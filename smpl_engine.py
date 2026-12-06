"""
Cinema Mode Temporal SMPL Engine (`smpl_engine.py`).

Provides standardized adapters for GVHMR and WHAM:
- Direct GPU CUDA inference when PyTorch+CUDA and GVHMR/WHAM are installed
  (or via CLI/python runner hooks).
- Direct import of `.npz` / `.json` results exported from Google Colab GPU
  (delegating parsing/normalization to `smpl_loader.py`).
- Emits canonical `mocap_v2` frames containing:
  * 24 temporal SMPL joint rotations (`joint_rotations` unit quaternions [x, y, z, w])
  * World-space camera-decoupled root trajectory (`root_translation`)
  * Foot contact probabilities (`foot_contact`: [left_heel, left_toe, right_heel, right_toe] in [0..1])
  * Optional 3D keypoints with confidence (`keypoints_3d`)
- Never crashes on DirectML / CPU-only hosts without CUDA or GVHMR/WHAM: reports
  clear structured status and signals clean fallback to `local_rtmw3d`.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from mocap_schema import SCHEMA_VERSION, validate_mocap_v2
from smpl_loader import (
    SMPL_24_NAMES,
    get_smpl_capabilities,
    load_smpl_bytes,
)


def _detect_backends(force_refresh: bool = False) -> dict[str, Any]:
    """Detect PyTorch/CUDA and GVHMR/WHAM backend availability safely."""
    base = get_smpl_capabilities(force_refresh=force_refresh)
    has_gvhmr_pkg = bool(importlib.util.find_spec("gvhmr") or importlib.util.find_spec("hmr4d"))
    has_wham_pkg = bool(importlib.util.find_spec("wham"))
    gvhmr_cli = os.environ.get("GVHMR_CMD", "").strip()
    wham_cli = os.environ.get("WHAM_CMD", "").strip()
    cuda_ok = bool(base.get("cuda"))

    gvhmr_ready = bool((cuda_ok and has_gvhmr_pkg) or gvhmr_cli)
    wham_ready = bool((cuda_ok and has_wham_pkg) or wham_cli)
    any_ready = gvhmr_ready or wham_ready

    if gvhmr_ready:
        engine = "gvhmr"
    elif wham_ready:
        engine = "wham"
    else:
        engine = "import_only"

    if any_ready:
        msg = f"Cinema SMPL ({engine.upper()}) sẵn sàng."
    else:
        msg = str(
            base.get("message")
            or "Không có CUDA/GVHMR/WHAM — hỗ trợ nhập file SMPL (.npz/.json) hoặc tự chuyển sang Local RTMW3D."
        )

    return {
        "available": any_ready,
        "cuda": cuda_ok,
        "engine": engine,
        "import_supported": True,
        "fallback_mode": "local_rtmw3d",
        "backends": {
            "gvhmr": {"installed": has_gvhmr_pkg, "cli": bool(gvhmr_cli), "ready": gvhmr_ready},
            "wham": {"installed": has_wham_pkg, "cli": bool(wham_cli), "ready": wham_ready},
        },
        "message": msg,
    }


def _to_numpy_or_plain(val: Any) -> Any:
    """Convert torch.Tensor / array-like objects safely to numpy or plain Python values."""
    if val is None or isinstance(val, (str, bytes, int, float, bool)):
        return val
    if isinstance(val, np.ndarray):
        return val
    # Support PyTorch / JAX / CuPy tensors without importing torch
    if hasattr(val, "detach") and callable(val.detach):
        try:
            t = val.detach()
            if hasattr(t, "cpu") and callable(t.cpu):
                t = t.cpu()
            if hasattr(t, "numpy") and callable(t.numpy):
                return np.asarray(t.numpy())
        except Exception:
            pass
    elif hasattr(val, "numpy") and callable(val.numpy):
        try:
            return np.asarray(val.numpy())
        except Exception:
            pass
    return val


def _flatten_raw_smpl_dict(raw_out: dict[str, Any]) -> dict[str, Any]:
    """
    Flatten nested GVHMR / WHAM output dicts (e.g. `smpl_params_global`, `net_outputs`)
    while preserving top-level keys and prioritizing global/world parameters over incam.
    """
    flat: dict[str, Any] = {}
    nested_priority = ("smpl_params_global", "global", "world", "smpl_params", "pred_smpl_params_global")
    # Pass 1: direct top-level non-dict entries
    for k, v in raw_out.items():
        if not isinstance(v, dict):
            flat[str(k)] = _to_numpy_or_plain(v)
    # Pass 2: high-priority global nested dicts first
    for pk in nested_priority:
        sub = raw_out.get(pk)
        if isinstance(sub, dict):
            for sk, sv in sub.items():
                if not isinstance(sv, dict):
                    flat.setdefault(str(sk), _to_numpy_or_plain(sv))
    # Pass 3: any other nested dicts (e.g. incam fallback or auxiliary outputs)
    for k, v in raw_out.items():
        if isinstance(v, dict) and k not in nested_priority:
            for sk, sv in v.items():
                if not isinstance(sv, dict):
                    flat.setdefault(str(sk), _to_numpy_or_plain(sv))
    return flat


def _pack_raw_dict_to_mocap_v2(
    raw_out: dict[str, Any],
    *,
    engine_label: str,
    default_fps: float = 24.0,
    one_euro_min_cutoff: float | None = None,
    one_euro_beta: float | None = None,
    foot_lock_ik: bool = True,
) -> dict[str, Any]:
    """
    Convert a raw GVHMR/WHAM dict output (numpy arrays, torch-like tensors, nested dicts,
    or JSON-serializable dicts) through `load_smpl_bytes` so all 24 joints, root_translation,
    foot_contact, and One-Euro filtering conform to `mocap_v2`.
    """
    # If already normalized mocap_v2 with frames, validate & enrich
    if (
        isinstance(raw_out, dict)
        and raw_out.get("schema_version") == SCHEMA_VERSION
        and isinstance(raw_out.get("frames"), list)
    ):
        ok, _ = validate_mocap_v2(raw_out)
        if ok:
            res = dict(raw_out)
            res.setdefault("ok", True)
            res["engine"] = engine_label
            res["source_mode"] = "cinema_smpl"
            return res

    # Flatten nested dicts & convert tensors before checking for numpy payloads
    flat_out = _flatten_raw_smpl_dict(raw_out)
    has_np = any(isinstance(v, np.ndarray) for v in flat_out.values())
    if has_np:
        buf = io.BytesIO()
        np_dict = {}
        for k, v in flat_out.items():
            if v is None:
                continue
            if isinstance(v, np.ndarray):
                np_dict[str(k)] = v
            elif isinstance(v, (int, float, bool)):
                np_dict[str(k)] = np.asarray(v)
            elif isinstance(v, (list, tuple)):
                try:
                    np_dict[str(k)] = np.asarray(v, dtype=np.float64)
                except Exception:
                    continue
        np.savez(buf, **np_dict)
        res = load_smpl_bytes(
            f"{engine_label.lower().replace(' ', '_')}.npz",
            buf.getvalue(),
            default_fps=default_fps,
            one_euro_min_cutoff=one_euro_min_cutoff,
            one_euro_beta=one_euro_beta,
            foot_lock_ik=foot_lock_ik,
        )
    else:
        raw_json = json.dumps(raw_out).encode("utf-8")
        res = load_smpl_bytes(
            f"{engine_label.lower().replace(' ', '_')}.json",
            raw_json,
            default_fps=default_fps,
            one_euro_min_cutoff=one_euro_min_cutoff,
            one_euro_beta=one_euro_beta,
            foot_lock_ik=foot_lock_ik,
        )

    res["engine"] = engine_label
    res["source_mode"] = "cinema_smpl"
    res["schema_version"] = SCHEMA_VERSION
    return res


class BaseSMPLAdapter:
    """Base adapter interface for Temporal SMPL video-to-motion backends."""

    name: str = "base"
    env_cmd_var: str = ""

    def __init__(self, runner: Callable[..., dict[str, Any] | Path | str] | None = None):
        # Optional injectable runner(video_path, fps=..., out_dir=...) for testing or custom integration
        self._runner = runner

    def is_available(self) -> bool:
        if self._runner is not None:
            return True
        caps = _detect_backends()
        return bool(caps.get("backends", {}).get(self.name, {}).get("ready", False))

    def _run_external_cli(self, video_path: Path, out_dir: Path, fps: float) -> Path:
        cmd_tpl = os.environ.get(self.env_cmd_var, "").strip()
        if not cmd_tpl:
            raise RuntimeError(f"{self.name.upper()} CLI chưa cấu hình ({self.env_cmd_var}).")
        out_npz = out_dir / f"{self.name}_output.npz"

        def _fmt_path(placeholder: str, p: Path) -> str:
            s = str(p)
            # Quote paths containing whitespace unless the user template already quoted the placeholder
            if any(ch.isspace() for ch in s) and (f'"{placeholder}"' not in cmd_tpl and f"'{placeholder}'" not in cmd_tpl):
                return f'"{s}"'
            return s

        cmd_str = cmd_tpl.format(
            video=_fmt_path("{video}", video_path),
            out=_fmt_path("{out}", out_npz),
            out_dir=_fmt_path("{out_dir}", out_dir),
            fps=float(fps),
        )
        cp = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, timeout=1800)
        if cp.returncode != 0:
            raise RuntimeError(f"{self.name.upper()} exited with code {cp.returncode}: {(cp.stderr or cp.stdout)[-400:]}")
        if out_npz.is_file():
            return out_npz
        # Search output directory for emitted .npz or .json
        for pat in ("*.npz", "*.json"):
            cands = sorted(out_dir.rglob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                return cands[0]
        raise RuntimeError(f"{self.name.upper()} chạy xong nhưng không tìm thấy file .npz/.json đầu ra.")

    def _run_native_python(self, video_path: Path, out_dir: Path, fps: float) -> dict[str, Any] | Path:
        raise NotImplementedError

    def infer_video(
        self,
        video_path: Path | str,
        *,
        fps: float = 24.0,
        one_euro_min_cutoff: float | None = None,
        one_euro_beta: float | None = None,
        foot_lock_ik: bool = True,
    ) -> dict[str, Any]:
        if not self.is_available():
            raise RuntimeError(f"Backend Cinema SMPL '{self.name}' chưa sẵn sàng trên máy này.")

        vpath = Path(video_path)
        with tempfile.TemporaryDirectory(prefix=f"smpl_{self.name}_") as td:
            out_dir = Path(td)
            if self._runner is not None:
                raw_out = self._runner(vpath, fps=fps, out_dir=out_dir)
            elif os.environ.get(self.env_cmd_var, "").strip():
                raw_out = self._run_external_cli(vpath, out_dir, fps)
            else:
                raw_out = self._run_native_python(vpath, out_dir, fps)

            engine_label = f"Cinema SMPL ({self.name.upper()})"
            if isinstance(raw_out, (str, Path)):
                p = Path(raw_out)
                res = load_smpl_bytes(
                    p.name,
                    p.read_bytes(),
                    default_fps=fps,
                    one_euro_min_cutoff=one_euro_min_cutoff,
                    one_euro_beta=one_euro_beta,
                    foot_lock_ik=foot_lock_ik,
                )
                res["engine"] = engine_label
                res["source_mode"] = "cinema_smpl"
                res["schema_version"] = SCHEMA_VERSION
                return res

            if isinstance(raw_out, dict):
                return _pack_raw_dict_to_mocap_v2(
                    raw_out,
                    engine_label=engine_label,
                    default_fps=fps,
                    one_euro_min_cutoff=one_euro_min_cutoff,
                    one_euro_beta=one_euro_beta,
                    foot_lock_ik=foot_lock_ik,
                )

            raise ValueError(f"Đầu ra không hợp lệ từ adapter {self.name}: {type(raw_out).__name__}")


class GVHMRAdapter(BaseSMPLAdapter):
    """Adapter for GVHMR (Gravity-View Human Motion Recovery, global world-space SMPL)."""

    name = "gvhmr"
    env_cmd_var = "GVHMR_CMD"

    def _run_native_python(self, video_path: Path, out_dir: Path, fps: float) -> dict[str, Any] | Path:
        # Try official GVHMR / hmr4d Python entry points when installed in a CUDA environment
        for mod_name in ("gvhmr", "hmr4d"):
            if importlib.util.find_spec(mod_name) is not None:
                mod = __import__(mod_name)
                fn = getattr(mod, "infer_video", None) or getattr(mod, "run_video", None)
                if callable(fn):
                    return fn(str(video_path), output_dir=str(out_dir), fps=float(fps))
        raise RuntimeError(
            "Đã phát hiện gói GVHMR nhưng không có API `infer_video` trực tiếp. "
            "Hãy đặt biến môi trường GVHMR_CMD hoặc nhập file .npz xuất từ Colab."
        )


class WHAMAdapter(BaseSMPLAdapter):
    """Adapter for WHAM (World-grounded Humans with Accurate Motion)."""

    name = "wham"
    env_cmd_var = "WHAM_CMD"

    def _run_native_python(self, video_path: Path, out_dir: Path, fps: float) -> dict[str, Any] | Path:
        if importlib.util.find_spec("wham") is not None:
            mod = __import__("wham")
            fn = getattr(mod, "infer_video", None) or getattr(mod, "run_video", None)
            if callable(fn):
                return fn(str(video_path), output_dir=str(out_dir), fps=float(fps))
        raise RuntimeError(
            "Đã phát hiện gói WHAM nhưng không có API `infer_video` trực tiếp. "
            "Hãy đặt biến môi trường WHAM_CMD hoặc nhập file .npz xuất từ Colab."
        )


class SMPLEngine:
    """
    Unified Cinema Mode engine managing GVHMR & WHAM adapters plus `.npz`/`.json` import.
    """

    def __init__(
        self,
        gvhmr_adapter: GVHMRAdapter | None = None,
        wham_adapter: WHAMAdapter | None = None,
    ):
        self.gvhmr = gvhmr_adapter or GVHMRAdapter()
        self.wham = wham_adapter or WHAMAdapter()

    def get_status(self, force_refresh: bool = False) -> dict[str, Any]:
        status = _detect_backends(force_refresh=force_refresh)
        # Reflect injected test/custom adapters as well
        g_ready = self.gvhmr.is_available()
        w_ready = self.wham.is_available()
        status["backends"]["gvhmr"]["ready"] = g_ready
        status["backends"]["wham"]["ready"] = w_ready
        if g_ready or w_ready:
            status["available"] = True
            status["engine"] = "gvhmr" if g_ready else "wham"
            status["message"] = f"Cinema SMPL ({status['engine'].upper()}) sẵn sàng."
        return status

    def select_adapter(self, preferred_backend: str = "auto") -> BaseSMPLAdapter | None:
        pref = str(preferred_backend or "auto").strip().lower()
        if pref == "gvhmr":
            return self.gvhmr if self.gvhmr.is_available() else None
        if pref == "wham":
            return self.wham if self.wham.is_available() else None
        if self.gvhmr.is_available():
            return self.gvhmr
        if self.wham.is_available():
            return self.wham
        return None

    def import_smpl_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        default_fps: float = 24.0,
        one_euro_min_cutoff: float | None = None,
        one_euro_beta: float | None = None,
        foot_lock_ik: bool = True,
    ) -> dict[str, Any]:
        """Import `.npz` or `.json` exported from GVHMR / WHAM / Google Colab GPU."""
        return load_smpl_bytes(
            filename,
            raw_bytes,
            default_fps=default_fps,
            one_euro_min_cutoff=one_euro_min_cutoff,
            one_euro_beta=one_euro_beta,
            foot_lock_ik=foot_lock_ik,
        )

    def import_smpl_file(self, path: Path | str, **kwargs: Any) -> dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp SMPL: {p}")
        return self.import_smpl_bytes(p.name, p.read_bytes(), **kwargs)

    def run_video_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        target_fps: float = 24.0,
        preferred_backend: str = "auto",
        one_euro_min_cutoff: float | None = None,
        one_euro_beta: float | None = None,
        foot_lock_ik: bool = True,
        progress_cb: Callable[..., None] | None = None,
    ) -> dict[str, Any]:
        """
        Execute Cinema SMPL on uploaded media bytes:
        - `.npz` / `.json`: imports directly into `mocap_v2`.
        - Video file + ready GVHMR/WHAM adapter: runs temporal SMPL inference.
        - Video file without CUDA/GVHMR/WHAM: returns structured non-crashing fallback
          response (`ok=False, fallback=True, fallback_mode='local_rtmw3d'`).
        """
        ext = Path(filename or "").suffix.lower()
        fps = float(target_fps) if (target_fps and target_fps > 0) else 24.0

        if ext in (".npz", ".json"):
            if progress_cb:
                progress_cb(0, 1, 0, 0.0, "smpl")
            res = self.import_smpl_bytes(
                filename,
                raw_bytes,
                default_fps=fps,
                one_euro_min_cutoff=one_euro_min_cutoff,
                one_euro_beta=one_euro_beta,
                foot_lock_ik=foot_lock_ik,
            )
            if progress_cb:
                progress_cb(res["total_frames"], res["total_frames"], res["detected_frames"], res["speed_fps"], "smpl")
            return res

        adapter = self.select_adapter(preferred_backend=preferred_backend)
        status = self.get_status()
        if adapter is None:
            return {
                "ok": False,
                "fallback": True,
                "fallback_mode": "local_rtmw3d",
                "status": status,
                "message": (
                    f"Cinema SMPL video inference chưa khả dụng ({status.get('message', 'thiếu CUDA/GVHMR/WHAM')}). "
                    "Hỗ trợ nhập tệp .npz/.json hoặc tự động chuyển sang Local RTMW3D."
                ),
            }

        t0 = time.time()
        if progress_cb:
            progress_cb(0, 1, 0, 0.0, "smpl")
        with tempfile.NamedTemporaryFile(suffix=ext or ".mp4", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_video = Path(tf.name)
        try:
            res = adapter.infer_video(
                tmp_video,
                fps=fps,
                one_euro_min_cutoff=one_euro_min_cutoff,
                one_euro_beta=one_euro_beta,
                foot_lock_ik=foot_lock_ik,
            )
            res["elapsed_sec"] = round(max(0.001, time.time() - t0), 3)
            if progress_cb:
                progress_cb(res["total_frames"], res["total_frames"], res["detected_frames"], res["speed_fps"], "smpl")
            return res
        except Exception as exc:
            return {
                "ok": False,
                "fallback": True,
                "fallback_mode": "local_rtmw3d",
                "status": status,
                "message": f"Cinema SMPL ({adapter.name.upper()}) gặp lỗi: {exc}. Đã tự động chuyển sang Local RTMW3D.",
            }
        finally:
            try:
                tmp_video.unlink(missing_ok=True)
            except Exception:
                pass


# Shared default engine instance
DEFAULT_SMPL_ENGINE = SMPLEngine()


def get_smpl_engine_status(force_refresh: bool = False) -> dict[str, Any]:
    return DEFAULT_SMPL_ENGINE.get_status(force_refresh=force_refresh)
