"""
Lightweight SMPL / GVHMR / WHAM capability detector and motion loader.

Pure NumPy + stdlib (+ optional motion_filters.py One-Euro filtering).
Safely detects optional PyTorch / CUDA / GVHMR / WHAM without importing heavy
libraries or crashing on DirectML / CPU-only hosts.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from motion_filters import (
    apply_bidirectional_one_euro,
    apply_two_bone_foot_lock,
    filter_positions_1e,
    filter_quaternions_1e,
    quat_align_hemisphere,
    quat_normalize,
)

SMPL_24_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)

SMPL_JOINT_ALIASES: dict[str, str] = {
    "global_orient": "pelvis",
    "root_orient": "pelvis",
    "root": "pelvis",
    "hips": "pelvis",
    "l_hip": "left_hip",
    "r_hip": "right_hip",
    "l_knee": "left_knee",
    "r_knee": "right_knee",
    "l_ankle": "left_ankle",
    "r_ankle": "right_ankle",
    "l_foot": "left_foot",
    "r_foot": "right_foot",
    "l_collar": "left_collar",
    "r_collar": "right_collar",
    "l_shoulder": "left_shoulder",
    "r_shoulder": "right_shoulder",
    "l_elbow": "left_elbow",
    "r_elbow": "right_elbow",
    "l_wrist": "left_wrist",
    "r_wrist": "right_wrist",
    "l_hand": "left_hand",
    "r_hand": "right_hand",
}

IDENTITY_QUAT: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
_CAPABILITIES_CACHE: dict[str, Any] | None = None


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


def _as_opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def get_smpl_capabilities(force_refresh: bool = False) -> dict[str, Any]:
    """
    Detect optional PyTorch + CUDA + GVHMR/WHAM video-to-SMPL availability.
    Never crashes when torch/CUDA is absent (e.g. DirectML RTX 3050 setups).
    """
    global _CAPABILITIES_CACHE
    if _CAPABILITIES_CACHE is not None and not force_refresh:
        return dict(_CAPABILITIES_CACHE)

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        caps = {
            "available": False,
            "cuda": False,
            "engine": "import_only",
            "import_supported": True,
            "message": "PyTorch/CUDA chưa cài — dùng nhập SMPL (.npz/.json) hoặc Local RTMW3D (DirectML).",
        }
        _CAPABILITIES_CACHE = caps
        return dict(caps)

    has_cuda = False
    try:
        import torch  # type: ignore

        has_cuda = bool(torch.cuda.is_available())
    except Exception as exc:
        caps = {
            "available": False,
            "cuda": False,
            "engine": "import_only",
            "import_supported": True,
            "message": f"Không khởi tạo được PyTorch/CUDA ({exc}) — dùng nhập SMPL (.npz/.json) hoặc Local RTMW3D.",
        }
        _CAPABILITIES_CACHE = caps
        return dict(caps)

    has_gvhmr = bool(importlib.util.find_spec("gvhmr") or importlib.util.find_spec("hmr4d"))
    has_wham = bool(importlib.util.find_spec("wham"))

    if has_cuda and (has_gvhmr or has_wham):
        engine = "gvhmr" if has_gvhmr else "wham"
        caps = {
            "available": True,
            "cuda": True,
            "engine": engine,
            "import_supported": True,
            "message": f"Cinema SMPL ({engine.upper()}) sẵn sàng trên CUDA GPU.",
        }
    elif has_cuda:
        caps = {
            "available": False,
            "cuda": True,
            "engine": "import_only",
            "import_supported": True,
            "message": "CUDA sẵn sàng nhưng chưa cài GVHMR/WHAM — hỗ trợ nhập SMPL (.npz/.json).",
        }
    else:
        caps = {
            "available": False,
            "cuda": False,
            "engine": "import_only",
            "import_supported": True,
            "message": "Không phát hiện CUDA GPU cho GVHMR/WHAM — hỗ trợ nhập SMPL (.npz/.json) hoặc Local RTMW3D.",
        }

    _CAPABILITIES_CACHE = caps
    return dict(caps)


# ---------------------------------------------------------------------------
# Rotation conversion helpers -> normalized unit quaternion [x, y, z, w]
# ---------------------------------------------------------------------------

def axis_angle_to_quat(rotvec: Sequence[float]) -> list[float]:
    if rotvec is None or len(rotvec) != 3:
        return list(IDENTITY_QUAT)
    rx, ry, rz = _safe_float(rotvec[0]), _safe_float(rotvec[1]), _safe_float(rotvec[2])
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-8:
        return list(IDENTITY_QUAT)
    half = 0.5 * theta
    s = math.sin(half) / theta
    w = math.cos(half)
    return list(quat_normalize((rx * s, ry * s, rz * s, w)))


def rotmat_to_quat(mat: Any) -> list[float]:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size != 9 or not np.all(np.isfinite(arr)):
        return list(IDENTITY_QUAT)
    m = arr.reshape(3, 3)
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])

    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(max(1e-12, tr + 1.0)) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return list(quat_normalize((x, y, z, w)))


def to_unit_quat(val: Any) -> list[float]:
    if val is None:
        return list(IDENTITY_QUAT)
    if isinstance(val, dict):
        if all(k in val for k in ("x", "y", "z", "w")):
            return list(quat_normalize((val["x"], val["y"], val["z"], val["w"])))
        return list(IDENTITY_QUAT)
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape == (3, 3) or arr.size == 9:
        return rotmat_to_quat(arr)
    flat = arr.reshape(-1)
    if flat.size == 4:
        return list(quat_normalize((flat[0], flat[1], flat[2], flat[3])))
    if flat.size == 3:
        return axis_angle_to_quat((flat[0], flat[1], flat[2]))
    return list(IDENTITY_QUAT)


def _complete_24_joints(raw_map: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {name: list(IDENTITY_QUAT) for name in SMPL_24_NAMES}
    for k, v in raw_map.items():
        canon = SMPL_JOINT_ALIASES.get(str(k), str(k))
        if canon in out:
            out[canon] = to_unit_quat(v)
    return out


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _normalize_contact_row(row: Any, treat_as_logits: bool = False) -> list[float]:
    if row is None:
        return [0.0, 0.0, 0.0, 0.0]
    if isinstance(row, dict):
        lh = _safe_float(row.get("l_heel", row.get("left_heel", row.get("L", row.get("left", 0.0)))))
        lt = _safe_float(row.get("l_toe", row.get("left_toe", row.get("L", row.get("left", lh)))))
        rh = _safe_float(row.get("r_heel", row.get("right_heel", row.get("R", row.get("right", 0.0)))))
        rt = _safe_float(row.get("r_toe", row.get("right_toe", row.get("R", row.get("right", rh)))))
        vals = [lh, lt, rh, rt]
    else:
        arr = np.asarray(row, dtype=np.float64).reshape(-1)
        if arr.size >= 4:
            vals = [_safe_float(arr[0]), _safe_float(arr[1]), _safe_float(arr[2]), _safe_float(arr[3])]
        elif arr.size == 2:
            lv, rv = _safe_float(arr[0]), _safe_float(arr[1])
            vals = [lv, lv, rv, rv]
        elif arr.size == 1:
            v = _safe_float(arr[0])
            vals = [v, v, v, v]
        else:
            vals = [0.0, 0.0, 0.0, 0.0]

    if treat_as_logits:
        vals = [_sigmoid(v) for v in vals]
    return [round(max(0.0, min(1.0, v)), 4) for v in vals]


def _normalize_contact_seq(raw: Any, t_len: int, is_logits_key: bool = False) -> list[list[float]]:
    if raw is None:
        return [[0.0, 0.0, 0.0, 0.0] for _ in range(t_len)]
    if isinstance(raw, dict):
        row = _normalize_contact_row(raw, treat_as_logits=is_logits_key)
        return [list(row) for _ in range(t_len)]
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0:
        return [[0.0, 0.0, 0.0, 0.0] for _ in range(t_len)]
    finite_vals = arr[np.isfinite(arr)]
    auto_logits = is_logits_key or (
        finite_vals.size > 0 and (float(np.min(finite_vals)) < -0.05 or float(np.max(finite_vals)) > 1.05)
    )
    if arr.ndim == 1:
        if t_len == 1 and arr.size in (2, 4, 6):
            return [_normalize_contact_row(arr, treat_as_logits=auto_logits)]
        if arr.size == t_len:
            return [_normalize_contact_row([arr[i]], treat_as_logits=auto_logits) for i in range(t_len)]
        row = _normalize_contact_row(arr, treat_as_logits=auto_logits)
        return [list(row) for _ in range(t_len)]
    out = []
    for i in range(t_len):
        src = arr[min(i, arr.shape[0] - 1)]
        out.append(_normalize_contact_row(src, treat_as_logits=auto_logits))
    return out


def _normalize_transl_row(row: Any) -> list[float]:
    if row is None:
        return [0.0, 0.0, 0.0]
    if isinstance(row, dict):
        return [
            round(_safe_float(row.get("x", 0.0)), 5),
            round(_safe_float(row.get("y", 0.0)), 5),
            round(_safe_float(row.get("z", 0.0)), 5),
        ]
    arr = np.asarray(row, dtype=np.float64).reshape(-1)
    if arr.size >= 3:
        return [round(_safe_float(arr[0]), 5), round(_safe_float(arr[1]), 5), round(_safe_float(arr[2]), 5)]
    return [0.0, 0.0, 0.0]


def _normalize_transl_seq(raw: Any, t_len: int) -> list[list[float]]:
    if raw is None:
        return [[0.0, 0.0, 0.0] for _ in range(t_len)]
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0:
        return [[0.0, 0.0, 0.0] for _ in range(t_len)]
    if arr.ndim == 1:
        row = _normalize_transl_row(arr)
        return [list(row) for _ in range(t_len)]
    return [_normalize_transl_row(arr[min(i, arr.shape[0] - 1)]) for i in range(t_len)]


def _normalize_keypoints_3d_frame(raw_frame: Any, conf_frame: Any = None) -> list[dict[str, Any]]:
    if raw_frame is None:
        return []
    if isinstance(raw_frame, list) and raw_frame and isinstance(raw_frame[0], dict):
        out = []
        for idx, pt in enumerate(raw_frame):
            if not isinstance(pt, dict):
                continue
            c = _safe_float(pt.get("confidence", pt.get("visibility", 1.0)), 1.0)
            out.append({
                "index": int(_safe_float(pt.get("index", idx), idx)),
                "x": round(_safe_float(pt.get("x", 0.0)), 5),
                "y": round(_safe_float(pt.get("y", 0.0)), 5),
                "z": round(_safe_float(pt.get("z", 0.0)), 5),
                "confidence": round(max(0.0, min(1.0, c)), 4),
            })
        return out
    arr = np.asarray(raw_frame, dtype=np.float64)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[1] < 3:
        return []
    conf_arr = np.asarray(conf_frame, dtype=np.float64).reshape(-1) if conf_frame is not None else None
    out = []
    for idx in range(int(arr.shape[0])):
        if arr.shape[1] >= 4:
            c = _safe_float(arr[idx, 3], 1.0)
        elif conf_arr is not None and idx < conf_arr.size:
            c = _safe_float(conf_arr[idx], 1.0)
        else:
            c = 1.0
        out.append({
            "index": idx,
            "x": round(_safe_float(arr[idx, 0]), 5),
            "y": round(_safe_float(arr[idx, 1]), 5),
            "z": round(_safe_float(arr[idx, 2]), 5),
            "confidence": round(max(0.0, min(1.0, c)), 4),
        })
    return out


def _normalize_keypoints_3d_seq(raw: Any, t_len: int, conf_raw: Any = None) -> list[list[dict[str, Any]]]:
    if raw is None:
        return [[] for _ in range(t_len)]
    if isinstance(raw, list) and raw and isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], dict):
        return [_normalize_keypoints_3d_frame(raw[min(i, len(raw) - 1)]) for i in range(t_len)]
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0:
        return [[] for _ in range(t_len)]
    if arr.ndim == 2:
        row = _normalize_keypoints_3d_frame(arr, conf_raw)
        return [list(row) for _ in range(t_len)]
    if arr.ndim != 3:
        return [[] for _ in range(t_len)]
    conf_arr = np.asarray(conf_raw, dtype=np.float64) if conf_raw is not None else None
    out = []
    for i in range(t_len):
        c_row = None
        if conf_arr is not None and conf_arr.size > 0:
            c_row = conf_arr[min(i, conf_arr.shape[0] - 1)] if conf_arr.ndim >= 2 else conf_arr
        out.append(_normalize_keypoints_3d_frame(arr[min(i, arr.shape[0] - 1)], c_row))
    return out


# ---------------------------------------------------------------------------
# Pose tensor decoding (axis-angle, 3x3 rotmat, or quat) -> per-frame 24 joints
# ---------------------------------------------------------------------------

def _decode_single_global_orient(arr: np.ndarray, t_idx: int) -> list[float]:
    if arr.ndim == 1:
        return to_unit_quat(arr)
    if arr.ndim == 2 and arr.shape == (3, 3):
        return rotmat_to_quat(arr)
    item = arr[min(t_idx, arr.shape[0] - 1)]
    if item.ndim >= 2 and item.shape[0] == 1:
        item = item[0]
    return to_unit_quat(item)


def _decode_pose_sequence(
    pose_arr: Any | None,
    global_orient: Any | None = None,
) -> list[dict[str, list[float]]]:
    go_np = None
    if global_orient is not None:
        go_np = np.asarray(global_orient, dtype=np.float64)
        if go_np.size == 0:
            go_np = None

    if pose_arr is None:
        if go_np is None:
            return []
        if go_np.ndim == 1 or go_np.shape == (3, 3):
            t_len = 1
        else:
            t_len = int(go_np.shape[0])
        frames = []
        for i in range(t_len):
            jm = {name: list(IDENTITY_QUAT) for name in SMPL_24_NAMES}
            jm["pelvis"] = _decode_single_global_orient(go_np, i)
            frames.append(jm)
        return frames

    arr = np.asarray(pose_arr, dtype=np.float64)
    if arr.size == 0:
        return []

    # Promote single-frame arrays to batch dimension T=1
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2 and arr.shape[0] in (21, 22, 23, 24) and arr.shape[1] in (3, 4, 9):
        arr = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[0] in (21, 22, 23, 24) and arr.shape[1:] == (3, 3):
        arr = arr[None, :, :, :]

    t_len = int(arr.shape[0])
    if t_len <= 0:
        return []

    # Reshape flat (T, D) into (T, J, K)
    if arr.ndim == 2:
        d = int(arr.shape[1])
        if d in (72, 69, 66, 63):
            arr = arr.reshape(t_len, d // 3, 3)
        elif d in (96, 92, 88, 84):
            arr = arr.reshape(t_len, d // 4, 4)
        elif d in (216, 207, 198, 189):
            arr = arr.reshape(t_len, d // 9, 3, 3)
        else:
            raise ValueError(f"Không hỗ trợ kích thước mảng pose SMPL: {arr.shape}")

    n_joints = int(arr.shape[1])
    if n_joints < 1:
        raise ValueError(f"Số khớp SMPL không hợp lệ: {arr.shape}")

    # 24+ joints include pelvis at index 0; 21/22/23 joints are body_pose starting at index 1 (left_hip)
    start_offset = 0 if n_joints >= 24 else 1

    frames: list[dict[str, list[float]]] = []
    for t_i in range(t_len):
        jm: dict[str, list[float]] = {name: list(IDENTITY_QUAT) for name in SMPL_24_NAMES}
        if go_np is not None:
            jm["pelvis"] = _decode_single_global_orient(go_np, t_i)
        for j_i in range(n_joints):
            target_idx = start_offset + j_i
            if target_idx >= len(SMPL_24_NAMES):
                break
            jm[SMPL_24_NAMES[target_idx]] = to_unit_quat(arr[t_i, j_i])
        if go_np is not None and start_offset == 0:
            # Explicit global_orient overrides pelvis if both provided
            jm["pelvis"] = _decode_single_global_orient(go_np, t_i)
        frames.append(jm)
    return frames


def _pick_first(mapping: dict[str, Any], keys: Sequence[str]) -> tuple[str | None, Any]:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return k, mapping[k]
    return None, None


def _flatten_npz_mapping(npz_obj: Any) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k in npz_obj.files:
        v = npz_obj[k]
        # Handle GVHMR/WHAM nested dict saved as 0-d object array
        if isinstance(v, np.ndarray) and v.dtype == object and v.ndim == 0:
            try:
                inner = v.item()
                if isinstance(inner, dict):
                    for ik, iv in inner.items():
                        flat.setdefault(str(ik), iv)
                    continue
            except Exception:
                pass
        flat[str(k)] = v
        # Also expose trailing segment after '/' (e.g. 'smpl_params_global/body_pose')
        if "/" in str(k):
            flat.setdefault(str(k).rsplit("/", 1)[-1], v)
    return flat


def _parse_npz_bytes(raw_bytes: bytes, default_fps: float) -> tuple[float, list[dict[str, Any]]]:
    if not zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        raise ValueError("File .npz không hợp lệ (không phải định dạng lưu trữ NPZ/ZIP).")
    try:
        try:
            npz = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        except ValueError:
            npz = np.load(io.BytesIO(raw_bytes), allow_pickle=True)
    except Exception as exc:
        raise ValueError(f"File .npz không hợp lệ: {exc}") from exc

    with npz:
        if not getattr(npz, "files", None):
            raise ValueError("File .npz rỗng, không có dữ liệu SMPL.")
        data = _flatten_npz_mapping(npz)

    _, fps_raw = _pick_first(data, ("fps", "mocap_framerate", "framerate", "frame_rate"))
    fps = _safe_float(np.asarray(fps_raw).reshape(-1)[0], default_fps) if fps_raw is not None else default_fps
    if fps <= 0.1 or fps > 240.0:
        fps = default_fps

    _, body_pose = _pick_first(data, ("body_pose", "pose_body", "pred_body_pose"))
    _, global_orient = _pick_first(data, ("global_orient", "root_orient", "pred_global_orient", "orient"))
    _, full_pose = _pick_first(
        data,
        ("pose_world", "poses", "pose", "full_pose", "smpl_poses", "joint_rotations", "rotvecs", "quats", "rotmats"),
    )

    if body_pose is not None:
        joint_seq = _decode_pose_sequence(body_pose, global_orient=global_orient)
    elif full_pose is not None:
        joint_seq = _decode_pose_sequence(full_pose, global_orient=global_orient)
    elif global_orient is not None:
        joint_seq = _decode_pose_sequence(None, global_orient=global_orient)
    else:
        raise ValueError(
            "Không tìm thấy khóa pose SMPL trong .npz (cần global_orient/body_pose, pose_world, hoặc poses)."
        )

    t_len = len(joint_seq)
    if t_len == 0:
        raise ValueError("File .npz không có frame SMPL nào.")

    _, transl_raw = _pick_first(
        data, ("transl", "trans_world", "root_translation", "pred_transl", "trans", "root_pos", "rootPos")
    )
    transl_seq = _normalize_transl_seq(transl_raw, t_len)

    c_key, contact_raw = _pick_first(data, ("static_conf", "static_conf_logits", "foot_contact", "contact", "contacts"))
    contact_seq = _normalize_contact_seq(contact_raw, t_len, is_logits_key=(c_key == "static_conf_logits"))

    _, kps_raw = _pick_first(data, ("keypoints_3d", "joints3d", "pred_j3d", "j3d", "joints_3d"))
    _, kps_conf = _pick_first(data, ("keypoints_3d_conf", "joints3d_conf", "kp3d_conf"))
    kps_seq = _normalize_keypoints_3d_seq(kps_raw, t_len, conf_raw=kps_conf)

    _, ts_raw = _pick_first(data, ("timestamps", "t", "times"))
    ts_arr = np.asarray(ts_raw, dtype=np.float64).reshape(-1) if ts_raw is not None else None

    _, cuts_raw = _pick_first(data, ("cuts", "cut"))
    cuts_arr = np.asarray(cuts_raw).reshape(-1) if cuts_raw is not None else None

    frames = []
    for i in range(t_len):
        t_val = _safe_float(ts_arr[i], i / fps) if (ts_arr is not None and i < ts_arr.size) else (i / fps)
        is_cut = bool(cuts_arr[i]) if (cuts_arr is not None and i < cuts_arr.size) else (i == 0)
        t_r = round(t_val, 4)
        fps_r = round(fps, 3)
        frames.append({
            "t": t_r,
            "timestamp": t_r,
            "fps": fps_r,
            "cut": is_cut,
            "actors": [
                {
                    "actor_id": 0,
                    "id": 0,
                    "source": "smpl",
                    "fps": fps_r,
                    "timestamp": t_r,
                    "root_translation": transl_seq[i],
                    "joint_rotations": joint_seq[i],
                    "keypoints_3d": kps_seq[i],
                    "foot_contact": contact_seq[i],
                }
            ],
        })
    return fps, frames


def _parse_json_actor_entry(
    entry: dict[str, Any],
    default_aid: int = 0,
    fps: float = 24.0,
    timestamp: float = 0.0,
) -> dict[str, Any] | None:
    aid = int(_safe_float(entry.get("actor_id", entry.get("id", default_aid)), default_aid))
    j_map: dict[str, list[float]] | None = None

    j_src = entry.get("joint_rotations") or entry.get("quats") or entry.get("smpl_quats")
    if isinstance(j_src, dict):
        j_map = _complete_24_joints(j_src)
    else:
        pose_src = (
            entry.get("body_pose")
            or entry.get("pose_world")
            or entry.get("poses")
            or entry.get("rotvecs")
            or entry.get("rotmats")
        )
        go_src = entry.get("global_orient") or entry.get("root_orient")
        if pose_src is not None or go_src is not None:
            seq = _decode_pose_sequence(pose_src, global_orient=go_src)
            if seq:
                j_map = seq[0]
        else:
            # Direct joint keys at dict top level (e.g. {"pelvis": [...], "left_hip": [...]})
            present_joints = {k: v for k, v in entry.items() if k in SMPL_24_NAMES or k in SMPL_JOINT_ALIASES}
            if present_joints:
                j_map = _complete_24_joints(present_joints)

    if j_map is None:
        return None

    transl_raw = (
        entry.get("root_translation")
        if "root_translation" in entry
        else entry.get("transl", entry.get("trans_world", entry.get("rootPos", entry.get("root"))))
    )
    contact_raw = (
        entry.get("foot_contact")
        if "foot_contact" in entry
        else entry.get("contact", entry.get("static_conf"))
    )
    kps_raw = entry.get("keypoints_3d", entry.get("joints3d", entry.get("pred_j3d")))
    return {
        "actor_id": aid,
        "id": aid,
        "source": "smpl",
        "fps": round(_safe_float(entry.get("fps", fps), fps), 3),
        "timestamp": round(_safe_float(entry.get("timestamp", timestamp), timestamp), 4),
        "root_translation": _normalize_transl_row(transl_raw),
        "joint_rotations": j_map,
        "keypoints_3d": _normalize_keypoints_3d_frame(kps_raw),
        "foot_contact": _normalize_contact_row(contact_raw),
    }


def _parse_json_bytes(raw_bytes: bytes, default_fps: float) -> tuple[float, list[dict[str, Any]]]:
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"File JSON SMPL không hợp lệ: {exc}") from exc

    fps = default_fps
    if isinstance(doc, dict):
        fps = _safe_float(doc.get("fps", doc.get("framerate", default_fps)), default_fps)
        if fps <= 0.1 or fps > 240.0:
            fps = default_fps

    # Case 1 & 2: frame list (top-level list or dict["frames"])
    raw_frames = doc if isinstance(doc, list) else (doc.get("frames") if isinstance(doc, dict) else None)
    if isinstance(raw_frames, list) and len(raw_frames) > 0:
        frames = []
        for idx, fr in enumerate(raw_frames):
            if not isinstance(fr, dict):
                continue
            t_val = _safe_float(fr.get("t", fr.get("timestamp", idx / fps)), idx / fps)
            fr_fps = _safe_float(fr.get("fps", fps), fps)
            is_cut = bool(fr.get("cut", idx == 0))
            actors = []
            if isinstance(fr.get("actors"), list):
                for r_idx, a_raw in enumerate(fr["actors"]):
                    if isinstance(a_raw, dict):
                        parsed_a = _parse_json_actor_entry(a_raw, default_aid=r_idx, fps=fr_fps, timestamp=t_val)
                        if parsed_a is not None:
                            actors.append(parsed_a)
            else:
                parsed_a = _parse_json_actor_entry(fr, default_aid=0, fps=fr_fps, timestamp=t_val)
                if parsed_a is not None:
                    actors.append(parsed_a)
            if actors:
                frames.append({
                    "t": round(t_val, 4),
                    "timestamp": round(t_val, 4),
                    "fps": round(fr_fps, 3),
                    "cut": is_cut,
                    "actors": actors,
                })
        if not frames:
            raise ValueError("JSON frames không chứa dữ liệu khớp SMPL hợp lệ.")
        return fps, frames

    if not isinstance(doc, dict):
        raise ValueError("Định dạng JSON SMPL không hợp lệ (cần object hoặc list frames).")

    # Case 3a: joint_rotations as list-of-dicts OR dict-of-sequences
    jr = doc.get("joint_rotations") or doc.get("quats")
    joint_seq: list[dict[str, list[float]]] | None = None
    if isinstance(jr, list) and jr and isinstance(jr[0], dict):
        joint_seq = [_complete_24_joints(item) for item in jr]
    elif isinstance(jr, dict) and jr:
        first_v = next(iter(jr.values()))
        # Detect dict-of-sequences: e.g. {"pelvis": [[x,y,z,w], ...]} vs single frame {"pelvis": [x,y,z,w]}
        if isinstance(first_v, list) and first_v and isinstance(first_v[0], (list, dict)):
            # Beware single 3x3 orthogonal rotation matrix vs 3 frames of axis-angle vectors
            is_single_rotmat = False
            if len(first_v) == 3 and all(
                isinstance(r, list) and len(r) == 3 and all(isinstance(n, (int, float)) for n in r)
                for r in first_v
            ):
                m = np.asarray(first_v, dtype=np.float64)
                if np.all(np.isfinite(m)):
                    det = float(np.linalg.det(m))
                    ortho_err = float(np.max(np.abs(m.T @ m - np.eye(3))))
                    is_single_rotmat = (abs(det - 1.0) < 0.15 and ortho_err < 0.15)
            if not is_single_rotmat:
                t_len = len(first_v)
                joint_seq = []
                for i in range(t_len):
                    frame_map = {k: v[min(i, len(v) - 1)] for k, v in jr.items() if isinstance(v, list) and v}
                    joint_seq.append(_complete_24_joints(frame_map))
            else:
                joint_seq = [_complete_24_joints(jr)]
        else:
            joint_seq = [_complete_24_joints(jr)]

    # Case 3b: sequence arrays (body_pose / global_orient / pose_world / poses)
    if joint_seq is None:
        _, body_pose = _pick_first(doc, ("body_pose", "pose_body", "pred_body_pose"))
        _, global_orient = _pick_first(doc, ("global_orient", "root_orient", "pred_global_orient"))
        _, full_pose = _pick_first(doc, ("pose_world", "poses", "pose", "full_pose", "rotvecs", "rotmats"))
        if body_pose is not None:
            joint_seq = _decode_pose_sequence(body_pose, global_orient=global_orient)
        elif full_pose is not None:
            joint_seq = _decode_pose_sequence(full_pose, global_orient=global_orient)
        elif global_orient is not None:
            joint_seq = _decode_pose_sequence(None, global_orient=global_orient)

    if not joint_seq:
        # Case 4: single-frame dict with direct SMPL joint names
        single = _parse_json_actor_entry(doc, default_aid=0, fps=fps, timestamp=0.0)
        if single is not None:
            return fps, [
                {
                    "t": 0.0,
                    "timestamp": 0.0,
                    "fps": round(fps, 3),
                    "cut": True,
                    "actors": [single],
                }
            ]
        raise ValueError("JSON không chứa khóa SMPL hợp lệ (frames, joint_rotations, body_pose, hoặc pose_world).")

    t_len = len(joint_seq)
    _, transl_raw = _pick_first(doc, ("root_translation", "transl", "trans_world", "trans", "root_pos", "rootPos"))
    transl_seq = _normalize_transl_seq(transl_raw, t_len)

    c_key, contact_raw = _pick_first(doc, ("foot_contact", "static_conf", "static_conf_logits", "contact", "contacts"))
    contact_seq = _normalize_contact_seq(contact_raw, t_len, is_logits_key=(c_key == "static_conf_logits"))

    _, kps_raw = _pick_first(doc, ("keypoints_3d", "joints3d", "pred_j3d", "j3d", "joints_3d"))
    kps_seq = _normalize_keypoints_3d_seq(kps_raw, t_len)

    ts_raw = doc.get("timestamps") or doc.get("t")
    cuts_raw = doc.get("cuts")

    frames = []
    for i in range(t_len):
        t_val = _safe_float(ts_raw[i], i / fps) if (isinstance(ts_raw, list) and i < len(ts_raw)) else (i / fps)
        is_cut = bool(cuts_raw[i]) if (isinstance(cuts_raw, list) and i < len(cuts_raw)) else (i == 0)
        t_r = round(t_val, 4)
        fps_r = round(fps, 3)
        frames.append({
            "t": t_r,
            "timestamp": t_r,
            "fps": fps_r,
            "cut": is_cut,
            "actors": [
                {
                    "actor_id": 0,
                    "id": 0,
                    "source": "smpl",
                    "fps": fps_r,
                    "timestamp": t_r,
                    "root_translation": transl_seq[i],
                    "joint_rotations": joint_seq[i],
                    "keypoints_3d": kps_seq[i],
                    "foot_contact": contact_seq[i],
                }
            ],
        })
    return fps, frames


# ---------------------------------------------------------------------------
# Filtering & public API
# ---------------------------------------------------------------------------

def _split_cut_segments(frames: list[dict[str, Any]]) -> list[tuple[int, int]]:
    if not frames:
        return []
    segs = []
    s0 = 0
    for i in range(1, len(frames)):
        if frames[i].get("cut"):
            segs.append((s0, i))
            s0 = i
    segs.append((s0, len(frames)))
    return segs


def _filter_smpl_frames(
    frames: list[dict[str, Any]],
    one_euro_min_cutoff: float | None,
    one_euro_beta: float | None,
) -> None:
    apply_1e = (one_euro_min_cutoff is not None or one_euro_beta is not None)
    mc = float(one_euro_min_cutoff) if one_euro_min_cutoff is not None else 1.2
    bt = float(one_euro_beta) if one_euro_beta is not None else 0.7
    if mc <= 0.0:
        apply_1e = False

    for s0, s1 in _split_cut_segments(frames):
        seg_len = s1 - s0
        if seg_len < 2:
            continue
        actor_ids = sorted({a["actor_id"] for i in range(s0, s1) for a in frames[i].get("actors", [])})
        for aid in actor_ids:
            track: list[tuple[int, dict[str, Any]]] = []
            for i in range(s0, s1):
                found = next((a for a in frames[i].get("actors", []) if a["actor_id"] == aid), None)
                if found is not None:
                    track.append((i, found))
            if len(track) < 2:
                continue
            times = [float(frames[i]["t"]) for i, _ in track]

            if apply_1e:
                pos_seq = [a["root_translation"] for _, a in track]
                filt_pos = filter_positions_1e(pos_seq, times, min_cutoff=mc, beta=bt, bidirectional=True)
                for (_, a), p in zip(track, filt_pos):
                    a["root_translation"] = [round(p[0], 5), round(p[1], 5), round(p[2], 5)]

                for jname in SMPL_24_NAMES:
                    q_seq = [a["joint_rotations"][jname] for _, a in track]
                    filt_q = filter_quaternions_1e(q_seq, times, min_cutoff=mc, beta=bt, bidirectional=True)
                    for (_, a), q in zip(track, filt_q):
                        a["joint_rotations"][jname] = [round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6)]
            else:
                # Guarantee unit norm & hemisphere continuity across non-cut frames
                for jname in SMPL_24_NAMES:
                    prev_q = None
                    for _, a in track:
                        q = quat_normalize(a["joint_rotations"][jname])
                        if prev_q is not None:
                            q = quat_align_hemisphere(prev_q, q)
                        prev_q = q
                        a["joint_rotations"][jname] = [round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6)]


def load_smpl_bytes(
    filename: str,
    raw_bytes: bytes,
    default_fps: float = 24.0,
    one_euro_min_cutoff: float | None = None,
    one_euro_beta: float | None = None,
    foot_lock_ik: bool = True,
) -> dict[str, Any]:
    """
    Parse SMPL motion bytes (.npz from GVHMR/WHAM/generic or .json) into
    normalized mocap_v2 frames with 24 unit-quaternion SMPL joints, world-space
    root_translation, and 4-channel foot_contact in [0..1].
    """
    t0 = time.time()
    if not raw_bytes:
        raise ValueError("Dữ liệu SMPL rỗng.")

    fps_def = _safe_float(default_fps, 24.0)
    if fps_def <= 0.1 or fps_def > 240.0:
        fps_def = 24.0

    ext = Path(filename or "").suffix.lower()
    is_npz = ext == ".npz" or raw_bytes[:2] == b"PK"
    is_json = ext == ".json" or raw_bytes.lstrip()[:1] in (b"{", b"[")

    if is_npz:
        fps, frames = _parse_npz_bytes(raw_bytes, fps_def)
    elif is_json:
        fps, frames = _parse_json_bytes(raw_bytes, fps_def)
    else:
        raise ValueError(f"Định dạng file SMPL không hỗ trợ: '{ext or filename}' (chỉ hỗ trợ .npz và .json).")

    _filter_smpl_frames(frames, one_euro_min_cutoff=one_euro_min_cutoff, one_euro_beta=one_euro_beta)

    total_frames = len(frames)
    detected_frames = sum(1 for fr in frames if fr.get("actors"))
    duration = float(frames[-1]["t"] - frames[0]["t"]) if total_frames >= 2 else 0.0
    elapsed = max(0.001, time.time() - t0)

    return {
        "ok": True,
        "engine": "Cinema SMPL Import",
        "source_mode": "cinema_smpl",
        "schema_version": "mocap_v2",
        "fps": round(float(fps), 3),
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "duration": round(max(0.0, duration), 3),
        "elapsed_sec": round(elapsed, 4),
        "speed_fps": round(total_frames / elapsed, 1),
        "media_kind": "smpl",
        "foot_lock_ik": bool(foot_lock_ik),
        "filter_config": {
            "one_euro_min_cutoff": one_euro_min_cutoff,
            "one_euro_beta": one_euro_beta,
            "foot_lock_ik": bool(foot_lock_ik),
        },
        "frames": frames,
    }


def parse_import_request(content_type: str, query_string: str, raw_body: bytes) -> tuple[str, bytes, dict[str, Any]]:
    """
    Decode POST /api/import_smpl request body for either:
    - application/octet-stream (params in query string)
    - application/json (data_b64 or inline SMPL JSON payload + filter params)
    """
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    qs = {k: v[-1] for k, v in urllib.parse.parse_qs(query_string or "").items()}

    if ctype == "application/octet-stream":
        filename = str(qs.get("filename") or "motion.npz")
        opts = {
            "default_fps": _safe_float(qs.get("fps"), 24.0),
            "one_euro_min_cutoff": _as_opt_float(qs.get("one_euro_min_cutoff")),
            "one_euro_beta": _as_opt_float(qs.get("one_euro_beta")),
            "foot_lock_ik": _as_bool(qs.get("foot_lock_ik"), default=True),
        }
        return filename, raw_body, opts

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"JSON body không hợp lệ: {exc}") from exc

    if not isinstance(payload, dict):
        # Raw JSON list of SMPL frames
        return "inline_smpl.json", raw_body, {
            "default_fps": _safe_float(qs.get("fps"), 24.0),
            "one_euro_min_cutoff": _as_opt_float(qs.get("one_euro_min_cutoff")),
            "one_euro_beta": _as_opt_float(qs.get("one_euro_beta")),
            "foot_lock_ik": _as_bool(qs.get("foot_lock_ik"), default=True),
        }

    opts = {
        "default_fps": _safe_float(payload.get("fps", qs.get("fps")), 24.0),
        "one_euro_min_cutoff": _as_opt_float(payload.get("one_euro_min_cutoff", qs.get("one_euro_min_cutoff"))),
        "one_euro_beta": _as_opt_float(payload.get("one_euro_beta", qs.get("one_euro_beta"))),
        "foot_lock_ik": _as_bool(payload.get("foot_lock_ik", qs.get("foot_lock_ik")), default=True),
    }

    b64 = payload.get("data_b64")
    if isinstance(b64, str) and b64.strip():
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            file_bytes = base64.b64decode(b64)
        except Exception as exc:
            raise ValueError(f"data_b64 không hợp lệ: {exc}") from exc
        filename = str(payload.get("filename") or qs.get("filename") or "motion.npz")
        return filename, file_bytes, opts

    filename = str(payload.get("filename") or qs.get("filename") or "inline_smpl.json")
    return filename, raw_body, opts


def apply_rtmw3d_motion_options(
    results: list[dict[str, Any]],
    one_euro_min_cutoff: float | None = None,
    one_euro_beta: float | None = None,
    foot_lock_ik: bool = True,
    rsi_ran: bool = False,
) -> list[dict[str, Any]]:
    """
    Apply optional One-Euro filter overrides and Foot-Lock IK toggle to RTMW3D
    landmark frames via motion_filters.py without bloating server.py.
    """
    out = results
    if (one_euro_min_cutoff is not None or one_euro_beta is not None) and len(out) >= 3:
        mc = one_euro_min_cutoff if (one_euro_min_cutoff is None or one_euro_min_cutoff > 0.0) else None
        if mc is not None or one_euro_beta is not None:
            out = apply_bidirectional_one_euro(out, min_cutoff=mc, beta=one_euro_beta)
    if not foot_lock_ik:
        for fr in out:
            fr.pop("footLock", None)
    elif not rsi_ran and len(out) >= 2:
        out, _ = apply_two_bone_foot_lock(out)
    return out
