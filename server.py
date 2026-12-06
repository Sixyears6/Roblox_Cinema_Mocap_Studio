import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import queue
import time
import urllib.parse
import uuid
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageSequence

from actor_tracker import MultiActorTracker, detect_with_scores, filter_valid_detections
from depth_curriculum import EXPERIMENTAL_DEPTH_FUSION_DEFAULT, absorb_depth_clip, depth_cfg_for_scan
from depth_fusion import DepthAnythingV2Engine
from mocap_schema import SCHEMA_VERSION, attach_mocap_v2_to_frames, normalize_to_mocap_v2
from rsi_engine import VIDEO_STYLES, build_rig_signals_sequence, classify_video_profile, learn_from_user_fix, load_rsi_memory, run_rsi_refinement, save_rsi_memory
from smpl_engine import DEFAULT_SMPL_ENGINE, get_smpl_engine_status
from smpl_loader import apply_rtmw3d_motion_options, parse_import_request

ort.set_default_logger_severity(3)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
WORKSPACE_DIR = BASE_DIR / "workspace_data"
AI_MEM_DIR = WORKSPACE_DIR / "01_ai_memory"
SCAN_DIR = WORKSPACE_DIR / "02_latest_scan"
SCAN_SNAP_DIR = SCAN_DIR / "snapshots"
PP_ROOT_DIR = WORKSPACE_DIR / "03_postprocess"
BLENDER_OUT_DIR = WORKSPACE_DIR / "04_exports_blender"
for _d in (ASSETS_DIR, AI_MEM_DIR, SCAN_SNAP_DIR, PP_ROOT_DIR, BLENDER_OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
DATA_FILE = SCAN_DIR / "last_mocap.json"
SCENE_SET_FILE = SCAN_DIR / "scene_set.json"
RSI_MEMORY_FILE = AI_MEM_DIR / "rsi_memory.json"
EXPORT_HELPER = BASE_DIR / "scripts" / "export_blend_to_glb.py"
def find_blender() -> Path:
    """Tìm Blender: biến BLENDER_PATH, bản Microsoft Store, PATH, rồi Program Files / Steam."""
    store_launcher = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps" / "blender-launcher.exe"
    candidates = []
    env_path = os.environ.get("BLENDER_PATH", "").strip().strip('"')
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(store_launcher)
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(Path(on_path))
    for root_var in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(root_var)
        if not root:
            continue
        # Blender Foundation\Blender 4.2, Blender 5.3 ... -> ưu tiên bản mới nhất.
        installs = sorted(
            (Path(root) / "Blender Foundation").glob("Blender*/blender.exe"),
            key=lambda exe: [int(n) for n in re.findall(r"\d+", exe.parent.name)],
            reverse=True,
        )
        candidates.extend(installs)
        candidates.append(Path(root) / "Steam" / "steamapps" / "common" / "Blender" / "blender.exe")
    for cand in candidates:
        if cand.is_file():
            return cand
    return store_launcher

BLENDER_LAUNCHER = find_blender()

LATEST_MOCAP = None
if DATA_FILE.exists():
    try:
        LATEST_MOCAP = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
        LATEST_MOCAP = None

# ============================================================
# RTX 3050 GPU DIRECTML ACCELERATED RTMW3D-X ENGINE (v6.0)
# ============================================================
RTM_LOCK = threading.Lock()
RTM_INFER_LOCK = threading.Lock()
GPU_INFER_LOCK = RTM_INFER_LOCK
RTM_DET = None
RTM_POSE = None
DEPTH_ENGINE = None
RTM_STATUS = "idle"
RTM_DEVICE_LABEL = "CPU"
JOBS = {}
JOBS_LOCK = threading.Lock()

def list_dxgi_adapters():
    """Danh sách card theo đúng thứ tự DXGI EnumAdapters1.

    DirectML (device_id) và OpenCV (CAP_PROP_HW_DEVICE) đánh số card theo thứ tự này. Thứ tự của
    Win32_VideoController thì khác: Windows đưa card "High performance" của app lên đầu danh sách DXGI,
    và card màn hình ảo (Parsec, Remote Desktop...) làm lệch số, nên không được dùng số từ WMI.
    Trả về [(index, tên, VRAM riêng (byte), là card phần mềm)].
    """
    import ctypes
    from ctypes import wintypes
    class _GUID(ctypes.Structure):
        _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]
    class _AdapterDesc1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
            ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
            ("LuidLow", wintypes.DWORD), ("LuidHigh", wintypes.LONG),
            ("Flags", ctypes.c_uint),
        ]
    def _vcall(obj, index, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])
    iid_factory1 = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    hr = ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    if hr != 0:
        raise OSError(f"CreateDXGIFactory1 failed: 0x{hr & 0xFFFFFFFF:08X}")
    adapters = []
    try:
        idx = 0
        while True:
            adapter = ctypes.c_void_p()
            # IDXGIFactory1::EnumAdapters1 (vtable 12); hết card thì trả DXGI_ERROR_NOT_FOUND.
            if _vcall(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(factory, idx, ctypes.byref(adapter)) != 0:
                break
            try:
                desc = _AdapterDesc1()
                # IDXGIAdapter1::GetDesc1 (vtable 10)
                if _vcall(adapter, 10, ctypes.POINTER(_AdapterDesc1))(adapter, ctypes.byref(desc)) == 0:
                    adapters.append((idx, desc.Description, int(desc.DedicatedVideoMemory), bool(desc.Flags & 2)))
            finally:
                _vcall(adapter, 2)(adapter)  # Release
            idx += 1
    finally:
        _vcall(factory, 2)(factory)  # Release
    return adapters

_GPU_PICK = None
_GPU_PICK_LOCK = threading.Lock()

def _is_rtx_or_nvidia(name: str) -> bool:
    u = name.upper()
    return any(k in u for k in ("NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO"))

def pick_best_dml_device():
    """Chọn RTX/NVIDIA theo thứ tự DXGI. Không dùng số WMI: kiểu cũ hay trỏ nhầm card tích hợp."""
    global _GPU_PICK
    with _GPU_PICK_LOCK:
        if _GPU_PICK is not None:
            return _GPU_PICK
        try:
            adapters = list_dxgi_adapters()
        except Exception as exc:
            print(f"[GPU] Khong doc duoc danh sach card DXGI: {exc}")
            adapters = []
        for idx, name, vram, is_sw in adapters:
            print(f"[GPU] DXGI #{idx}: {name} | VRAM rieng {vram // (1024 * 1024)} MB{' | phan mem' if is_sw else ''}")
        # Không lấy card tích hợp khi có RTX. VRAM chỉ dùng để phá hòa nếu có nhiều card NVIDIA.
        hardware = [a for a in adapters if not a[3]]
        discrete = [a for a in hardware if _is_rtx_or_nvidia(a[1])]
        pool = discrete or hardware
        if pool:
            best = max(pool, key=lambda a: a[2])
            _GPU_PICK = (best[0], best[1])
        else:
            _GPU_PICK = (0, "DirectML GPU")
        if discrete:
            print(f"[GPU] Uu tien RTX DXGI #{_GPU_PICK[0]}: {_GPU_PICK[1]} (bo qua card tich hop)")
        else:
            print(f"[GPU] Khong thay RTX, dung DXGI #{_GPU_PICK[0]}: {_GPU_PICK[1]}")
        return _GPU_PICK

LAST_DECODE_LABEL = "CPU"

def open_hw_video(path: str):
    """Grab frames on the discrete GPU via D3D11. Fall back to CPU ffmpeg."""
    global LAST_DECODE_LABEL
    dev_id, gpu_name = pick_best_dml_device()
    attempts = [
        (
            f"D3D11 {gpu_name}",
            cv2.CAP_MSMF,
            [
                cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11,
                cv2.CAP_PROP_HW_DEVICE, int(dev_id),
            ],
        ),
    ]
    def _open(api, params):
        cap = cv2.VideoCapture(path, api, params) if params else cv2.VideoCapture(path, api)
        if not cap.isOpened():
            cap.release()
            return None
        ok, fr = cap.read()
        if not ok or fr is None or getattr(fr, "size", 0) == 0:
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0) > 1:
            cap.release()
            cap = cv2.VideoCapture(path, api, params) if params else cv2.VideoCapture(path, api)
            if not cap.isOpened():
                cap.release()
                return None
        return cap
    for label, api, params in attempts:
        cap = _open(api, params)
        if cap is not None:
            LAST_DECODE_LABEL = label
            print(f"[Decode] GPU frame grab: {label}")
            return cap, label
    threads = max(2, (os.cpu_count() or 4) // 2)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"threads;{threads}"
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(path)
    LAST_DECODE_LABEL = "CPU"
    print(f"[Decode] GPU grab unavailable, CPU ffmpeg threads={threads}")
    return cap, "CPU"
def _make_ort_session(onnx_path: str, use_dml: bool, device_id: int, session_cls=None):
    cls = session_cls or ort.InferenceSession
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if use_dml:
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return cls(onnx_path, sess_options=so, providers=providers)

def get_rtmw3d_models():
    global RTM_DET, RTM_POSE, DEPTH_ENGINE, RTM_STATUS, RTM_DEVICE_LABEL
    with RTM_LOCK:
        if RTM_DET is not None and RTM_POSE is not None:
            return RTM_DET, RTM_POSE

        RTM_STATUS = "loading"
        from rtmlib.tools import YOLOX, RTMPose3d
        from rtmlib.tools.file import download_checkpoint
        from rtmlib.tools.solution.wholebody3d import Wholebody3d

        det_url = Wholebody3d.MODE["balanced"]["det"]
        pose_url = Wholebody3d.MODE["balanced"]["pose"]
        det_onnx = download_checkpoint(det_url) if not os.path.exists(det_url) else det_url
        pose_onnx = download_checkpoint(pose_url) if not os.path.exists(pose_url) else pose_url

        avail = ort.get_available_providers()
        use_dml = "DmlExecutionProvider" in avail
        use_cuda = (not use_dml) and ("CUDAExecutionProvider" in avail)
        dev_id = 0
        gpu_name = "CPU"

        if use_cuda:
            det = YOLOX(det_onnx, model_input_size=(640, 640), score_thr=0.35, backend="onnxruntime", device="cuda")
            pose = RTMPose3d(pose_onnx, model_input_size=(288, 384), backend="onnxruntime", device="cuda")
            RTM_DEVICE_LABEL = "NVIDIA CUDA GPU"
        elif use_dml:
            dev_id, gpu_name = pick_best_dml_device()
            # Monkey-patch rtmlib BaseTool provider lookup so it loads directly onto the RTX GPU once!
            from rtmlib.tools import base as rtm_base

            rtm_base.RTMLIB_SETTINGS["onnxruntime"]["dml_best"] = (
                "DmlExecutionProvider",
                {"device_id": dev_id},
            )
            orig_sess = ort.InferenceSession

            def _dml_sess(path_or_bytes, *a, **kw):
                return _make_ort_session(path_or_bytes, True, dev_id, session_cls=orig_sess)

            ort.InferenceSession = _dml_sess
            try:
                det = YOLOX(det_onnx, model_input_size=(640, 640), score_thr=0.35, backend="onnxruntime", device="dml_best")
                pose = RTMPose3d(pose_onnx, model_input_size=(288, 384), backend="onnxruntime", device="dml_best")
            finally:
                ort.InferenceSession = orig_sess

            # Warmup once on RTX GPU under GPU_INFER_LOCK so first user request is instant & TDR-safe!
            with GPU_INFER_LOCK:
                det.session.run(None, {det.session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})
                pose.session.run(None, {pose.session.get_inputs()[0].name: np.zeros((1, 3, 384, 288), dtype=np.float32)})
            RTM_DEVICE_LABEL = f"{gpu_name} (DirectML GPU)"
        else:
            det = YOLOX(det_onnx, model_input_size=(640, 640), score_thr=0.35, backend="onnxruntime", device="cpu")
            pose = RTMPose3d(pose_onnx, model_input_size=(288, 384), backend="onnxruntime", device="cpu")
            RTM_DEVICE_LABEL = "CPU"

        RTM_DET = det
        RTM_POSE = pose
        try:
            print(f"[GPU Check] RTM_DET providers : {det.session.get_providers()}")
            print(f"[GPU Check] RTM_POSE providers: {pose.session.get_providers()}")
        except Exception:
            pass
        depth_onnx = BASE_DIR / "models" / "depth_anything_v2_small.onnx"
        if depth_onnx.exists() and DEPTH_ENGINE is None:
            try:
                with GPU_INFER_LOCK:
                    DEPTH_ENGINE = DepthAnythingV2Engine(depth_onnx, use_dml=use_dml, device_id=dev_id, input_size=252)
                    DEPTH_ENGINE.lock = GPU_INFER_LOCK
                print(f"Depth-Anything-V2-Small 3D READY on {RTM_DEVICE_LABEL}!")
            except Exception as dexc:
                print("Depth-Anything-V2 init warning:", dexc)
        RTM_STATUS = "ready"
        return RTM_DET, RTM_POSE

def _preload_bg():
    try:
        get_rtmw3d_models()
        print(f"RTMW3D-X v6.0 READY on {RTM_DEVICE_LABEL}!")
    except Exception as exc:
        global RTM_STATUS
        RTM_STATUS = f"error: {exc}"
        print("RTMW3D-X preload warning:", exc)

def _as_flag(value) -> bool:
    """Bool từ JSON (true/false) hoặc query string ("true"/"false")."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)

def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(name))

def convert_blend_to_glb(blend_path: Path):
    glb_path = blend_path.with_suffix(".glb")
    if not BLENDER_LAUNCHER.exists() or not EXPORT_HELPER.exists():
        return glb_path if glb_path.exists() else None
    try:
        if glb_path.exists():
            glb_path.unlink()
        subprocess.Popen(
            [str(BLENDER_LAUNCHER), "-b", str(blend_path), "-P", str(EXPORT_HELPER), "--", str(glb_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            if glb_path.exists() and glb_path.stat().st_size > 1000:
                time.sleep(0.35)
                return glb_path
            time.sleep(0.25)
    except Exception:
        pass
    return glb_path if glb_path.exists() else None

# Map COCO-WholeBody-133 indices from RTMW3D-X -> MediaPipe-33 sparse landmark format.
# Includes eyes (1->2, 2->5), feet (17,19,20,22), and hands (95,96,108,116,117,129 -> 17..22).
COCO_TO_MP = {
    0: 0,    # nose
    1: 2,    # left_eye
    2: 5,    # right_eye
    3: 7,    # left_ear
    4: 8,    # right_ear
    5: 11,   # left_shoulder
    6: 12,   # right_shoulder
    7: 13,   # left_elbow
    8: 14,   # right_elbow
    9: 15,   # left_wrist
    10: 16,  # right_wrist
    11: 23,  # left_hip
    12: 24,  # right_hip
    13: 25,  # left_knee
    14: 26,  # right_knee
    15: 27,  # left_ankle
    16: 28,  # right_ankle
    17: 31,  # left_big_toe -> MP left foot index
    19: 29,  # left_heel
    20: 32,  # right_big_toe -> MP right foot index
    22: 30,  # right_heel
    108: 17, # left_pinky1 -> MP left pinky
    129: 18, # right_pinky1 -> MP right pinky
    96: 19,  # left_forefinger1 -> MP left index
    117: 20, # right_forefinger1 -> MP right index
    95: 21,  # left_thumb4 -> MP left thumb
    116: 22, # right_thumb4 -> MP right thumb
}

def filter_valid_bboxes(bboxes, w, h, max_actors=4):
    """Drop tiny corner channel watermarks/avatars, nested ghost boxes (IoA > 0.70), and sort by prominent size."""
    valid = filter_valid_detections(bboxes, w, h, max_actors=max_actors * 2)
    kept = []
    for b, _sc in valid:
        bx1, by1, bx2, by2 = b
        b_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
        nested = False
        for kb in kept:
            ix1, iy1 = max(bx1, kb[0]), max(by1, kb[1])
            ix2, iy2 = min(bx2, kb[2]), min(by2, kb[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                k_area = max(1e-6, (kb[2] - kb[0]) * (kb[3] - kb[1]))
                if inter / min(b_area, k_area) > 0.70:
                    nested = True
                    break
        if not nested:
            kept.append(b)
            if len(kept) >= max_actors:
                break
    return kept

def run_rtmw3d_on_bgr(
    det_model,
    pose_model,
    bgr_img,
    max_actors=4,
    cached_bboxes=None,
    tracker: MultiActorTracker | None = None,
    is_cut: bool = False,
    out_actor_ids: list[int] | None = None,
):
    h, w = bgr_img.shape[:2]
    if h == 0 or w == 0:
        return [], [], []

    # Downscale >960px frames to accelerate OpenCV affine preprocessing with zero AI loss
    work = bgr_img
    if w > 960:
        sc_w = 960.0 / float(w)
        work = cv2.resize(bgr_img, (960, max(1, int(h * sc_w))), interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]

    tracked_ids: list[int] = []
    with GPU_INFER_LOCK:
        raw_scores = None
        if cached_bboxes is not None and len(cached_bboxes) > 0:
            raw_boxes = cached_bboxes
            already_filtered = True
        else:
            det_low = tracker.low_thresh if tracker is not None else 0.30
            raw_boxes, raw_scores = detect_with_scores(det_model, work, low_thresh=det_low)
            already_filtered = False

        if tracker is not None:
            tracked = tracker.update(
                raw_boxes,
                ww,
                wh,
                scores=raw_scores,
                is_cut=is_cut,
                already_filtered=already_filtered,
            )
            good_boxes = [tb.bbox for tb in tracked]
            tracked_ids = [tb.actor_id for tb in tracked]
        elif already_filtered:
            good_boxes = list(raw_boxes)[:max_actors]
            tracked_ids = list(range(len(good_boxes)))
        else:
            good_boxes = filter_valid_bboxes(raw_boxes, ww, wh, max_actors=max_actors)
            tracked_ids = list(range(len(good_boxes)))

        # CRITICAL FIX: Never call pose_model when YOLOX finds 0 people (prevents flower/ship hallucinations!)
        if not good_boxes:
            return [], [], []

        kp3d, scores, _simcc, kp2d = pose_model(work, bboxes=good_boxes)

    if kp3d is None or len(kp3d) == 0:
        return [], [], []

    # Validate each person via TOP-6 visible body joints so bust/medium anime shots are NEVER dropped!
    persons = []
    for p_idx in range(len(kp3d)):
        body = scores[p_idx][:17]
        top6 = float(np.mean(np.sort(body)[-6:]))
        vis_n = int(np.sum(body >= 0.34))
        # Also require at least 1 shoulder or torso joint OR clear head/arms
        upper_vis = int(np.sum(body[:11] >= 0.34))
        if top6 < 0.40 or vis_n < 4 or upper_vis < 3:
            continue
        aid = tracked_ids[p_idx] if p_idx < len(tracked_ids) else p_idx
        persons.append((top6, p_idx, aid))
    if tracker is not None:
        # Preserve stable tracker actor_id ordering across frames
        persons.sort(key=lambda x: x[2])
    else:
        persons.sort(key=lambda x: x[0], reverse=True)
    persons = persons[:max_actors]

    world_list = []
    lm2d_list = []
    next_boxes = []
    kept_ids = []
    for _sc, p_idx, aid in persons:
        w33 = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0, "confidence": 0.0} for _ in range(33)]
        l33 = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0, "confidence": 0.0} for _ in range(33)]

        # Compute exact pixel-to-meter scale from 2D image coordinates so straight/tilted angles
        # match the video 100.0% with ZERO crop-aspect distortion!
        sc_arr = scores[p_idx]
        k2_arr = kp2d[p_idx]
        if sc_arr[5] >= 0.30 and sc_arr[6] >= 0.30 and sc_arr[11] >= 0.30 and sc_arr[12] >= 0.30:
            sh_mx = 0.5 * float(k2_arr[5][0] + k2_arr[6][0])
            sh_my = 0.5 * float(k2_arr[5][1] + k2_arr[6][1])
            hp_mx = 0.5 * float(k2_arr[11][0] + k2_arr[12][0])
            hp_my = 0.5 * float(k2_arr[11][1] + k2_arr[12][1])
            torso_px = float(np.hypot(sh_mx - hp_mx, sh_my - hp_my))
            sh_w_px = float(np.hypot(k2_arr[5][0] - k2_arr[6][0], k2_arr[5][1] - k2_arr[6][1]))
            ref_px = max(torso_px, sh_w_px * 1.42, 24.0)
            origin_x, origin_y = hp_mx, hp_my
        elif sc_arr[5] >= 0.30 and sc_arr[6] >= 0.30:
            sh_w_px = float(np.hypot(k2_arr[5][0] - k2_arr[6][0], k2_arr[5][1] - k2_arr[6][1]))
            ref_px = max(sh_w_px * 1.48, 24.0)
            origin_x = 0.5 * float(k2_arr[5][0] + k2_arr[6][0])
            origin_y = 0.5 * float(k2_arr[5][1] + k2_arr[6][1]) + ref_px
        else:
            ref_px = max(float(wh) * 0.25, 32.0)
            origin_x, origin_y = float(ww) * 0.5, float(wh) * 0.5

        px_per_meter = ref_px / 0.52  # Human torso = 0.52m (isotropic 1:1 with z3 meters!)
        # Anchor z3 relative to shoulder/hip torso center so z3 noise doesn't drift
        torso_c_idxs = [ci for ci in (5, 6, 11, 12) if sc_arr[ci] >= 0.30]
        z_center = float(np.mean([kp3d[p_idx][ci][2] for ci in torso_c_idxs])) if torso_c_idxs else 0.0

        xs, ys = [], []
        for c_idx, mp_idx in COCO_TO_MP.items():
            if c_idx >= len(sc_arr) or c_idx >= len(kp3d[p_idx]) or c_idx >= len(k2_arr):
                continue
            _x3, _y3, z3 = kp3d[p_idx][c_idx]
            x2, y2 = k2_arr[c_idx]
            sc = max(0.0, min(1.0, float(sc_arr[c_idx]))) if np.isfinite(sc_arr[c_idx]) else 0.0
            if sc >= 0.34 and c_idx < 23:
                xs.append(float(x2))
                ys.append(float(y2))
            z3_f = float(z3) if np.isfinite(z3) else z_center
            rel_z = z3_f - z_center
            w33[mp_idx] = {
                "x": round(float((x2 - origin_x) / px_per_meter), 4),
                "y": round(float((y2 - origin_y) / px_per_meter), 4),
                "z": round(rel_z, 4),
                "raw_z": round(z3_f, 4),
                "visibility": round(sc, 3),
                "confidence": round(sc, 4),
            }
            l33[mp_idx] = {
                "x": round(float(x2 / ww), 4),
                "y": round(float(y2 / wh), 4),
                "z": round(rel_z, 4),
                "visibility": round(sc, 3),
                "confidence": round(sc, 4),
            }
        # Blend big + little toe into the foot-index slot preserving confidence and Z without hard dropping low-conf feet
        for mp_idx, srcs in ((31, (17, 18)), (32, (20, 21))):
            acc = []
            for c_idx in srcs:
                if c_idx >= len(sc_arr) or c_idx >= len(kp3d[p_idx]) or c_idx >= len(k2_arr):
                    continue
                sc_ft = max(0.0, min(1.0, float(sc_arr[c_idx]))) if np.isfinite(sc_arr[c_idx]) else 0.0
                if sc_ft <= 0.01:
                    continue
                z3_ft = float(kp3d[p_idx][c_idx][2]) if np.isfinite(kp3d[p_idx][c_idx][2]) else z_center
                acc.append((
                    sc_ft,
                    float(k2_arr[c_idx][0]),
                    float(k2_arr[c_idx][1]),
                    z3_ft,
                ))
            if not acc:
                continue
            wsum = sum(p[0] for p in acc) or 1.0
            x2 = sum(p[0] * p[1] for p in acc) / wsum
            y2 = sum(p[0] * p[2] for p in acc) / wsum
            z3 = sum(p[0] * p[3] for p in acc) / wsum
            sc_ft = max(p[0] for p in acc)
            rel_z = float(z3) - z_center
            w33[mp_idx] = {
                "x": round(float((x2 - origin_x) / px_per_meter), 4),
                "y": round(float((y2 - origin_y) / px_per_meter), 4),
                "z": round(rel_z, 4),
                "raw_z": round(float(z3), 4),
                "visibility": round(sc_ft, 3),
                "confidence": round(sc_ft, 4),
            }
            l33[mp_idx] = {
                "x": round(float(x2 / ww), 4),
                "y": round(float(y2 / wh), 4),
                "z": round(rel_z, 4),
                "visibility": round(sc_ft, 3),
                "confidence": round(sc_ft, 4),
            }
        world_list.append(w33)
        lm2d_list.append(l33)
        kept_ids.append(int(aid))
        if xs and ys:
            pad_x = max(36.0, (max(xs) - min(xs)) * 0.25)
            pad_y = max(36.0, (max(ys) - min(ys)) * 0.25)
            next_boxes.append([
                max(0.0, min(xs) - pad_x),
                max(0.0, min(ys) - pad_y),
                min(float(ww), max(xs) + pad_x),
                min(float(wh), max(ys) + pad_y),
            ])
        elif p_idx < len(good_boxes):
            next_boxes.append(list(good_boxes[p_idx]))
    if out_actor_ids is not None:
        out_actor_ids.clear()
        out_actor_ids.extend(kept_ids)
    return world_list, lm2d_list, next_boxes

def encode_preview_jpeg(bgr_img, max_w=480):
    h, w = bgr_img.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        bgr_img = cv2.resize(bgr_img, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

def analyze_media_bytes(
    filename: str,
    raw_bytes: bytes,
    max_actors: int = 4,
    target_fps: float = 12.0,
    max_frames: int = 0,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    fast_track: bool = True,
    use_rsi: bool = True,
    use_depth: bool = False,
    progress_cb=None,
    video_style: str | None = None,
    cancel_event=None,
    mode: str = "local_rtmw3d",
    one_euro_min_cutoff: float | None = None,
    one_euro_beta: float | None = None,
    foot_lock_ik: bool = True,
    experimental_depth_fusion: bool = EXPERIMENTAL_DEPTH_FUSION_DEFAULT,
    smpl_backend: str = "auto",
):
    ext = Path(filename).suffix.lower()
    mode_norm = str(mode or "local_rtmw3d").strip().lower()
    smpl_fallback_note = None
    if mode_norm == "cinema_smpl":
        smpl_res = DEFAULT_SMPL_ENGINE.run_video_bytes(
            filename,
            raw_bytes,
            target_fps=target_fps if target_fps > 0 else 24.0,
            preferred_backend=smpl_backend,
            one_euro_min_cutoff=one_euro_min_cutoff,
            one_euro_beta=one_euro_beta,
            foot_lock_ik=foot_lock_ik,
            progress_cb=progress_cb,
        )
        if smpl_res.get("ok"):
            return smpl_res
        smpl_fallback_note = str(smpl_res.get("message") or "Cinema SMPL chưa khả dụng — đã tự chuyển sang Local RTMW3D.")

    det_model, pose_model = get_rtmw3d_models()
    frames_bgr = []
    timestamps = []
    media_kind = "video"
    src_w, src_h, src_duration = 0, 0, 0.0

    frame_q = None
    decode_thread = None
    decode_cancel = None
    decode_err = {}
    decode_label = "CPU"
    infer_started = threading.Event()
    est_samples_hint = 0
    video_tmp = None
    if ext == ".gif":
        media_kind = "gif"
        pil_img = Image.open(io.BytesIO(raw_bytes))
        t_acc = 0.0
        all_gif = []
        for fr in ImageSequence.Iterator(pil_img):
            dur = max(0.03, float(fr.info.get("duration", 60)) / 1000.0)
            rgb = np.array(fr.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            all_gif.append((t_acc, bgr))
            t_acc += dur
        src_duration = t_acc
        if all_gif:
            src_h, src_w = all_gif[0][1].shape[:2]
        filtered = [(t, b) for t, b in all_gif if t >= start_sec and (end_sec <= 0 or t <= end_sec)]
        step = max(1, int(np.ceil(len(filtered) / max_frames))) if (filtered and max_frames and max_frames > 0) else 1
        for t_s, bgr in filtered[::step]:
            timestamps.append(round(t_s, 3))
            frames_bgr.append(bgr)

    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        media_kind = "image"
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            src_h, src_w = bgr.shape[:2]
            timestamps.append(0.0)
            frames_bgr.append(bgr)

    else:
        media_kind = "video"
        with tempfile.NamedTemporaryFile(suffix=ext or ".mp4", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name
        try:
            cap, decode_label = open_hw_video(tmp_path)
            if not cap.isOpened():
                raise RuntimeError("Không mở được video để GPU lấy frame")
            video_tmp = tmp_path
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if src_fps < 1:
                src_fps = 30.0
            total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            src_duration = total_src / src_fps if total_src > 0 else 0.0
            start_f = max(0, int(round(start_sec * src_fps)))
            end_f = int(round(end_sec * src_fps)) if end_sec > start_sec else total_src
            if end_f <= start_f:
                end_f = total_src
            span_f = max(1, end_f - start_f)
            sample_dt = 1.0 / max(2.0, float(target_fps))
            span_sec = span_f / src_fps
            effective_max = max_frames if (max_frames and max_frames > 0) else 100000
            est_samples = min(effective_max, max(1, int(np.ceil(span_sec / sample_dt))))
            est_samples_hint = est_samples
            frame_q = queue.Queue(maxsize=6)
            decode_cancel = threading.Event()
            def _decode_worker():
                idx = start_f
                next_sample_t = start_sec
                decode_t0 = time.time()
                queued = 0
                phase = "gpu_decode" if str(decode_label).startswith("D3D11") else "decode"
                try:
                    if start_f > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                    while idx < end_f and queued < effective_max and not decode_cancel.is_set() and not (cancel_event is not None and cancel_event.is_set()):
                        t_now = idx / src_fps
                        if t_now + 1e-4 >= next_sample_t:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            fh, fw = frame.shape[:2]
                            if fw > 960:
                                sc_w = 960.0 / float(fw)
                                frame = cv2.resize(
                                    frame,
                                    (960, max(1, int(fh * sc_w))),
                                    interpolation=cv2.INTER_LINEAR,
                                )
                            while not decode_cancel.is_set():
                                try:
                                    frame_q.put((round(t_now, 3), frame), timeout=0.25)
                                    break
                                except queue.Full:
                                    continue
                            else:
                                break
                            queued += 1
                            next_sample_t += sample_dt
                        else:
                            if not cap.grab():
                                break
                        idx += 1
                        if progress_cb and not infer_started.is_set() and (idx - start_f) % 12 == 0:
                            elapsed = max(0.05, time.time() - decode_t0)
                            progress_cb(queued, est_samples, 0, queued / elapsed, phase)
                except Exception as exc:
                    decode_err["err"] = exc
                finally:
                    try:
                        frame_q.put(None, timeout=1.0)
                    except Exception:
                        pass
                    cap.release()
            decode_thread = threading.Thread(target=_decode_worker, daemon=True)
            decode_thread.start()
        finally:
            try:
                pass  # unlinked after GPU grab thread finishes
            except Exception:
                pass

    total_n = len(frames_bgr) if frame_q is None else max(1, est_samples_hint)
    if progress_cb and frame_q is None:
        progress_cb(0, total_n, 0, 0.0, "gpu")

    results = []
    prev_tiny = None
    prev_hist = None
    prev_boxes = None
    detected_count = 0
    detected_indices = []
    actor_tracker = MultiActorTracker(max_actors=max_actors)
    t_begin = time.time()
    pose_elapsed = 0.05

    def _iter_scan_frames():
        if frame_q is None:
            for i, (t_s, bgr) in enumerate(zip(timestamps, frames_bgr)):
                yield i, t_s, bgr
            return
        i = 0
        while True:
            item = frame_q.get()
            if item is None:
                break
            infer_started.set()
            t_s, bgr = item
            timestamps.append(t_s)
            frames_bgr.append(bgr)
            yield i, t_s, bgr
            i += 1
    try:
        for i, t_s, bgr in _iter_scan_frames():
            if cancel_event is not None and cancel_event.is_set():
                if decode_cancel is not None:
                    decode_cancel.set()
                raise RuntimeError("cancelled")
            small_bgr = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
            tiny = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
            cur_hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
            cv2.normalize(cur_hist, cur_hist)
            cut_diff = float(np.mean(np.abs(tiny.astype(np.float32) - prev_tiny.astype(np.float32)))) if prev_tiny is not None else 99.0
            hist_dist = (1.0 - float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_CORREL))) if prev_hist is not None else 1.0
            is_cut = (i == 0) or (cut_diff > 20.0) or (hist_dist > 0.28)
            if is_cut and i > 0 and actor_tracker is not None:
                actor_tracker.reset()
            prev_tiny = tiny
            prev_hist = cur_hist

            # For multi-actor scenes (>1 tracked box), run full YOLOX every frame so crossing trajectories
            # feed fresh detections into MultiActorTracker without stale cached boxes.
            use_cached = (
                fast_track
                and (not is_cut)
                and (i % 2 == 1)
                and (prev_boxes is not None and len(prev_boxes) == 1)
                and (cut_diff < 11.0)
                and (hist_dist < 0.14)
            )
            frame_actor_ids: list[int] = []
            if use_cached:
                # Validate cached bbox with pose_model FIRST before advancing tracker so a fallback
                # to full YOLOX never double-steps Kalman prediction on the same frame.
                w_list, l_list, next_boxes = run_rtmw3d_on_bgr(
                    det_model,
                    pose_model,
                    bgr,
                    max_actors=max_actors,
                    cached_bboxes=prev_boxes,
                    tracker=None,
                    is_cut=False,
                    out_actor_ids=frame_actor_ids,
                )
                if len(w_list) > 0:
                    bh_t, bw_t = bgr.shape[:2]
                    ww_t = 960 if bw_t > 960 else bw_t
                    wh_t = max(1, int(bh_t * (960.0 / float(bw_t)))) if bw_t > 960 else bh_t
                    tracked_cached = actor_tracker.update(
                        next_boxes,
                        ww_t,
                        wh_t,
                        is_cut=False,
                        already_filtered=True,
                    )
                    if len(tracked_cached) == len(w_list):
                        frame_actor_ids = [tb.actor_id for tb in tracked_cached]
                else:
                    frame_actor_ids = []
                    w_list, l_list, next_boxes = run_rtmw3d_on_bgr(
                        det_model,
                        pose_model,
                        bgr,
                        max_actors=max_actors,
                        cached_bboxes=None,
                        tracker=actor_tracker,
                        is_cut=False,
                        out_actor_ids=frame_actor_ids,
                    )
            else:
                w_list, l_list, next_boxes = run_rtmw3d_on_bgr(
                    det_model,
                    pose_model,
                    bgr,
                    max_actors=max_actors,
                    cached_bboxes=None,
                    tracker=actor_tracker,
                    is_cut=is_cut,
                    out_actor_ids=frame_actor_ids,
                )

            prev_boxes = next_boxes if next_boxes else None
            if len(w_list) > 0:
                detected_count += 1
                detected_indices.append(i)

            results.append({
                "t": t_s,
                "cut": is_cut,
                "actor_ids": frame_actor_ids,
                "bboxes": next_boxes,
                "worldLandmarks": w_list,
                "landmarks": l_list,
                "preview": encode_preview_jpeg(bgr) if media_kind in ("gif", "image") else None,
            })

            if progress_cb and ((i + 1) % 3 == 0 or i + 1 == total_n):
                elapsed = max(0.05, time.time() - t_begin)
                progress_cb(i + 1, total_n, detected_count, (i + 1) / elapsed, "gpu")
        pose_elapsed = max(0.05, time.time() - t_begin)
    finally:
        if decode_cancel is not None:
            decode_cancel.set()
        if decode_thread is not None:
            decode_thread.join(timeout=30)
        if video_tmp:
            try:
                os.unlink(video_tmp)
            except Exception:
                pass
    if decode_err.get("err"):
        raise decode_err["err"]
    total_n = len(frames_bgr)

    # --- OPTIONAL AUXILIARY DEPTH SEPARATION (actor_z_sep) / EXPERIMENTAL DEPTH FUSION ---
    # Phase 1: experimental_depth_fusion defaults to False; depth map is NOT used to flip per-joint Z signs.
    depth_cfg = None
    run_depth_pass = bool(use_depth or experimental_depth_fusion)
    if run_depth_pass and DEPTH_ENGINE is not None and DEPTH_ENGINE.ready and detected_count > 0:
        depth_cfg = depth_cfg_for_scan(
            load_rsi_memory(RSI_MEMORY_FILE),
            experimental_depth_fusion=bool(experimental_depth_fusion),
        )
        if progress_cb:
            progress_cb(0, total_n, detected_count, 0.0, "depth")
        results = DEPTH_ENGINE.fuse_sequence_depth(
            results,
            frames_bgr,
            max_actors=max_actors,
            learned_depth_cfg=depth_cfg,
            experimental_depth_fusion=bool(experimental_depth_fusion),
        )

    # --- CLOSED-LOOP RECURSIVE SELF-IMPROVEMENT (4 PASSES) ---
    rsi_summary = None
    if use_rsi and len(results) >= 2 and detected_count > 0:
        if progress_cb:
            progress_cb(0, total_n, detected_count, 0.0, "rsi")

        def _rescan_blur_fn(enh_bgr, forced_boxes):
            w_r, l_r, _ = run_rtmw3d_on_bgr(det_model, pose_model, enh_bgr, max_actors=max_actors, cached_bboxes=forced_boxes)
            return w_r, l_r

        results, rsi_summary = run_rsi_refinement(
            results,
            frames_bgr,
            src_w,
            src_h,
            mem_path=RSI_MEMORY_FILE,
            diag_dir=AI_MEM_DIR,
            rescan_frame_fn=_rescan_blur_fn,
            max_actors=max_actors,
            style_override=video_style,
        )
        detected_indices = [idx_r for idx_r, r in enumerate(results) if len(r.get("worldLandmarks") or []) > 0]
        detected_count = len(detected_indices)

    if detected_count > 0:
        results = apply_rtmw3d_motion_options(
            results,
            one_euro_min_cutoff=one_euro_min_cutoff,
            one_euro_beta=one_euro_beta,
            foot_lock_ik=foot_lock_ik,
            rsi_ran=bool(rsi_summary is not None),
        )
        if rsi_summary is None:
            results = build_rig_signals_sequence(results)

    depth_learn = None
    if experimental_depth_fusion and depth_cfg is not None and DEPTH_ENGINE is not None:
        mem = load_rsi_memory(RSI_MEMORY_FILE)
        tags = (rsi_summary or {}).get("profile_tags") or {}
        if not tags:
            try:
                _, tags = classify_video_profile(results, frames_bgr, style_override=video_style)
            except Exception:
                tags = {}
        depth_learn = absorb_depth_clip(mem, DEPTH_ENGINE.last_depth_stats, tags)
        save_rsi_memory(RSI_MEMORY_FILE, mem)
        if rsi_summary is not None:
            rsi_summary["depth_learn"] = depth_learn

    # Attach unified mocap_v2 per-frame/per-actor intermediate schema (backward-compatible with worldLandmarks)
    eff_fps = float(target_fps) if (target_fps and target_fps > 0) else 24.0
    if len(timestamps) >= 2:
        span_t = float(timestamps[-1] - timestamps[0])
        if span_t > 1e-3:
            eff_fps = (len(timestamps) - 1) / span_t
    attach_mocap_v2_to_frames(results, fps=eff_fps)

    # Guarantee crisp preview JPEGs on 5 evenly-spaced detected frames for exact diagnostic snapshots!
    if media_kind == "video" and detected_indices:
        k = min(5, len(detected_indices))
        for s in range(k):
            di = detected_indices[int((s * (len(detected_indices) - 1)) / max(1, k - 1))]
            if not results[di]["preview"]:
                results[di]["preview"] = encode_preview_jpeg(frames_bgr[di])

    elapsed_total = max(0.05, time.time() - t_begin)
    pose_fps = round(total_n / max(0.05, pose_elapsed), 1)
    depth_active = bool(run_depth_pass and DEPTH_ENGINE and DEPTH_ENGINE.ready)
    out_doc = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "engine": f"RTMW3D-X + DepthV2 3D · {RTM_DEVICE_LABEL}" if (experimental_depth_fusion and depth_active) else f"RTMW3D-X v7.0 RSI · {RTM_DEVICE_LABEL}",
        "source_mode": "local_rtmw3d",
        "fps": round(eff_fps, 3),
        "device": RTM_DEVICE_LABEL,
        "decode": decode_label,
        "depth_v2": depth_active,
        "experimental_depth_fusion": bool(experimental_depth_fusion),
        "foot_lock_ik": bool(foot_lock_ik),
        "media_kind": media_kind,
        "width": src_w,
        "height": src_h,
        "duration": round(src_duration, 2),
        "elapsed_sec": round(elapsed_total, 2),
        "pose_sec": round(pose_elapsed, 2),
        "speed_fps": pose_fps,
        "total_frames": total_n,
        "detected_frames": detected_count,
        "rsi": rsi_summary,
        "depth_learn": depth_learn,
        "frames": results,
    }
    if smpl_fallback_note:
        out_doc["smpl_fallback_note"] = smpl_fallback_note
    return out_doc

class MocapBridgeHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def end_headers(self):
        # Không gửi Access-Control-Allow-Origin: trang studio cùng origin với server nên không cần CORS,
        # và trang web lạ không được đọc hay gọi API cục bộ này.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _allowed_hosts(self):
        port = self.server.server_address[1]
        return {f"localhost:{port}", f"127.0.0.1:{port}"}

    def _reject_foreign_request(self, is_post: bool) -> bool:
        """Chặn request không đến từ chính trang studio. Trả True nếu đã gửi lỗi."""
        allowed = self._allowed_hosts()
        # Chặn DNS rebinding: tên miền lạ trỏ về 127.0.0.1 vẫn mang Host của nó.
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in allowed:
            self.send_error(403, "Host not allowed")
            return True
        # Trình duyệt luôn gửi Origin khi trang khác origin gọi tới (kể cả localhost cổng khác).
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip().lower() not in {f"http://{h}" for h in allowed}:
            self.send_error(403, "Origin not allowed")
            return True
        if is_post:
            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site is not None and fetch_site not in ("same-origin", "none"):
                self.send_error(403, "Cross-site request blocked")
                return True
            # Chỉ nhận JSON hoặc file nhị phân: hai kiểu này buộc trình duyệt gửi preflight (bị chặn ở trên),
            # nên form HTML hay text/plain từ trang khác không lọt qua được.
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype not in ("application/json", "application/octet-stream"):
                self.send_error(415, "Content-Type must be application/json or application/octet-stream")
                return True
        return False

    def do_OPTIONS(self):
        # Không trả lời preflight CORS: mọi request khác origin đều bị trình duyệt chặn.
        self.send_error(403, "CORS not allowed")

    def do_GET(self):
        if self._reject_foreign_request(is_post=False):
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/api/health":
            mem = load_rsi_memory(RSI_MEMORY_FILE)
            self._send_json({
                "ok": True,
                "schema_version": SCHEMA_VERSION,
                "has_data": LATEST_MOCAP is not None,
                "rtmw3d": RTM_STATUS,
                "depth_v2": bool(DEPTH_ENGINE and DEPTH_ENGINE.ready),
                "experimental_depth_fusion_default": EXPERIMENTAL_DEPTH_FUSION_DEFAULT,
                "device": RTM_DEVICE_LABEL,
                "smpl": get_smpl_engine_status(),
                "rsi_runs": mem.get("total_runs", 0),
                "rsi_best_z": mem.get("best_z_scale", 0.55),
                "depth_stage": (mem.get("depth_curriculum") or {}).get("stage", "LOCK"),
                "depth_confidence": (mem.get("depth_curriculum") or {}).get("confidence", 0.0),
                "depth_clips": (mem.get("depth_curriculum") or {}).get("clips_accepted", 0),
            })
            return

        if path == "/api/rsi_memory":
            self._send_json({"ok": True, "memory": load_rsi_memory(RSI_MEMORY_FILE)})
            return

        if path == "/api/analyze_cancel":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = (qs.get("job") or [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    self._send_json({"ok": False, "error": "Job not found"}, 404)
                    return
                ev = job.get("cancel_ev")
                if ev is not None:
                    ev.set()
                job["status"] = "cancelled"
            self._send_json({"ok": True})
            return
        if path == "/api/analyze_status":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = (qs.get("job") or [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    self._send_json({"ok": False, "error": "Job not found"}, 404)
                    return
                resp = {
                    "ok": True,
                    "status": job["status"],
                    "done": job["done"],
                    "total": job["total"],
                    "detected": job["detected"],
                    "speed_fps": job["speed_fps"],
                    "phase": job.get("phase") or "gpu",
                    "decode": LAST_DECODE_LABEL,
                    "device": RTM_DEVICE_LABEL,
                }
                if job["status"] == "done":
                    resp["result"] = job["result"]
                elif job["status"] == "error":
                    resp["error"] = job.get("error", "Unknown error")
            self._send_json(resp)
            if job["status"] in ("done", "error"):
                with JOBS_LOCK:
                    JOBS.pop(job_id, None)
            return

        if path == "/api/default_asset":
            default_blend = ASSETS_DIR / "mrxeno_r15_rig" / "MrXen0_R15RIG_v1.2.blend"
            default_glb = ASSETS_DIR / "mrxeno_r15_rig" / "MrXen0_R15RIG_v1.2.glb"
            if default_blend.exists():
                self._send_json({
                    "ok": True,
                    "asset": {
                        "folder": "mrxeno_r15_rig",
                        "primary_name": default_blend.name,
                        "primary_ext": ".blend",
                        "primary_path": str(default_blend),
                        "primary_url": "/assets/mrxeno_r15_rig/MrXen0_R15RIG_v1.2.blend",
                        "preview_glb_url": "/assets/mrxeno_r15_rig/MrXen0_R15RIG_v1.2.glb" if default_glb.exists() else None,
                    },
                })
            else:
                self._send_json({"ok": False})
            return

        if path == "/api/scene_set":
            if SCENE_SET_FILE.exists():
                try:
                    data = json.loads(SCENE_SET_FILE.read_text(encoding="utf-8"))
                    self._send_json({"ok": True, "scene_set": data})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
            else:
                self._send_json({"ok": False, "scene_set": None})
            return

        if path == "/api/latest_mocap":
            if LATEST_MOCAP is None:
                self._send_json({"ok": False, "error": "Chua co du lieu mocap."}, 404)
            else:
                qs = urllib.parse.parse_qs(parsed.query)
                data_out = normalize_to_mocap_v2(LATEST_MOCAP) if (qs.get("format") or [""])[0] == "mocap_v2" else LATEST_MOCAP
                self._send_json({"ok": True, "data": data_out})
            return

        if path == "/api/postprocess_fixes":
            PP_ROOT_DIR.mkdir(parents=True, exist_ok=True)
            qs = urllib.parse.parse_qs(parsed.query)
            req_file = qs.get("file", [None])[0]
            def _pp_fix_entry(name, path_obj):
                count = 0
                summary = ""
                package_name = ""
                try:
                    data = json.loads(path_obj.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        fixes = data.get("fixes")
                        count = len(fixes) if isinstance(fixes, list) else 0
                        summary = str(data.get("summary") or "")[:220]
                        package_name = str(data.get("package_name") or "")
                except Exception as exc:
                    summary = f"Không đọc được: {exc}"
                return {"name": name, "count": count, "summary": summary, "package_name": package_name}
            sub_fixes = []
            for sub in PP_ROOT_DIR.iterdir():
                if sub.is_dir():
                    fx = sub / "fixes.json"
                    if fx.exists():
                        sub_fixes.append((fx.stat().st_mtime, f"{sub.name}/fixes.json", fx))
            sub_fixes.sort(key=lambda item: item[0], reverse=True)
            file_entries = [_pp_fix_entry(n, p) for _, n, p in sub_fixes]
            latest_fix = PP_ROOT_DIR / "_latest_fixes.json"
            if latest_fix.exists():
                file_entries.append(_pp_fix_entry("_latest_fixes.json", latest_fix))
            target_path = None
            if req_file:
                if "/" in req_file:
                    pkg_part = safe_name(req_file.split("/")[0])
                    cand = PP_ROOT_DIR / pkg_part / "fixes.json"
                else:
                    stem = safe_name(req_file.replace("_fixes.json", ""))
                    cand_sub = PP_ROOT_DIR / stem / "fixes.json"
                    cand = cand_sub if cand_sub.exists() else (PP_ROOT_DIR / safe_name(req_file))
                if cand.exists():
                    target_path = cand
            if req_file and target_path and target_path.exists():
                try:
                    data = json.loads(target_path.read_text(encoding="utf-8"))
                    disp_name = f"{target_path.parent.name}/fixes.json" if target_path.name == "fixes.json" else target_path.name
                    self._send_json({"ok": True, "file": disp_name, "files": file_entries, "fixes": data})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc), "files": file_entries, "fixes": None}, 500)
            elif req_file:
                self._send_json({"ok": False, "error": "Không thấy file bản sửa đã chọn.", "files": file_entries, "fixes": None}, 404)
            else:
                self._send_json({"ok": True, "files": file_entries, "fixes": None})
            return
        super().do_GET()

    def do_POST(self):
        global LATEST_MOCAP
        if self._reject_foreign_request(is_post=True):
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)

        post_url = urllib.parse.urlparse(self.path)
        if post_url.path == "/api/import_smpl":
            try:
                fname, file_bytes, opts = parse_import_request(
                    self.headers.get("Content-Type") or "", post_url.query, raw
                )
                self._send_json(DEFAULT_SMPL_ENGINE.import_smpl_bytes(fname, file_bytes, **opts))
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if post_url.path == "/api/analyze_start":
            try:
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype == "application/octet-stream":
                    # Body là nguyên file video, tham số nằm trên query string: không phình base64.
                    payload = {k: v[-1] for k, v in urllib.parse.parse_qs(post_url.query).items()}
                    raw_bytes = raw
                else:
                    payload = json.loads(raw.decode("utf-8"))
                    b64 = payload.get("data_b64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64)
                del raw
                fname = payload.get("filename") or "clip.mp4"
                max_actors = int(payload.get("max_actors", 4))
                target_fps = float(payload.get("target_fps", 12.0))
                max_frames = int(payload.get("max_frames", 0))
                start_sec = float(payload.get("start_sec", 0.0))
                end_sec = float(payload.get("end_sec", 0.0))
                fast_track = _as_flag(payload.get("fast_track", True))
                use_rsi = _as_flag(payload.get("use_rsi", True))
                use_depth = _as_flag(payload.get("use_depth", False))
                experimental_depth_fusion = _as_flag(
                    payload.get("experimental_depth_fusion", EXPERIMENTAL_DEPTH_FUSION_DEFAULT)
                )
                mode = str(payload.get("mode") or "local_rtmw3d").strip().lower()
                smpl_backend = str(payload.get("smpl_backend") or "auto").strip().lower()
                raw_mc = payload.get("one_euro_min_cutoff")
                one_euro_min_cutoff = float(raw_mc) if raw_mc not in (None, "") else None
                raw_beta = payload.get("one_euro_beta")
                one_euro_beta = float(raw_beta) if raw_beta not in (None, "") else None
                foot_lock_ik = _as_flag(payload.get("foot_lock_ik", True))
                # "auto" hoặc giá trị lạ -> để server tự đoán kiểu video.
                video_style = str(payload.get("video_style") or "auto").strip().upper()
                video_style = video_style if video_style in VIDEO_STYLES else None

                job_id = uuid.uuid4().hex[:12]
                cancel_ev = threading.Event()
                with JOBS_LOCK:
                    JOBS[job_id] = {
                        "status": "running",
                        "cancel_ev": cancel_ev,
                        "done": 0,
                        "total": 0,
                        "detected": 0,
                        "speed_fps": 0.0,
                        "phase": "upload",
                        "result": None,
                    }

                def _worker():
                    def _cb(done, total, det_n, fps_sp, phase="gpu"):
                        with JOBS_LOCK:
                            if job_id in JOBS:
                                JOBS[job_id]["done"] = done
                                JOBS[job_id]["total"] = total
                                JOBS[job_id]["detected"] = det_n
                                JOBS[job_id]["speed_fps"] = round(fps_sp, 1)
                                JOBS[job_id]["phase"] = phase

                    try:
                        res = analyze_media_bytes(
                            fname,
                            raw_bytes,
                            max_actors=max_actors,
                            target_fps=target_fps,
                            max_frames=max_frames,
                            start_sec=start_sec,
                            end_sec=end_sec,
                            fast_track=fast_track,
                            use_rsi=use_rsi,
                            use_depth=use_depth,
                            progress_cb=_cb,
                            video_style=video_style,
                            cancel_event=cancel_ev,
                            mode=mode,
                            one_euro_min_cutoff=one_euro_min_cutoff,
                            one_euro_beta=one_euro_beta,
                            foot_lock_ik=foot_lock_ik,
                            experimental_depth_fusion=experimental_depth_fusion,
                            smpl_backend=smpl_backend,
                        )
                        with JOBS_LOCK:
                            if job_id in JOBS:
                                JOBS[job_id]["status"] = "done"
                                JOBS[job_id]["result"] = res
                                JOBS[job_id]["done"] = res["total_frames"]
                                JOBS[job_id]["total"] = res["total_frames"]
                                JOBS[job_id]["detected"] = res["detected_frames"]
                                JOBS[job_id]["speed_fps"] = res["speed_fps"]
                    except Exception as exc:
                        with JOBS_LOCK:
                            if job_id in JOBS:
                                JOBS[job_id]["status"] = "error"
                                JOBS[job_id]["error"] = str(exc)

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"ok": True, "job_id": job_id, "device": RTM_DEVICE_LABEL})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if self.path == "/api/analyze_media":
            try:
                payload = json.loads(raw.decode("utf-8"))
                fname = payload.get("filename", "clip.mp4")
                b64 = payload.get("data_b64", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)
                raw_mc = payload.get("one_euro_min_cutoff")
                raw_beta = payload.get("one_euro_beta")
                vs_raw = str(payload.get("video_style") or "auto").strip().upper()
                result = analyze_media_bytes(
                    fname,
                    raw_bytes,
                    max_actors=int(payload.get("max_actors", 4)),
                    target_fps=float(payload.get("target_fps", 12.0)),
                    max_frames=int(payload.get("max_frames", 0)),
                    start_sec=float(payload.get("start_sec", 0.0)),
                    end_sec=float(payload.get("end_sec", 0.0)),
                    fast_track=_as_flag(payload.get("fast_track", True)),
                    use_rsi=_as_flag(payload.get("use_rsi", True)),
                    use_depth=_as_flag(payload.get("use_depth", False)),
                    video_style=vs_raw if vs_raw in VIDEO_STYLES else None,
                    mode=str(payload.get("mode") or "local_rtmw3d").strip().lower(),
                    one_euro_min_cutoff=float(raw_mc) if raw_mc not in (None, "") else None,
                    one_euro_beta=float(raw_beta) if raw_beta not in (None, "") else None,
                    foot_lock_ik=_as_flag(payload.get("foot_lock_ik", True)),
                    experimental_depth_fusion=_as_flag(
                        payload.get("experimental_depth_fusion", EXPERIMENTAL_DEPTH_FUSION_DEFAULT)
                    ),
                    smpl_backend=str(payload.get("smpl_backend") or "auto").strip().lower(),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if self.path == "/api/save_mocap":
            try:
                payload = json.loads(raw.decode("utf-8"))
                LATEST_MOCAP = payload
                DATA_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                self._send_json({"ok": True, "frames": len(payload.get("frames", [])), "scene": payload.get("scene", "scene_01")})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/scene_set":
            try:
                payload = json.loads(raw.decode("utf-8"))
                SCENE_SET_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json({"ok": True, "props": len(payload.get("props", []))})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/rsi_learn_fix":
            try:
                payload = json.loads(raw.decode("utf-8"))
                profile_key = str(payload.get("profile_key") or "REAL_LIFE_FULL_SOLO_NORMAL_DANCE")
                delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
                res = learn_from_user_fix(RSI_MEMORY_FILE, profile_key, delta)
                self._send_json({"ok": True, **res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/save_diagnostic_log":
            try:
                payload = json.loads(raw.decode("utf-8"))
                SCAN_SNAP_DIR.mkdir(parents=True, exist_ok=True)
                for old in SCAN_SNAP_DIR.glob("diag_*.png"):
                    old.unlink(missing_ok=True)
                saved_imgs = []
                for idx, snap in enumerate(payload.get("snapshots", []), start=1):
                    b64 = snap.get("image_b64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    img_path = SCAN_SNAP_DIR / f"diag_{idx:02d}_t{snap.get('t', 0):.2f}s.png"
                    img_path.write_bytes(base64.b64decode(b64))
                    saved_imgs.append(str(img_path))
                log_doc = {
                    "scene": payload.get("scene", "unknown"),
                    "engine": payload.get("engine", RTM_DEVICE_LABEL),
                    "video_size": payload.get("video_size"),
                    "total_frames": payload.get("total_frames", 0),
                    "max_actors": payload.get("max_actors", 1),
                    "settings": payload.get("settings", {}),
                    "anomalies": payload.get("anomalies", []),
                    "sample_frames": payload.get("sample_frames", []),
                    "snapshot_files": saved_imgs,
                }
                log_path = SCAN_DIR / "diagnostic_log.json"
                log_path.write_text(json.dumps(log_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json({"ok": True, "log_path": str(log_path), "snapshots": len(saved_imgs), "anomalies": len(log_doc["anomalies"])})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/upload_asset":
            try:
                payload = json.loads(raw.decode("utf-8"))
                files = payload.get("files", [])
                primary = next((f["name"] for f in files if Path(f["name"]).suffix.lower() in (".blend", ".zip", ".obj", ".glb", ".gltf", ".fbx")), None)
                if not primary:
                    self._send_json({"ok": False, "error": "Can file .blend / .zip / .obj / .glb / .fbx"}, 400)
                    return
                folder_name = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(primary).stem) or "roblox_asset"
                target_dir = ASSETS_DIR / folder_name
                target_dir.mkdir(parents=True, exist_ok=True)
                saved, primary_path, mtl_url, primary_url = [], None, None, None
                primary_ext = Path(primary).suffix.lower()
                for f in files:
                    fname = safe_name(f["name"])
                    out_file = target_dir / fname
                    out_file.write_bytes(base64.b64decode(f["data_b64"]))
                    rel_url = f"/assets/{folder_name}/{fname}"
                    saved.append(fname)
                    if f["name"] == primary:
                        primary_path, primary_url = str(out_file), rel_url
                    if Path(fname).suffix.lower() == ".mtl":
                        mtl_url = rel_url
                if primary_ext == ".zip" and primary_path:
                    with zipfile.ZipFile(primary_path, "r") as zf:
                        zf.extractall(target_dir)
                    for cand in sorted(target_dir.rglob("*")):
                        if cand.is_file() and cand.suffix.lower() in (".blend", ".glb", ".obj", ".fbx"):
                            primary_path = str(cand); primary_ext = cand.suffix.lower()
                            primary_url = f"/assets/{folder_name}/{cand.relative_to(target_dir).as_posix()}"
                            primary = cand.name; break
                preview_glb_url = None
                if primary_ext == ".blend" and primary_path:
                    glb_file = convert_blend_to_glb(Path(primary_path))
                    if glb_file and glb_file.exists():
                        preview_glb_url = f"/assets/{folder_name}/{glb_file.relative_to(target_dir).as_posix()}"
                self._send_json({
                    "ok": True, "folder": folder_name, "primary_name": safe_name(primary),
                    "primary_ext": primary_ext, "primary_path": primary_path, "primary_url": primary_url,
                    "preview_glb_url": preview_glb_url, "mtl_url": mtl_url, "base_url": f"/assets/{folder_name}/", "saved_files": saved,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/export_postprocess_package":
            try:
                payload = json.loads(raw.decode("utf-8"))
                pkg_name, pkg_dir, pkg_doc, saved_imgs = _save_postprocess_package(payload)
                named_path = pkg_dir / "package.json"
                self._send_json({"ok": True, "package_name": pkg_name, "pkg_path": str(named_path), "snapshots": len(saved_imgs), "flagged": len(pkg_doc["flagged_frames"])})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/gemini_vision_learn":
            try:
                payload = json.loads(raw.decode("utf-8"))
                api_key = str(payload.get("api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
                if not api_key:
                    self._send_json({"ok": False, "error": "Chưa có Gemini API Key. Hãy nhập API key vào ô 'Gemini API Key' hoặc đặt biến môi trường GEMINI_API_KEY."}, 400)
                    return
                pkg_name, pkg_dir, pkg_doc, saved_imgs = _save_postprocess_package(payload)
                result = _run_gemini_vision_learn(
                    pkg_name=pkg_name,
                    pkg_dir=pkg_dir,
                    pkg_doc=pkg_doc,
                    saved_imgs=saved_imgs,
                    api_key=api_key,
                    profile_key=str(payload.get("profile_key") or ""),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if self.path == "/api/open_in_blender":
            try:
                payload = json.loads(raw.decode("utf-8"))
                BLENDER_OUT_DIR.mkdir(parents=True, exist_ok=True)
                out_py = BLENDER_OUT_DIR / "last_cinema_scene.py"
                out_blend = BLENDER_OUT_DIR / "last_cinema_scene.blend"
                script_text = payload.get("script", "")
                save_footer = f"\nimport bpy\nbpy.ops.wm.save_as_mainfile(filepath=r'{out_blend}')\n"
                out_py.write_text(script_text + save_footer, encoding="utf-8")
                if not BLENDER_LAUNCHER.exists():
                    self._send_json({"ok": False, "error": "Khong tim thay Blender. Cai Blender hoac dat bien moi truong BLENDER_PATH tro toi blender.exe roi chay lai studio."}, 404)
                    return
                if out_blend.exists():
                    out_blend.unlink(missing_ok=True)
                # Step 1: Build exact .blend file reliably in headless Blender 5.3 (~2-3s)
                subprocess.Popen(
                    [str(BLENDER_LAUNCHER), "-b", "-P", str(out_py)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                ready = False
                for _ in range(40):
                    if out_blend.exists() and out_blend.stat().st_size > 10000:
                        time.sleep(0.35)
                        ready = True
                        break
                    time.sleep(0.25)
                # Step 2: Open the .blend via Windows ShellExecute (same as double-clicking in Explorer!)
                if ready:
                    os.startfile(str(out_blend))
                    self._send_json({"ok": True, "blend_path": str(out_blend), "script_path": str(out_py)})
                else:
                    # Fallback direct GUI launch via cmd start
                    subprocess.Popen(
                        ["cmd", "/c", "start", "", str(BLENDER_LAUNCHER), "--python", str(out_py)],
                        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
                    )
                    self._send_json({"ok": True, "script_path": str(out_py)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        self.send_error(404)

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def _save_postprocess_package(payload: dict):
    pkg_name = safe_name(payload.get("package_name") or payload.get("scene") or "hau_ky").replace(".json", "")
    if not pkg_name:
        pkg_name = "hau_ky"
    pkg_dir = PP_ROOT_DIR / pkg_name
    img_dir = pkg_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink(missing_ok=True)
    saved_imgs = []
    for idx, snap in enumerate(payload.get("snapshots", []), start=1):
        b64 = snap.get("image_b64", "")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        img_path = img_dir / f"snap_{idx:02d}_t{snap.get('t', 0):.2f}s.png"
        img_path.write_bytes(base64.b64decode(b64))
        saved_imgs.append({"t": snap.get("t", 0), "file": str(img_path), "reason": snap.get("reason", ""), "b64": b64})
    pkg_doc = {
        "package_name": pkg_name,
        "scene": payload.get("scene", "unknown"),
        "range": payload.get("range", {}),
        "flagged_frames": payload.get("flagged_frames", []),
        "keyframes": payload.get("keyframes", []),
        "snapshot_files": [{k: v for k, v in s.items() if k != "b64"} for s in saved_imgs],
    }
    (pkg_dir / "package.json").write_text(json.dumps(pkg_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return pkg_name, pkg_dir, pkg_doc, saved_imgs

def _call_gemini_interactions(api_key: str, inputs: list, schema: dict) -> tuple[dict, str]:
    import importlib
    import sys
    importlib.invalidate_caches()
    if "google" in sys.modules:
        try:
            importlib.reload(sys.modules["google"])
        except Exception:
            pass
    models = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.1-flash-lite", "gemini-4-carbon"]
    last_err = None
    try:
        import google.genai as genai
        client = genai.Client(api_key=api_key, http_options={"timeout": 35000, "retry_options": {"attempts": 1}})
        for model_name in models:
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=inputs,
                    response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                    store=False,
                )
                return json.loads(interaction.output_text or "{}"), model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "429", "404", "403", "unavailable", "high demand", "overloaded", "resource_exhausted", "not_found", "permission", "quota")):
                    continue
                raise
        raise last_err
    except ImportError:
        import urllib.request
        for model_name in models:
            try:
                req_body = json.dumps({
                    "model": model_name,
                    "input": inputs,
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
                    "store": False,
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1/interactions",
                    data=req_body,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for step in reversed(data.get("steps") or []):
                    if step.get("type") == "model_output":
                        texts = [c.get("text", "") for c in (step.get("content") or []) if c.get("type") == "text"]
                        if texts:
                            return json.loads("".join(texts)), model_name
                return {}, model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "429", "unavailable", "high demand")):
                    continue
                raise
        raise last_err

def _run_gemini_vision_learn(pkg_name: str, pkg_dir: Path, pkg_doc: dict, saved_imgs: list, api_key: str, profile_key: str = ""):
    flags_summary = json.dumps(pkg_doc.get("flagged_frames", [])[:20], ensure_ascii=False)
    scene_name = pkg_doc.get("scene", "unknown")
    prompt = (
        "Bạn là Kỹ sư QA Chuyển động 3D & Technical Animator chuyên sâu về Roblox R15 (Mocap Studio).\n"
        "Nhiệm vụ của bạn là đối chiếu chuỗi ảnh lưới liên tiếp theo thời gian giữa Video 2D gốc và Rig 3D R15 để:\n"
        "1) Chẩn đoán lỗi chuyển động bằng bằng chứng đa góc nhìn (không đoán mò).\n"
        "2) Tách bạch giữa \"vá tạm cho clip này\" (fixes) và \"sửa tận gốc mã nguồn\" (antigravity_prompt).\n\n"
        "=== DỮ LIỆU ĐẦU VÀO ===\n"
        f"- Tên cảnh: {scene_name}\n"
        f"- Gói dữ liệu: workspace_data/03_postprocess/{pkg_name}/\n"
        f"- Cảnh báo tự động hiện có: {flags_summary}\n"
        "- Bố cục mỗi ảnh (lưới 3 cột × 2 hàng):\n"
        "  * Hàng trên:\n"
        "    [1] Video 2D gốc + khung xương (Ground Truth tham chiếu)\n"
        "    [2] 3D Chính diện (so khớp silhouette 2D, độ nghiêng vai/hông, góc mở tay/chân)\n"
        "    [3] 3D Bên phải (+X) (soi chiều sâu Z, độ vươn tay trước/sau, độ gù/ngả lưng)\n"
        "  * Hàng dưới:\n"
        "    [4] 3D Bên trái (-X) (đối chứng chiều sâu Z bên còn lại, phát hiện tay/chân bị che khuất)\n"
        "    [5] 3D Từ trên xuống (+Y) (soi góc xoay yaw vai/hông, hướng cánh tay, khoảng cách Z giữa A1 và A2)\n"
        "    [6] 3D Góc thấp từ dưới lên (soi tiếp đất của bàn chân: lơ lửng/chìm sàn/trượt chân, gập gối, tay giơ cao)\n\n"
        "=== QUY TRÌNH KIỂM ĐỊNH 4 BƯỚC (BẮT BUỘC) ===\n"
        "Bước 1 — Đối chiếu Ground Truth [1] vs [2]: Phân biệt lỗi thật với hiệu ứng phối cảnh 2D (foreshortening). Không báo lỗi nếu [2] khớp với [1] chỉ vì tay hướng thẳng vào camera.\n"
        "Bước 2 — Kiểm tra chiều sâu & trục [3], [4], [5]: Soi tay đưa trước/sau sai trục Z, lưng ngả ngược, vai xoay lệch trục, khoảng cách Z giữa A1 và A2 bị dính hoặc tách quá xa.\n"
        "Bước 3 — Kiểm tra giải phẫu R15 & tiếp đất [6] + [2..5]: Soi khuỷu tay/đầu gối gãy ngược (hyperextension), tay xuyên thân (self-collision), cổ tay/vai vặn xoắn (gimbal lock/twist), chân lơ lửng hoặc chìm sàn.\n"
        "Bước 4 — Kiểm tra tính liên tục theo thời gian (Frame t vs Frame t+1): Soi hiện tượng giật cục (jitter), nhảy pose đột ngột (popping), lật khớp 180°, hoặc lỗi tracking nhảy sang nhân vật khác (ID swap giữa A1/A2).\n\n"
        "=== ÁNH XẠ LỖI → MODULE MÃ NGUỒN (DÙNG KHI VIẾT CHO ANTIGRAVITY) ===\n"
        "- `depth_fusion.py`: Sai chiều sâu Z, tay/chân bị che khuất (occlusion) khiến Z bị kéo tụt/nhảy vọt, lệch khoảng cách Z giữa A1 và A2.\n"
        "- `rig_solver.js`: Gãy ngược khuỷu tay/đầu gối, vặn xoắn khớp (twist/gimbal lock), góc xoay vai/hông/lưng sai hệ trục hoặc vượt giới hạn giải phẫu R15.\n"
        "- `arm_humanize.js`: Tay xuyên thân/đầu (self-collision), chuyển động cánh tay cứng đơ hoặc phản xạ sai tự nhiên.\n"
        "- `rsi_engine.py`: Rung giật tần số cao (jitter), nhảy khung hình đột ngột, bàn chân trượt/lơ lửng không bám mặt sàn (foot locking/grounding).\n"
        "- `server.py`: Lệch timestamp/frame sync, lỗi truyền hệ tọa độ hoặc sai thứ tự dữ liệu giữa các bước pipeline.\n\n"
        "=== NGUYÊN TẮC BẮT BUỘC ===\n"
        "1. CHỈ báo lỗi khi xác nhận được qua ít nhất 2 góc nhìn (ví dụ: [1] lệch [3] và [5]). Ghi rõ số góc [1]..[6] làm bằng chứng.\n"
        "2. Mọi nhận định phải gắn chính xác mốc thời gian `t=...s`, nhân vật (`A1` hoặc `A2`), và tên khớp R15 (`UpperTorso`, `LowerTorso`, `LeftUpperArm`, `LeftLowerArm`, `RightUpperArm`, `RightLowerArm`, `LeftUpperLeg`, `LeftLowerLeg`, `LeftFoot`, v.v.).\n"
        "3. Trong `antigravity_prompt`, CẤM viết chung chung kiểu \"cải thiện độ mượt\" hay \"sửa lại cho tự nhiên\". Phải chỉ rõ: File nào cần sửa → Điều kiện kích hoạt lỗi → Logic toán học/ràng buộc cần thêm (vd: clamp góc khuỷu 0°-145°, capsule collision thân-tay, anchor chiều sâu Z khi confidence thấp) → Tiêu chí nghiệm thu (Acceptance Criteria).\n"
        "4. Nếu một mốc trong cảnh báo tự động thực tế KHÔNG lỗi (false positive), ghi nhận rõ trong `summary` để tránh sửa thừa.\n"
        f"5. Trong mục (4) của `antigravity_prompt`, ghi rõ kiểm thử lại trên gói `{pkg_name}`.\n"
    )
    inputs = [{"type": "text", "text": prompt}]
    for s in saved_imgs[:14]:
        if not s.get("b64"):
            continue
        inputs.append({"type": "text", "text": f"Mốc t={float(s.get('t', 0)):.2f}s ({s.get('reason') or 'chuyển động'})"})
        inputs.append({"type": "image", "data": s["b64"], "mime_type": "image/png"})
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "motion_diagnosis": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "t_range": {"type": "string"},
                        "actor": {"type": "string"},
                        "severity": {"type": "string", "enum": ["critical", "major", "minor"]},
                        "joints": {"type": "array", "items": {"type": "string"}},
                        "views_evidence": {"type": "array", "items": {"type": "integer"}},
                        "error_type": {
                            "type": "string",
                            "enum": ["depth_z_error", "hyperextension", "self_collision", "torso_tilt", "foot_floating", "jitter", "id_swap"],
                        },
                        "description": {"type": "string"},
                        "suspected_files": {"type": "array", "items": {"type": "string"}},
                        "root_cause": {"type": "string"},
                    },
                    "required": ["t_range", "actor", "severity", "joints", "views_evidence", "error_type", "description", "suspected_files", "root_cause"],
                },
            },
            "antigravity_prompt": {"type": "string"},
            "learned_rule": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "rule": {"type": "string"},
                        "target_file": {"type": "string"},
                    },
                    "required": ["pattern", "rule", "target_file"],
                },
            },
            "recommended_smooth": {
                "type": "object",
                "properties": {
                    "level": {"type": "string", "enum": ["none", "low", "medium", "high"]},
                    "cutoff_hint": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["level", "cutoff_hint", "reason"],
            },
            "fixes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "t_start": {"type": "number"},
                        "t_end": {"type": "number"},
                        "actor": {"type": "string"},
                        "joint": {"type": "string"},
                        "action": {
                            "type": "string",
                            "enum": ["clamp_angle", "offset_z", "ground_snap", "smooth_window", "prevent_clip"],
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["t_start", "t_end", "actor", "joint", "action", "note"],
                },
            },
        },
        "required": ["summary", "motion_diagnosis", "antigravity_prompt", "learned_rule", "recommended_smooth", "fixes"],
    }
    parsed, used_model = _call_gemini_interactions(api_key=api_key, inputs=inputs, schema=schema)
    (pkg_dir / "vision_qa.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_prompt = (parsed.get("antigravity_prompt") or "").strip()
    header = (
        f"[Báo lỗi từ Gemini Vision ({used_model}) — gói workspace_data/03_postprocess/{pkg_name}/]\n"
        f"Hãy đọc package.json, vision_qa.json và các ảnh 6 góc nhìn (2D, Chính diện, Phải, Trái, Trên, Dưới) trong workspace_data/03_postprocess/{pkg_name}/images/ rồi sửa tận gốc các lỗi sau:\n\n"
    )
    full_prompt = header + (raw_prompt or parsed.get("summary") or "Kiểm tra chuyển động 3D trong gói này.")
    prompt_path = pkg_dir / "antigravity_prompt.txt"
    prompt_path.write_text(full_prompt, encoding="utf-8")
    action_map = {
        "clamp_angle": "human_arms",
        "prevent_clip": "human_arms",
        "smooth_window": "smooth",
        "ground_snap": "straight_legs",
        "offset_z": "natural_motion",
    }
    studio_fixes = []
    for fx in (parsed.get("fixes") or []):
        actor_raw = str(fx.get("actor", "A1")).upper().strip()
        actor_idx = int(actor_raw[1:]) - 1 if actor_raw.startswith("A") and actor_raw[1:].isdigit() else (int(actor_raw) if actor_raw.isdigit() else 0)
        studio_fixes.append({
            "actor": max(0, actor_idx),
            "tStart": float(fx.get("t_start", 0.0)),
            "tEnd": float(fx.get("t_end", 0.0)),
            "action": action_map.get(str(fx.get("action", "")), "smooth"),
            "reason": f"[{fx.get('joint', '')}] {fx.get('note', '')}".strip(),
        })
    fixes_doc = {
        "package_name": pkg_name,
        "scene": scene_name,
        "summary": parsed.get("summary", "Gemini Vision QA chuyển động 3D"),
        "fixes": studio_fixes,
    }
    (pkg_dir / "fixes.json").write_text(json.dumps(fixes_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    # Học vào bộ nhớ RSI
    mem = load_rsi_memory(RSI_MEMORY_FILE)
    lessons = mem.setdefault("vision_lessons", [])
    lessons.append({
        "ts": int(time.time()),
        "scene": scene_name,
        "profile_key": profile_key or "DEFAULT",
        "summary": parsed.get("summary", ""),
        "diagnosis": parsed.get("motion_diagnosis", []),
        "learned_rule": parsed.get("learned_rule", []),
    })
    mem["vision_lessons"] = lessons[-25:]
    mem["total_user_fixes"] = int(mem.get("total_user_fixes", 0)) + len(studio_fixes)
    level_to_smooth = {"none": 0.08, "low": 0.14, "medium": 0.24, "high": 0.36}
    rec_obj = parsed.get("recommended_smooth") or {}
    rec_sm = level_to_smooth.get(str(rec_obj.get("level", "")).lower()) if isinstance(rec_obj, dict) else None
    if rec_sm is not None:
        old_sm = float(mem.get("recommended_smooth", 0.15))
        mem["recommended_smooth"] = round(old_sm * 0.65 + rec_sm * 0.35, 3)
    save_rsi_memory(RSI_MEMORY_FILE, mem)
    diag_items = parsed.get("motion_diagnosis") or []
    return {
        "ok": True,
        "model": used_model,
        "package_name": pkg_name,
        "fix_file": f"{pkg_name}/fixes.json",
        "prompt_file": f"workspace_data/03_postprocess/{pkg_name}/antigravity_prompt.txt",
        "antigravity_prompt": full_prompt,
        "summary": parsed.get("summary", ""),
        "fixes": fixes_doc,
        "motion_diagnosis": diag_items,
        "diagnosis_count": len(diag_items),
        "learned_rule": parsed.get("learned_rule", []),
        "recommended_smooth": rec_obj,
    }

if __name__ == "__main__":
    os.chdir(BASE_DIR)
    threading.Thread(target=_preload_bg, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8765), MocapBridgeHandler)
    print(f"[Blender] {BLENDER_LAUNCHER if BLENDER_LAUNCHER.is_file() else 'khong tim thay (dat BLENDER_PATH neu can)'}")
    print("Roblox Cinema Mocap Studio v6.0 (RTX 3050 GPU DirectML · Fast Action) running at http://localhost:8765")
    server.serve_forever()
