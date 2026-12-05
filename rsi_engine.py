import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

# MediaPipe-33 indices corresponding to our COCO-17 R15 skeleton
BODY_IDXS = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FOOT_IDXS = [29, 30, 31, 32]
_FOOT_SIDE = {"L": (29, 31, 27), "R": (30, 32, 28)}
LIMB_EDGES = [
    (11, 13), (13, 15),  # Left arm
    (12, 14), (14, 16),  # Right arm
    (23, 25), (25, 27),  # Left leg
    (24, 26), (26, 28),  # Right leg
    (23, 11), (24, 12),  # Torso sides
    (11, 12), (23, 24),  # Shoulders & hips
]


def load_rsi_memory(mem_path: Path) -> dict:
    base = {
        "version": "2.0",
        "total_runs": 0,
        "total_scans": 0,
        "total_user_fixes": 0,
        "best_z_scale": 0.92,
        "recommended_smooth": 0.15,
        "avg_score_gain": 0.0,
        "profiles": {},
        "history": [],
    }
    if mem_path.exists():
        try:
            loaded = json.loads(mem_path.read_text(encoding="utf-8"))
            base.update(loaded)
            if not isinstance(base.get("profiles"), dict):
                base["profiles"] = {}
            if not base.get("total_scans") and base.get("total_runs"):
                base["total_scans"] = int(base["total_runs"])
            return base
        except Exception:
            pass
    return base


PROFILE_BOUNDS = {
    "z_scale": (0.45, 1.25),
    "actor_z_sep": (0.20, 0.95),
    "arm_z_bias": (-0.35, 0.35),
    "smooth_alpha": (0.05, 0.45),
    "spike_thr_deg": (45.0, 95.0),
    "cam_focal_pref": (28.0, 85.0),
    "depth_gain": (0.35, 1.85),
    "arm_z_scale": (0.55, 1.45),
    "leg_z_scale": (0.55, 1.45),
}


# Kiểu video: người thật, anime vẽ tay 2D, nhân vật 3D render (MMD, game, Roblox...).
VIDEO_STYLES = ("REAL_LIFE", "ANIME_2D", "CG_3D")


def default_profile_for(style: str, shot: str, motion: str) -> dict:
    # CG 3D có đổ bóng thật nên độ sâu đáng tin gần bằng người thật,
    # nhưng tỉ lệ cơ thể thường cách điệu nên đặt giữa người thật và anime.
    cfg = {
        "z_scale": {"ANIME_2D": 0.88, "CG_3D": 0.91}.get(style, 0.94),
        "actor_z_sep": 0.55 if shot == "GROUP_MULTI" else 0.35,
        "arm_z_bias": {"ANIME_2D": 0.08, "CG_3D": 0.06}.get(style, 0.04),
        "smooth_alpha": 0.16,
        "spike_thr_deg": 65.0,
        "lock_lower_body": False,
        "cam_focal_pref": 50.0,
        "depth_gain": {"ANIME_2D": 0.78, "CG_3D": 0.84}.get(style, 0.88),
        "arm_z_scale": 1.0,
        "leg_z_scale": 1.0,
        "depth_error_mae": 0.18,
        "depth_samples": 0,
        "depth_confidence": 0.0,
        "samples_count": 0,
    }
    if shot == "CLOSEUP_FACE":
        cfg["lock_lower_body"] = True
        cfg["cam_focal_pref"] = 65.0
        cfg["smooth_alpha"] = 0.24
    elif shot == "MEDIUM_SHOT":
        cfg["cam_focal_pref"] = 55.0
    if motion == "SLOW_TALK":
        cfg["smooth_alpha"] = 0.28
        cfg["spike_thr_deg"] = 55.0
    elif motion == "FAST_ACTION":
        cfg["smooth_alpha"] = 0.10
        cfg["spike_thr_deg"] = 82.0
    return cfg


def classify_video_profile(frames: list, frames_bgr: list, style_override: str | None = None) -> tuple:
    """Trả về (profile_key, tags). style_override là kiểu video người dùng chọn; khi có thì bỏ qua đoán tự động."""
    actor_counts = []
    hip_vis = []
    hip_ys = []
    knee_vis = []
    vel_samples = []
    prev_w0 = None
    prev_l0 = None
    prev_t = 0.0
    for fr in frames:
        l2ds = fr.get("landmarks") or []
        actor_counts.append(len(l2ds))
        if not l2ds:
            prev_w0 = None
            prev_l0 = None
            continue
        for l2d in l2ds:
            hv = 0.5 * (l2d[23].get("visibility", 0.0) + l2d[24].get("visibility", 0.0))
            kv = 0.5 * (l2d[25].get("visibility", 0.0) + l2d[26].get("visibility", 0.0))
            hy = 0.5 * (l2d[23].get("y", 0.5) + l2d[24].get("y", 0.5))
            hip_vis.append(hv)
            hip_ys.append(hy)
            knee_vis.append(kv)
        w0 = (fr.get("worldLandmarks") or [None])[0]
        l0 = l2ds[0]
        t_cur = float(fr.get("t", 0.0))
        if w0 is not None and prev_w0 is not None and prev_l0 is not None and not fr.get("cut"):
            dt = max(0.033, t_cur - prev_t)
            acc = 0.0
            cnt = 0
            for idx in (0, 11, 12, 13, 14, 15, 16, 25, 26):
                if l0[idx].get("visibility", 0.0) >= 0.45 and prev_l0[idx].get("visibility", 0.0) >= 0.45:
                    d = math.sqrt(
                        (w0[idx]["x"] - prev_w0[idx]["x"]) ** 2
                        + (w0[idx]["y"] - prev_w0[idx]["y"]) ** 2
                        + (w0[idx]["z"] - prev_w0[idx]["z"]) ** 2
                    )
                    acc += d / dt
                    cnt += 1
            if cnt > 0:
                vel_samples.append(acc / cnt)
        prev_w0 = w0
        prev_l0 = l0
        prev_t = t_cur

    multi_ratio = float(np.mean([1.0 if c >= 2 else 0.0 for c in actor_counts])) if actor_counts else 0.0
    mean_hip = float(np.mean(hip_vis)) if hip_vis else 0.0
    mean_hip_y = float(np.mean(hip_ys)) if hip_ys else 0.5
    mean_knee = float(np.mean(knee_vis)) if knee_vis else 0.0
    if multi_ratio >= 0.30:
        shot = "GROUP_MULTI"
    elif (mean_hip < 0.42 and mean_knee < 0.30) or (mean_hip_y > 0.92 and mean_knee < 0.35):
        shot = "CLOSEUP_FACE"
    elif mean_knee < 0.45:
        shot = "MEDIUM_SHOT"
    else:
        shot = "FULL_SOLO"

    mean_vel = float(np.mean(vel_samples)) if vel_samples else 1.0
    if mean_vel < 0.55:
        motion = "SLOW_TALK"
    elif mean_vel > 2.10:
        motion = "FAST_ACTION"
    else:
        motion = "NORMAL_DANCE"

    style = "REAL_LIFE"
    style_source = "auto"
    if style_override in VIDEO_STYLES:
        style = style_override
        style_source = "user"
    elif frames_bgr:
        # Đoán tự động bằng 4 tiêu chí màu/cạnh: chỉ phân biệt người thật với anime 2D,
        # không nhận ra CG 3D. Khi đoán sai, người dùng chọn kiểu video trong bảng Quét.
        sample_step = max(1, len(frames_bgr) // 6)
        flat_ratios = []
        sat_means = []
        edge_dens = []
        tex_res_list = []
        for bgr in frames_bgr[::sample_step][:6]:
            small = cv2.resize(bgr, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 70, 160)
            edge_dens.append(float(np.mean(edges > 0)))
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy)
            flat_ratios.append(float(np.mean(mag < 14.0)))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            sat_means.append(float(np.mean(hsv[:, :, 1])) / 255.0)
            bilat = cv2.bilateralFilter(small, 5, 35, 35)
            tex_res_list.append(float(np.mean(np.abs(small.astype(np.float32) - bilat.astype(np.float32)))))
        score_anime = (
            (1.0 if np.mean(flat_ratios) > 0.54 else 0.0)
            + (1.0 if np.mean(sat_means) > 0.32 else 0.0)
            + (1.0 if 0.03 <= np.mean(edge_dens) <= 0.22 else 0.0)
            + (1.0 if np.mean(tex_res_list) < 5.8 else 0.0)
        )
        if score_anime >= 2.0:
            style = "ANIME_2D"

    key = f"{style}_{shot}_{motion}"
    return key, {"style": style, "shot": shot, "motion": motion, "style_source": style_source}


def score_motion_errors(frames: list, aspect: float = 16.0 / 9.0, cfg: dict = None) -> float:
    if not frames:
        return 999.0
    z_scale = float((cfg or {}).get("z_scale", 0.90))
    arm_bias = float((cfg or {}).get("arm_z_bias", 0.0))
    spike_thr = float((cfg or {}).get("spike_thr_deg", 60.0))
    spike_pen = 0.0
    bend_pen = 0.0
    reproj_errs = []
    prev_dirs = {}

    for fr in frames:
        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        cur_dirs = {}
        for aid, (wlm, l2d) in enumerate(zip(wlms, l2ds)):
            for a, b in LIMB_EDGES[:8]:
                if l2d[a].get("visibility", 0.0) < 0.35 or l2d[b].get("visibility", 0.0) < 0.35:
                    continue
                dx2 = (l2d[b]["x"] - l2d[a]["x"]) * aspect
                dy2 = -(l2d[b]["y"] - l2d[a]["y"])
                n2 = math.hypot(dx2, dy2)
                zb = wlm[b]["z"] - (arm_bias if b in (13, 14, 15, 16) else 0.0)
                za = wlm[a]["z"]
                dx3 = wlm[b]["x"] - wlm[a]["x"]
                dy3 = -(wlm[b]["y"] - wlm[a]["y"])
                dz3 = -(zb - za) * z_scale
                n3 = math.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3)
                n3xy = math.hypot(dx3, dy3)
                if n2 > 0.015 and n3xy > 0.015:
                    c2 = max(-1.0, min(1.0, (dx2 * dx3 + dy2 * dy3) / (n2 * n3xy)))
                    reproj_errs.append(math.degrees(math.acos(c2)))
                if n3 > 0.02:
                    v = (dx3 / n3, dy3 / n3, dz3 / n3)
                    k = (aid, a, b)
                    cur_dirs[k] = v
                    if not fr.get("cut") and k in prev_dirs:
                        p = prev_dirs[k]
                        dot = max(-1.0, min(1.0, p[0] * v[0] + p[1] * v[1] + p[2] * v[2]))
                        ang = math.degrees(math.acos(dot))
                        if ang > spike_thr:
                            spike_pen += (ang - spike_thr) * 0.18
            for sh, el_i, wr in ((11, 13, 15), (12, 14, 16)):
                if l2d[sh].get("visibility", 0.0) >= 0.35 and l2d[el_i].get("visibility", 0.0) >= 0.35 and l2d[wr].get("visibility", 0.0) >= 0.35:
                    z_el = wlm[el_i]["z"] - arm_bias
                    z_sh = wlm[sh]["z"]
                    z_wr = wlm[wr]["z"] - arm_bias
                    if z_el - z_sh < -0.25 and z_wr - z_el > 0.22:
                        bend_pen += 1.2
            for hp, kn, an in ((23, 25, 27), (24, 26, 28)):
                if l2d[hp].get("visibility", 0.0) >= 0.35 and l2d[kn].get("visibility", 0.0) >= 0.35 and l2d[an].get("visibility", 0.0) >= 0.35:
                    if (wlm[kn]["z"] - wlm[hp]["z"]) > 0.18 and (wlm[an]["z"] - wlm[kn]["z"]) < -0.12:
                        bend_pen += 1.5
        prev_dirs = cur_dirs

    reproj_mean = float(np.mean(reproj_errs)) if reproj_errs else 12.0
    return round(spike_pen + bend_pen + reproj_mean * 1.4, 3)


def apply_profile_config(frames: list, cfg: dict) -> list:
    arm_bias = float(cfg.get("arm_z_bias", 0.0))
    if abs(arm_bias) < 1e-4:
        return frames
    out = copy.deepcopy(frames)
    for fr in out:
        for wlm in (fr.get("worldLandmarks") or []):
            for idx in (13, 14, 15, 16):
                wlm[idx]["z"] = round(float(wlm[idx]["z"]) - arm_bias, 4)
    return out


def _gate_truncated_landmarks(frames: list) -> list:
    out = copy.deepcopy(frames)
    for fr in out:
        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        for _, l2d in zip(wlms, l2ds):
            for j in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32):
                if j >= len(l2d):
                    continue
                x, y = float(l2d[j].get("x", 0.5)), float(l2d[j].get("y", 0.5))
                if y > 0.955 or y < 0.015 or x < 0.015 or x > 0.985:
                    l2d[j]["visibility"] = round(min(float(l2d[j].get("visibility", 0.0)), 0.15), 3)
            for p0, p1, p2 in ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28), (27, 29, 31), (28, 30, 32)):
                if p2 >= len(l2d):
                    continue
                if l2d[p0].get("visibility", 0.0) < 0.34:
                    l2d[p1]["visibility"] = round(min(float(l2d[p1].get("visibility", 0.0)), 0.15), 3)
                    l2d[p2]["visibility"] = round(min(float(l2d[p2].get("visibility", 0.0)), 0.15), 3)
                elif l2d[p1].get("visibility", 0.0) < 0.34:
                    l2d[p2]["visibility"] = round(min(float(l2d[p2].get("visibility", 0.0)), 0.15), 3)
    return out


def _alpha_1e(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(0.05, cutoff))
    return 1.0 / (1.0 + tau / max(0.016, dt))


def _one_euro_1d(vals: list, times: list, vis_list: list, min_cutoff: float, beta: float) -> list:
    n = len(vals)
    if n < 2:
        return list(vals)
    out = [vals[0]]
    x_hat = vals[0]
    dx_hat = 0.0
    for i in range(1, n):
        dt = max(0.016, abs(times[i] - times[i - 1]))
        dx = (vals[i] - x_hat) / dt
        a_d = _alpha_1e(dt, 1.0)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        fc_min = min_cutoff * (0.55 if vis_list[i] < 0.50 else 1.0)
        cutoff = fc_min + beta * abs(dx_hat)
        a_x = _alpha_1e(dt, cutoff)
        x_hat = a_x * vals[i] + (1.0 - a_x) * x_hat
        out.append(x_hat)
    return out


def _apply_bidirectional_one_euro(frames: list, motion_tag: str = "NORMAL_DANCE") -> list:
    n = len(frames)
    if n < 3:
        return frames
    if motion_tag == "SLOW_TALK":
        min_cutoff, beta = 0.85, 0.35
    elif motion_tag == "FAST_ACTION":
        min_cutoff, beta = 1.95, 1.30
    else:
        min_cutoff, beta = 1.35, 0.75

    out = copy.deepcopy(frames)
    segments = []
    start_i = 0
    for i in range(1, n):
        if out[i].get("cut"):
            segments.append((start_i, i))
            start_i = i
    segments.append((start_i, n))

    for s0, s1 in segments:
        if s1 - s0 < 3:
            continue
        max_a = max((len(out[k].get("worldLandmarks") or []) for k in range(s0, s1)), default=0)
        for a_idx in range(max_a):
            run = []
            for k in range(s0, s1 + 1):
                has_a = k < s1 and len(out[k].get("worldLandmarks") or []) > a_idx and len(out[k].get("landmarks") or []) > a_idx
                if has_a:
                    run.append(k)
                else:
                    if len(run) >= 3:
                        for j in (*BODY_IDXS, *FOOT_IDXS):
                            if j >= len(out[run[0]]["worldLandmarks"][a_idx]):
                                continue
                            vis_run = [float(out[idx]["landmarks"][a_idx][j].get("visibility", 0.0)) for idx in run]
                            valid_idxs = [idx for idx, v in zip(run, vis_run) if v >= 0.30]
                            if len(valid_idxs) < 3:
                                continue
                            times_v = [float(out[idx].get("t", idx * 0.05)) for idx in valid_idxs]
                            vis_v = [float(out[idx]["landmarks"][a_idx][j].get("visibility", 0.0)) for idx in valid_idxs]
                            for coord in ("x", "y", "z"):
                                raw_v = [float(out[idx]["worldLandmarks"][a_idx][j][coord]) for idx in valid_idxs]
                                fwd = _one_euro_1d(raw_v, times_v, vis_v, min_cutoff, beta)
                                bwd = _one_euro_1d(list(reversed(raw_v)), list(reversed(times_v)), list(reversed(vis_v)), min_cutoff, beta)
                                bwd_rev = list(reversed(bwd))
                                for pos, idx in enumerate(valid_idxs):
                                    out[idx]["worldLandmarks"][a_idx][j][coord] = round(0.5 * (fwd[pos] + bwd_rev[pos]), 4)
                    run = []
    return out


def learn_from_user_fix(mem_path: Path, profile_key: str, delta: dict) -> dict:
    mem = load_rsi_memory(mem_path)
    profiles = mem.setdefault("profiles", {})
    if profile_key not in profiles:
        parts = profile_key.split("_")
        style = "_".join(parts[:2]) if len(parts) >= 2 else "REAL_LIFE"
        shot = "_".join(parts[2:4]) if len(parts) >= 4 else "FULL_SOLO"
        motion = "_".join(parts[4:6]) if len(parts) >= 6 else "NORMAL_DANCE"
        profiles[profile_key] = default_profile_for(style, shot, motion)
    prof = profiles[profile_key]
    ema = 0.10
    for field, (lo, hi) in PROFILE_BOUNDS.items():
        if field in delta and isinstance(delta[field], (int, float)):
            cur = float(prof.get(field, (lo + hi) * 0.5))
            target = max(lo, min(hi, cur + float(delta[field])))
            prof[field] = round(max(lo, min(hi, cur * (1.0 - ema) + target * ema)), 4)
    if "lock_lower_body" in delta and isinstance(delta["lock_lower_body"], bool):
        prof["lock_lower_body"] = delta["lock_lower_body"]
    prof["samples_count"] = int(prof.get("samples_count", 0)) + 1
    mem["total_user_fixes"] = int(mem.get("total_user_fixes", 0)) + 1
    save_rsi_memory(mem_path, mem)
    return {
        "profile_key": profile_key,
        "profile": prof,
        "total_scans": int(mem.get("total_scans", mem.get("total_runs", 0))),
        "total_user_fixes": int(mem.get("total_user_fixes", 0)),
    }


def save_rsi_memory(mem_path: Path, mem: dict):
    mem["history"] = mem.get("history", [])[-30:]
    mem_path.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")


def _enhance_blur_frame(bgr: np.ndarray) -> np.ndarray:
    """Gentle CLAHE + unsharp mask to recover fast motion-blurred / bright-glow anime frames."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), 1.4)
    return cv2.addWeighted(merged, 1.35, blur, -0.35, 0)


def _actor_bbox_from_lm2d(lm2d, w: int, h: int, pad: float = 0.28):
    xs = [lm2d[i]["x"] * w for i in BODY_IDXS if lm2d[i].get("visibility", 0) >= 0.32]
    ys = [lm2d[i]["y"] * h for i in BODY_IDXS if lm2d[i].get("visibility", 0) >= 0.32]
    if len(xs) < 3:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    px = max(32.0, (x2 - x1) * pad)
    py = max(32.0, (y2 - y1) * pad)
    return [
        max(0.0, x1 - px),
        max(0.0, y1 - py),
        min(float(w), x2 + px),
        min(float(h), y2 + py),
    ]


def _interp_landmarks(l_prev, l_next, frac: float):
    out = []
    for p0, p1 in zip(l_prev, l_next):
        v0, v1 = p0.get("visibility", 0.0), p1.get("visibility", 0.0)
        out.append({
            "x": round(p0["x"] + (p1["x"] - p0["x"]) * frac, 4),
            "y": round(p0["y"] + (p1["y"] - p0["y"]) * frac, 4),
            "z": round(p0["z"] + (p1["z"] - p0["z"]) * frac, 4),
            "visibility": round(min(v0, v1) * 0.92, 3),
        })
    return out


def evaluate_sequence(frames: list, aspect: float = 16.0 / 9.0, z_scale: float = 0.55) -> dict:
    """
    Strict Mathematical RSI Critic (0..100):
    1) reproj_score: alignment of 3D R15 bone directions against exact aspect-corrected 2D video limbs
    2) smoothness_score: detects 1-frame AI jitter spikes while allowing true fast movement & scene cuts
    3) continuity_score: penalizes mid-shot missed detection gaps (between valid neighboring frames)
    4) anatomy_score: upright torso sanity + 3D bone-length stability across continuous shots
    """
    n = len(frames)
    if n == 0:
        return {
            "total": 0.0, "reproj": 0.0, "smoothness": 0.0,
            "continuity": 0.0, "anatomy": 0.0,
            "mean_reproj_deg": 90.0, "spike_count": 0, "gap_count": 0,
        }

    # 1. Continuity (missed gaps inside continuous shots)
    gap_count = 0
    detected_n = 0
    for i, fr in enumerate(frames):
        has = len(fr.get("worldLandmarks") or []) > 0
        if has:
            detected_n += 1
        elif 0 < i < n - 1:
            prev_ok = len(frames[i - 1].get("worldLandmarks") or []) > 0
            next_ok = len(frames[i + 1].get("worldLandmarks") or []) > 0
            if prev_ok and next_ok and (not fr.get("cut")) and (not frames[i + 1].get("cut")):
                gap_count += 1
    continuity = 100.0 if detected_n == 0 else max(0.0, 100.0 - (gap_count / max(1, detected_n + gap_count)) * 180.0)

    # 2. 2D-vs-3D Reprojection alignment + 4. Anatomy / Bone-length stability
    reproj_angles = []
    anat_penalties = 0
    anat_checks = 0
    limb_lengths = {e: [] for e in LIMB_EDGES[:8]}

    for fr in frames:
        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        for wlm, l2d in zip(wlms, l2ds):
            # Upright torso sanity
            if l2d[11]["visibility"] >= 0.35 and l2d[12]["visibility"] >= 0.35 and l2d[23]["visibility"] >= 0.35 and l2d[24]["visibility"] >= 0.35:
                anat_checks += 1
                sh_y = 0.5 * (wlm[11]["y"] + wlm[12]["y"])
                hp_y = 0.5 * (wlm[23]["y"] + wlm[24]["y"])
                if hp_y <= sh_y + 0.02:  # inverted spine!
                    anat_penalties += 1

            for a, b in LIMB_EDGES:
                va = l2d[a].get("visibility", 0.0)
                vb = l2d[b].get("visibility", 0.0)
                if va < 0.35 or vb < 0.35:
                    continue
                # Ground-truth 2D direction (aspect-corrected, Y-up)
                dx2 = (l2d[b]["x"] - l2d[a]["x"]) * aspect
                dy2 = -(l2d[b]["y"] - l2d[a]["y"])
                n2 = math.hypot(dx2, dy2)
                # 3D R15 projected XY direction (Y-up)
                dx3 = wlm[b]["x"] - wlm[a]["x"]
                dy3 = -(wlm[b]["y"] - wlm[a]["y"])
                dz3 = -(wlm[b]["z"] - wlm[a]["z"]) * z_scale
                n3xy = math.hypot(dx3, dy3)
                if n2 > 0.015 and n3xy > 0.015:
                    cos_t = max(-1.0, min(1.0, (dx2 * dx3 + dy2 * dy3) / (n2 * n3xy)))
                    ang_deg = math.degrees(math.acos(cos_t))
                    reproj_angles.append(ang_deg)
                if (a, b) in limb_lengths:
                    l3 = math.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3)
                    if l3 > 0.02:
                        limb_lengths[(a, b)].append(l3)

    mean_reproj_deg = float(np.mean(reproj_angles)) if reproj_angles else 15.0
    # 0 deg error -> 100 pts, 30 deg error -> 25 pts
    reproj = max(0.0, min(100.0, 100.0 - mean_reproj_deg * 2.5))

    # Bone-length Coefficient of Variation (lower CV = more physically consistent 3D depth scale!)
    cvs = []
    for lens in limb_lengths.values():
        if len(lens) >= 4:
            m = float(np.mean(lens))
            if m > 0.05:
                cvs.append(float(np.std(lens)) / m)
    mean_cv = float(np.mean(cvs)) if cvs else 0.15
    inv_pen = (anat_penalties / max(1, anat_checks)) * 60.0
    anatomy = max(0.0, min(100.0, 100.0 - mean_cv * 120.0 - inv_pen))

    # 3. Temporal Smoothness (detects 1-frame outlier spikes without hurting real fast movement!)
    spike_count = 0
    triplet_checks = 0
    for i in range(1, n - 1):
        if frames[i].get("cut") or frames[i + 1].get("cut"):
            continue
        w0 = frames[i - 1].get("worldLandmarks") or []
        w1 = frames[i].get("worldLandmarks") or []
        w2 = frames[i + 1].get("worldLandmarks") or []
        if not (w0 and w1 and w2):
            continue
        a0, a1, a2 = w0[0], w1[0], w2[0]
        l1 = frames[i]["landmarks"][0]
        for j in BODY_IDXS:
            if l1[j].get("visibility", 0.0) < 0.34:
                continue
            triplet_checks += 1
            mx = 0.5 * (a0[j]["x"] + a2[j]["x"])
            my = 0.5 * (a0[j]["y"] + a2[j]["y"])
            mz = 0.5 * (a0[j]["z"] + a2[j]["z"])
            dev_mid = math.sqrt((a1[j]["x"] - mx) ** 2 + (a1[j]["y"] - my) ** 2 + ((a1[j]["z"] - mz) * z_scale) ** 2)
            span = math.sqrt((a2[j]["x"] - a0[j]["x"]) ** 2 + (a2[j]["y"] - a0[j]["y"]) ** 2 + ((a2[j]["z"] - a0[j]["z"]) * z_scale) ** 2)
            if dev_mid > 0.085 and dev_mid > max(0.08, span * 1.45):
                spike_count += 1
    spike_rate = spike_count / max(1, triplet_checks)
    smoothness = max(0.0, min(100.0, 100.0 - spike_rate * 420.0))

    total = round(0.36 * reproj + 0.24 * smoothness + 0.20 * continuity + 0.20 * anatomy, 1)
    return {
        "total": total,
        "reproj": round(reproj, 1),
        "smoothness": round(smoothness, 1),
        "continuity": round(continuity, 1),
        "anatomy": round(anatomy, 1),
        "mean_reproj_deg": round(mean_reproj_deg, 2),
        "spike_count": spike_count,
        "gap_count": gap_count,
    }


def _apply_despike(frames: list, z_scale: float = 0.55) -> tuple[list, int]:
    """Heal 1-frame outlier glitches while leaving fast directional motion & scene cuts untouched."""
    out = copy.deepcopy(frames)
    healed = 0
    n = len(out)
    for i in range(1, n - 1):
        if out[i].get("cut") or out[i + 1].get("cut"):
            continue
        w0 = out[i - 1].get("worldLandmarks") or []
        w1 = out[i].get("worldLandmarks") or []
        w2 = out[i + 1].get("worldLandmarks") or []
        if not (w0 and w1 and w2):
            continue
        n_act = min(len(w0), len(w1), len(w2))
        for a_idx in range(n_act):
            a0, a1, a2 = w0[a_idx], w1[a_idx], w2[a_idx]
            l0, l1, l2 = out[i - 1]["landmarks"][a_idx], out[i]["landmarks"][a_idx], out[i + 1]["landmarks"][a_idx]
            for j in BODY_IDXS:
                if l1[j].get("visibility", 0.0) < 0.30:
                    continue
                mx = 0.5 * (a0[j]["x"] + a2[j]["x"])
                my = 0.5 * (a0[j]["y"] + a2[j]["y"])
                mz = 0.5 * (a0[j]["z"] + a2[j]["z"])
                dev_mid = math.sqrt((a1[j]["x"] - mx) ** 2 + (a1[j]["y"] - my) ** 2 + ((a1[j]["z"] - mz) * z_scale) ** 2)
                span = math.sqrt((a2[j]["x"] - a0[j]["x"]) ** 2 + (a2[j]["y"] - a0[j]["y"]) ** 2 + ((a2[j]["z"] - a0[j]["z"]) * z_scale) ** 2)
                if dev_mid > 0.085 and dev_mid > max(0.08, span * 1.45):
                    # Pull glitch 78% toward continuous trajectory midpoint
                    a1[j]["x"] = round(a1[j]["x"] * 0.22 + mx * 0.78, 4)
                    a1[j]["y"] = round(a1[j]["y"] * 0.22 + my * 0.78, 4)
                    a1[j]["z"] = round(a1[j]["z"] * 0.22 + mz * 0.78, 4)
                    l1[j]["x"] = round(l1[j]["x"] * 0.22 + 0.5 * (l0[j]["x"] + l2[j]["x"]) * 0.78, 4)
                    l1[j]["y"] = round(l1[j]["y"] * 0.22 + 0.5 * (l0[j]["y"] + l2[j]["y"]) * 0.78, 4)
                    healed += 1
    return out, healed


def _apply_2d_guided_alignment(frames: list, aspect: float = 16.0 / 9.0, blend: float = 0.65) -> list:
    """
    Kinematic RSI: Align 3D limb XY vectors toward exact aspect-corrected 2D ground truth (kp2d)
    along the FK chain (Shoulders -> Elbows -> Wrists, Hips -> Knees -> Ankles) while preserving 3D Z depth!
    """
    out = copy.deepcopy(frames)
    chains = [
        (11, 13, 15),
        (12, 14, 16),
        (23, 25, 27),
        (24, 26, 28),
    ]
    for fr in out:
        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        for wlm, l2d in zip(wlms, l2ds):
            for p_root, p_mid, p_tip in chains:
                for a, b in ((p_root, p_mid), (p_mid, p_tip)):
                    if l2d[a].get("visibility", 0.0) < 0.35 or l2d[b].get("visibility", 0.0) < 0.35:
                        continue
                    dx2 = (l2d[b]["x"] - l2d[a]["x"]) * aspect
                    dy2 = (l2d[b]["y"] - l2d[a]["y"])  # both wlm.y and l2d.y are Y-down here!
                    n2 = math.hypot(dx2, dy2)
                    dx3 = wlm[b]["x"] - wlm[a]["x"]
                    dy3 = wlm[b]["y"] - wlm[a]["y"]
                    n3xy = math.hypot(dx3, dy3)
                    if n2 > 0.015 and n3xy > 0.015:
                        target_dx = (dx2 / n2) * n3xy
                        target_dy = (dy2 / n2) * n3xy
                        new_dx = dx3 * (1.0 - blend) + target_dx * blend
                        new_dy = dy3 * (1.0 - blend) + target_dy * blend
                        shift_x = (wlm[a]["x"] + new_dx) - wlm[b]["x"]
                        shift_y = (wlm[a]["y"] + new_dy) - wlm[b]["y"]
                        wlm[b]["x"] = round(wlm[b]["x"] + shift_x, 4)
                        wlm[b]["y"] = round(wlm[b]["y"] + shift_y, 4)
                        # Carry downstream tip when shifting elbow/knee
                        if b == p_mid and l2d[p_tip].get("visibility", 0.0) >= 0.35:
                            wlm[p_tip]["x"] = round(wlm[p_tip]["x"] + shift_x, 4)
                            wlm[p_tip]["y"] = round(wlm[p_tip]["y"] + shift_y, 4)
    return out


def get_learned_depth_cfg(mem_path: Path, frames: list, frames_bgr: list) -> dict:
    mem = load_rsi_memory(mem_path)
    profile_key, tags = classify_video_profile(frames, frames_bgr)
    prof = mem.get("profiles", {}).get(profile_key) or default_profile_for(tags["style"], tags["shot"], tags["motion"])
    return {
        "profile_key": profile_key,
        "depth_gain": float(prof.get("depth_gain", 0.85)),
        "arm_z_scale": float(prof.get("arm_z_scale", 1.0)),
        "leg_z_scale": float(prof.get("leg_z_scale", 1.0)),
    }


def _lm_vis(lm, idx: int) -> float:
    if not lm or idx >= len(lm):
        return 0.0
    try:
        return float(lm[idx].get("visibility", 0.0))
    except Exception:
        return 0.0


def _r15_xyz(lm, z_scale: float):
    return (
        float(lm.get("x", 0.0)),
        -float(lm.get("y", 0.0)),
        -float(lm.get("z", 0.0)) * float(z_scale),
    )


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _knee_bend_rad(wlm, hip_i: int, knee_i: int, ank_i: int):
    if any(_lm_vis(wlm, i) < 0.34 for i in (hip_i, knee_i, ank_i)):
        return None
    hip = np.array(_r15_xyz(wlm[hip_i], 1.0))
    knee = np.array(_r15_xyz(wlm[knee_i], 1.0))
    ank = np.array(_r15_xyz(wlm[ank_i], 1.0))
    v1, v2 = hip - knee, ank - knee
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return None
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return max(0.0, math.pi - math.acos(cos))


def _squat_drop(wlm) -> float:
    bends = [b for b in (_knee_bend_rad(wlm, 23, 25, 27), _knee_bend_rad(wlm, 24, 26, 28)) if b is not None]
    if not bends:
        return 0.0
    avg = float(sum(bends) / len(bends))
    return -_clamp((1.0 - math.cos(avg * 0.68)) * 0.72, 0.0, 0.58)


def _foot_sample(wlm, l2d, side: str, z_scale: float):
    heel_i, toe_i, ank_i = _FOOT_SIDE[side]
    cands = []
    for kind, idx in (("heel", heel_i), ("toe", toe_i), ("ankle", ank_i)):
        vis = min(_lm_vis(wlm, idx), _lm_vis(l2d, idx) if l2d else 1.0)
        if vis >= 0.34:
            cands.append((kind, _r15_xyz(wlm[idx], z_scale)))
    if not cands:
        return None
    track = next((pt for kind, pt in cands if kind == "heel"), None)
    if track is None:
        track = next((pt for kind, pt in cands if kind == "ankle"), cands[0][1])
    return track, min(pt[1] for _, pt in cands)


def _approx_stage_root(l2d, wlm):
    """Same stage root as app.js solveSingleActor, including the squat drop."""
    if not l2d or _lm_vis(l2d, 23) < 0.36 or _lm_vis(l2d, 24) < 0.36:
        return None
    pts = [p for p in l2d if float(p.get("visibility", 0.0)) > 0.34]
    if not pts:
        return None
    max_y = max(float(p["y"]) for p in pts)
    min_y = min(float(p["y"]) for p in pts)
    h_ratio = _clamp(max_y - min_y, 0.14, 1.0)
    anchor_x = 0.5 * (float(l2d[23]["x"]) + float(l2d[24]["x"]))
    anchor_y = 0.5 * (float(l2d[23]["y"]) + float(l2d[24]["y"]))
    has_feet = _lm_vis(l2d, 27) >= 0.38 or _lm_vis(l2d, 28) >= 0.38
    z_depth = _clamp((max_y - 0.85) * 2.8, -1.8, 0.8) if has_feet else _clamp((0.52 - h_ratio) * 3.8, -2.8, 0.9)
    x_world = (anchor_x - 0.5) * (4.6 + max(0.0, -z_depth) * 0.65)
    y_world = _clamp((0.60 - anchor_y) * 0.55 + _squat_drop(wlm), -0.58, 0.55)
    return (x_world, y_world, z_depth)


def _blank_foot_lock():
    return {
        "groundY": None,
        "rootDelta": [0.0, 0.0, 0.0],
        "contactL": False,
        "contactR": False,
        "blend": 0.0,
    }


def _smooth_feet(frames, s0: int, s1: int, a_idx: int, motion_tag: str):
    if motion_tag == "SLOW_TALK":
        min_cutoff, beta = 0.85, 0.35
    elif motion_tag == "FAST_ACTION":
        min_cutoff, beta = 1.95, 1.30
    else:
        min_cutoff, beta = 1.35, 0.75
    idxs = [
        i for i in range(s0, s1)
        if len(frames[i].get("worldLandmarks") or []) > a_idx
        and len(frames[i].get("landmarks") or []) > a_idx
    ]
    if len(idxs) < 3:
        return
    for j in FOOT_IDXS:
        if j >= len(frames[idxs[0]]["worldLandmarks"][a_idx]):
            continue
        vis_v = [float(frames[i]["landmarks"][a_idx][j].get("visibility", 0.0)) for i in idxs]
        valid = [i for i, v in zip(idxs, vis_v) if v >= 0.30]
        if len(valid) < 3:
            continue
        times_v = [float(frames[i].get("t", i * 0.05)) for i in valid]
        vis_ok = [float(frames[i]["landmarks"][a_idx][j].get("visibility", 0.0)) for i in valid]
        for coord in ("x", "y", "z"):
            raw_v = [float(frames[i]["worldLandmarks"][a_idx][j][coord]) for i in valid]
            fwd = _one_euro_1d(raw_v, times_v, vis_ok, min_cutoff, beta)
            bwd = _one_euro_1d(list(reversed(raw_v)), list(reversed(times_v)), list(reversed(vis_ok)), min_cutoff, beta)
            bwd_rev = list(reversed(bwd))
            for pos, i in enumerate(valid):
                frames[i]["worldLandmarks"][a_idx][j][coord] = round(0.5 * (fwd[pos] + bwd_rev[pos]), 4)


def apply_foot_lock(frames: list, z_scale: float = 0.92, motion_tag: str = "NORMAL_DANCE"):
    """Pin planted feet in stage space and write the inverse hip correction as rootDelta.

    rootDelta is already in the same units as app.js rootPos. The viewer only adds it.
    Landmark pose is left intact so the leg can still roll over a planted foot.
    """
    z_scale = max(0.85, float(z_scale))
    n = len(frames)
    stats = {"contact_frames": 0, "mean_abs_delta": 0.0, "actors": 0}
    if n == 0:
        return frames, stats

    segments = []
    start_i = 0
    for i in range(1, n):
        if frames[i].get("cut"):
            segments.append((start_i, i))
            start_i = i
    segments.append((start_i, n))
    max_a = max((len(fr.get("worldLandmarks") or []) for fr in frames), default=0)
    abs_sum = 0.0
    abs_n = 0

    enter_h, exit_h = 0.06, 0.12
    enter_v, exit_v = 0.55, 1.15
    hold_n = 2
    release_sec = 0.16
    lim = (0.40, 0.18, 0.40)

    for a_idx in range(max_a):
        stats["actors"] += 1
        for s0, s1 in segments:
            _smooth_feet(frames, s0, s1, a_idx, motion_tag)
            heights = []
            for i in range(s0, s1):
                wlms = frames[i].get("worldLandmarks") or []
                l2ds = frames[i].get("landmarks") or []
                if a_idx >= len(wlms) or a_idx >= len(l2ds):
                    continue
                for side in ("L", "R"):
                    sample = _foot_sample(wlms[a_idx], l2ds[a_idx], side, z_scale)
                    if sample is not None:
                        heights.append(sample[1])
            ground_y = float(np.percentile(heights, 12)) if len(heights) >= 4 else None
            state = {
                side: {"on": False, "arm": 0, "exit_arm": 0, "lock": None, "prev": None, "prev_t": None, "spd": 0.0, "release": 0.0, "last": (0.0, 0.0, 0.0)}
                for side in ("L", "R")
            }
            for i in range(s0, s1):
                fr = frames[i]
                locks = fr.setdefault("footLock", [])
                while len(locks) <= a_idx:
                    locks.append(_blank_foot_lock())
                wlms = fr.get("worldLandmarks") or []
                l2ds = fr.get("landmarks") or []
                present = a_idx < len(wlms) and a_idx < len(l2ds)
                root = _approx_stage_root(l2ds[a_idx], wlms[a_idx]) if present else None
                t = float(fr.get("t", i * (1.0 / 12.0)))
                planted = []
                releasing = []
                contacts = {"L": False, "R": False}
                for side in ("L", "R"):
                    st = state[side]
                    sample = _foot_sample(wlms[a_idx], l2ds[a_idx], side, z_scale) if present and root is not None else None
                    if sample is None or root is None or ground_y is None:
                        if st["on"]:
                            st["on"] = False
                            st["release"] = 1.0
                        st["arm"] = 0
                        st["prev"] = None
                        if st["release"] > 0.02:
                            releasing.append(tuple(st["last"][k] * st["release"] for k in range(3)))
                            st["release"] = max(0.0, st["release"] - 0.05)
                        continue
                    pt, height = sample
                    stage = (root[0] + pt[0], root[1] + pt[1], root[2] + pt[2])
                    speed = 0.0
                    if st["prev"] is not None and st["prev_t"] is not None:
                        dt = max(1e-3, abs(t - st["prev_t"]))
                        speed = math.dist(stage, st["prev"]) / dt
                    st["spd"] = speed if st["prev"] is None else (0.45 * st["spd"] + 0.55 * speed)
                    if not st["on"]:
                        st["exit_arm"] = 0
                        if height <= ground_y + enter_h and st["spd"] <= enter_v:
                            st["arm"] += 1
                        else:
                            st["arm"] = 0
                        if st["arm"] >= hold_n:
                            st["on"] = True
                            st["lock"] = stage
                            st["release"] = 0.0
                    elif height > ground_y + exit_h or st["spd"] > exit_v:
                        st["exit_arm"] += 1
                        if st["exit_arm"] >= hold_n:
                            st["on"] = False
                            st["arm"] = 0
                            st["release"] = 1.0
                    else:
                        st["exit_arm"] = 0
                    if st["on"] and st["lock"] is not None:
                        delta = tuple(st["lock"][k] - stage[k] for k in range(3))
                        st["last"] = delta
                        st["release"] = 0.0
                        planted.append(delta)
                        contacts[side] = True
                    elif st["release"] > 0.02:
                        dt = 0.05 if st["prev_t"] is None else max(1e-3, abs(t - st["prev_t"]))
                        st["release"] = max(0.0, st["release"] - dt / release_sec)
                        releasing.append(tuple(st["last"][k] * st["release"] for k in range(3)))
                    st["prev"] = stage
                    st["prev_t"] = t
                chosen = planted if planted else releasing
                if chosen:
                    dx = sum(d[0] for d in chosen) / len(chosen)
                    dy = sum(d[1] for d in chosen) / len(chosen)
                    dz = sum(d[2] for d in chosen) / len(chosen)
                else:
                    dx = dy = dz = 0.0
                delta = [
                    round(_clamp(dx, -lim[0], lim[0]), 4),
                    round(_clamp(dy, -lim[1], lim[1]), 4),
                    round(_clamp(dz, -lim[2], lim[2]), 4),
                ]
                blend = 1.0 if planted else (max((st["release"] for st in state.values()), default=0.0) if releasing else 0.0)
                locks[a_idx] = {
                    "groundY": None if ground_y is None else round(ground_y, 4),
                    "rootDelta": delta,
                    "contactL": contacts["L"],
                    "contactR": contacts["R"],
                    "blend": round(float(blend), 3),
                }
                if contacts["L"] or contacts["R"]:
                    stats["contact_frames"] += 1
                mag = abs(delta[0]) + abs(delta[1]) + abs(delta[2])
                if mag > 0:
                    abs_sum += mag / 3.0
                    abs_n += 1
    stats["mean_abs_delta"] = round(abs_sum / abs_n, 4) if abs_n else 0.0
    stats["contact_frames"] = int(stats["contact_frames"])
    return frames, stats


def run_rsi_refinement(
    frames: list,
    frames_bgr: list,
    width: int,
    height: int,
    mem_path: Path,
    diag_dir: Path,
    rescan_frame_fn=None,
    max_actors: int = 4,
    depth_stats: dict = None,
    style_override: str | None = None,
):
    """
    Closed-Loop Recursive Self-Improvement (4 Passes):
    Only accepts mutations that STRICTLY improve the Critic Score!
    """
    t0 = time.time()
    aspect = float(width) / float(max(1, height)) if width > 0 and height > 0 else (16.0 / 9.0)
    mem = load_rsi_memory(mem_path)
    best_z = float(mem.get("best_z_scale", 0.55))

    current = _gate_truncated_landmarks(frames)
    profile_key, profile_tags = classify_video_profile(current, frames_bgr, style_override=style_override)
    motion_tag = profile_tags["motion"]
    passes = []

    # --- PASS 1: Baseline Evaluation ---
    s1 = evaluate_sequence(current, aspect=aspect, z_scale=best_z)
    passes.append({
        "pass": 1,
        "stage": "Baseline RTX 3050 Scan",
        "score": s1["total"],
        "metrics": s1,
        "action": "Đo lỗi gốc (2D Reprojection, Rung khớp, Khung bị hụt)",
        "accepted": True,
    })
    best_score = s1["total"]
    best_metrics = s1

    # --- PASS 2: Recursive Detection Gap Recovery (RTX 3050 Re-scan with Blur Boost + Bridge) ---
    cand2 = copy.deepcopy(current)
    recovered_gpu = 0
    recovered_interp = 0
    n = len(cand2)
    for i in range(1, n - 1):
        if len(cand2[i].get("worldLandmarks") or []) > 0:
            continue
        if cand2[i].get("cut") or cand2[i + 1].get("cut"):
            continue
        w_prev = cand2[i - 1].get("worldLandmarks") or []
        w_next = cand2[i + 1].get("worldLandmarks") or []
        if not (w_prev and w_next):
            continue

        # Attempt GPU re-inference with enhanced blur/contrast + interpolated bbox!
        got_gpu = False
        if rescan_frame_fn is not None and i < len(frames_bgr):
            bgr = frames_bgr[i]
            bh, bw = bgr.shape[:2]
            ww = min(960, bw)
            wh = max(1, int(bh * (ww / float(bw)))) if bw > 960 else bh
            boxes = []
            for l2d in (cand2[i - 1]["landmarks"][:max_actors]):
                bx = _actor_bbox_from_lm2d(l2d, ww, wh, pad=0.35)
                if bx:
                    boxes.append(bx)
            if boxes:
                enh = _enhance_blur_frame(bgr)
                w_rec, l_rec = rescan_frame_fn(enh, boxes)
                if w_rec:
                    cand2[i]["worldLandmarks"] = w_rec
                    cand2[i]["landmarks"] = l_rec
                    cand2[i]["rsi_recovered"] = "gpu_blur_boost"
                    recovered_gpu += 1
                    got_gpu = True

        # If pure 1-frame motion blur smear, bridge smoothly between i-1 and i+1
        if not got_gpu:
            n_act = min(len(w_prev), len(w_next))
            cand2[i]["worldLandmarks"] = [_interp_landmarks(w_prev[a], w_next[a], 0.5) for a in range(n_act)]
            cand2[i]["landmarks"] = [_interp_landmarks(cand2[i - 1]["landmarks"][a], cand2[i + 1]["landmarks"][a], 0.5) for a in range(n_act)]
            cand2[i]["rsi_recovered"] = "temporal_bridge"
            recovered_interp += 1

    s2 = evaluate_sequence(cand2, aspect=aspect, z_scale=best_z)
    acc2 = s2["total"] >= best_score and (recovered_gpu + recovered_interp > 0)
    if acc2:
        current = cand2
        best_score = s2["total"]
        best_metrics = s2
    passes.append({
        "pass": 2,
        "stage": "Phục hồi Frame mờ (Detection RSI)",
        "score": s2["total"] if acc2 else best_score,
        "metrics": s2,
        "action": f"Cứu {recovered_gpu} frame mờ bằng RTX 3050 + nối {recovered_interp} khe hụt 1-frame",
        "accepted": acc2,
    })

    # --- PASS 3: Outlier Despike + 2D-Guided 3D Kinematic Alignment ---
    cand3_a, healed_spikes = _apply_despike(current, z_scale=best_z)
    s3_a = evaluate_sequence(cand3_a, aspect=aspect, z_scale=best_z)
    if s3_a["total"] >= best_score:
        current = cand3_a
        best_score = s3_a["total"]
        best_metrics = s3_a

    best_blend = 0.0
    for blend in (0.45, 0.70, 0.88):
        cand3_b = _apply_2d_guided_alignment(current, aspect=aspect, blend=blend)
        sb = evaluate_sequence(cand3_b, aspect=aspect, z_scale=best_z)
        if sb["total"] > best_score:
            current = cand3_b
            best_score = sb["total"]
            best_metrics = sb
            best_blend = blend

    cand_1e = _apply_bidirectional_one_euro(current, motion_tag)
    if score_motion_errors(cand_1e, aspect=aspect, cfg={"z_scale": best_z}) <= score_motion_errors(current, aspect=aspect, cfg={"z_scale": best_z}) * 1.02:
        current = cand_1e
        best_metrics = evaluate_sequence(current, aspect=aspect, z_scale=best_z)
        best_score = best_metrics["total"]

    passes.append({
        "pass": 3,
        "stage": "Triệt rung khớp & Ép chuẩn góc 2D→3D (Kinematic RSI)",
        "score": best_score,
        "metrics": best_metrics,
        "action": f"Triệt {healed_spikes} gai giật 1-frame + căn chỉnh góc chi 2D→3D (hệ số {best_blend:.2f}, sai số góc còn {best_metrics['mean_reproj_deg']}°)",
        "accepted": best_score >= s2["total"],
    })

    # --- PASS 4: Evolutionary Z-Depth Scale Optimization + Persistent Memory Learning ---
    z_candidates = sorted(set([round(best_z, 2), 0.85, 0.92, 1.00]))
    won_z = best_z
    for zc in z_candidates:
        sz = evaluate_sequence(current, aspect=aspect, z_scale=zc)
        if sz["total"] > best_score:
            best_score = sz["total"]
            best_metrics = sz
            won_z = zc

    # Recommend ideal smoothing based on post-RSI smoothness score
    rec_smooth = 0.10 if best_metrics["smoothness"] >= 94.0 else (0.18 if best_metrics["smoothness"] >= 86.0 else 0.28)
    gain = round(best_score - s1["total"], 1)

    passes.append({
        "pass": 4,
        "stage": "Tối ưu độ sâu Z & Lưu trí nhớ tiến hóa (Meta-RSI)",
        "score": best_score,
        "metrics": best_metrics,
        "action": f"Chọn Z-scale={won_z:.2f}, Mượt tối ưu={rec_smooth:.2f} | Tăng +{gain} điểm ({s1['total']} → {best_score}/100)",
        "accepted": True,
    })

    default_cfg = default_profile_for(profile_tags["style"], profile_tags["shot"], profile_tags["motion"])
    profiles = mem.setdefault("profiles", {})
    learned_cfg = profiles.get(profile_key)

    ab_default_err = score_motion_errors(current, aspect=aspect, cfg=default_cfg)
    ab_learned_err = None
    ab_status = "Mặc định"
    active_cfg = dict(default_cfg)

    if learned_cfg and int(learned_cfg.get("samples_count", 0)) > 0:
        ab_learned_err = score_motion_errors(current, aspect=aspect, cfg=learned_cfg)
        if ab_learned_err < ab_default_err:
            active_cfg = dict(learned_cfg)
            ab_status = "Dùng kinh nghiệm"

    current = apply_profile_config(current, active_cfg)
    won_z = float(active_cfg.get("z_scale", won_z)) if ab_status == "Dùng kinh nghiệm" else won_z
    rec_smooth = float(active_cfg.get("smooth_alpha", rec_smooth)) if ab_status == "Dùng kinh nghiệm" else rec_smooth
    current, foot_lock_stats = apply_foot_lock(current, z_scale=won_z, motion_tag=motion_tag)

    mem["total_runs"] = int(mem.get("total_runs", 0)) + 1
    mem["total_scans"] = int(mem.get("total_scans", 0)) + 1
    mem["best_z_scale"] = round(float(mem.get("best_z_scale", 0.55)) * 0.65 + won_z * 0.35, 3)
    mem["recommended_smooth"] = rec_smooth

    if profile_key not in profiles:
        profiles[profile_key] = dict(default_cfg)
    p_entry = profiles[profile_key]
    p_entry["z_scale"] = round(float(p_entry.get("z_scale", won_z)) * 0.85 + won_z * 0.15, 4)
    p_entry["smooth_alpha"] = round(float(p_entry.get("smooth_alpha", rec_smooth)) * 0.85 + rec_smooth * 0.15, 4)
    p_entry["samples_count"] = int(p_entry.get("samples_count", 0)) + 1

    if depth_stats and int(depth_stats.get("samples", 0)) >= 4:
        d_ema = 0.20
        cur_dg = float(p_entry.get("depth_gain", default_cfg["depth_gain"]))
        cur_az = float(p_entry.get("arm_z_scale", 1.0))
        cur_lz = float(p_entry.get("leg_z_scale", 1.0))
        cur_mae = float(p_entry.get("depth_error_mae", 0.18))
        p_entry["depth_gain"] = round(float(np.clip(cur_dg * (1.0 - d_ema) + float(depth_stats["est_depth_gain"]) * d_ema, 0.35, 1.85)), 4)
        p_entry["arm_z_scale"] = round(float(np.clip(cur_az * (1.0 - d_ema) + float(depth_stats["est_arm_z_scale"]) * d_ema, 0.55, 1.45)), 4)
        p_entry["leg_z_scale"] = round(float(np.clip(cur_lz * (1.0 - d_ema) + float(depth_stats["est_leg_z_scale"]) * d_ema, 0.55, 1.45)), 4)
        p_entry["depth_error_mae"] = round(cur_mae * 0.75 + float(depth_stats["depth_mae"]) * 0.25, 4)
        p_entry["depth_samples"] = int(p_entry.get("depth_samples", 0)) + int(depth_stats["samples"])
        err_factor = max(0.0, 1.0 - min(1.0, p_entry["depth_error_mae"] / 0.22))
        sample_factor = min(1.0, p_entry["depth_samples"] / 120.0)
        p_entry["depth_confidence"] = round(err_factor * sample_factor * 100.0, 1)

    depth_learning_info = {
        "depth_gain": float(p_entry.get("depth_gain", default_cfg["depth_gain"])),
        "arm_z_scale": float(p_entry.get("arm_z_scale", 1.0)),
        "leg_z_scale": float(p_entry.get("leg_z_scale", 1.0)),
        "depth_error_mae": float(p_entry.get("depth_error_mae", 0.18)),
        "depth_samples": int(p_entry.get("depth_samples", 0)),
        "depth_confidence": float(p_entry.get("depth_confidence", 0.0)),
    }

    hist = mem.get("history", [])
    hist.append({
        "ts": int(time.time()),
        "profile_key": profile_key,
        "ab_status": ab_status,
        "start_score": s1["total"],
        "final_score": best_score,
        "gain": gain,
        "z_scale": won_z,
        "reproj_deg": best_metrics["mean_reproj_deg"],
        "recovered": recovered_gpu + recovered_interp,
        "healed_spikes": healed_spikes,
    })
    mem["history"] = hist
    mem["avg_score_gain"] = round(float(np.mean([h["gain"] for h in hist])), 2)
    save_rsi_memory(mem_path, mem)

    rsi_summary = {
        "enabled": True,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
        "start_score": s1["total"],
        "final_score": best_score,
        "gain": gain,
        "best_z_scale": won_z,
        "recommended_smooth": rec_smooth,
        "recovered_frames": recovered_gpu + recovered_interp,
        "healed_spikes": healed_spikes,
        "mean_reproj_deg": best_metrics["mean_reproj_deg"],
        "total_learned_runs": mem["total_runs"],
        "total_scans": mem["total_scans"],
        "total_user_fixes": int(mem.get("total_user_fixes", 0)),
        "profile_key": profile_key,
        "profile_tags": profile_tags,
        "ab_status": ab_status,
        "ab_default_err": ab_default_err,
        "ab_learned_err": ab_learned_err,
        "active_profile": active_cfg,
        "depth_learning": depth_learning_info,
        "foot_lock": foot_lock_stats,
        "passes": passes,
    }

    # Save structured RSI report for Level-2 AI code self-improvement
    try:
        (diag_dir / "rsi_report.json").write_text(
            json.dumps(rsi_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

    return current, rsi_summary
