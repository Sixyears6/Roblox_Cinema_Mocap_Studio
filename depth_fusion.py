import math
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

LIMB_CHAINS = [
    (11, 13, 15, 0.27, 0.25),
    (12, 14, 16, 0.27, 0.25),
    (23, 25, 27, 0.40, 0.39),
    (24, 26, 28, 0.40, 0.39),
]


def _pearson(pairs: list) -> float:
    if len(pairs) < 8:
        return 0.0
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ys = np.array([p[1] for p in pairs], dtype=np.float64)
    if float(xs.std()) < 1e-6 or float(ys.std()) < 1e-6:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


class DepthAnythingV2Engine:
    def __init__(self, model_path: Path, use_dml: bool = True, device_id: int = 1, input_size: int = 252, crop_depth: bool = True, experimental_depth_fusion: bool = False):
        self.model_path = Path(model_path)
        self.input_size = input_size
        # Chạy thêm độ sâu trên vùng cắt quanh từng người: cả khung bị bóp còn 252px thì
        # cánh tay chỉ còn vài pixel, quyết định tay trước/sau thân dễ nhiễu.
        self.crop_depth = crop_depth
        self.experimental_depth_fusion = bool(experimental_depth_fusion)
        self.lock = threading.Lock()
        self.session = None
        self.input_name = "pixel_values"
        self.ready = False
        self.last_depth_stats = None

        if not self.model_path.exists():
            return

        so = ort.SessionOptions()
        so.log_severity_level = 3
        if use_dml:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        self.ready = True

    def infer_depth_map(self, bgr: np.ndarray) -> np.ndarray | None:
        if not self.ready or self.session is None:
            return None
        s = self.input_size
        rgb = cv2.cvtColor(cv2.resize(bgr, (s, s), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        x = (x - MEAN) / STD
        with self.lock:
            out = self.session.run(None, {self.input_name: x})[0]
        return np.squeeze(out).astype(np.float32)

    @staticmethod
    def _sample_fg_depth(dmap: np.ndarray, nx: float, ny: float, radius: int = 4) -> float:
        h, w = dmap.shape[:2]
        cx = int(np.clip(round(nx * (w - 1)), 0, w - 1))
        cy = int(np.clip(round(ny * (h - 1)), 0, h - 1))
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = dmap[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0
        return float(np.median(patch))

    @staticmethod
    def _person_box(l2d, w: int, h: int, pad: float = 0.18, min_vis: float = 0.30):
        """(vùng cắt vuông có lề, khung sát quanh các khớp) theo pixel, hoặc None nếu ít khớp / người gần chiếm cả khung."""
        pts = [(p["x"] * w, p["y"] * h) for p in l2d if p.get("visibility", 0.0) >= min_vis]
        if len(pts) < 4:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        tight = (min(xs), min(ys), max(xs), max(ys))
        side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1.0 + 2.0 * pad)
        side = max(side, 64.0)
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        x0 = int(max(0, round(cx - side / 2)))
        y0 = int(max(0, round(cy - side / 2)))
        x1 = int(min(w, round(cx + side / 2)))
        y1 = int(min(h, round(cy + side / 2)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        if (x1 - x0) * (y1 - y0) > 0.70 * w * h:
            return None  # gần bằng cả khung: bản đồ toàn khung đã đủ chi tiết
        return (x0, y0, x1, y1), tight

    def _aligned_crop_depth(self, bgr: np.ndarray, full_dmap: np.ndarray, boxes):
        """Độ sâu trên vùng cắt, quy về cùng thang đo với bản đồ toàn khung.

        Depth-Anything cho độ sâu tương đối: mỗi ảnh một thang khác nhau. Phép so tay/chân với thân chỉ dùng
        hiệu số, nên chỉ cần đúng hệ số tỉ lệ: lấy tỉ số độ trải (IQR) của hai bản đồ trên khung sát quanh người.
        Không khớp trên cả vùng cắt vì mép vùng cắt hay dính vật thể khác làm lệch phép khớp.
        Trả về (map, (x0, y0, x1, y1) chuẩn hóa 0..1, hệ số tỉ lệ) hoặc None nếu không đo được.
        """
        h, w = bgr.shape[:2]
        (x0, y0, x1, y1), (tx0, ty0, tx1, ty1) = boxes
        cd = self.infer_depth_map(bgr[y0:y1, x0:x1])
        if cd is None:
            return None

        def region(m, rx0, ry0, rx1, ry1):
            mh, mw = m.shape[:2]
            ax0 = int(np.clip(np.floor(rx0 * mw), 0, mw - 1))
            ay0 = int(np.clip(np.floor(ry0 * mh), 0, mh - 1))
            ax1 = int(np.clip(np.ceil(rx1 * mw), ax0 + 1, mw))
            ay1 = int(np.clip(np.ceil(ry1 * mh), ay0 + 1, mh))
            return m[ay0:ay1, ax0:ax1]

        cw, ch = float(x1 - x0), float(y1 - y0)
        crop_t = region(cd, (tx0 - x0) / cw, (ty0 - y0) / ch, (tx1 - x0) / cw, (ty1 - y0) / ch)
        full_t = region(full_dmap, tx0 / w, ty0 / h, tx1 / w, ty1 / h)
        if crop_t.size < 16 or full_t.size < 4:
            return None
        iqr_c = float(np.percentile(crop_t, 75) - np.percentile(crop_t, 25))
        iqr_f = float(np.percentile(full_t, 75) - np.percentile(full_t, 25))
        if iqr_c < 1e-6 or iqr_f < 1e-6:
            return None  # người và nền gần như cùng độ sâu: không đo được tỉ lệ
        a = float(np.clip(iqr_f / iqr_c, 0.02, 50.0))
        b = float(np.median(full_t)) - a * float(np.median(crop_t))
        norm_box = (x0 / w, y0 / h, x1 / w, y1 / h)
        return (a * cd + b).astype(np.float32), norm_box, a

    def _sample_view(self, full_dmap: np.ndarray, crop, nx: float, ny: float, radius: int) -> float:
        """Lấy độ sâu tại (nx, ny) của khung: ưu tiên bản đồ vùng cắt chi tiết hơn nếu điểm nằm trong đó."""
        if crop is not None:
            cmap, (bx0, by0, bx1, by1), _ = crop
            if bx0 <= nx <= bx1 and by0 <= ny <= by1:
                return self._sample_fg_depth(cmap, (nx - bx0) / max(1e-6, bx1 - bx0), (ny - by0) / max(1e-6, by1 - by0), radius)
        return self._sample_fg_depth(full_dmap, nx, ny, radius)

    def _estimate_actor_z_sep(self, frames: list, frames_bgr: list, max_actors: int = 4, learned_depth_cfg: dict = None) -> list:
        """Estimate only relative actor-to-actor Z separation without overwriting limb Z signs."""
        cfg = learned_depth_cfg or {}
        z_depth_gain = float(cfg.get("depth_gain", 0.85))
        if not math.isfinite(z_depth_gain):
            z_depth_gain = 0.85
        z_hold = float(np.clip(float(cfg.get("z_smooth", 0.65) if math.isfinite(float(cfg.get("z_smooth", 0.65))) else 0.65), 0.15, 0.92))
        cached_dmap = None
        smooth_actor_z = {}
        for idx, fr in enumerate(frames):
            wlms = fr.get("worldLandmarks") or []
            l2ds = fr.get("landmarks") or []
            if not wlms:
                continue
            if self.ready and idx < len(frames_bgr):
                if cached_dmap is None or fr.get("cut") or (idx % 2 == 0):
                    raw_d = self.infer_depth_map(frames_bgr[idx])
                    if raw_d is not None and np.isfinite(raw_d).any():
                        cached_dmap = np.nan_to_num(raw_d, nan=0.5, posinf=1.0, neginf=0.0)
                    else:
                        cached_dmap = None
            dmap = cached_dmap
            d_mid, d_spread = 0.0, 1.0
            if dmap is not None:
                d_lo = float(np.percentile(dmap, 15))
                d_hi = float(np.percentile(dmap, 95))
                d_spread = max(1e-4, (d_hi - d_lo) * 0.5)
                d_mid = 0.5 * (d_lo + d_hi)
            fr["actor_z_sep"] = []
            for a_slot in range(min(len(wlms), max_actors)):
                wlm, l2d = wlms[a_slot], l2ds[a_slot]
                torso_pts = [i for i in (11, 12, 23, 24) if l2d[i].get("visibility", 0) >= 0.32]
                target_shift_z = 0.0
                if dmap is not None and torso_pts:
                    tx = float(np.mean([l2d[i]["x"] for i in torso_pts]))
                    ty = float(np.mean([l2d[i]["y"] for i in torso_pts]))
                    d_torso = self._sample_fg_depth(dmap, tx, ty, radius=4)
                    if math.isfinite(d_torso):
                        norm_rel = float(np.clip((d_torso - d_mid) / d_spread, -1.5, 1.5))
                        target_shift_z = -norm_rel * z_depth_gain
                if fr.get("cut") or a_slot not in smooth_actor_z:
                    smooth_actor_z[a_slot] = target_shift_z
                else:
                    smooth_actor_z[a_slot] = smooth_actor_z[a_slot] * z_hold + target_shift_z * (1.0 - z_hold)
                shift_z = smooth_actor_z[a_slot]
                fr["actor_z_sep"].append(round(shift_z, 4))
                for i in range(len(wlm)):
                    zi = float(wlm[i].get("z", 0.0))
                    if not math.isfinite(zi):
                        zi = 0.0
                    wlm[i]["z"] = round(zi + shift_z, 4)
                    l2d[i]["z"] = wlm[i]["z"]
                # Keep hand/foot extremities anatomically bounded near wrist/ankle
                for base_i, ext_idxs, max_d in ((15, (17, 19, 21), 0.18), (16, (18, 20, 22), 0.18), (27, (29, 31), 0.24), (28, (30, 32), 0.24)):
                    if base_i < len(wlm):
                        bz = float(wlm[base_i]["z"])
                        for ei in ext_idxs:
                            if ei < len(wlm):
                                dz_e = float(wlm[ei]["z"]) - bz
                                if abs(dz_e) > max_d:
                                    wlm[ei]["z"] = round(bz + max(-max_d, min(max_d, dz_e)), 4)
                                    l2d[ei]["z"] = wlm[ei]["z"]
        return frames

    def fuse_sequence_depth(self, frames: list, frames_bgr: list, max_actors: int = 4, learned_depth_cfg: dict = None, experimental_depth_fusion: bool | None = None) -> list:
        if not frames:
            self.last_depth_stats = None
            return frames
        use_exp = self.experimental_depth_fusion if experimental_depth_fusion is None else bool(experimental_depth_fusion)
        if not use_exp:
            self.last_depth_stats = {"mode": "actor_z_sep_only", "samples": 0}
            return stabilize_arm_depth_kalman(
                self._estimate_actor_z_sep(frames, frames_bgr, max_actors=max_actors, learned_depth_cfg=learned_depth_cfg)
            )

        per_actor_samples = [
            {
                **{(r, m): [] for r, m, _, _, _ in LIMB_CHAINS},
                **{(m, t): [] for _, m, t, _, _ in LIMB_CHAINS},
            }
            for _ in range(max_actors)
        ]

        for fr in frames:
            wlms = fr.get("worldLandmarks") or []
            l2ds = fr.get("landmarks") or []
            paired = sorted(
                zip(wlms, l2ds),
                key=lambda wl: 0.5 * (wl[1][11]["x"] + wl[1][12]["x"]),
            )[:max_actors]
            for a_slot, (wlm, l2d) in enumerate(paired):
                s_map = per_actor_samples[a_slot]
                for r_i, m_i, t_i, _, _ in LIMB_CHAINS:
                    if l2d[r_i].get("visibility", 0) >= 0.40 and l2d[m_i].get("visibility", 0) >= 0.40:
                        d_rm = math.hypot(wlm[m_i]["x"] - wlm[r_i]["x"], wlm[m_i]["y"] - wlm[r_i]["y"])
                        if 0.06 < d_rm < 0.65:
                            s_map[(r_i, m_i)].append(d_rm)
                    if l2d[m_i].get("visibility", 0) >= 0.40 and l2d[t_i].get("visibility", 0) >= 0.40:
                        d_mt = math.hypot(wlm[t_i]["x"] - wlm[m_i]["x"], wlm[t_i]["y"] - wlm[m_i]["y"])
                        if 0.06 < d_mt < 0.65:
                            s_map[(m_i, t_i)].append(d_mt)

        actor_len_maps = []
        for a_slot in range(max_actors):
            s_map = per_actor_samples[a_slot]
            t_map = {}
            for (r_l, m_l, t_l, def_u, def_l), (r_r, m_r, t_r, _, _) in [
                (LIMB_CHAINS[0], LIMB_CHAINS[1]),
                (LIMB_CHAINS[2], LIMB_CHAINS[3]),
            ]:
                u_pool = s_map[(r_l, m_l)] + s_map[(r_r, m_r)]
                l_pool = s_map[(m_l, t_l)] + s_map[(m_r, t_r)]
                u_len = float(np.percentile(u_pool, 90)) if len(u_pool) >= 4 else def_u
                l_len = float(np.percentile(l_pool, 90)) if len(l_pool) >= 4 else def_l
                t_map[(r_l, m_l)] = t_map[(r_r, m_r)] = u_len
                t_map[(m_l, t_l)] = t_map[(m_r, t_r)] = l_len
            actor_len_maps.append(t_map)

        cached_dmap = None
        cached_crops = {}
        crop_used = 0
        crop_fallback = 0
        crop_scales = []
        smooth_actor_z = {}
        smooth_limb_z = {}
        prev_signs = {}
        cfg = learned_depth_cfg or {}
        z_depth_gain = float(cfg.get("depth_gain", 0.85))
        arm_z_scale = float(cfg.get("arm_z_scale", 1.0))
        leg_z_scale = float(cfg.get("leg_z_scale", 1.0))
        z_hold = float(np.clip(float(cfg.get("z_smooth", 0.65)), 0.15, 0.92))
        sign_flip_hi = float(cfg.get("sign_flip_hi", 0.08))
        sign_flip_lo = float(cfg.get("sign_flip_lo", -0.10))
        flex_budget = cfg.get("flex_budget")
        flex_budget = None if flex_budget is None else float(np.clip(float(flex_budget), 0.05, 1.0))
        depth_pairs = []
        arm_ratios = []
        leg_ratios = []
        sign_holds = 0
        sign_flips = 0

        for idx, fr in enumerate(frames):
            wlms = fr.get("worldLandmarks") or []
            l2ds = fr.get("landmarks") or []
            if not wlms:
                continue

            refreshed = False
            if self.ready and idx < len(frames_bgr):
                if cached_dmap is None or fr.get("cut") or (idx % 2 == 0):
                    raw_d = self.infer_depth_map(frames_bgr[idx])
                    if raw_d is not None and np.isfinite(raw_d).any():
                        cached_dmap = np.nan_to_num(raw_d, nan=0.5, posinf=1.0, neginf=0.0)
                    else:
                        cached_dmap = None
                    cached_crops = {}
                    refreshed = True
            dmap = cached_dmap

            d_mid = 0.0
            d_spread = 1.0
            if dmap is not None:
                d_lo = float(np.percentile(dmap, 15))
                d_hi = float(np.percentile(dmap, 95))
                d_spread = max(1e-4, (d_hi - d_lo) * 0.5)
                d_mid = 0.5 * (d_lo + d_hi)

            order = sorted(
                range(min(len(wlms), max_actors)),
                key=lambda k: 0.5 * (l2ds[k][11]["x"] + l2ds[k][12]["x"]),
            )
            for a_slot, orig_k in enumerate(order):
                wlm, l2d = wlms[orig_k], l2ds[orig_k]
                true_len_map = actor_len_maps[a_slot]
                torso_pts = [i for i in (11, 12, 23, 24) if l2d[i].get("visibility", 0) >= 0.32]
                if not torso_pts:
                    continue

                d_torso = None
                if dmap is not None:
                    tx = float(np.mean([l2d[i]["x"] for i in torso_pts]))
                    ty = float(np.mean([l2d[i]["y"] for i in torso_pts]))
                    d_torso = self._sample_fg_depth(dmap, tx, ty, radius=4)

                # Bản đồ chi tiết quanh người này (tính lại cùng nhịp với bản đồ toàn khung).
                crop = None
                if self.crop_depth and dmap is not None and idx < len(frames_bgr):
                    if refreshed or a_slot not in cached_crops:
                        fh_px, fw_px = frames_bgr[idx].shape[:2]
                        boxes = self._person_box(l2d, fw_px, fh_px)
                        made = self._aligned_crop_depth(frames_bgr[idx], dmap, boxes) if boxes else None
                        cached_crops[a_slot] = made
                        if made is not None:
                            crop_scales.append(made[2])
                        elif boxes is not None:
                            crop_fallback += 1
                    crop = cached_crops.get(a_slot)
                    if crop is not None:
                        crop_used += 1

                # Vị trí cả người trong cảnh dùng bản đồ toàn khung; so tay/chân với thân dùng bản đồ chi tiết.
                d_torso_c = d_torso
                if crop is not None and d_torso is not None:
                    d_torso_c = self._sample_view(dmap, crop, tx, ty, radius=4)

                target_shift_z = 0.0
                if dmap is not None and d_torso is not None:
                    norm_rel = float(np.clip((d_torso - d_mid) / d_spread, -1.5, 1.5))
                    target_shift_z = -norm_rel * z_depth_gain

                if fr.get("cut") or a_slot not in smooth_actor_z:
                    smooth_actor_z[a_slot] = target_shift_z
                else:
                    smooth_actor_z[a_slot] = smooth_actor_z[a_slot] * z_hold + target_shift_z * (1.0 - z_hold)

                shift_z = smooth_actor_z[a_slot]

                raw_leg_z = {
                    i: float(wlm[i]["z"])
                    for i in (23, 24, 25, 26, 27, 28)
                    if i < len(wlm)
                }
                for i in range(len(wlm)):
                    zi = float(wlm[i].get("z", 0.0))
                    if not math.isfinite(zi):
                        zi = 0.0
                    wlm[i]["z"] = round(zi * 0.65 + shift_z, 4)
                    l2d[i]["z"] = wlm[i]["z"]

                for r_i, m_i, t_i, def_u, def_l in LIMB_CHAINS:
                    is_leg = r_i in (23, 24)
                    L_u = true_len_map.get((r_i, m_i), def_u)
                    L_l = true_len_map.get((m_i, t_i), def_l)

                    if l2d[r_i].get("visibility", 0) < 0.32 or l2d[m_i].get("visibility", 0) < 0.32:
                        continue
                    xy_u = math.hypot(wlm[m_i]["x"] - wlm[r_i]["x"], wlm[m_i]["y"] - wlm[r_i]["y"])
                    if is_leg and r_i in raw_leg_z and m_i in raw_leg_z:
                        dz_u_raw = raw_leg_z[m_i] - raw_leg_z[r_i]
                    else:
                        dz_u_raw = float(wlm[m_i]["z"] - wlm[r_i]["z"])
                    ratio_u = xy_u / max(0.08, L_u)

                    if ratio_u >= 0.94:
                        # Chân duỗi trong hình vẫn có thể đang bước tới. Đừng bóp Z còn 5 cm.
                        if is_leg:
                            dz_u = float(np.clip(dz_u_raw, -0.34, 0.34))
                        else:
                            dz_u = float(np.clip(dz_u_raw * 0.25, -0.05, 0.05))
                    else:
                        py_u = math.sqrt(max(0.0, L_u * L_u - xy_u * xy_u))
                        blend_f = float(np.clip((0.94 - ratio_u) / 0.24, 0.0, 1.0))
                        k_sign_u = (a_slot, r_i, m_i)
                        sign_u = prev_signs.get(k_sign_u, -1.0 if dz_u_raw <= 0.02 else 1.0)
                        if fr.get("cut"):
                            sign_u = -1.0 if dz_u_raw <= 0.02 else 1.0
                        if dmap is not None and d_torso is not None:
                            d_m = self._sample_view(dmap, crop, l2d[m_i]["x"], l2d[m_i]["y"], radius=3)
                            delta_d = (d_m - d_torso_c) / d_spread
                            if delta_d > sign_flip_hi:
                                sign_u = -1.0
                            elif delta_d < sign_flip_lo:
                                sign_u = 1.0
                            if ratio_u < 0.88 and l2d[m_i].get("visibility", 0) >= 0.45:
                                depth_pairs.append((abs(delta_d), py_u))
                                if abs(dz_u_raw) > 0.04:
                                    (leg_ratios if is_leg else arm_ratios).append(float(np.clip(py_u / abs(dz_u_raw), 0.55, 1.45)))
                        prev_su = prev_signs.get(k_sign_u)
                        if prev_su is not None and not fr.get("cut"):
                            if sign_u == prev_su:
                                sign_holds += 1
                            else:
                                sign_flips += 1
                        prev_signs[k_sign_u] = sign_u
                        scale_u = leg_z_scale if is_leg else arm_z_scale
                        dz_u = sign_u * py_u * scale_u * (0.35 + 0.65 * blend_f)
                        if flex_budget is not None and not is_leg:
                            gate_u = float(np.clip((float(l2d[m_i].get("visibility", 0.0)) - 0.32) / 0.45, 0.2, 1.0))
                            dz_u *= flex_budget * gate_u

                    wlm[m_i]["z"] = round(float(wlm[r_i]["z"]) + dz_u, 4)
                    l2d[m_i]["z"] = wlm[m_i]["z"]

                    if l2d[t_i].get("visibility", 0) < 0.32:
                        continue
                    xy_l = math.hypot(wlm[t_i]["x"] - wlm[m_i]["x"], wlm[t_i]["y"] - wlm[m_i]["y"])
                    if is_leg and m_i in raw_leg_z and t_i in raw_leg_z:
                        dz_l_raw = raw_leg_z[t_i] - raw_leg_z[m_i]
                    else:
                        dz_l_raw = float(wlm[t_i]["z"] - wlm[m_i]["z"])
                    ratio_l = xy_l / max(0.08, L_l)

                    if ratio_l >= 0.94:
                        if is_leg:
                            dz_l = float(np.clip(dz_l_raw, -0.28, 0.28))
                        else:
                            dz_l = float(np.clip(dz_l_raw * 0.25, -0.05, 0.05))
                    else:
                        py_l = math.sqrt(max(0.0, L_l * L_l - xy_l * xy_l))
                        blend_l = float(np.clip((0.94 - ratio_l) / 0.24, 0.0, 1.0))
                        if is_leg:
                            sign_l = 1.0 if dz_l_raw >= -0.05 else -1.0
                        else:
                            k_sign_l = (a_slot, m_i, t_i)
                            sign_l = prev_signs.get(k_sign_l, -1.0 if dz_l_raw <= 0.08 else 1.0)
                            if fr.get("cut"):
                                sign_l = -1.0 if dz_l_raw <= 0.08 else 1.0
                            if dmap is not None and d_torso is not None:
                                d_t = self._sample_view(dmap, crop, l2d[t_i]["x"], l2d[t_i]["y"], radius=3)
                                delta_dt = (d_t - d_torso_c) / d_spread
                                if delta_dt > sign_flip_hi or dz_u < -0.05:
                                    sign_l = -1.0
                                elif delta_dt < sign_flip_lo and dz_u > 0.05:
                                    sign_l = 1.0
                                if ratio_l < 0.88 and l2d[t_i].get("visibility", 0) >= 0.45:
                                    depth_pairs.append((abs(delta_dt), py_l))
                        if not is_leg and ratio_u < 0.65 and ratio_l < 0.65 and sign_u < 0:
                            sign_l = -1.0
                        if not is_leg:
                            prev_sl = prev_signs.get(k_sign_l)
                            if prev_sl is not None and not fr.get("cut"):
                                if sign_l == prev_sl:
                                    sign_holds += 1
                                else:
                                    sign_flips += 1
                            prev_signs[k_sign_l] = sign_l
                        scale_l = leg_z_scale if is_leg else arm_z_scale
                        dz_l = sign_l * py_l * scale_l * (0.35 + 0.65 * blend_l)
                        if flex_budget is not None and not is_leg:
                            gate_l = float(np.clip((float(l2d[t_i].get("visibility", 0.0)) - 0.32) / 0.45, 0.2, 1.0))
                            dz_l *= flex_budget * gate_l

                    wlm[t_i]["z"] = round(float(wlm[m_i]["z"]) + dz_l, 4)
                    l2d[t_i]["z"] = wlm[t_i]["z"]

                # Post-Process Pass: Occlusion-Aware Front/Back + Anti-Torso-Clip!
                # If a clearly visible wrist/elbow projects inside the 2D torso silhouette,
                # it is IN FRONT of the body (negative Z in camera space), never behind the back!
                sh_vis = [i for i in (11, 12, 23, 24) if l2d[i].get("visibility", 0) >= 0.32]
                if len(sh_vis) >= 3:
                    tx_min = min(l2d[i]["x"] for i in sh_vis) - 0.025
                    tx_max = max(l2d[i]["x"] for i in sh_vis) + 0.025
                    ty_min = min(l2d[i]["y"] for i in sh_vis) - 0.02
                    ty_max = max(l2d[i]["y"] for i in sh_vis) + 0.04
                    torso_z = float(np.mean([wlm[i]["z"] for i in sh_vis]))
                    torso_x = float(np.mean([wlm[i]["x"] for i in sh_vis]))

                    for sh_i, el_i, wr_i in ((11, 13, 15), (12, 14, 16)):
                        if l2d[sh_i].get("visibility", 0) < 0.32 or l2d[wr_i].get("visibility", 0) < 0.32:
                            continue
                        wx, wy = l2d[wr_i]["x"], l2d[wr_i]["y"]
                        w_vis = l2d[wr_i].get("visibility", 0.0)
                        inside_torso_2d = (tx_min <= wx <= tx_max) and (ty_min <= wy <= ty_max)
                        if inside_torso_2d:
                            # Clearly visible hand over torso -> MUST be in front (-Z), else occluded behind (+Z)
                            target_wr_z = (torso_z - 0.19) if w_vis >= 0.45 else (torso_z + 0.17)
                            if (w_vis >= 0.45 and wlm[wr_i]["z"] > target_wr_z) or (w_vis < 0.45 and wlm[wr_i]["z"] < target_wr_z):
                                wlm[wr_i]["z"] = round(target_wr_z, 4)
                                l2d[wr_i]["z"] = wlm[wr_i]["z"]
                                if wlm[el_i]["z"] > torso_z + 0.06 and w_vis >= 0.45:
                                    wlm[el_i]["z"] = round(0.5 * (wlm[sh_i]["z"] + target_wr_z), 4)
                                    l2d[el_i]["z"] = wlm[el_i]["z"]
                        else:
                            # Anti-Body-Clip: prevent forearm/wrist from slicing inside torso thickness
                            if abs(wlm[wr_i]["x"] - torso_x) < 0.22 and ty_min <= wy <= ty_max:
                                dz_t = wlm[wr_i]["z"] - torso_z
                                if abs(dz_t) < 0.14:
                                    wlm[wr_i]["z"] = round(torso_z + (-0.16 if dz_t <= 0.02 else 0.16), 4)
                                    l2d[wr_i]["z"] = wlm[wr_i]["z"]

                # Temporal Z-stabilizer for arm joints (elbows 13/14, wrists 15/16)
                # Prevents binary +Z/-Z sign flips from causing 80-120 deg arm snaps in 1 frame.
                for j_i in (13, 14, 15, 16):
                    if j_i >= len(wlm) or l2d[j_i].get("visibility", 0) < 0.30:
                        continue
                    kz = (a_slot, j_i)
                    cur_z = float(wlm[j_i]["z"])
                    if fr.get("cut") or kz not in smooth_limb_z:
                        smooth_limb_z[kz] = cur_z
                    else:
                        prev_z = smooth_limb_z[kz]
                        dz_step = float(np.clip(cur_z - prev_z, -0.14, 0.14))
                        blended_z = prev_z * 0.45 + (prev_z + dz_step) * 0.55
                        smooth_limb_z[kz] = blended_z
                    wlm[j_i]["z"] = round(smooth_limb_z[kz], 4)
                    l2d[j_i]["z"] = wlm[j_i]["z"]

        bone_cvs = []
        for s_map in per_actor_samples:
            for pool in s_map.values():
                if len(pool) >= 6:
                    mu = float(np.mean(pool))
                    if mu > 1e-4:
                        bone_cvs.append(float(np.std(pool) / mu))
        bone_cv = float(np.median(bone_cvs)) if bone_cvs else None
        corr = _pearson(depth_pairs)
        sign_n = sign_holds + sign_flips
        sign_stability = (sign_holds / sign_n) if sign_n else 0.0
        if len(depth_pairs) >= 4:
            num = sum(dr * td for dr, td in depth_pairs)
            den = sum(dr * dr for dr, _ in depth_pairs)
            est_gain = float(np.clip(num / max(1e-4, den), 0.35, 1.85))
            mae = float(np.mean([abs(dr * z_depth_gain - td) for dr, td in depth_pairs]))
        else:
            est_gain = None
            mae = None
        self.last_depth_stats = {
            "samples": len(depth_pairs),
            "est_depth_gain": None if est_gain is None else round(est_gain, 4),
            "est_arm_z_scale": round(float(np.median(arm_ratios)), 4) if arm_ratios else None,
            "est_leg_z_scale": round(float(np.median(leg_ratios)), 4) if leg_ratios else None,
            "depth_mae": None if mae is None else round(mae, 4),
            "depth_corr": round(corr, 4),
            "sign_stability": round(sign_stability, 4),
            "sign_holds": sign_holds,
            "sign_flips": sign_flips,
            "bone_cv": None if bone_cv is None else round(bone_cv, 4),
            "crop_samples": crop_used,
            "crop_fallbacks": crop_fallback,
            "crop_scale": round(float(np.median(crop_scales)), 4) if crop_scales else None,
        }

        return frames



class ArmDepthKalman1D:
    """1D constant-velocity Kalman filter on joint Z with bone-length constraint."""

    def __init__(self, init_z: float = 0.0):
        self.z = float(init_z)
        self.vz = 0.0
        self.p00 = 0.05
        self.p01 = 0.0
        self.p11 = 0.50

    def step(self, meas_z: float, dt: float, confidence: float, q_pos: float = 0.008, q_vel: float = 0.12) -> float:
        dt = max(1e-3, min(0.5, float(dt)))
        z_pred = self.z + self.vz * dt
        p00 = self.p00 + dt * (self.p01 + self.p01) + dt * dt * self.p11 + q_pos * dt
        p01 = self.p01 + dt * self.p11
        p11 = self.p11 + q_vel * dt

        conf = max(0.08, min(1.0, float(confidence)))
        r_meas = 0.004 / (conf * conf)

        s = p00 + r_meas
        k0 = p00 / max(1e-9, s)
        k1 = p01 / max(1e-9, s)
        innov = float(meas_z) - z_pred

        self.z = z_pred + k0 * innov
        self.vz = self.vz + k1 * innov
        self.p00 = (1.0 - k0) * p00
        self.p01 = (1.0 - k0) * p01
        self.p11 = p11 - k1 * p01
        return self.z


def stabilize_arm_depth_kalman(
    frames: list,
    upper_len: float = 0.27,
    lower_len: float = 0.25,
) -> list:
    """Stabilize arm Z-depth via 1D Kalman + fixed R15 bone-length constraint (UpperArm + LowerArm = const).

    When low frame rate causes arm keypoint confidence drops, preserves raised-arm 2D profile
    without collapsing into negative Z.
    """
    if not frames:
        return frames

    filters: dict[tuple[int, int], ArmDepthKalman1D] = {}
    prev_t = None

    for i, fr in enumerate(frames):
        t_cur = float(fr.get("t", i * (1.0 / 12.0)))
        dt = (t_cur - prev_t) if (prev_t is not None and not fr.get("cut")) else (1.0 / 12.0)
        if dt <= 0.0:
            dt = 1.0 / 12.0
        prev_t = t_cur

        if fr.get("cut"):
            filters.clear()

        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        actor_ids = fr.get("actor_ids")

        for a_idx, (wlm, l2d) in enumerate(zip(wlms, l2ds)):
            aid = int(actor_ids[a_idx]) if (isinstance(actor_ids, list) and a_idx < len(actor_ids)) else a_idx
            for sh_i, el_i, wr_i in ((11, 13, 15), (12, 14, 16)):
                if wr_i >= len(wlm) or wr_i >= len(l2d):
                    continue
                for parent_i, child_i, seg_len in ((sh_i, el_i, upper_len), (el_i, wr_i, lower_len)):
                    pz = float(wlm[parent_i].get("z", 0.0))
                    cz = float(wlm[child_i].get("z", 0.0))
                    if not (math.isfinite(pz) and math.isfinite(cz)):
                        continue
                    conf = float(l2d[child_i].get("visibility", 0.0))
                    dx = float(wlm[child_i].get("x", 0.0)) - float(wlm[parent_i].get("x", 0.0))
                    dy = float(wlm[child_i].get("y", 0.0)) - float(wlm[parent_i].get("y", 0.0))
                    xy_dist = math.hypot(dx, dy)
                    max_dz = math.sqrt(max(0.0, seg_len * seg_len - min(xy_dist, seg_len) ** 2))

                    raised_2d = float(l2d[child_i].get("y", 1.0)) <= float(l2d[sh_i].get("y", 0.5)) + 0.05
                    meas_z = cz
                    if conf < 0.55:
                        if raised_2d and meas_z - pz > 0.10:
                            meas_z = pz - min(max_dz, 0.08)
                        elif abs(meas_z - pz) > seg_len:
                            sign = -1.0 if meas_z <= pz else 1.0
                            meas_z = pz + sign * max_dz

                        key = (aid, child_i)
                        if key not in filters:
                            filters[key] = ArmDepthKalman1D(meas_z)
                        else:
                            meas_z = filters[key].step(meas_z, dt=dt, confidence=conf)

                        dz_bounded = max(-max_dz - 0.04, min(max_dz + 0.04, meas_z - pz))
                        wlm[child_i]["z"] = round(pz + dz_bounded, 4)
                        l2d[child_i]["z"] = wlm[child_i]["z"]
                    else:
                        key = (aid, child_i)
                        filters[key] = ArmDepthKalman1D(cz)

    return frames
