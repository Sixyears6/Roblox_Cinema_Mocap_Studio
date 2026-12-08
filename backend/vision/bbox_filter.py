"""
Smart BBox & Person Keypoint Filter Module (CPU-only, 0 MB VRAM).

Preserves:
- Distant actors in wide shots (down to >= 6.0% frame height & >= 0.12% frame area).
- Leg-only / waist-down / back-facing shots (>= 3 lower-body keypoints OR >= 3 upper-body
  keypoints OR >= 4 full-body keypoints).
- Real actors moving in upper frame corners, while suppressing static upper-corner
  watermarks/logos ONLY after staying motionless across `min_static_frames` (default 10) frames.
- Padded high-res (1280px) person crops and Kalman-velocity shifted `fast_track` bboxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class _CornerCandidate:
    cx: float
    cy: float
    w: float
    h: float
    static_streak: int = 1
    missed: int = 0


class StaticCornerWatermarkFilter:
    """
    Smart upper-corner watermark/logo filter:
    - Immediately drops tiny square-ish icon/avatar stamps in extreme top corners (height < 11.5% H, area < 1.5%).
    - For person-proportioned small boxes in upper corners (area < 4.5%, cy < 0.20), keeps real actors
      that move, and ONLY suppresses a box once it stays nearly motionless (< 0.6% shift)
      across `min_static_frames` (default 10) consecutive frames.
    """

    def __init__(self, min_static_frames: int = 10, max_jitter_norm: float = 0.006):
        self.min_static_frames = max(3, int(min_static_frames))
        self.max_jitter_norm = float(max_jitter_norm)
        self._candidates: list[_CornerCandidate] = []

    def reset(self) -> None:
        self._candidates.clear()

    @staticmethod
    def is_upper_corner_zone(cx_norm: float, cy_norm: float, area_ratio: float) -> bool:
        return area_ratio < 0.045 and cy_norm < 0.20 and (cx_norm > 0.78 or cx_norm < 0.22)

    def should_reject_corner_box(
        self,
        bbox: Sequence[float],
        w: int,
        h: int,
        stateful: bool = True,
    ) -> bool:
        if w <= 0 or h <= 0 or len(bbox) < 4:
            return True
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area_ratio = (bw * bh) / float(w * h)
        bh_ratio = bh / float(h)
        aspect = bh / max(1e-6, bw)
        cx = 0.5 * (x1 + x2) / float(w)
        cy = 0.5 * (y1 + y2) / float(h)

        if not self.is_upper_corner_zone(cx, cy, area_ratio):
            return False
        if bh_ratio < 0.115 and aspect < 1.35 and area_ratio < 0.015:
            return True
        if not stateful:
            return False

        best: _CornerCandidate | None = None
        best_d = 1e9
        for cand in self._candidates:
            d = math.hypot(cx - cand.cx, cy - cand.cy)
            if d < best_d:
                best_d = d
                best = cand

        if best is not None and best_d <= self.max_jitter_norm:
            best.cx = 0.8 * best.cx + 0.2 * cx
            best.cy = 0.8 * best.cy + 0.2 * cy
            best.w = 0.8 * best.w + 0.2 * (bw / float(w))
            best.h = 0.8 * best.h + 0.2 * bh_ratio
            best.static_streak += 1
            best.missed = 0
            return best.static_streak >= self.min_static_frames

        if best is not None and best_d <= self.max_jitter_norm * 5.0:
            best.cx, best.cy = cx, cy
            best.static_streak = 1
            best.missed = 0
            return False

        self._candidates.append(_CornerCandidate(cx=cx, cy=cy, w=bw / float(w), h=bh_ratio))
        if len(self._candidates) > 12:
            self._candidates = self._candidates[-12:]
        return False

    def step_cleanup(self) -> None:
        kept: list[_CornerCandidate] = []
        for c in self._candidates:
            c.missed += 1
            if c.missed <= 6:
                kept.append(c)
        self._candidates = kept


def filter_valid_detections(
    bboxes: Any,
    w: int,
    h: int,
    max_actors: int = 4,
    scores: Any = None,
    corner_filter: StaticCornerWatermarkFilter | None = None,
) -> list[tuple[list[float], float]]:
    """
    Wide-shot aware person box filter:
    - Preserves distant actors down to >= 6.0% frame height & >= 0.12% area.
    - Rejects upper-corner boxes ONLY if tiny icon badges or static across >= 10 frames.
    """
    if bboxes is None or len(bboxes) == 0 or w <= 0 or h <= 0:
        return []
    frame_area = float(max(1, w * h))
    wm_filter = corner_filter or StaticCornerWatermarkFilter()
    use_stateful_wm = corner_filter is not None

    scored: list[tuple[float, list[float], float]] = []
    for idx, b in enumerate(bboxes):
        if b is None or len(b) < 4:
            continue
        try:
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if bw < 4.0 or bh < 6.0:
            continue

        sc = float(scores[idx]) if (scores is not None and idx < len(scores)) else (float(b[4]) if len(b) >= 5 else 0.85)
        sc = max(0.0, min(1.0, 0.85 if not math.isfinite(sc) else sc))
        area_ratio, bh_ratio = (bw * bh) / frame_area, bh / float(h)

        if bh_ratio < 0.060 or area_ratio < 0.0012:
            continue
        if (bh_ratio < 0.11 or area_ratio < 0.008) and sc < 0.32:
            continue
        if wm_filter.should_reject_corner_box([x1, y1, x2, y2], w, h, stateful=use_stateful_wm):
            continue
        scored.append((area_ratio, [x1, y1, x2, y2], sc))

    if use_stateful_wm:
        wm_filter.step_cleanup()
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(box, sc) for _, box, sc in scored[: max(int(max_actors) * 2, 8)]]


def filter_valid_bboxes(
    bboxes: Any,
    w: int,
    h: int,
    max_actors: int = 4,
    corner_filter: StaticCornerWatermarkFilter | None = None,
) -> list[list[float]]:
    """Drop tiny static corner watermarks, nested ghost boxes (IoA > 0.70), and sort by prominent size."""
    valid = filter_valid_detections(bboxes, w, h, max_actors=max_actors * 2, corner_filter=corner_filter)
    kept: list[list[float]] = []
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


def is_valid_person_keypoints(
    scores_row: np.ndarray,
    conf_thresh: float = 0.34,
    min_top6: float = 0.36,
) -> tuple[bool, float]:
    """
    Validate COCO-17 body keypoints without dropping leg-only or back-facing shots:
    accepts >= 3 upper-body keypoints (0..10), >= 3 lower-body keypoints (11..16), or >= 4 total (0..16).
    """
    body = np.asarray(scores_row[:17], dtype=np.float32)
    if body.size == 0 or not np.any(np.isfinite(body)):
        return False, 0.0
    body = np.where(np.isfinite(body), body, 0.0)
    top_mean = float(np.mean(np.sort(body)[-min(6, body.size) :]))
    top4_mean = float(np.mean(np.sort(body)[-min(4, body.size) :]))
    vis_n = int(np.sum(body >= conf_thresh))
    upper_vis = int(np.sum(body[:11] >= conf_thresh))
    lower_vis = int(np.sum(body[11:17] >= conf_thresh))
    has_valid_group = (upper_vis >= 3) or (lower_vis >= 3) or (vis_n >= 4)
    score_ok = (top_mean >= min_top6) or (lower_vis >= 3 and top4_mean >= min_top6)
    return bool(has_valid_group and score_ok), top_mean


def expand_crop_bboxes_with_padding(
    bboxes: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    pad_x_ratio: float = 0.08,
    pad_y_ratio: float = 0.06,
) -> list[list[float]]:
    """Expand person bboxes slightly on 1280px input frames so distal hands/feet stay inside RTMW3D crops."""
    fw, fh = float(max(1, img_w)), float(max(1, img_h))
    out: list[list[float]] = []
    for b in bboxes or []:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        px = max(4.0, (x2 - x1) * pad_x_ratio)
        py = max(4.0, (y2 - y1) * pad_y_ratio)
        out.append([max(0.0, x1 - px), max(0.0, y1 - py), min(fw, x2 + px), min(fh, y2 + py)])
    return out


def predict_fast_track_bboxes(
    prev_boxes: Sequence[Sequence[float]],
    velocities: dict[int, tuple[float, float]] | None,
    actor_ids: Sequence[int] | None,
    img_w: int,
    img_h: int,
    base_pad_ratio: float = 0.10,
    max_vel_pad_ratio: float = 0.38,
) -> list[list[float]]:
    """Shift odd-frame `fast_track` cached bboxes by Kalman velocity and add directional limb padding."""
    out: list[list[float]] = []
    vel_map = velocities or {}
    ids = list(actor_ids) if actor_ids is not None else []
    fw, fh = float(max(1, img_w)), float(max(1, img_h))

    for idx, box in enumerate(prev_boxes or []):
        if box is None or len(box) < 4:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        aid = ids[idx] if idx < len(ids) else idx
        vx, vy = vel_map.get(aid, (0.0, 0.0))
        if not (math.isfinite(vx) and math.isfinite(vy)):
            vx, vy = 0.0, 0.0

        sx1, sy1, sx2, sy2 = x1 + vx, y1 + vy, x2 + vx, y2 + vy
        speed_ratio_x = min(1.0, abs(vx) / max(24.0, 0.25 * bw))
        speed_ratio_y = min(1.0, abs(vy) / max(24.0, 0.25 * bh))
        pad_x_base = bw * (base_pad_ratio + (max_vel_pad_ratio - base_pad_ratio) * 0.5 * speed_ratio_x)
        pad_y_base = bh * (base_pad_ratio + (max_vel_pad_ratio - base_pad_ratio) * 0.5 * speed_ratio_y)

        extra_left = abs(vx) * 0.65 if vx < 0 else abs(vx) * 0.15
        extra_right = abs(vx) * 0.65 if vx > 0 else abs(vx) * 0.15
        extra_top = abs(vy) * 0.65 if vy < 0 else abs(vy) * 0.15
        extra_bot = abs(vy) * 0.65 if vy > 0 else abs(vy) * 0.15

        nx1 = max(0.0, sx1 - pad_x_base - extra_left)
        ny1 = max(0.0, sy1 - pad_y_base - extra_top)
        nx2 = min(fw, sx2 + pad_x_base + extra_right)
        ny2 = min(fh, sy2 + pad_y_base + extra_bot)
        if nx2 > nx1 + 4.0 and ny2 > ny1 + 4.0:
            out.append([nx1, ny1, nx2, ny2])
        else:
            out.append([max(0.0, x1), max(0.0, y1), min(fw, x2), min(fh, y2)])
    return out
