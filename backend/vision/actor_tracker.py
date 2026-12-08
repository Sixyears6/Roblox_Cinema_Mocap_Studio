"""
Lightweight ByteTrack-inspired Multi-Actor Tracker (Kalman Filter + Hungarian IoU/Motion + CPU HSV Re-ID).
Designed to sit directly after YOLOX in `server.py` so 2-4 actors keep stable `actor_id`
across crossing trajectories, partial occlusions, and hard scene cuts (`lost_gallery` recovery).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from backend.vision.bbox_filter import (
    StaticCornerWatermarkFilter,
    filter_valid_detections,
    is_valid_person_keypoints,
)
from backend.vision.reid_matcher import (
    AppearanceGallery,
    appearance_distance,
    blend_appearance_feature,
    extract_appearance_feature,
)


@dataclass
class TrackedBox:
    actor_id: int
    bbox: list[float]
    score: float
    predicted: bool = False


def linear_sum_assignment_np(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kuhn-Munkres / Hungarian algorithm for rectangular cost matrices (pure NumPy/Python)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(cost)):
        cost = np.where(np.isfinite(cost), cost, 1e12)

    n_rows, n_cols = cost.shape
    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = cost.shape

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    inf = 1e18

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta, j1, c_i0 = inf, 0, cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = c_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    rows = [int(p[j] - 1) for j in range(1, n_cols + 1) if p[j] > 0]
    cols = [int(j - 1) for j in range(1, n_cols + 1) if p[j] > 0]
    row_ind = np.asarray(rows, dtype=np.int64)
    col_ind = np.asarray(cols, dtype=np.int64)
    order = np.argsort(row_ind)
    row_ind, col_ind = row_ind[order], col_ind[order]
    if transposed:
        order_c = np.argsort(col_ind)
        return col_ind[order_c], row_ind[order_c]
    return row_ind, col_ind


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    denom = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def _xyxy_to_cxywh(bbox: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w, h = max(4.0, x2 - x1), max(4.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def _cxywh_to_xyxy(state: Sequence[float]) -> list[float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(4.0, float(state[2])), max(4.0, float(state[3]))
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


class KalmanBoxTrack:
    """8-state Constant-Velocity Kalman Filter for 2D bounding box [cx, cy, w, h, vx, vy, vw, vh]."""

    _F = np.eye(8, dtype=np.float64)
    _F[0, 4] = _F[1, 5] = _F[2, 6] = _F[3, 7] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(
        self,
        actor_id: int,
        bbox: Sequence[float],
        score: float = 0.85,
        appearance: np.ndarray | None = None,
    ):
        self.actor_id = int(actor_id)
        meas = _xyxy_to_cxywh(bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = meas
        s = max(10.0, math.hypot(meas[2], meas[3]))
        self.P = np.diag([(0.05 * s) ** 2] * 2 + [(0.08 * s) ** 2] * 2 + [(0.25 * s) ** 2] * 2 + [(0.05 * s) ** 2] * 2)
        self.score = float(score)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.state = "active"
        self.last_meas = meas.copy()
        self.last_bbox = [float(v) for v in bbox[:4]]
        self.appearance: np.ndarray | None = appearance.copy() if appearance is not None else None

    def predict(self) -> list[float]:
        if self.time_since_update > 0:
            self.x[4] *= 0.98
            self.x[5] *= 0.98
            self.x[6] *= 0.45
            self.x[7] *= 0.45
        s = max(12.0, math.hypot(self.x[2], self.x[3]))
        Q = np.diag([(0.03 * s) ** 2] * 2 + [(0.02 * s) ** 2] * 2 + [(0.04 * s) ** 2] * 2 + [(0.008 * s) ** 2] * 2)
        self.x = self._F @ self.x
        self.x[2], self.x[3] = max(8.0, self.x[2]), max(8.0, self.x[3])
        self.P = self._F @ self.P @ self._F.T + Q
        self.age += 1
        self.time_since_update += 1
        return self.to_xyxy()

    def update(
        self,
        bbox: Sequence[float],
        score: float = 0.85,
        appearance: np.ndarray | None = None,
        appearance_alpha: float = 0.25,
    ) -> None:
        meas = _xyxy_to_cxywh(bbox)
        s = max(12.0, math.hypot(meas[2], meas[3]))
        R = np.diag([(0.04 * s) ** 2] * 2 + [(0.06 * s) ** 2] * 2)
        if self.hits == 1:
            dt = max(1.0, float(self.time_since_update))
            self.x[4:6] = (meas[:2] - self.last_meas[:2]) / dt
            self.x[6:8] = (meas[2:4] - self.last_meas[2:4]) / dt * 0.25

        y = meas - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[2], self.x[3] = max(8.0, self.x[2]), max(8.0, self.x[3])
        self.P = (np.eye(8, dtype=np.float64) - K @ self._H) @ self.P

        self.last_meas = meas.copy()
        self.last_bbox = [float(v) for v in bbox[:4]]
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.state = "active"
        if appearance is not None and appearance_alpha > 0.0:
            self.appearance = blend_appearance_feature(self.appearance, appearance, alpha=appearance_alpha)

    def to_xyxy(self) -> list[float]:
        return _cxywh_to_xyxy(self.x[:4])

    @property
    def center(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])


class MultiActorTracker:
    """ByteTrack-style multi-actor tracker with Kalman prediction + Hungarian association + CPU HSV Re-ID."""

    def __init__(
        self,
        max_actors: int = 4,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        iou_thresh: float = 0.20,
        max_lost_frames: int = 18,
    ):
        self.max_actors = max(1, int(max_actors))
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_lost_frames = max(3, int(max_lost_frames))
        self._tracks: list[KalmanBoxTrack] = []
        self._next_id = 0
        self._frame_count = 0
        self.lost_gallery = AppearanceGallery(max_entries=max(8, self.max_actors * 2))
        self.corner_filter = StaticCornerWatermarkFilter(min_static_frames=10)

    def reset(self, preserve_gallery: bool = False) -> None:
        if preserve_gallery:
            for tr in self._tracks:
                if tr.appearance is not None:
                    self.lost_gallery.register(tr.actor_id, tr.appearance, hits=tr.hits)
            self.lost_gallery.on_cut_advance()
        else:
            self.lost_gallery.clear()
            self._next_id = 0
            self._frame_count = 0
        self._tracks.clear()
        self.corner_filter.reset()

    @property
    def active_tracks(self) -> list[KalmanBoxTrack]:
        return [t for t in self._tracks if t.state == "active"]

    @property
    def lost_tracks(self) -> list[KalmanBoxTrack]:
        return [t for t in self._tracks if t.state == "lost"]

    def get_track_velocities(self) -> dict[int, tuple[float, float]]:
        return {tr.actor_id: tr.velocity for tr in self._tracks if tr.state == "active"}

    def _pair_cost(
        self,
        track: KalmanBoxTrack,
        det_box: Sequence[float],
        det_feat: np.ndarray | None = None,
        is_lost: bool = False,
        crowded: bool = False,
    ) -> float:
        pred_box = track.to_xyxy()
        iou = bbox_iou(pred_box, det_box)
        det_c = _xyxy_to_cxywh(det_box)
        pred_cx, pred_cy = track.center
        diag = max(32.0, math.hypot(track.x[2], track.x[3]), math.hypot(det_c[2], det_c[3]))
        center_dist = math.hypot(det_c[0] - pred_cx, det_c[1] - pred_cy) / diag

        w_ratio = abs(math.log(max(det_c[2], 1.0) / max(track.x[2], 1.0)))
        h_ratio = abs(math.log(max(det_c[3], 1.0) / max(track.x[3], 1.0)))
        size_cost = 0.5 * (w_ratio + h_ratio)

        vel_cost = 0.0
        vx, vy = track.velocity
        speed = math.hypot(vx, vy)
        if track.hits >= 2 and speed > 1.5:
            steps = max(1.0, float(track.time_since_update))
            obs_vx = (det_c[0] - float(track.last_meas[0])) / steps
            obs_vy = (det_c[1] - float(track.last_meas[1])) / steps
            vel_cost = math.hypot(obs_vx - vx, obs_vy - vy) / max(speed * 1.5, 0.25 * diag)

        app_dist = appearance_distance(track.appearance, det_feat)
        strong_app_match = app_dist is not None and app_dist < 0.34

        max_dist = 1.15 + 0.14 * min(track.time_since_update, 10) + (0.55 if (strong_app_match or crowded) else 0.0)
        if iou < 0.01 and center_dist > max_dist:
            return 1e6
        if size_cost > 0.95 and iou < self.iou_thresh:
            return 1e6
        if (not strong_app_match) and (not crowded) and track.hits >= 3 and speed > 3.0 and vel_cost > 1.45 and center_dist > 0.18:
            return 1e6

        reid_term = 0.0
        if app_dist is not None:
            reid_weight = 0.95 if (crowded or is_lost or iou < 0.35) else 0.42
            reid_term = reid_weight * app_dist + (0.65 if (app_dist > 0.55 and (crowded or iou < 0.30)) else 0.0)

        age_bias = 0.015 * min(track.time_since_update, 10) if is_lost else 0.0
        vel_w = 0.08 if (strong_app_match or crowded) else 0.24
        return float(
            0.38 * (1.0 - iou)
            + 0.42 * center_dist
            + 0.14 * size_cost
            + vel_w * vel_cost
            + reid_term
            + age_bias
        )

    def _associate(
        self,
        tracks: list[KalmanBoxTrack],
        dets: list[tuple[list[float], float, np.ndarray | None]],
        max_cost: float = 1.35,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        crowded_t = {
            k
            for i in range(len(tracks))
            for j in range(i + 1, len(tracks))
            if bbox_iou(tracks[i].to_xyxy(), tracks[j].to_xyxy()) > 0.18
            for k in (i, j)
        }
        crowded_d = {
            k
            for i in range(len(dets))
            for j in range(i + 1, len(dets))
            if bbox_iou(dets[i][0], dets[j][0]) > 0.18
            for k in (i, j)
        }

        cost = np.full((len(tracks), len(dets)), 1e6, dtype=np.float64)
        for ti, tr in enumerate(tracks):
            is_lost = tr.state == "lost"
            for di, (dbox, _sc, dfeat) in enumerate(dets):
                cost[ti, di] = self._pair_cost(
                    tr, dbox, det_feat=dfeat, is_lost=is_lost, crowded=(ti in crowded_t or di in crowded_d)
                )

        row_ind, col_ind = linear_sum_assignment_np(cost)
        matches = [(int(r), int(c)) for r, c in zip(row_ind, col_ind) if cost[r, c] <= max_cost]
        matched_t = {r for r, _ in matches}
        matched_d = {c for _, c in matches}
        return (
            matches,
            [i for i in range(len(tracks)) if i not in matched_t],
            [j for j in range(len(dets)) if j not in matched_d],
        )

    def _allocate_actor_id(self, used_ids: set[int] | None = None) -> int:
        blocked = used_ids or set()
        while self._next_id in blocked:
            self._next_id += 1
        aid = self._next_id
        self._next_id += 1
        return aid

    def update(
        self,
        bboxes: Any,
        w: int,
        h: int,
        scores: Any = None,
        is_cut: bool = False,
        already_filtered: bool = False,
        bgr_img: np.ndarray | None = None,
    ) -> list[TrackedBox]:
        has_real_image = bgr_img is not None and isinstance(bgr_img, np.ndarray) and bgr_img.ndim == 3
        if is_cut and self._frame_count > 0:
            self.reset(preserve_gallery=has_real_image)
        self._frame_count += 1

        if already_filtered:
            valid: list[tuple[list[float], float]] = []
            for idx, b in enumerate(bboxes or []):
                if b is None or len(b) < 4:
                    continue
                try:
                    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                    continue
                try:
                    sc = float(scores[idx]) if (scores is not None and idx < len(scores)) else (float(b[4]) if len(b) >= 5 else 0.85)
                except (TypeError, ValueError):
                    sc = 0.85
                valid.append(([x1, y1, x2, y2], max(0.0, min(1.0, 0.85 if not math.isfinite(sc) else sc))))
        else:
            valid = filter_valid_detections(
                bboxes, w, h, max_actors=self.max_actors, scores=scores, corner_filter=self.corner_filter
            )

        det_with_feat = [
            (b, s, extract_appearance_feature(bgr_img, b) if has_real_image else None) for b, s in valid
        ]
        high_dets = [d for d in det_with_feat if d[1] >= self.high_thresh]
        low_dets = [d for d in det_with_feat if self.low_thresh <= d[1] < self.high_thresh]

        for tr in self._tracks:
            tr.predict()

        pool_tracks = list(self._tracks)
        matches_1, unm_t_idx, unm_d_idx = self._associate(pool_tracks, high_dets, max_cost=1.45)

        matched_tracks: list[KalmanBoxTrack] = []
        matched_ids: set[int] = set()
        for ti, di in matches_1:
            tr = pool_tracks[ti]
            dbox, dsc, dfeat = high_dets[di]
            overlapped = any(di != oi and bbox_iou(dbox, high_dets[oi][0]) > 0.28 for oi in range(len(high_dets)))
            tr.update(dbox, dsc, appearance=dfeat, appearance_alpha=0.0 if overlapped else 0.25)
            if tr.appearance is not None:
                self.lost_gallery.register(tr.actor_id, tr.appearance, hits=tr.hits)
            matched_tracks.append(tr)
            matched_ids.add(tr.actor_id)

        rem_active = [pool_tracks[i] for i in unm_t_idx if pool_tracks[i].state == "active"]
        matches_2, _, _ = self._associate(rem_active, low_dets, max_cost=1.18)
        for ti, di in matches_2:
            tr = rem_active[ti]
            dbox, dsc, dfeat = low_dets[di]
            tr.update(dbox, dsc, appearance=dfeat, appearance_alpha=0.10)
            matched_tracks.append(tr)
            matched_ids.add(tr.actor_id)

        surviving: list[KalmanBoxTrack] = []
        for tr in self._tracks:
            if tr.actor_id in matched_ids:
                surviving.append(tr)
            else:
                tr.state = "lost"
                if tr.appearance is not None:
                    self.lost_gallery.register(tr.actor_id, tr.appearance, hits=tr.hits)
                if tr.time_since_update <= self.max_lost_frames:
                    surviving.append(tr)
        self._tracks = surviving

        active_or_surviving_ids = {t.actor_id for t in self._tracks} | matched_ids
        unm_candidates = [
            high_dets[di]
            for di in unm_d_idx
            if not any(bbox_iou(mt.last_bbox, high_dets[di][0]) > 0.65 for mt in matched_tracks)
        ]
        gallery_matches = self.lost_gallery.match_detections(
            [c[2] for c in unm_candidates], forbidden_ids=active_or_surviving_ids
        )

        for local_idx, (dbox, dsc, dfeat) in enumerate(unm_candidates):
            rec_id = gallery_matches.get(local_idx)
            if rec_id is not None and rec_id not in active_or_surviving_ids:
                aid = rec_id
                self._next_id = max(self._next_id, aid + 1)
            else:
                aid = self._allocate_actor_id(used_ids=active_or_surviving_ids)
            active_or_surviving_ids.add(aid)
            new_tr = KalmanBoxTrack(aid, dbox, dsc, appearance=dfeat)
            if dfeat is not None:
                self.lost_gallery.register(aid, dfeat, hits=1)
            self._tracks.append(new_tr)
            matched_tracks.append(new_tr)
            matched_ids.add(aid)

        matched_tracks.sort(key=lambda t: t.actor_id)
        if len(matched_tracks) > self.max_actors:
            matched_tracks = sorted(
                matched_tracks,
                key=lambda t: (t.hits, (t.last_bbox[2] - t.last_bbox[0]) * (t.last_bbox[3] - t.last_bbox[1])),
                reverse=True,
            )[: self.max_actors]
            matched_tracks.sort(key=lambda t: t.actor_id)

        return [
            TrackedBox(actor_id=tr.actor_id, bbox=list(tr.last_bbox), score=float(tr.score), predicted=False)
            for tr in matched_tracks
        ]


def detect_with_scores(det_model: Any, bgr_img: np.ndarray, low_thresh: float = 0.15) -> tuple[Any, Any]:
    """Run detector and preserve confidence scores for ByteTrack Stage 2 low-confidence association."""
    if hasattr(det_model, "preprocess") and hasattr(det_model, "inference") and hasattr(det_model, "postprocess"):
        try:
            prep_img, ratio = det_model.preprocess(bgr_img)
            outputs = det_model.inference(prep_img)[0]
            if isinstance(outputs, np.ndarray) and outputs.ndim >= 3 and outputs.shape[-1] == 5:
                boxes = outputs[0, :, :4].astype(np.float64, copy=True) / max(1e-6, float(ratio))
                scores = outputs[0, :, 4].astype(np.float64, copy=True)
                mask = np.isfinite(scores) & (scores >= float(low_thresh))
                return boxes[mask], scores[mask]
            raw = det_model.postprocess(outputs, ratio)
            return (raw[0], None) if isinstance(raw, tuple) and len(raw) >= 1 else (raw, None)
        except Exception:
            pass

    raw = det_model(bgr_img)
    if isinstance(raw, tuple) and len(raw) == 2:
        boxes, maybe_scores = raw
        try:
            s_arr = np.asarray(maybe_scores, dtype=np.float64)
            if s_arr.ndim == 1 and len(s_arr) == len(boxes) and np.all((s_arr >= 0.0) & (s_arr <= 1.0)):
                return boxes, s_arr
        except Exception:
            pass
        return boxes, None
    return raw, None
