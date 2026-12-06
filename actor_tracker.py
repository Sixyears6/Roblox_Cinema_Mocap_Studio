"""
Lightweight ByteTrack-inspired Multi-Actor Tracker (Kalman Filter + Hungarian IoU/Motion).

Pure NumPy + Python stdlib (zero heavy dependencies).
Designed to sit directly after YOLOX in `server.py` so 2-4 actors keep stable `actor_id`
across crossing trajectories, partial low-confidence occlusions, and multi-frame full occlusions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class TrackedBox:
    actor_id: int
    bbox: list[float]  # [x1, y1, x2, y2]
    score: float
    predicted: bool = False


def linear_sum_assignment_np(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Kuhn-Munkres / Hungarian algorithm for rectangular cost matrices (pure NumPy/Python).
    Returns (row_indices, col_indices) minimizing total assignment cost.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(cost)):
        cost = np.where(np.isfinite(cost), cost, 1e12)

    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    # Shortest augmenting path algorithm (1-indexed potentials u, v, matching p, predecessor way)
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
        row_cost = cost[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = inf
            j1 = 0
            c_i0 = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = c_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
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

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    k = 0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[k] = p[j] - 1
            col_ind[k] = j - 1
            k += 1

    order = np.argsort(row_ind[:k])
    row_ind = row_ind[:k][order]
    col_ind = col_ind[:k][order]
    if transposed:
        order_c = np.argsort(col_ind)
        return col_ind[order_c], row_ind[order_c]
    return row_ind, col_ind


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


def _xyxy_to_cxywh(bbox: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def _cxywh_to_xyxy(state: Sequence[float]) -> list[float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


def filter_valid_detections(
    bboxes: Any,
    w: int,
    h: int,
    max_actors: int = 4,
    scores: Any = None,
) -> list[tuple[list[float], float]]:
    """
    Drop tiny corner channel watermarks/avatars and return valid `(bbox, score)` pairs.
    Accepts `[x1, y1, x2, y2]` or `[x1, y1, x2, y2, score]` rows, plus optional `scores` array.
    """
    if bboxes is None or len(bboxes) == 0 or w <= 0 or h <= 0:
        return []
    frame_area = float(max(1, w * h))
    scored: list[tuple[float, list[float], float]] = []
    for idx, b in enumerate(bboxes):
        if b is None or len(b) < 4:
            continue
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area_ratio = (bw * bh) / frame_area
        if area_ratio < 0.018 or bh < 0.14 * h:
            continue
        cx, cy = (x1 + x2) * 0.5 / w, (y1 + y2) * 0.5 / h
        if area_ratio < 0.045 and cy < 0.20 and (cx > 0.78 or cx < 0.22):
            continue
        if scores is not None and idx < len(scores):
            sc = float(scores[idx])
        elif len(b) >= 5:
            sc = float(b[4])
        else:
            sc = 0.85
        if not math.isfinite(sc):
            sc = 0.85
        scored.append((area_ratio, [x1, y1, x2, y2], max(0.0, min(1.0, sc))))

    # Keep up to max(max_actors * 2, 8) detections before tracking so occluded/smaller actors
    # entering the frame aren't prematurely clipped before association.
    scored.sort(key=lambda item: item[0], reverse=True)
    keep_n = max(int(max_actors) * 2, 8)
    return [(box, sc) for _, box, sc in scored[:keep_n]]


class KalmanBoxTrack:
    """8-state Constant-Velocity Kalman Filter for 2D bounding box [cx, cy, w, h, vx, vy, vw, vh]."""

    _F = np.array(
        [
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(self, actor_id: int, bbox: Sequence[float], score: float = 0.85):
        self.actor_id = int(actor_id)
        meas = _xyxy_to_cxywh(bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = meas

        # Initial covariance: moderate uncertainty in pos/size, high uncertainty in initial velocity
        scale = max(10.0, math.hypot(meas[2], meas[3]))
        self.P = np.diag(
            [
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.08 * scale) ** 2,
                (0.08 * scale) ** 2,
                (0.25 * scale) ** 2,
                (0.25 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
            ]
        )
        self.score = float(score)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.state = "active"
        self.last_meas = meas.copy()
        self.last_bbox = [float(v) for v in bbox[:4]]

    def predict(self) -> list[float]:
        # When track is coasting through occlusion, dampen size velocity strongly
        # while keeping center velocity almost intact for accurate crossing re-ID.
        if self.time_since_update > 0:
            self.x[4] *= 0.98
            self.x[5] *= 0.98
            self.x[6] *= 0.45
            self.x[7] *= 0.45

        scale = max(12.0, math.hypot(self.x[2], self.x[3]))
        q_pos = (0.03 * scale) ** 2
        q_size = (0.02 * scale) ** 2
        q_vel = (0.04 * scale) ** 2
        q_svel = (0.008 * scale) ** 2
        Q = np.diag([q_pos, q_pos, q_size, q_size, q_vel, q_vel, q_svel, q_svel])

        self.x = self._F @ self.x
        self.x[2] = max(8.0, self.x[2])
        self.x[3] = max(8.0, self.x[3])
        self.P = self._F @ self.P @ self._F.T + Q
        self.age += 1
        self.time_since_update += 1
        return self.to_xyxy()

    def update(self, bbox: Sequence[float], score: float = 0.85) -> None:
        meas = _xyxy_to_cxywh(bbox)
        scale = max(12.0, math.hypot(meas[2], meas[3]))
        r_pos = (0.04 * scale) ** 2
        r_size = (0.06 * scale) ** 2
        R = np.diag([r_pos, r_pos, r_size, r_size])

        # Bootstrap velocity cleanly on second observation (or after short gap)
        if self.hits == 1:
            dt = max(1.0, float(self.time_since_update))
            self.x[4] = (meas[0] - self.last_meas[0]) / dt
            self.x[5] = (meas[1] - self.last_meas[1]) / dt
            self.x[6] = (meas[2] - self.last_meas[2]) / dt * 0.25
            self.x[7] = (meas[3] - self.last_meas[3]) / dt * 0.25

        y = meas - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[2] = max(8.0, self.x[2])
        self.x[3] = max(8.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self._H) @ self.P

        self.last_meas = meas.copy()
        self.last_bbox = [float(v) for v in bbox[:4]]
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.state = "active"

    def to_xyxy(self) -> list[float]:
        return _cxywh_to_xyxy(self.x[:4])

    @property
    def center(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])


class MultiActorTracker:
    """
    ByteTrack-style multi-actor tracker with Kalman prediction + Hungarian association.

    Key properties:
    - Keeps stable `actor_id` when 2-4 actors cross paths or get occluded for multiple frames.
    - Stage 1 matches high-confidence detections jointly against active and recently lost tracks
      using IoU + predicted center distance + velocity-direction consistency (resolving exact
      crossing-frame ambiguity cleanly).
    - Stage 2 (ByteTrack) matches remaining unmatched active tracks against low-confidence
      detections so partially occluded actors stay locked.
    - Supports `reset()` on hard scene cuts (`is_cut=True`).
    """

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

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0
        self._frame_count = 0

    @property
    def active_tracks(self) -> list[KalmanBoxTrack]:
        return [t for t in self._tracks if t.state == "active"]

    @property
    def lost_tracks(self) -> list[KalmanBoxTrack]:
        return [t for t in self._tracks if t.state == "lost"]

    def _pair_cost(
        self,
        track: KalmanBoxTrack,
        det_box: Sequence[float],
        is_lost: bool = False,
    ) -> float:
        pred_box = track.to_xyxy()
        iou = bbox_iou(pred_box, det_box)

        det_c = _xyxy_to_cxywh(det_box)
        pred_cx, pred_cy = track.center
        diag = max(32.0, math.hypot(track.x[2], track.x[3]), math.hypot(det_c[2], det_c[3]))
        center_dist = math.hypot(det_c[0] - pred_cx, det_c[1] - pred_cy) / diag

        # Scale/aspect consistency
        w_ratio = abs(math.log(max(det_c[2], 1.0) / max(track.x[2], 1.0)))
        h_ratio = abs(math.log(max(det_c[3], 1.0) / max(track.x[3], 1.0)))
        size_cost = 0.5 * (w_ratio + h_ratio)

        # Velocity consistency: strongly penalizes assigning a moving track to an actor moving opposite
        vel_cost = 0.0
        vx, vy = track.velocity
        speed = math.hypot(vx, vy)
        if track.hits >= 2 and speed > 1.5:
            steps = max(1.0, float(track.time_since_update))
            obs_vx = (det_c[0] - float(track.last_meas[0])) / steps
            obs_vy = (det_c[1] - float(track.last_meas[1])) / steps
            vel_diff = math.hypot(obs_vx - vx, obs_vy - vy)
            vel_cost = vel_diff / max(speed * 1.5, 0.25 * diag)

        # Dynamic distance gate relaxes slightly for lost tracks coasting through occlusion
        max_dist = 1.15 + 0.14 * min(track.time_since_update, 10)
        if iou < 0.01 and center_dist > max_dist:
            return 1e6
        if size_cost > 0.95 and iou < self.iou_thresh:
            return 1e6
        # Reject stark velocity reversals when a track has clear momentum and misses its prediction
        if track.hits >= 3 and speed > 3.0 and vel_cost > 1.45 and center_dist > 0.18:
            return 1e6

        age_bias = 0.015 * min(track.time_since_update, 10) if is_lost else 0.0
        return float(
            0.40 * (1.0 - iou)
            + 0.45 * center_dist
            + 0.15 * size_cost
            + 0.25 * vel_cost
            + age_bias
        )

    def _associate(
        self,
        tracks: list[KalmanBoxTrack],
        dets: list[tuple[list[float], float]],
        max_cost: float = 1.25,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        cost = np.full((len(tracks), len(dets)), 1e6, dtype=np.float64)
        for ti, tr in enumerate(tracks):
            is_lost = tr.state == "lost"
            for di, (dbox, _sc) in enumerate(dets):
                cost[ti, di] = self._pair_cost(tr, dbox, is_lost=is_lost)

        row_ind, col_ind = linear_sum_assignment_np(cost)
        matches: list[tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= max_cost:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def _allocate_actor_id(self) -> int:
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
    ) -> list[TrackedBox]:
        """
        Advance tracker by one frame and return matched `TrackedBox` items sorted by `actor_id`.
        """
        if is_cut and self._frame_count > 0:
            self.reset()
        self._frame_count += 1

        if already_filtered:
            valid = []
            for idx, b in enumerate(bboxes or []):
                if b is None or len(b) < 4:
                    continue
                try:
                    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                    continue
                if x2 <= x1 or y2 <= y1:
                    continue
                try:
                    sc = float(scores[idx]) if (scores is not None and idx < len(scores)) else (float(b[4]) if len(b) >= 5 else 0.85)
                except (TypeError, ValueError):
                    sc = 0.85
                if not math.isfinite(sc):
                    sc = 0.85
                valid.append(([x1, y1, x2, y2], max(0.0, min(1.0, sc))))
        else:
            valid = filter_valid_detections(bboxes, w, h, max_actors=self.max_actors, scores=scores)

        high_dets = [(b, s) for b, s in valid if s >= self.high_thresh]
        low_dets = [(b, s) for b, s in valid if self.low_thresh <= s < self.high_thresh]

        # Predict all live (active + lost) tracks forward one step
        for tr in self._tracks:
            tr.predict()

        # Stage 1: Joint Hungarian match of active + recently lost tracks against high-conf detections
        pool_tracks = list(self._tracks)
        matches_1, unm_t_idx, unm_d_idx = self._associate(pool_tracks, high_dets, max_cost=1.35)

        matched_tracks: list[KalmanBoxTrack] = []
        matched_ids: set[int] = set()
        for ti, di in matches_1:
            tr = pool_tracks[ti]
            dbox, dsc = high_dets[di]
            tr.update(dbox, dsc)
            matched_tracks.append(tr)
            matched_ids.add(tr.actor_id)

        # Stage 2 (ByteTrack): Match remaining unmatched ACTIVE tracks against low-conf detections
        rem_active = [pool_tracks[i] for i in unm_t_idx if pool_tracks[i].state == "active"]
        matches_2, _unm_t2, _unm_d2 = self._associate(rem_active, low_dets, max_cost=1.10)
        for ti, di in matches_2:
            tr = rem_active[ti]
            dbox, dsc = low_dets[di]
            tr.update(dbox, dsc)
            matched_tracks.append(tr)
            matched_ids.add(tr.actor_id)

        # Transition unmatched tracks to lost and prune expired lost tracks
        surviving: list[KalmanBoxTrack] = []
        for tr in self._tracks:
            if tr.actor_id in matched_ids:
                surviving.append(tr)
            else:
                tr.state = "lost"
                if tr.time_since_update <= self.max_lost_frames:
                    surviving.append(tr)
        self._tracks = surviving

        # Initialize new tracks for remaining unmatched high-confidence detections
        for di in unm_d_idx:
            dbox, dsc = high_dets[di]
            # Avoid duplicating an existing matched box with high IoU
            if any(bbox_iou(mt.last_bbox, dbox) > 0.65 for mt in matched_tracks):
                continue
            new_tr = KalmanBoxTrack(self._allocate_actor_id(), dbox, dsc)
            self._tracks.append(new_tr)
            matched_tracks.append(new_tr)
            matched_ids.add(new_tr.actor_id)

        # Sort matched outputs deterministically by stable actor_id, cap to max_actors
        matched_tracks.sort(key=lambda t: t.actor_id)
        if len(matched_tracks) > self.max_actors:
            # Prefer tracks with highest hit count / prominence while preserving actor_id order
            by_prominence = sorted(
                matched_tracks,
                key=lambda t: (t.hits, (t.last_bbox[2] - t.last_bbox[0]) * (t.last_bbox[3] - t.last_bbox[1])),
                reverse=True,
            )[: self.max_actors]
            by_prominence.sort(key=lambda t: t.actor_id)
            matched_tracks = by_prominence

        return [
            TrackedBox(
                actor_id=tr.actor_id,
                bbox=list(tr.last_bbox),
                score=float(tr.score),
                predicted=False,
            )
            for tr in matched_tracks
        ]


def detect_with_scores(
    det_model: Any,
    bgr_img: np.ndarray,
    low_thresh: float = 0.15,
) -> tuple[Any, Any]:
    """
    Run detector and preserve confidence scores when available so ByteTrack Stage 2
    can associate low-confidence partially occluded actors.
    Transparently supports both:
    - rtmlib YOLOX ONNX models with built-in NMS (outputs.shape[-1] == 5)
    - Standard callable/mock det_model(img) returning (N,4), (N,5), or (boxes, scores)
    """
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
            if isinstance(raw, tuple) and len(raw) >= 1:
                return raw[0], None
            return raw, None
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
