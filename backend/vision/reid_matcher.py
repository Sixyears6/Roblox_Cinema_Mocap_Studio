"""
CPU-Only Appearance Re-ID Matcher & Cross-Cut Gallery (0 MB VRAM).

Provides:
1. Upper/Lower-body OpenCV HSV + Value color histogram descriptors extracted inside core torso/leg ROIs
   (cropping out outer background margins so crossing backgrounds don't pollute clothing color).
2. Bhattacharyya / Cosine distance matching to prevent ID swaps during crossing & combat, and
   `AppearanceGallery` (`lost_gallery`) to preserve `actor_id` across hard scene cuts when an actor's
   distinctive outfit reappears.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from backend.vision.bbox_filter import (
    StaticCornerWatermarkFilter,
    expand_crop_bboxes_with_padding,
    filter_valid_bboxes,
    filter_valid_detections,
    is_valid_person_keypoints,
    predict_fast_track_bboxes,
)

__all__ = [
    "AppearanceGallery",
    "GalleryEntry",
    "StaticCornerWatermarkFilter",
    "appearance_distance",
    "blend_appearance_feature",
    "expand_crop_bboxes_with_padding",
    "extract_appearance_feature",
    "filter_valid_bboxes",
    "filter_valid_detections",
    "is_valid_person_keypoints",
    "predict_fast_track_bboxes",
]


def extract_appearance_feature(
    bgr_img: np.ndarray | None,
    bbox: Sequence[float],
) -> np.ndarray | None:
    """
    Extract a compact L1-normalized upper+lower body HSV histogram on CPU (0 MB VRAM).
    Returns `None` if `bgr_img` is unavailable or the crop is uniform/degenerate.
    """
    if bgr_img is None or not isinstance(bgr_img, np.ndarray) or bgr_img.ndim != 3:
        return None
    ih, iw = bgr_img.shape[:2]
    if ih < 8 or iw < 8 or len(bbox) < 4:
        return None

    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    bw, bh = x2 - x1, y2 - y1
    if bw < 6.0 or bh < 8.0:
        return None

    # Focus on inner 64% width and 12%..90% height to minimize background bleed
    cx1 = max(0, min(iw - 1, int(round(x1 + 0.18 * bw))))
    cx2 = max(cx1 + 1, min(iw, int(round(x2 - 0.18 * bw))))
    cy1 = max(0, min(ih - 1, int(round(y1 + 0.12 * bh))))
    cy2 = max(cy1 + 2, min(ih, int(round(y2 - 0.10 * bh))))

    roi = bgr_img[cy1:cy2, cx1:cx2]
    rh, rw = roi.shape[:2]
    if rh < 4 or rw < 3:
        return None

    # Skip blank synthetic test images (e.g. np.zeros) where every pixel is identical
    if float(np.std(roi)) < 2.0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mid = max(2, rh // 2)
    upper = hsv[:mid, :]
    lower = hsv[mid:, :] if (rh - mid) >= 2 else upper

    def _zone_vec(patch: np.ndarray) -> np.ndarray:
        sat_mask = cv2.inRange(patch, (0, 28, 24), (180, 255, 255))
        h_hs = cv2.calcHist([patch], [0, 1], sat_mask, [12, 4], [0, 180, 28, 256]).flatten()
        achrom_mask = cv2.bitwise_not(sat_mask)
        h_v = cv2.calcHist([patch], [2], achrom_mask, [6], [0, 256]).flatten()
        vec = np.concatenate([h_hs, h_v]).astype(np.float32)
        s = float(np.sum(vec))
        if s > 1e-6:
            vec /= s
        return vec

    feat = np.concatenate([_zone_vec(upper), _zone_vec(lower)])
    total = float(np.sum(feat))
    if total <= 1e-6:
        return None
    feat /= total
    return feat


def appearance_distance(feat_a: np.ndarray | None, feat_b: np.ndarray | None) -> float | None:
    """
    Combined Bhattacharyya + Cosine histogram distance in [0.0, 1.0].
    0.0 = identical clothing colors, ~0.7-1.0 = completely distinct outfits.
    """
    if feat_a is None or feat_b is None:
        return None
    if feat_a.shape != feat_b.shape or feat_a.size == 0:
        return None

    bc = float(np.sum(np.sqrt(np.maximum(feat_a, 0.0) * np.maximum(feat_b, 0.0))))
    bhatt = math.sqrt(max(0.0, 1.0 - min(1.0, bc)))

    na = float(np.linalg.norm(feat_a))
    nb = float(np.linalg.norm(feat_b))
    cos_d = 1.0 - (float(np.dot(feat_a, feat_b)) / max(1e-6, na * nb)) if (na > 1e-6 and nb > 1e-6) else 1.0
    return float(max(0.0, min(1.0, 0.65 * bhatt + 0.35 * max(0.0, cos_d))))


def blend_appearance_feature(
    old_feat: np.ndarray | None,
    new_feat: np.ndarray | None,
    alpha: float = 0.25,
) -> np.ndarray | None:
    if new_feat is None:
        return old_feat
    if old_feat is None or old_feat.shape != new_feat.shape:
        return new_feat.copy()
    w = max(0.05, min(0.95, float(alpha)))
    mixed = (1.0 - w) * old_feat + w * new_feat
    s = float(np.sum(mixed))
    if s > 1e-6:
        mixed /= s
    return mixed


@dataclass
class GalleryEntry:
    actor_id: int
    feature: np.ndarray
    hits: int = 1
    last_cut_age: int = 0


class AppearanceGallery:
    """
    Short-term `lost_gallery` storing known actor clothing histograms across hard cuts.
    """

    def __init__(self, max_entries: int = 8, max_cuts_ttl: int = 6, match_thresh: float = 0.34):
        self.max_entries = max(2, int(max_entries))
        self.max_cuts_ttl = max(1, int(max_cuts_ttl))
        self.match_thresh = float(match_thresh)
        self._entries: dict[int, GalleryEntry] = {}

    def clear(self) -> None:
        self._entries.clear()

    def on_cut_advance(self) -> None:
        expired = []
        for aid, ent in self._entries.items():
            ent.last_cut_age += 1
            if ent.last_cut_age > self.max_cuts_ttl:
                expired.append(aid)
        for aid in expired:
            self._entries.pop(aid, None)

    def register(self, actor_id: int, feature: np.ndarray | None, hits: int = 1) -> None:
        if feature is None:
            return
        ent = self._entries.get(int(actor_id))
        if ent is not None:
            ent.feature = blend_appearance_feature(ent.feature, feature, alpha=0.30)
            ent.hits = max(ent.hits, int(hits))
            ent.last_cut_age = 0
        else:
            if len(self._entries) >= self.max_entries:
                oldest = max(self._entries.values(), key=lambda e: (e.last_cut_age, -e.hits))
                self._entries.pop(oldest.actor_id, None)
            self._entries[int(actor_id)] = GalleryEntry(
                actor_id=int(actor_id),
                feature=feature.copy(),
                hits=int(hits),
                last_cut_age=0,
            )

    def match_detections(
        self,
        det_features: Sequence[np.ndarray | None],
        forbidden_ids: set[int] | None = None,
    ) -> dict[int, int]:
        if not self._entries or not det_features:
            return {}
        blocked = forbidden_ids or set()
        candidates = [e for e in self._entries.values() if e.actor_id not in blocked]
        if not candidates:
            return {}

        pairs: list[tuple[float, int, int]] = []
        for di, dfeat in enumerate(det_features):
            if dfeat is None:
                continue
            for ent in candidates:
                d = appearance_distance(ent.feature, dfeat)
                if d is not None and d <= self.match_thresh:
                    pairs.append((d, di, ent.actor_id))

        pairs.sort(key=lambda x: x[0])
        assigned_dets: set[int] = set()
        assigned_ids: set[int] = set()
        out: dict[int, int] = {}
        for _dist, di, aid in pairs:
            if di in assigned_dets or aid in assigned_ids:
                continue
            out[di] = aid
            assigned_dets.add(di)
            assigned_ids.add(aid)
        return out
