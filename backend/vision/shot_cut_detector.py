"""
Robust Shot-Cut Detector for Anime, Action & Cinema Video (CPU-only, 0 MB VRAM).

Prevents false hard-cut triggers caused by:
- Single-frame anime impact flashes / lightning strobes / camera flashes.
- Fast camera pans or motion blur where structural edges shift smoothly without a scene change.

Combines HSV color distribution distance, normalized structural/edge map correlation,
and a flash-recovery reference buffer so transient brightness spikes do not reset
MultiActorTracker or frontend pose-hold state.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class ShotCutMetrics:
    is_cut: bool
    luma_diff: float
    chroma_dist: float
    edge_dist: float
    is_flash: bool = False

    @property
    def fast_track_stable(self) -> bool:
        """True when consecutive frames are calm enough for odd-frame bbox prediction."""
        return (
            (not self.is_cut)
            and (not self.is_flash)
            and self.luma_diff < 12.5
            and self.chroma_dist < 0.16
            and self.edge_dist < 0.32
        )


def _extract_frame_signature(bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    small = cv2.resize(bgr_img, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_luma = float(np.mean(gray))

    # Zero-mean, unit-std normalized grayscale makes structural comparison invariant to uniform brightness flashes
    g_std = float(np.std(gray))
    norm_gray = (gray - mean_luma) / max(g_std, 6.0)

    gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(gx, gy)
    e_norm = float(np.linalg.norm(edge_mag))
    if e_norm > 1e-4:
        edge_mag = edge_mag / e_norm

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    cv2.normalize(hist_hs, hist_hs)
    return gray, edge_mag, hist_hs, mean_luma


def _compare_signatures(
    sig_a: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    sig_b: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> tuple[float, float, float]:
    gray_a, edge_a, hist_a, _ = sig_a
    gray_b, edge_b, hist_b, _ = sig_b

    luma_diff = float(np.mean(np.abs(gray_a - gray_b)))
    corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    chroma_dist = max(0.0, min(1.0, 1.0 - corr))

    e_na = float(np.linalg.norm(edge_a))
    e_nb = float(np.linalg.norm(edge_b))
    if e_na < 1e-4 and e_nb < 1e-4:
        edge_dist = 0.0
    elif e_na < 1e-4 or e_nb < 1e-4:
        edge_dist = 0.85
    else:
        cos_sim = float(np.sum(edge_a * edge_b))
        edge_dist = max(0.0, min(1.0, 1.0 - cos_sim))

    return luma_diff, chroma_dist, edge_dist


class ShotCutDetector:
    """
    Stateful per-clip shot-cut detector tolerant to single/double-frame flashes and motion blur.
    """

    def __init__(
        self,
        luma_cut_thresh: float = 30.0,
        chroma_cut_thresh: float = 0.38,
        edge_cut_thresh: float = 0.48,
        flash_jump_thresh: float = 42.0,
        max_flash_hold: int = 2,
    ):
        self.luma_cut_thresh = float(luma_cut_thresh)
        self.chroma_cut_thresh = float(chroma_cut_thresh)
        self.edge_cut_thresh = float(edge_cut_thresh)
        self.flash_jump_thresh = float(flash_jump_thresh)
        self.max_flash_hold = max(1, int(max_flash_hold))
        self.reset()

    def reset(self) -> None:
        self._frame_idx = 0
        self._prev_sig: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        self._anchor_sig: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        self._flash_streak = 0

    def update(self, bgr_img: np.ndarray | None) -> ShotCutMetrics:
        if bgr_img is None or bgr_img.size == 0:
            is_first = self._frame_idx == 0
            self._frame_idx += 1
            return ShotCutMetrics(is_cut=is_first, luma_diff=0.0, chroma_dist=0.0, edge_dist=0.0)

        cur_sig = _extract_frame_signature(bgr_img)
        if self._frame_idx == 0 or self._prev_sig is None or self._anchor_sig is None:
            self._frame_idx = 1
            self._prev_sig = cur_sig
            self._anchor_sig = cur_sig
            self._flash_streak = 0
            return ShotCutMetrics(is_cut=True, luma_diff=99.0, chroma_dist=1.0, edge_dist=1.0)

        self._frame_idx += 1
        ref_sig = self._anchor_sig if self._flash_streak > 0 else self._prev_sig
        luma_diff, chroma_dist, edge_dist = _compare_signatures(ref_sig, cur_sig)

        ref_luma = ref_sig[3]
        cur_luma = cur_sig[3]
        luma_jump = abs(cur_luma - ref_luma)
        cur_gray_std = float(np.std(cur_sig[0]))

        # Detect transient flash / whiteout / blackout impact frame:
        # Either near-uniform frame (white/black flash) OR huge luma jump while structural edges persist.
        is_uniform_flash = (luma_jump >= self.flash_jump_thresh) and (
            cur_luma >= 225.0 or cur_luma <= 18.0 or cur_gray_std < 12.0
        )
        is_lit_flash = (luma_jump >= self.flash_jump_thresh * 0.85) and (edge_dist < 0.35)

        if (is_uniform_flash or is_lit_flash) and self._flash_streak < self.max_flash_hold:
            self._flash_streak += 1
            self._prev_sig = cur_sig
            return ShotCutMetrics(
                is_cut=False,
                luma_diff=luma_diff,
                chroma_dist=chroma_dist,
                edge_dist=edge_dist,
                is_flash=True,
            )

        # If returning from a flash frame, compare against pre-flash anchor:
        # if the scene returned to the pre-flash shot, suppress the post-flash rebound cut!
        if self._flash_streak > 0:
            self._flash_streak = 0
            if chroma_dist < self.chroma_cut_thresh and (
                luma_diff < self.luma_cut_thresh * 0.90 or edge_dist < self.edge_cut_thresh
            ):
                self._prev_sig = cur_sig
                self._anchor_sig = cur_sig
                return ShotCutMetrics(
                    is_cut=False,
                    luma_diff=luma_diff,
                    chroma_dist=chroma_dist,
                    edge_dist=edge_dist,
                    is_flash=False,
                )

        # Hard cut decision: require multi-cue confirmation so camera pan / motion blur alone does not cut.
        strong_chroma_and_edge = (chroma_dist > self.chroma_cut_thresh) and (edge_dist > 0.30)
        strong_luma_and_structure = (
            luma_diff > self.luma_cut_thresh
            and edge_dist > self.edge_cut_thresh
            and chroma_dist > 0.18
        )
        extreme_scene_swap = (chroma_dist > 0.58) or (luma_diff > 52.0 and edge_dist > 0.55)
        is_cut = bool(strong_chroma_and_edge or strong_luma_and_structure or extreme_scene_swap)

        self._prev_sig = cur_sig
        self._anchor_sig = cur_sig
        return ShotCutMetrics(
            is_cut=is_cut,
            luma_diff=luma_diff,
            chroma_dist=chroma_dist,
            edge_dist=edge_dist,
            is_flash=False,
        )
