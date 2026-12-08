"""
Unit tests verifying Vision Preprocessing & Tracking Hotfixes (A1–A6):
- A6: `get_depth_engine()` is lazy-loaded when `use_depth=True` and skipped when `use_depth=False`.
- A1: 1920x1080 video/image frames downscale to max long edge 1280px (1280x720), NOT 960px, with padded person crops.
- A2: Distant actors (~8% frame height), leg-only actors (0 upper-body keypoints), and moving actors in upper corners
      are preserved, while motionless upper-corner logos (>= 10 frames) are rejected.
- A3: Two actors with distinct outfit colors (Red vs Yellow) crossing/swapping trajectories or surviving a Hard Cut
      keep their exact `actor_id` via 0-VRAM HSV Appearance Re-ID + `lost_gallery`.
- A4: Single-frame white/impact flash does NOT trigger a false scene cut or reset `MultiActorTracker`.
- A5: `fast_track` odd-frame cached bboxes shift along Kalman velocity and expand directional padding (25%–40%).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import server
from backend.vision import actor_tracker
from backend.vision import reid_matcher
from backend.vision import shot_cut_detector


def _make_coco133_person(cx: float, cy: float, upper_conf: float = 0.92, lower_conf: float = 0.92):
    kp2d = np.zeros((133, 2), dtype=np.float32)
    kp3d = np.zeros((133, 3), dtype=np.float32)
    scores = np.full((133,), 0.05, dtype=np.float32)

    upper_pts = {
        0: (cx, cy - 80),
        1: (cx + 6, cy - 84),
        2: (cx - 6, cy - 84),
        5: (cx + 26, cy - 45),
        6: (cx - 26, cy - 45),
        7: (cx + 38, cy - 10),
        8: (cx - 38, cy - 10),
        9: (cx + 42, cy + 25),
        10: (cx - 42, cy + 25),
    }
    lower_pts = {
        11: (cx + 16, cy + 20),
        12: (cx - 16, cy + 20),
        13: (cx + 18, cy + 70),
        14: (cx - 18, cy + 70),
        15: (cx + 18, cy + 120),
        16: (cx - 18, cy + 120),
        17: (cx + 20, cy + 128),
        20: (cx - 20, cy + 128),
    }
    for idx, (x, y) in upper_pts.items():
        kp2d[idx] = [x, y]
        kp3d[idx] = [0.0, 0.0, -0.04]
        scores[idx] = upper_conf
    for idx, (x, y) in lower_pts.items():
        kp2d[idx] = [x, y]
        kp3d[idx] = [0.0, 0.0, 0.02]
        scores[idx] = lower_conf
    return kp3d, scores, kp2d


def _paint_outfit_box(
    canvas: np.ndarray,
    bbox: list[float],
    shirt_bgr: tuple[int, int, int],
    pants_bgr: tuple[int, int, int],
) -> None:
    h, w = canvas.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 2, min(h, int(round(bbox[3]))))
    ym = (y1 + y2) // 2
    canvas[y1:ym, x1:x2] = shirt_bgr
    canvas[ym:y2, x1:x2] = pants_bgr


class TestVisionPreprocessingFixes(unittest.TestCase):
    def test_a6_depth_engine_lazy_loaded_only_when_enabled(self):
        """A6: Calls `get_depth_engine()` when `use_depth=True` and never calls it when `use_depth=False`."""
        kp3d, sc, kp2d = _make_coco133_person(320.0, 200.0)
        det_mock = lambda _img: [[220.0, 60.0, 420.0, 360.0]]
        pose_mock = lambda _img, bboxes=None: (kp3d[None, ...], sc[None, ...], None, kp2d[None, ...])

        img = np.full((420, 640, 3), 60, dtype=np.uint8)
        ok, png_buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        depth_get_calls = [0]
        fuse_calls = [0]

        class _FakeDepthEngine:
            ready = True
            last_depth_stats = {"mode": "actor_z_sep_only"}

            def fuse_sequence_depth(self, results, frames_bgr, **kwargs):
                fuse_calls[0] += 1
                for fr in results:
                    fr["actor_z_sep"] = [0.0]
                return results

        def _fake_get_depth_engine():
            depth_get_calls[0] += 1
            return _FakeDepthEngine()

        orig_rtm = server.get_rtmw3d_models
        orig_get_depth = server.get_depth_engine
        orig_depth_eng = server.DEPTH_ENGINE
        try:
            server.get_rtmw3d_models = lambda: (det_mock, pose_mock)
            server.get_depth_engine = _fake_get_depth_engine
            server.DEPTH_ENGINE = None

            # 1) Depth disabled -> must NOT load depth model (saves 4GB VRAM)
            res_off = server.analyze_media_bytes(
                "frame.png", png_buf.tobytes(), max_actors=1, use_rsi=False, use_depth=False
            )
            self.assertTrue(res_off["ok"])
            self.assertFalse(res_off["depth_v2"])
            self.assertEqual(depth_get_calls[0], 0, "get_depth_engine() must NOT be called when use_depth=False")
            self.assertEqual(fuse_calls[0], 0)

            # 2) Depth enabled & DEPTH_ENGINE is None -> MUST call get_depth_engine() and run fusion
            res_on = server.analyze_media_bytes(
                "frame.png", png_buf.tobytes(), max_actors=1, use_rsi=False, use_depth=True
            )
            self.assertTrue(res_on["ok"])
            self.assertTrue(res_on["depth_v2"])
            self.assertEqual(depth_get_calls[0], 1, "get_depth_engine() MUST be called when use_depth=True")
            self.assertEqual(fuse_calls[0], 1)
        finally:
            server.get_rtmw3d_models = orig_rtm
            server.get_depth_engine = orig_get_depth
            server.DEPTH_ENGINE = orig_depth_eng

    def test_a1_1080p_video_resized_to_1280_not_960_and_crops_padded(self):
        """A1: 1920x1080 frames resize to 1280x720 (not 960x540) and RTMW3D crop boxes preserve distal limb padding."""
        observed_shapes: list[tuple[int, int]] = []
        observed_crop_boxes: list[list[float]] = []
        kp3d, sc, kp2d = _make_coco133_person(640.0, 360.0)

        def det_spy(work_img):
            observed_shapes.append((work_img.shape[1], work_img.shape[0]))
            return [[580.0, 220.0, 700.0, 500.0, 0.92]]

        def pose_spy(work_img, bboxes=None):
            if bboxes:
                observed_crop_boxes.append(list(bboxes[0]))
            return kp3d[None, ...], sc[None, ...], None, kp2d[None, ...]

        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "hd_1080p.avi"
            vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (1920, 1080))
            frame_1080 = np.full((1080, 1920, 3), 48, dtype=np.uint8)
            cv2.rectangle(frame_1080, (870, 330), (1050, 750), (40, 60, 220), -1)
            for _ in range(2):
                vw.write(frame_1080)
            vw.release()

            orig_rtm = server.get_rtmw3d_models
            try:
                server.get_rtmw3d_models = lambda: (det_spy, pose_spy)
                res = server.analyze_media_bytes(
                    "hd_1080p.avi", vpath.read_bytes(), max_actors=1, fast_track=False, use_rsi=False, use_depth=False
                )
                self.assertTrue(res["ok"])
                self.assertGreaterEqual(len(observed_shapes), 1)
                self.assertEqual(
                    observed_shapes[0],
                    (1280, 720),
                    f"Expected 1920x1080 video decoded at (1280, 720), got {observed_shapes[0]}",
                )
                # Verify crop padding expanded beyond raw [580, 220, 700, 500]
                cb = observed_crop_boxes[0]
                self.assertLess(cb[0], 580.0)
                self.assertLess(cb[1], 220.0)
                self.assertGreater(cb[2], 700.0)
                self.assertGreater(cb[3], 500.0)
            finally:
                server.get_rtmw3d_models = orig_rtm

    def test_a2_preserves_distant_8pct_actor_leg_only_shot_and_filters_static_corner_logo(self):
        """A2: Keeps ~8% distant actor, keeps leg-only actor (0 upper keypoints), and filters >=10f static corner logo."""
        w, h = 1280, 720
        # 1) Distant actor ~8% height (58px tall, 26px wide -> height=8.05%, area=0.16%? Wait: 58x68 -> area=0.43%, height=8.05%)
        distant_box = [600.0, 340.0, 668.0, 398.0, 0.86]  # 68x58 px: bh=8.05% of 720, area=0.428%
        kept = actor_tracker.filter_valid_detections([distant_box], w, h, max_actors=4)
        self.assertEqual(len(kept), 1, "Distant actor (~8% height) was wrongly filtered out!")

        # 2) Upper-corner actor vs static upper-corner logo across >= 10 frames
        wm_filter = reid_matcher.StaticCornerWatermarkFilter(min_static_frames=10)
        # Moving person in upper-left corner (8.5% height, aspect > 1.5, moves 12px/frame)
        for f in range(14):
            moving_corner_person = [40.0 + f * 12.0, 30.0, 76.0 + f * 12.0, 120.0, 0.88]
            out_m = actor_tracker.filter_valid_detections([moving_corner_person], w, h, corner_filter=wm_filter)
            self.assertEqual(len(out_m), 1, f"Moving real actor in upper corner was deleted at frame {f}!")

        # Motionless tall watermark in upper-right corner -> kept initially, suppressed once static >= 10 frames
        wm_filter.reset()
        static_logo = [1160.0, 20.0, 1210.0, 115.0, 0.90]
        kept_counts = [
            len(actor_tracker.filter_valid_detections([static_logo], w, h, corner_filter=wm_filter))
            for _ in range(12)
        ]
        self.assertEqual(kept_counts[0], 1)
        self.assertEqual(kept_counts[-1], 0, "Static upper-corner watermark must be suppressed after >= 10 static frames")

        # 3) Leg-only shot (0 upper-body keypoints, only hips/knees/ankles visible)
        kp3d_legs, sc_legs, kp2d_legs = _make_coco133_person(320.0, 180.0, upper_conf=0.02, lower_conf=0.91)
        det_legs = lambda _img: [[240.0, 160.0, 400.0, 390.0, 0.90]]
        pose_legs = lambda _img, bboxes=None: (kp3d_legs[None, ...], sc_legs[None, ...], None, kp2d_legs[None, ...])
        img = np.zeros((420, 640, 3), dtype=np.uint8)
        w_list, l_list, _ = server.run_rtmw3d_on_bgr(det_legs, pose_legs, img, max_actors=2)
        self.assertEqual(len(w_list), 1, "Leg-only shot (0 upper-body keypoints) was dropped by server.py!")
        self.assertGreater(l_list[0][25]["confidence"], 0.8)
        self.assertGreater(l_list[0][27]["confidence"], 0.8)

    def test_a3_appearance_reid_red_vs_yellow_crossing_and_hard_cut_recovery(self):
        """A3: Red-shirt vs Yellow-shirt actors crossing with sudden swap/ambiguity & across Hard Cut keep their IDs."""
        w, h = 960, 540
        bw, bh = 100.0, 240.0
        tracker = actor_tracker.MultiActorTracker(max_actors=4)

        red_bgr = (20, 25, 230)      # Bright Red shirt
        navy_bgr = (120, 40, 25)     # Dark Blue pants
        yellow_bgr = (15, 230, 245)  # Bright Yellow shirt
        green_bgr = (40, 130, 35)    # Green pants

        def mk_box(cx: float, cy: float = 270.0) -> list[float]:
            return [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5, 0.92]

        # Simulate crossing where right at overlap (frame 4..5) one actor occludes the other or they bounce back
        # (combat clash / direction reversal where pure Kalman velocity would swap IDs without Re-ID!)
        red_xs = [260, 315, 370, 425, 480, 430, 370, 310]
        yel_xs = [700, 645, 590, 535, None, 530, 590, 650]

        red_id = None
        yel_id = None
        tracked = []
        for f, (rx, yx) in enumerate(zip(red_xs, yel_xs)):
            canvas = np.full((h, w, 3), 90, dtype=np.uint8)
            r_box = mk_box(float(rx))
            dets = [r_box]
            if yx is not None:
                y_box = mk_box(float(yx))
                _paint_outfit_box(canvas, y_box, yellow_bgr, green_bgr)
                _paint_outfit_box(canvas, r_box, red_bgr, navy_bgr)
                dets = [y_box, r_box] if (f % 2 == 1) else [r_box, y_box]
            else:
                _paint_outfit_box(canvas, r_box, red_bgr, navy_bgr)

            tracked = tracker.update(dets, w, h, bgr_img=canvas)
            expected_n = 1 if yx is None else 2
            self.assertEqual(len(tracked), expected_n, f"Frame {f}: expected {expected_n} tracked actors")
            if f == 0:
                by_x = sorted(tracked, key=lambda t: t.bbox[0])
                red_id, yel_id = by_x[0].actor_id, by_x[1].actor_id
                self.assertNotEqual(red_id, yel_id)

        # After clash & bounce-back: Red is back at x=310, Yellow is back at x=650
        final_centers = {t.actor_id: 0.5 * (t.bbox[0] + t.bbox[2]) for t in tracked}
        self.assertLess(abs(final_centers[red_id] - 310.0), 20.0, f"Red actor swapped ID! {final_centers}")
        self.assertLess(abs(final_centers[yel_id] - 650.0), 20.0, f"Yellow actor swapped ID! {final_centers}")

        # Now trigger a TRUE Hard Cut where camera flips sides (Red now stands on the RIGHT, Yellow on the LEFT)
        cut_canvas = np.full((h, w, 3), 145, dtype=np.uint8)
        r_cut_box = mk_box(740.0, 290.0)
        y_cut_box = mk_box(220.0, 290.0)
        _paint_outfit_box(cut_canvas, y_cut_box, yellow_bgr, green_bgr)
        _paint_outfit_box(cut_canvas, r_cut_box, red_bgr, navy_bgr)

        after_cut = tracker.update([y_cut_box, r_cut_box], w, h, is_cut=True, bgr_img=cut_canvas)
        self.assertEqual(len(after_cut), 2)
        cut_centers = {t.actor_id: 0.5 * (t.bbox[0] + t.bbox[2]) for t in after_cut}
        self.assertIn(red_id, cut_centers, "Red actor ID lost after hard cut despite `lost_gallery`")
        self.assertIn(yel_id, cut_centers, "Yellow actor ID lost after hard cut despite `lost_gallery`")
        self.assertGreater(cut_centers[red_id], 650.0, "Red actor ID was assigned to the wrong person after cut")
        self.assertLess(cut_centers[yel_id], 300.0, "Yellow actor ID was assigned to the wrong person after cut")

    def test_a4_single_frame_flash_does_not_trigger_cut_or_reset_tracker(self):
        """A4: A single-frame bright flash does NOT mark `is_cut=True` and does NOT reset tracker IDs."""
        detector = shot_cut_detector.ShotCutDetector()
        tracker = actor_tracker.MultiActorTracker(max_actors=2)
        w, h = 640, 360

        def make_scene_frame(cx: int) -> np.ndarray:
            img = np.full((h, w, 3), (45, 70, 50), dtype=np.uint8)
            cv2.rectangle(img, (0, 250), (w, h), (60, 95, 75), -1)
            cv2.rectangle(img, (cx - 35, 90), (cx + 35, 290), (30, 40, 210), -1)
            return img

        # Frame 0 initializes both ShotCutDetector and MultiActorTracker (actor 0 on left, actor 1 in center)
        m0 = detector.update(make_scene_frame(285))
        self.assertTrue(m0.is_cut)
        _ = tracker.update([[40.0, 90.0, 110.0, 290.0, 0.90], [250.0, 90.0, 320.0, 290.0, 0.92]], w, h, is_cut=m0.is_cut)
        active_id = 1

        cuts: list[bool] = []
        tracked_ids: list[int] = []
        for f in range(6):
            cx = 295 + f * 10
            if f == 3:
                # Single-frame anime whiteout impact flash!
                bgr = np.full((h, w, 3), 250, dtype=np.uint8)
            else:
                bgr = make_scene_frame(cx)
            m = detector.update(bgr)
            cuts.append(m.is_cut)
            out = tracker.update([[cx - 35.0, 90.0, cx + 35.0, 290.0, 0.92]], w, h, is_cut=m.is_cut)
            tracked_ids.append(out[0].actor_id)

        self.assertEqual(cuts, [False, False, False, False, False, False], f"Flash caused false cut: {cuts}")
        self.assertTrue(all(aid == active_id for aid in tracked_ids), f"Tracker reset ID during flash: {tracked_ids}")

        # Verify a genuine hard cut to a completely different colorful scene STILL triggers is_cut=True
        new_scene = np.full((h, w, 3), (210, 140, 20), dtype=np.uint8)
        cv2.circle(new_scene, (140, 120), 85, (20, 220, 240), -1)
        cv2.rectangle(new_scene, (380, 40), (590, 330), (180, 30, 190), -1)
        self.assertTrue(detector.update(new_scene).is_cut, "Genuine scene cut was not detected!")

    def test_a5_fast_track_velocity_shifts_and_expands_bbox_in_motion_direction(self):
        """A5: `predict_fast_track_bboxes` shifts center by Kalman velocity and adds directional limb padding."""
        prev_boxes = [[300.0, 120.0, 400.0, 360.0]]  # 100x240, center_x = 350
        # Fast rightward dash (+48 px/frame)
        velocities = {0: (48.0, -10.0)}
        pred = reid_matcher.predict_fast_track_bboxes(prev_boxes, velocities, [0], 1280, 720)
        self.assertEqual(len(pred), 1)
        px1, py1, px2, py2 = pred[0]
        pred_cx = 0.5 * (px1 + px2)
        pred_w = px2 - px1

        # Center moved right beyond old 350, right margin expanded far past old 400 + 25% (=425)
        self.assertGreater(pred_cx, 390.0)
        self.assertGreater(px2, 470.0, f"Rightward fast limb swing would be clipped: px2={px2}")
        self.assertGreater(pred_w, 130.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
