import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import actor_tracker
import depth_curriculum
import depth_fusion
import mocap_schema
import server
import smpl_engine


def _make_coco133_mock_person(cx: float, cy: float, z_arm: float = -0.18, foot_conf: float = 0.25):
    kp2d = np.zeros((133, 2), dtype=np.float32)
    kp3d = np.zeros((133, 3), dtype=np.float32)
    scores = np.full((133,), 0.90, dtype=np.float32)

    pts = {
        0: (cx, cy - 110, -0.05),
        1: (cx + 8, cy - 116, -0.04),
        2: (cx - 8, cy - 116, -0.04),
        3: (cx + 16, cy - 112, 0.0),
        4: (cx - 16, cy - 112, 0.0),
        5: (cx + 36, cy - 60, 0.0),
        6: (cx - 36, cy - 60, 0.0),
        7: (cx + 50, cy - 5, z_arm * 0.5),
        8: (cx - 50, cy - 5, z_arm * 0.5),
        9: (cx + 56, cy + 45, z_arm),
        10: (cx - 56, cy + 45, z_arm),
        11: (cx + 22, cy + 35, 0.0),
        12: (cx - 22, cy + 35, 0.0),
        13: (cx + 24, cy + 100, -0.04),
        14: (cx - 24, cy + 100, -0.04),
        15: (cx + 24, cy + 165, 0.02),
        16: (cx - 24, cy + 165, 0.02),
        # Wholebody feet (17..22)
        17: (cx + 26, cy + 178, -0.12),
        18: (cx + 32, cy + 177, -0.11),
        19: (cx + 22, cy + 176, 0.06),
        20: (cx - 26, cy + 178, -0.12),
        21: (cx - 32, cy + 177, -0.11),
        22: (cx - 22, cy + 176, 0.06),
        # Wholebody hands
        95: (cx + 50, cy + 56, z_arm - 0.04),
        96: (cx + 60, cy + 62, z_arm - 0.03),
        108: (cx + 64, cy + 60, z_arm - 0.02),
        116: (cx - 50, cy + 56, z_arm - 0.04),
        117: (cx - 60, cy + 62, z_arm - 0.03),
        129: (cx - 64, cy + 60, z_arm - 0.02),
    }
    for idx, (x, y, z) in pts.items():
        kp2d[idx] = [x, y]
        kp3d[idx] = [0.0, 0.0, z]
    for f_idx in (17, 18, 19, 20, 21, 22):
        scores[f_idx] = foot_conf
    return kp3d, scores, kp2d


class TestPhase1MultiActorTracker(unittest.TestCase):
    def test_crossing_two_actors_with_3_frame_occlusion_no_id_swap(self):
        """
        DoD test: 2 bounding boxes move across each other in X and one actor is
        completely occluded for 3 frames during crossing -> actor_id must NOT swap.
        """
        w, h = 960, 540
        box_w, box_h = 110.0, 260.0
        tracker = actor_tracker.MultiActorTracker(max_actors=4)

        def make_box(cx, cy=270.0):
            return [cx - box_w * 0.5, cy - box_h * 0.5, cx + box_w * 0.5, cy + box_h * 0.5, 0.92]

        # Actor A moves left -> right: cx from 160 to 760 (+30 px/frame)
        # Actor B moves right -> left: cx from 760 to 160 (-30 px/frame)
        # Exact overlap occurs at frame 10 (cx_a == cx_b == 460).
        # Occlude Actor B for 3 consecutive frames around crossing: frames 10, 11, 12.
        a_id = None
        b_id = None
        for f in range(21):
            cx_a = 160.0 + 30.0 * f
            cx_b = 760.0 - 30.0 * f
            dets = [make_box(cx_a)]
            b_occluded = f in (10, 11, 12)
            if not b_occluded:
                # Deliberately shuffle detection order every frame to stress ID assignment
                if f % 2 == 1:
                    dets = [make_box(cx_b), make_box(cx_a)]
                else:
                    dets = [make_box(cx_a), make_box(cx_b)]

            tracked = tracker.update(dets, w, h)
            if f == 0:
                self.assertEqual(len(tracked), 2)
                by_x = sorted(tracked, key=lambda tb: tb.bbox[0])
                a_id = by_x[0].actor_id
                b_id = by_x[1].actor_id
                self.assertNotEqual(a_id, b_id)
                continue

            if b_occluded:
                self.assertEqual(len(tracked), 1, f"Frame {f}: expected 1 visible actor during occlusion")
                # Check that the visible box near cx_a keeps a_id (or recovers cleanly at f=11..12)
                if f > 10:
                    self.assertEqual(
                        tracked[0].actor_id,
                        a_id,
                        f"Frame {f}: visible actor A swapped ID to {tracked[0].actor_id} (expected {a_id})",
                    )
            else:
                self.assertEqual(len(tracked), 2, f"Frame {f}: expected 2 tracked actors")
                # Match each tracked output to ground truth by center proximity
                centers = {tb.actor_id: 0.5 * (tb.bbox[0] + tb.bbox[2]) for tb in tracked}
                self.assertIn(a_id, centers, f"Frame {f}: actor A id={a_id} lost, got {centers}")
                self.assertIn(b_id, centers, f"Frame {f}: actor B id={b_id} lost, got {centers}")
                self.assertLess(
                    abs(centers[a_id] - cx_a),
                    25.0,
                    f"Frame {f}: actor A id={a_id} swapped! tracked_cx={centers[a_id]} vs true_cx_a={cx_a}",
                )
                self.assertLess(
                    abs(centers[b_id] - cx_b),
                    25.0,
                    f"Frame {f}: actor B id={b_id} swapped! tracked_cx={centers[b_id]} vs true_cx_b={cx_b}",
                )

    def test_four_actors_crossing_low_conf_bytetrack_and_cut_reset(self):
        w, h = 1280, 720
        bw, bh = 100.0, 260.0
        tracker = actor_tracker.MultiActorTracker(max_actors=4)

        def b(cx, cy, sc=0.90):
            return [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5, sc]

        # 4 actors: two horizontal crossers (y=300), two vertical/diagonal movers (y=460)
        init_ids = None
        for f in range(14):
            positions = [
                (200.0 + 35.0 * f, 300.0, 0.90),
                (655.0 - 35.0 * f, 300.0, 0.28 if f in (6, 7) else 0.88),  # ByteTrack low-conf during partial occlusion
                (300.0 + 25.0 * f, 480.0, 0.86),
                (900.0 - 25.0 * f, 480.0, 0.86),
            ]
            # Include a tiny top-right corner watermark that must be filtered out
            watermark = [1180.0, 20.0, 1250.0, 80.0, 0.99]
            dets = [b(*p) for p in positions] + [watermark]
            tracked = tracker.update(dets, w, h)
            self.assertEqual(len(tracked), 4, f"Frame {f}: expected 4 actors (watermark rejected)")
            if f == 0:
                init_ids = [tb.actor_id for tb in sorted(tracked, key=lambda t: (round(t.bbox[1], -1), t.bbox[0]))]
            elif f == 13:
                # Verify all 4 original IDs survived without spawning new IDs
                self.assertEqual(sorted(tb.actor_id for tb in tracked), sorted(init_ids))

        # Scene cut resets tracker cleanly back to ID 0
        cut_out = tracker.update([b(640.0, 360.0, 0.92)], w, h, is_cut=True)
        self.assertEqual(len(cut_out), 1)
        self.assertEqual(cut_out[0].actor_id, 0)

    def test_occlusion_phase_variants_direction_reversal_and_empty_frames(self):
        w, h = 960, 540
        box_w, box_h = 110.0, 260.0

        def make_box(cx, cy=270.0):
            return [cx - box_w * 0.5, cy - box_h * 0.5, cx + box_w * 0.5, cy + box_h * 0.5, 0.90]

        # Test occlusion starting BEFORE, AT, and AFTER exact overlap (frame 10)
        for occ_frames in ((8, 9, 10), (9, 10, 11), (11, 12, 13)):
            tracker = actor_tracker.MultiActorTracker(max_actors=4)
            a_id = b_id = None
            for f in range(21):
                cx_a = 160.0 + 30.0 * f
                cx_b = 760.0 - 30.0 * f
                dets = [make_box(cx_a)] if (f in occ_frames) else [make_box(cx_a), make_box(cx_b)]
                tracked = tracker.update(dets, w, h)
                if f == 0:
                    by_x = sorted(tracked, key=lambda tb: tb.bbox[0])
                    a_id, b_id = by_x[0].actor_id, by_x[1].actor_id
                elif f == 20:
                    centers = {tb.actor_id: 0.5 * (tb.bbox[0] + tb.bbox[2]) for tb in tracked}
                    self.assertIn(a_id, centers, f"occ={occ_frames}: lost A")
                    self.assertIn(b_id, centers, f"occ={occ_frames}: lost B")
                    self.assertLess(abs(centers[a_id] - cx_a), 25.0, f"occ={occ_frames}: swapped A")
                    self.assertLess(abs(centers[b_id] - cx_b), 25.0, f"occ={occ_frames}: swapped B")

        # Single actor sudden direction reversal + 3-frame total dropout keeps original ID
        tracker_rev = actor_tracker.MultiActorTracker(max_actors=4)
        xs = [200, 225, 250, 275, 300, 275, 250, 225, None, None, None, 150, 125]
        first_id = None
        for idx, cx in enumerate(xs):
            dets = [] if cx is None else [make_box(float(cx))]
            out = tracker_rev.update(dets, w, h)
            if idx == 0:
                first_id = out[0].actor_id
            elif cx is not None:
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0].actor_id, first_id, f"Step {idx} lost/changed ID on reversal or empty gap")

    def test_hungarian_assignment_optimality(self):
        cost = np.array([
            [10.0, 1.0, 9.0],
            [2.0, 8.0, 7.0],
            [9.0, 6.0, 1.0],
            [100.0, 100.0, 100.0],
        ])
        r, c = actor_tracker.linear_sum_assignment_np(cost)
        self.assertEqual(len(r), 3)
        total = float(sum(cost[ri, ci] for ri, ci in zip(r, c)))
        self.assertAlmostEqual(total, 4.0, places=6)

        # NaN / Inf cost matrix must never hang or crash
        r2, c2 = actor_tracker.linear_sum_assignment_np(np.array([[1.0, 2.0], [np.nan, np.inf]]))
        self.assertEqual(len(r2), 2)

    def test_nan_bbox_sanitization_and_yolox_score_extraction(self):
        tracker = actor_tracker.MultiActorTracker(max_actors=4)
        out0 = tracker.update([[100.0, 100.0, 220.0, 380.0, 0.90]], 960, 540)
        self.assertEqual(len(out0), 1)
        # NaN, Inf, and inverted boxes under already_filtered=True must be dropped cleanly
        out_bad = tracker.update(
            [
                [float("nan"), 100.0, 220.0, 380.0, 0.90],
                [250.0, 100.0, 200.0, 380.0, 0.90],
                [100.0, float("inf"), 220.0, 380.0, 0.90],
            ],
            960,
            540,
            already_filtered=True,
        )
        self.assertEqual(out_bad, [])
        # Next valid frame still recovers track 0 cleanly without NaN corruption
        out_next = tracker.update([[108.0, 100.0, 228.0, 380.0, 0.90]], 960, 540)
        self.assertEqual(len(out_next), 1)
        self.assertEqual(out_next[0].actor_id, out0[0].actor_id)
        self.assertTrue(all(math.isfinite(v) for v in out_next[0].bbox))

        # Mock rtmlib YOLOX (outputs.shape == (1, N, 5)) preserves low-conf score 0.24 for ByteTrack Stage 2
        class _FakeYolox:
            def preprocess(self, img):
                return img, 0.5

            def inference(self, _img):
                arr = np.array(
                    [[[50.0, 50.0, 110.0, 190.0, 0.91], [200.0, 50.0, 260.0, 190.0, 0.24], [300.0, 50.0, 350.0, 190.0, 0.05]]],
                    dtype=np.float32,
                )
                return [arr]

            def postprocess(self, outputs, ratio):
                return outputs[0, :, :4] / ratio

        boxes, scores = actor_tracker.detect_with_scores(_FakeYolox(), np.zeros((540, 960, 3), dtype=np.uint8), low_thresh=0.15)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(len(scores), 2)
        self.assertAlmostEqual(float(scores[1]), 0.24, places=2)
        self.assertAlmostEqual(float(boxes[0][0]), 100.0, places=2)


class TestPhase1MocapV2Schema(unittest.TestCase):
    def test_upgrade_legacy_last_mocap_11_and_19_joint_to_mocap_v2(self):
        legacy_11 = {
            "scene": "legacy_clip",
            "maxActors": 1,
            "frames": [
                {
                    "frame": 1,
                    "t": 0.0,
                    "root": [0.1, 0.0, -0.2],
                    "lt": [0.05, 0.1, 0.0],
                    "ut": [0.0, 0.2, 0.0],
                    "lua": [-0.5, 0.1, 0.2],
                    "lla": [-0.8, 0.0, 0.0],
                },
                {
                    "frame": 2,
                    "t": 0.0417,
                    "root": [0.12, 0.01, -0.18],
                    "lt": [0.05, 0.12, 0.0],
                    "ut": [0.0, 0.22, 0.0],
                    "lua": [-0.6, 0.1, 0.2],
                    "lla": [-0.9, 0.0, 0.0],
                },
            ],
        }
        v2 = mocap_schema.normalize_to_mocap_v2(legacy_11, default_fps=24.0)
        ok, errs = mocap_schema.validate_mocap_v2(v2)
        self.assertTrue(ok, f"Upgraded legacy payload failed mocap_v2 validation: {errs}")
        a0 = v2["frames"][0]["actors"][0]
        self.assertEqual(a0["actor_id"], 0)
        self.assertEqual(a0["root_translation"], [0.1, 0.0, -0.2])
        self.assertIn("leftUpperArm", a0["joint_rotations"])
        self.assertEqual(len(a0["foot_contact"]), 4)
        # Legacy flat keys preserved for backward compatibility
        self.assertEqual(v2["frames"][0]["lua"], [-0.5, 0.1, 0.2])

    def test_validate_catches_invalid_mocap_v2(self):
        bad_doc = {
            "schema_version": "mocap_v2",
            "frames": [
                {
                    "timestamp": 0.0,
                    "fps": 24.0,
                    "actors": [
                        {
                            "actor_id": 0,
                            "fps": 24.0,
                            "timestamp": 0.0,
                            "root_translation": [0.0, float("nan"), 0.0],
                            "joint_rotations": {"pelvis": [0.0, 0.0, 0.0, 5.0]},
                            "keypoints_3d": [{"x": 0.0, "y": 0.0, "z": 0.0}],  # missing confidence
                            "foot_contact": [1.5, 0.0, 0.0, 0.0],  # out of [0..1]
                        }
                    ],
                }
            ],
        }
        ok, errs = mocap_schema.validate_mocap_v2(bad_doc)
        self.assertFalse(ok)
        self.assertGreaterEqual(len(errs), 4)

        # Actor-level invalid actor_id / fps / timestamp must also be rejected
        bad_actor_meta = {
            "schema_version": "mocap_v2",
            "frames": [
                {
                    "timestamp": 0.0,
                    "fps": 24.0,
                    "actors": [
                        {
                            "actor_id": True,
                            "fps": -1.0,
                            "timestamp": float("nan"),
                            "root_translation": [0.0, 0.0, 0.0],
                            "joint_rotations": None,
                            "keypoints_3d": [],
                            "foot_contact": [0.0, 0.0, 0.0, 0.0],
                        }
                    ],
                }
            ],
        }
        ok_m, errs_m = mocap_schema.validate_mocap_v2(bad_actor_meta)
        self.assertFalse(ok_m)
        self.assertGreaterEqual(len(errs_m), 3)

    def test_empty_frames_no_phantom_actor_continuous_root_and_legacy_source_not_smpl(self):
        # 1) Empty RTMW3D & SMPL frames must NOT fabricate a phantom actor
        empty_rtm = {"fps": 12.0, "frames": [{"t": 0.0, "worldLandmarks": [], "landmarks": []}]}
        v2_empty_rtm = mocap_schema.normalize_to_mocap_v2(empty_rtm)
        self.assertEqual(v2_empty_rtm["frames"][0]["actors"], [])
        ok1, e1 = mocap_schema.validate_mocap_v2(v2_empty_rtm)
        self.assertTrue(ok1, f"Empty RTMW3D failed validation: {e1}")

        empty_smpl = {"schema_version": "mocap_v2", "fps": 24.0, "frames": [{"t": 0.0, "actors": []}]}
        v2_empty_smpl = mocap_schema.normalize_to_mocap_v2(empty_smpl)
        self.assertEqual(v2_empty_smpl["frames"][0]["actors"], [])

        # 2) estimate_root_translation_from_landmarks must be continuous (no 1m threshold teleport)
        wlm_a = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(33)]
        wlm_b = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(33)]
        l2d = [{"x": 0.25, "y": 0.5, "z": 0.0} for _ in range(33)]
        wlm_a[23] = {"x": 0.1000, "y": 0.0, "z": 0.0}
        wlm_a[24] = {"x": -0.1000, "y": 0.0, "z": 0.0}
        wlm_b[23] = {"x": 0.1003, "y": 0.0, "z": 0.0}
        wlm_b[24] = {"x": -0.1000, "y": 0.0, "z": 0.0}
        ra = mocap_schema.estimate_root_translation_from_landmarks(wlm_a, l2d)
        rb = mocap_schema.estimate_root_translation_from_landmarks(wlm_b, l2d)
        self.assertLess(abs(ra[0] - rb[0]), 0.01, f"Root X teleported: {ra} -> {rb}")

        # 3) Upgraded legacy R15 last_mocap.json must NOT be misclassified as SMPL by studio_bridge.js
        legacy = {"scene": "x", "frames": [{"frame": 1, "t": 0.0, "root": [0, 0, 0], "lua": [0.5, 0.0, 0.0]}]}
        v2_leg = mocap_schema.normalize_to_mocap_v2(legacy)
        self.assertEqual(v2_leg["frames"][0]["actors"][0]["source"], "r15_legacy")
        js_code = (
            "import { isSmplRawFrame, assignSlotsFromBackendIds } from './studio_bridge.js';\n"
            "const fr = JSON.parse(process.argv[1]);\n"
            "const tracks = [0,1,2,3].map(s => ({ slot: s, x: 0.5, y: 0.5, h: 0.5, used: false, misses: 0, backendActorId: null }));\n"
            "const s0 = assignSlotsFromBackendIds([{ actor_id: 0 }, { actor_id: 1 }], tracks, 4, true);\n"
            "const s1 = assignSlotsFromBackendIds([{ actor_id: 1 }], tracks, 4, false);\n"
            "const s2 = assignSlotsFromBackendIds([{ actor_id: 0 }, { actor_id: 1 }], tracks, 4, false);\n"
            "process.stdout.write(JSON.stringify({\n"
            "  legacyIsSmpl: isSmplRawFrame(fr),\n"
            "  occSlot0: s1[0] ? s1[0].actor_id : null,\n"
            "  occSlot1: s1[1] ? s1[1].actor_id : null,\n"
            "  recSlot0: s2[0] ? s2[0].actor_id : null,\n"
            "  recSlot1: s2[1] ? s2[1].actor_id : null,\n"
            "}));\n"
        )
        cp = subprocess.run(
            ["node", "--input-type=module", "-e", js_code, json.dumps(v2_leg["frames"][0])],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        js_res = json.loads(cp.stdout)
        self.assertFalse(js_res["legacyIsSmpl"])
        self.assertIsNone(js_res["occSlot0"])
        self.assertEqual(js_res["occSlot1"], 1)
        self.assertEqual(js_res["recSlot0"], 0)
        self.assertEqual(js_res["recSlot1"], 1)


class TestPhase1SMPLEngine(unittest.TestCase):
    def test_capabilities_and_npz_json_import_mocap_v2(self):
        eng = smpl_engine.SMPLEngine()
        status = eng.get_status(force_refresh=True)
        for k in ("available", "cuda", "engine", "import_supported", "fallback_mode", "backends", "message"):
            self.assertIn(k, status)
        self.assertTrue(status["import_supported"])
        self.assertEqual(status["fallback_mode"], "local_rtmw3d")

        # Build GVHMR-style .npz (body_pose 69 + global_orient 3 + transl + static_conf_logits + joints3d)
        T = 8
        buf = io.BytesIO()
        body_pose = np.zeros((T, 69), dtype=np.float32)
        body_pose[:, 51:54] = np.linspace(0.0, 1.2, T)[:, None] * np.array([0.0, 0.0, 1.0])
        global_orient = np.zeros((T, 3), dtype=np.float32)
        transl = np.stack([np.linspace(0.0, 0.7, T), np.zeros(T), np.linspace(0.0, -0.35, T)], axis=1).astype(np.float32)
        logits = np.full((T, 4), 2.5, dtype=np.float32)
        j3d = np.zeros((T, 24, 3), dtype=np.float32)
        j3d[:, 10, :] = [0.1, 0.0, 0.15]
        np.savez(buf, fps=np.array(30.0), body_pose=body_pose, global_orient=global_orient, transl=transl, static_conf_logits=logits, joints3d=j3d)

        res = eng.import_smpl_bytes("gvhmr_colab.npz", buf.getvalue(), default_fps=24.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["schema_version"], "mocap_v2")
        self.assertEqual(res["total_frames"], T)
        ok, errs = mocap_schema.validate_mocap_v2(res)
        self.assertTrue(ok, f"Imported GVHMR .npz failed mocap_v2 validation: {errs}")
        a0 = res["frames"][0]["actors"][0]
        self.assertEqual(len(a0["joint_rotations"]), 24)
        self.assertEqual(len(a0["keypoints_3d"]), 24)
        self.assertTrue(all(0.85 < c <= 1.0 for c in a0["foot_contact"]))

    def test_injected_gvhmr_adapter_and_unavailable_fallback(self):
        # 1) Injectable GVHMR runner produces valid mocap_v2 from video bytes
        def _fake_gvhmr_runner(_video_path, fps=24.0, out_dir=None):
            t_n = 5
            return {
                "fps": np.array(fps),
                "global_orient": np.zeros((t_n, 3), dtype=np.float32),
                "body_pose": np.zeros((t_n, 23, 3), dtype=np.float32),
                "transl": np.array([[0.1 * i, 0.0, 0.0] for i in range(t_n)], dtype=np.float32),
                "foot_contact": np.array([[0.9, 0.85, 0.1, 0.05] for _ in range(t_n)], dtype=np.float32),
            }

        eng_mock = smpl_engine.SMPLEngine(gvhmr_adapter=smpl_engine.GVHMRAdapter(runner=_fake_gvhmr_runner))
        self.assertTrue(eng_mock.get_status()["available"])
        res = eng_mock.run_video_bytes("dance.mp4", b"fake-mp4-bytes", target_fps=24.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["engine"], "Cinema SMPL (GVHMR)")
        ok, errs = mocap_schema.validate_mocap_v2(res)
        self.assertTrue(ok, f"GVHMR adapter output failed mocap_v2 validation: {errs}")

        # 2) Unavailable backend returns graceful fallback signal without crashing
        class _OffAdapter(smpl_engine.BaseSMPLAdapter):
            name = "off"
            def is_available(self):
                return False

        eng_off = smpl_engine.SMPLEngine(gvhmr_adapter=_OffAdapter(), wham_adapter=_OffAdapter())
        fb = eng_off.run_video_bytes("dance.mp4", b"fake-mp4-bytes", target_fps=24.0)
        self.assertFalse(fb["ok"])
        self.assertTrue(fb["fallback"])
        self.assertEqual(fb["fallback_mode"], "local_rtmw3d")

        # 3) Nested GVHMR dict (smpl_params_global) + torch-like tensor objects pack cleanly
        class _FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float32)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        def _nested_gvhmr_runner(_video_path, fps=24.0, out_dir=None):
            t_n = 4
            return {
                "fps": 24.0,
                "smpl_params_global": {
                    "global_orient": _FakeTensor(np.zeros((t_n, 3))),
                    "body_pose": _FakeTensor(np.zeros((t_n, 69))),
                    "transl": _FakeTensor(np.zeros((t_n, 3))),
                },
                "static_conf_logits": _FakeTensor(np.ones((t_n, 4)) * 2.0),
            }

        eng_nested = smpl_engine.SMPLEngine(gvhmr_adapter=smpl_engine.GVHMRAdapter(runner=_nested_gvhmr_runner))
        res_nested = eng_nested.run_video_bytes("nested.mp4", b"fake", target_fps=24.0)
        self.assertTrue(res_nested["ok"], f"Nested GVHMR output failed: {res_nested}")
        ok_n, errs_n = mocap_schema.validate_mocap_v2(res_nested)
        self.assertTrue(ok_n, f"Nested GVHMR mocap_v2 invalid: {errs_n}")


class TestPhase1LocalRTMW3DDepthAndLock(unittest.TestCase):
    def test_depth_fusion_default_preserves_limb_z_and_only_estimates_actor_z_sep(self):
        self.assertFalse(depth_curriculum.EXPERIMENTAL_DEPTH_FUSION_DEFAULT)
        cfg = depth_curriculum.depth_cfg_for_scan({})
        self.assertFalse(cfg["experimental_depth_fusion"])

        eng = depth_fusion.DepthAnythingV2Engine(Path("missing.onnx"), use_dml=False, crop_depth=False)
        self.assertFalse(eng.experimental_depth_fusion)
        eng.ready = True
        # Depth map: left half much closer (0.9) than right half (0.2)
        dmap = np.zeros((100, 200), dtype=np.float32)
        dmap[:, :100] = 0.9
        dmap[:, 100:] = 0.2
        eng.infer_depth_map = lambda _b: dmap

        def _actor_at(nx_shift, wrist_z_rel):
            wlm = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.95} for _ in range(33)]
            l2d = [{"x": nx_shift, "y": 0.5, "z": 0.0, "visibility": 0.95} for _ in range(33)]
            # Shoulders & hips at z=0, foreshortened elbow/wrist with deliberate positive Z (+0.22)
            for idx, (x, y, z) in {
                11: (0.18, -0.50, 0.0), 12: (-0.18, -0.50, 0.0),
                13: (0.19, -0.45, wrist_z_rel * 0.5), 15: (0.20, -0.40, wrist_z_rel),
                23: (0.10, 0.0, 0.0), 24: (-0.10, 0.0, 0.0),
                25: (0.10, 0.40, 0.0), 27: (0.10, 0.80, 0.0),
            }.items():
                wlm[idx] = {"x": x, "y": y, "z": z, "visibility": 0.95}
                l2d[idx] = {"x": nx_shift + x * 0.15, "y": 0.5 + y * 0.25, "z": z, "visibility": 0.95}
            return wlm, l2d

        w0, l0 = _actor_at(0.25, +0.22)
        w1, l1 = _actor_at(0.75, -0.22)
        frames = [{"t": i * 0.08, "cut": i == 0, "actor_ids": [0, 1], "worldLandmarks": [json.loads(json.dumps(w0)), json.loads(json.dumps(w1))], "landmarks": [json.loads(json.dumps(l0)), json.loads(json.dumps(l1))]} for i in range(4)]
        bgrs = [np.zeros((100, 200, 3), dtype=np.uint8) for _ in range(4)]

        out = eng.fuse_sequence_depth(frames, bgrs, max_actors=2, learned_depth_cfg=cfg)
        self.assertEqual(eng.last_depth_stats["mode"], "actor_z_sep_only")
        for fr in out:
            a0, a1 = fr["worldLandmarks"][0], fr["worldLandmarks"][1]
            # Relative internal arm Z signs MUST be preserved exactly (not flipped by depth map!)
            self.assertAlmostEqual(a0[15]["z"] - a0[11]["z"], +0.22, places=3)
            self.assertAlmostEqual(a1[15]["z"] - a1[11]["z"], -0.22, places=3)
            # Auxiliary inter-actor separation must separate closer actor 0 (-Z) from farther actor 1 (+Z)
            self.assertIn("actor_z_sep", fr)
            self.assertLess(fr["actor_z_sep"][0], fr["actor_z_sep"][1])
            self.assertGreater(abs(fr["actor_z_sep"][1] - fr["actor_z_sep"][0]), 0.15)

    def test_gpu_infer_lock_serializes_concurrent_requests(self):
        """Verify threading.Lock around GPU ONNX/DirectML inference prevents concurrent overlap."""
        active = 0
        max_active = 0
        probe_lock = threading.Lock()
        kp3d_1, sc_1, kp2d_1 = _make_coco133_mock_person(320.0, 200.0)

        def det_slow(_img):
            nonlocal active, max_active
            with probe_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.015)
            with probe_lock:
                active -= 1
            return [[220.0, 40.0, 420.0, 390.0]]

        def pose_slow(_img, bboxes=None):
            nonlocal active, max_active
            with probe_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.015)
            with probe_lock:
                active -= 1
            return kp3d_1[None, ...], sc_1[None, ...], None, kp2d_1[None, ...]

        img = np.zeros((420, 640, 3), dtype=np.uint8)
        errors = []

        def _worker():
            try:
                w_l, l_l, _ = server.run_rtmw3d_on_bgr(det_slow, pose_slow, img, max_actors=1)
                if len(w_l) != 1 or len(l_l) != 1:
                    errors.append("unexpected output length")
            except Exception as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(max_active, 1, f"GPU_INFER_LOCK failed: {max_active} concurrent ONNX calls overlapped!")

    def test_rtmw3d_preserves_3d_foot_confidence_and_emits_mocap_v2_end_to_end(self):
        kp3d, sc, kp2d = _make_coco133_mock_person(320.0, 200.0, z_arm=-0.22, foot_conf=0.22)
        det_mock = lambda _img: [[220.0, 40.0, 420.0, 390.0]]
        pose_mock = lambda _img, bboxes=None: (kp3d[None, ...], sc[None, ...], None, kp2d[None, ...])

        img = np.zeros((420, 640, 3), dtype=np.uint8)
        w_list, l_list, _ = server.run_rtmw3d_on_bgr(det_mock, pose_mock, img, max_actors=1)
        self.assertEqual(len(w_list), 1)
        w0 = w_list[0]
        # Low-confidence foot (0.22) MUST preserve both confidence and non-zero Z (not dropped at 0.34 cutoff!)
        self.assertAlmostEqual(w0[31]["confidence"], 0.22, places=2)
        self.assertAlmostEqual(w0[31]["z"], -0.12, places=2)
        self.assertAlmostEqual(w0[29]["confidence"], 0.22, places=2)
        self.assertAlmostEqual(w0[29]["z"], 0.06, places=2)
        # Hands mapped from COCO-133 preserve confidence & Z
        for h_slot in (17, 18, 19, 20, 21, 22):
            self.assertGreater(w0[h_slot]["confidence"], 0.8)

        # End-to-end analyze_media_bytes emits valid mocap_v2 with joint_rotations=None for Local RTMW3D
        ok, png_buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            orig_get = server.get_rtmw3d_models
            orig_depth = server.DEPTH_ENGINE
            orig_mem = server.RSI_MEMORY_FILE
            orig_dir = server.AI_MEM_DIR
            try:
                server.get_rtmw3d_models = lambda: (det_mock, pose_mock)
                server.DEPTH_ENGINE = None
                server.RSI_MEMORY_FILE = td_p / "rsi_memory.json"
                server.AI_MEM_DIR = td_p

                res = server.analyze_media_bytes("test.png", png_buf.tobytes(), max_actors=1, use_rsi=False)
                self.assertTrue(res["ok"])
                self.assertEqual(res["schema_version"], "mocap_v2")
                self.assertFalse(res["experimental_depth_fusion"])
                ok_v2, errs = mocap_schema.validate_mocap_v2(res)
                self.assertTrue(ok_v2, f"analyze_media_bytes output failed mocap_v2 validation: {errs}")
                actor0 = res["frames"][0]["actors"][0]
                self.assertIsNone(actor0["joint_rotations"], "Local RTMW3D must set joint_rotations=None so JS does not treat it as SMPL")
                self.assertEqual(len(actor0["keypoints_3d"]), 33)
                self.assertAlmostEqual(actor0["keypoints_3d"][31]["confidence"], 0.22, places=2)

                # Cinema SMPL mode on image without CUDA/GVHMR must fallback cleanly without crash
                orig_engine = server.DEFAULT_SMPL_ENGINE
                class _OffAdapter(smpl_engine.BaseSMPLAdapter):
                    name = "off"
                    def is_available(self):
                        return False
                server.DEFAULT_SMPL_ENGINE = smpl_engine.SMPLEngine(
                    gvhmr_adapter=_OffAdapter(), wham_adapter=_OffAdapter()
                )
                try:
                    res_fb = server.analyze_media_bytes(
                        "test.png", png_buf.tobytes(), max_actors=1, use_rsi=False, mode="cinema_smpl"
                    )
                    self.assertTrue(res_fb["ok"])
                    self.assertEqual(res_fb["source_mode"], "local_rtmw3d")
                    self.assertIn("smpl_fallback_note", res_fb)
                finally:
                    server.DEFAULT_SMPL_ENGINE = orig_engine

                # Cross-language verification: studio_bridge.js isSmplRawFrame classifies Python outputs accurately
                buf_npz = io.BytesIO()
                np.savez(
                    buf_npz,
                    fps=np.array(24.0),
                    global_orient=np.zeros((2, 3), dtype=np.float32),
                    body_pose=np.zeros((2, 69), dtype=np.float32),
                    transl=np.zeros((2, 3), dtype=np.float32),
                    foot_contact=np.ones((2, 4), dtype=np.float32),
                )
                smpl_doc = smpl_engine.DEFAULT_SMPL_ENGINE.import_smpl_bytes("clip.npz", buf_npz.getvalue())
                js_probe = (
                    "import { isSmplRawFrame } from './studio_bridge.js';\n"
                    "const [localFr, smplFr] = JSON.parse(process.argv[1]);\n"
                    "process.stdout.write(JSON.stringify({ localIsSmpl: isSmplRawFrame(localFr), smplIsSmpl: isSmplRawFrame(smplFr) }));\n"
                )
                cp = subprocess.run(
                    ["node", "--input-type=module", "-e", js_probe, json.dumps([res["frames"][0], smpl_doc["frames"][0]])],
                    cwd=str(ROOT_DIR),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                js_out = json.loads(cp.stdout)
                self.assertFalse(js_out["localIsSmpl"], "Local RTMW3D mocap_v2 frame was misclassified as SMPL in studio_bridge.js!")
                self.assertTrue(js_out["smplIsSmpl"], "Cinema SMPL mocap_v2 frame was NOT classified as SMPL in studio_bridge.js!")
            finally:
                server.get_rtmw3d_models = orig_get
                server.DEPTH_ENGINE = orig_depth
                server.RSI_MEMORY_FILE = orig_mem
                server.AI_MEM_DIR = orig_dir

    def test_http_api_health_import_smpl_and_legacy_mocap_v2_upgrade(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.MocapBridgeHandler)
        port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()
        orig_latest = server.LATEST_MOCAP
        try:
            # 1) /api/health exposes mocap_v2 schema, experimental_depth_fusion_default=False, and smpl status
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
            self.assertTrue(health["ok"])
            self.assertEqual(health["schema_version"], "mocap_v2")
            self.assertFalse(health["experimental_depth_fusion_default"])
            self.assertIn("smpl", health)
            self.assertTrue(health["smpl"]["import_supported"])

            # 2) POST /api/import_smpl returns valid mocap_v2
            buf = io.BytesIO()
            np.savez(
                buf,
                fps=np.array(24.0),
                global_orient=np.zeros((3, 3), dtype=np.float32),
                body_pose=np.zeros((3, 69), dtype=np.float32),
                transl=np.zeros((3, 3), dtype=np.float32),
                foot_contact=np.full((3, 4), 0.75, dtype=np.float32),
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/import_smpl?filename=http_test.npz",
                data=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                imp = json.loads(r.read().decode("utf-8"))
            self.assertTrue(imp["ok"])
            ok_v2, errs = mocap_schema.validate_mocap_v2(imp)
            self.assertTrue(ok_v2, f"/api/import_smpl failed mocap_v2 validation: {errs}")

            # 3) /api/latest_mocap?format=mocap_v2 upgrades legacy 11-joint payload cleanly
            server.LATEST_MOCAP = {
                "scene": "legacy_http",
                "frames": [{"frame": 1, "t": 0.0, "root": [0.0, 0.0, 0.0], "lua": [0.1, 0.2, 0.3]}],
            }
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/latest_mocap?format=mocap_v2", timeout=5) as r:
                latest_resp = json.loads(r.read().decode("utf-8"))
            self.assertTrue(latest_resp["ok"])
            ok_up, up_errs = mocap_schema.validate_mocap_v2(latest_resp["data"])
            self.assertTrue(ok_up, f"/api/latest_mocap?format=mocap_v2 invalid: {up_errs}")
        finally:
            server.LATEST_MOCAP = orig_latest
            httpd.shutdown()
            httpd.server_close()

    def test_multi_actor_partial_occlusion_no_filter_bleed_and_single_tracker_step_on_fast_track_miss(self):
        import motion_filters
        import rsi_engine

        def _mk_wlm(x_off):
            return [{"x": x_off, "y": 0.0, "z": 0.0, "visibility": 0.95, "confidence": 0.95} for _ in range(33)]

        def _mk_l2d(x_off):
            return [{"x": 0.5 + x_off * 0.1, "y": 0.5, "z": 0.0, "visibility": 0.95, "confidence": 0.95} for _ in range(33)]

        frames = []
        for i in range(7):
            if i in (3, 4):
                frames.append({
                    "t": i * 0.08,
                    "cut": i == 0,
                    "actor_ids": [1],
                    "worldLandmarks": [_mk_wlm(+2.0)],
                    "landmarks": [_mk_l2d(+2.0)],
                })
            else:
                frames.append({
                    "t": i * 0.08,
                    "cut": i == 0,
                    "actor_ids": [0, 1],
                    "worldLandmarks": [_mk_wlm(-2.0), _mk_wlm(+2.0)],
                    "landmarks": [_mk_l2d(-2.0), _mk_l2d(+2.0)],
                })

        filt = motion_filters.apply_bidirectional_one_euro(frames, min_cutoff=0.8, beta=0.1)
        self.assertAlmostEqual(filt[2]["worldLandmarks"][0][11]["x"], -2.0, places=3)
        self.assertAlmostEqual(filt[3]["worldLandmarks"][0][11]["x"], +2.0, places=3)

        desp, healed = rsi_engine._apply_despike(filt, z_scale=0.55)
        self.assertEqual(healed, 0)
        self.assertAlmostEqual(desp[3]["worldLandmarks"][0][11]["x"], +2.0, places=3)

        # Verify fast_track=True cached-box miss never double-updates MultiActorTracker on a single frame
        kp3d, sc_ok, kp2d = _make_coco133_mock_person(320.0, 200.0)
        sc_bad = np.full((133,), 0.05, dtype=np.float32)
        pose_calls = [0]

        def det_mock(_img):
            return [[220.0, 40.0, 420.0, 390.0]]

        def pose_mock(_img, bboxes=None):
            pose_calls[0] += 1
            if pose_calls[0] == 2:
                return kp3d[None, ...], sc_bad[None, ...], None, kp2d[None, ...]
            return kp3d[None, ...], sc_ok[None, ...], None, kp2d[None, ...]

        img = np.zeros((420, 640, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "clip.avi"
            vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (640, 420))
            for _ in range(4):
                vw.write(img)
            vw.release()
            vbytes = vpath.read_bytes()

            orig_get = server.get_rtmw3d_models
            orig_depth = server.DEPTH_ENGINE
            orig_upd = actor_tracker.MultiActorTracker.update
            upd_calls = [0]

            def spy_upd(self_tr, *a, **kw):
                upd_calls[0] += 1
                return orig_upd(self_tr, *a, **kw)

            try:
                server.get_rtmw3d_models = lambda: (det_mock, pose_mock)
                server.DEPTH_ENGINE = None
                actor_tracker.MultiActorTracker.update = spy_upd
                res = server.analyze_media_bytes("clip.avi", vbytes, max_actors=1, fast_track=True, use_rsi=False)
                self.assertEqual(res["total_frames"], 4)
                self.assertEqual(upd_calls[0], 4, f"Expected 4 tracker.update() calls for 4 frames, got {upd_calls[0]}")
            finally:
                actor_tracker.MultiActorTracker.update = orig_upd
                server.get_rtmw3d_models = orig_get
                server.DEPTH_ENGINE = orig_depth


if __name__ == "__main__":
    unittest.main(verbosity=2)
