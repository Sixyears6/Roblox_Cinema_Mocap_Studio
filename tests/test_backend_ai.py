import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import depth_curriculum
import depth_fusion
import rsi_engine
import server


def _make_blank_33():
    return [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(33)]


def _make_standing_actor(
    z_offset: float = 0.0,
    hand_dz: float = -0.04,
    foot_dz: float = -0.10,
    overhead_left: bool = False,
    inverted_3d_upright_2d: bool = False,
    inverted_both: bool = False,
):
    wlm = _make_blank_33()
    l2d = _make_blank_33()

    # Stage/MP world coords: +X char left, +Y down, +Z away
    pts3d = {
        0: (0.0, -0.78, -0.08),
        2: (0.04, -0.81, -0.06),
        5: (-0.04, -0.81, -0.06),
        7: (0.08, -0.79, 0.0),
        8: (-0.08, -0.79, 0.0),
        11: (0.20, -0.52, 0.0),
        12: (-0.20, -0.52, 0.0),
        13: (0.22, -0.24, 0.0),
        14: (-0.22, -0.24, 0.0),
        15: (0.22, 0.02, -0.02),
        16: (-0.22, 0.02, -0.02),
        17: (0.22, 0.11, -0.02 + hand_dz),
        18: (-0.22, 0.11, -0.02 + hand_dz),
        19: (0.22, 0.11, -0.06 + hand_dz),
        20: (-0.22, 0.11, -0.06 + hand_dz),
        21: (0.20, 0.08, -0.08 + hand_dz),
        22: (-0.20, 0.08, -0.08 + hand_dz),
        23: (0.11, 0.0, 0.0),
        24: (-0.11, 0.0, 0.0),
        25: (0.11, 0.40, 0.0),
        26: (-0.11, 0.40, 0.0),
        27: (0.11, 0.80, 0.0),
        28: (-0.11, 0.80, 0.0),
        29: (0.11, 0.84, 0.05),
        30: (-0.11, 0.84, 0.05),
        31: (0.11, 0.84, foot_dz),
        32: (-0.11, 0.84, foot_dz),
    }

    if overhead_left:
        pts3d[13] = (0.20, -0.80, -0.05)
        pts3d[15] = (0.20, -1.06, -0.06)
        pts3d[17] = (0.20, -1.15, -0.04)
        pts3d[19] = (0.20, -1.15, -0.08)
        pts3d[21] = (0.18, -1.12, -0.09)

    if inverted_3d_upright_2d or inverted_both:
        # Swap shoulder and hip Y in 3D (shoulders below hips in +Y down -> sh_y > hp_y)
        pts3d[11] = (0.20, 0.10, 0.0)
        pts3d[12] = (-0.20, 0.10, 0.0)
        pts3d[23] = (0.11, -0.45, 0.0)
        pts3d[24] = (-0.11, -0.45, 0.0)

    for idx, (x, y, z) in pts3d.items():
        wlm[idx] = {"x": float(x), "y": float(y), "z": float(z + z_offset), "visibility": 0.94}
        l2d[idx] = {
            "x": float(0.5 + x * 0.25),
            "y": float(0.50 + y * 0.25),
            "z": float(z + z_offset),
            "visibility": 0.94,
        }

    if inverted_3d_upright_2d:
        # Force 2D to stay clearly upright (hip_y_2d > sh_y_2d + 0.15)
        l2d[11]["y"] = 0.34
        l2d[12]["y"] = 0.34
        l2d[23]["y"] = 0.56
        l2d[24]["y"] = 0.56

    return wlm, l2d


def _vec_norm(v):
    return math.sqrt(sum(float(c) ** 2 for c in v))


class TestBackendAI(unittest.TestCase):
    def test_depth_curriculum_budgets_and_memory_compat(self):
        mem = {
            "version": "2.0",
            "total_runs": 1,
            "best_z_scale": 0.92,
            "profiles": {},
            "history": [],
        }
        cfg_lock = depth_curriculum.depth_cfg_for_scan(mem)
        self.assertEqual(cfg_lock["stage"], depth_curriculum.STAGE_LOCK)
        self.assertIn("spine_flex_budget", cfg_lock)
        self.assertIn("clavicle_budget", cfg_lock)
        self.assertIn("extremity_budget", cfg_lock)
        self.assertAlmostEqual(cfg_lock["spine_flex_budget"], 0.55, places=2)
        self.assertAlmostEqual(cfg_lock["clavicle_budget"], 0.50, places=2)
        self.assertAlmostEqual(cfg_lock["extremity_budget"], 0.40, places=2)

        # Simulate progression to CALIBRATE and FLEX
        cur = depth_curriculum.ensure_curriculum(mem)
        cur["stage"] = depth_curriculum.STAGE_CALIBRATE
        cfg_cal = depth_curriculum.depth_cfg_for_scan(mem)
        self.assertAlmostEqual(cfg_cal["spine_flex_budget"], 0.80, places=2)
        self.assertAlmostEqual(cfg_cal["clavicle_budget"], 0.78, places=2)
        self.assertAlmostEqual(cfg_cal["extremity_budget"], 0.72, places=2)

        cur["stage"] = depth_curriculum.STAGE_FLEX
        cfg_flex = depth_curriculum.depth_cfg_for_scan(mem)
        self.assertAlmostEqual(cfg_flex["spine_flex_budget"], 1.00, places=2)
        self.assertAlmostEqual(cfg_flex["clavicle_budget"], 1.00, places=2)
        self.assertAlmostEqual(cfg_flex["extremity_budget"], 1.00, places=2)

        # Backward compatibility on absorb_depth_clip
        cur["stage"] = depth_curriculum.STAGE_LOCK
        stats = {
            "samples": 20,
            "depth_corr": 0.75,
            "sign_stability": 0.95,
            "depth_mae": 0.08,
            "est_depth_gain": 0.90,
            "est_arm_z_scale": 1.0,
            "est_leg_z_scale": 1.0,
            "bone_cv": 0.05,
        }
        res = depth_curriculum.absorb_depth_clip(mem, stats, {"style": "REAL_LIFE", "shot": "FULL_SOLO", "motion": "SLOW_TALK"})
        self.assertEqual(res["verdict"], "accepted")
        self.assertIn("depth_curriculum", mem)
        self.assertIn("clips_accepted", mem["depth_curriculum"])

    def test_depth_fusion_extremity_reanchor_and_overhead_anti_clip(self):
        engine = depth_fusion.DepthAnythingV2Engine(Path("nonexistent_model.onnx"), use_dml=False, crop_depth=False)
        # Provide deterministic synthetic depth map (gradient: top nearer/brighter, center torso mid)
        dmap = np.linspace(0.2, 0.8, 180 * 320, dtype=np.float32).reshape(180, 320)
        engine.ready = True
        engine.infer_depth_map = lambda _bgr: dmap

        frames = []
        frames_bgr = []
        for i in range(6):
            wlm, l2d = _make_standing_actor(hand_dz=-0.05, foot_dz=-0.12, overhead_left=True)
            # Put left wrist well above shoulders and slightly close in X to torso center to test overhead anti-clip exemption
            wlm[15]["z"] = -0.35
            l2d[15]["x"] = 0.52
            l2d[15]["y"] = 0.20  # above shoulders (l2d[11/12].y ~ 0.37)
            frames.append({"t": i * 0.08, "cut": i == 0, "worldLandmarks": [wlm], "landmarks": [l2d]})
            frames_bgr.append(np.zeros((180, 320, 3), dtype=np.uint8))

        cfg = {
            "depth_gain": 0.85,
            "arm_z_scale": 1.0,
            "leg_z_scale": 1.0,
            "flex_budget": 1.0,
            "spine_flex_budget": 1.0,
            "clavicle_budget": 1.0,
            "extremity_budget": 1.0,
            "z_smooth": 0.5,
            "sign_flip_hi": 0.08,
            "sign_flip_lo": -0.10,
        }
        out = engine.fuse_sequence_depth(frames, frames_bgr, max_actors=1, learned_depth_cfg=cfg)
        self.assertIsNotNone(engine.last_depth_stats)
        for fr in out:
            w = fr["worldLandmarks"][0]
            # Hand Z must remain anatomically bounded near wrist Z (<= 0.18m)
            for hj in (17, 19, 21):
                self.assertLessEqual(abs(w[hj]["z"] - w[15]["z"]), 0.185)
            for hj in (18, 20, 22):
                self.assertLessEqual(abs(w[hj]["z"] - w[16]["z"]), 0.185)
            # Foot Z must remain anatomically bounded near ankle Z (<= 0.24m)
            for fj in (29, 31):
                self.assertLessEqual(abs(w[fj]["z"] - w[27]["z"]), 0.245)
            for fj in (30, 32):
                self.assertLessEqual(abs(w[fj]["z"] - w[28]["z"]), 0.245)
            # All Z values finite
            for p in w:
                self.assertTrue(math.isfinite(p["z"]))

        # Overhead wrist should NOT be clamped onto torso Z + 0.17 (anti-body-clip exemption)
        w0 = out[-1]["worldLandmarks"][0]
        torso_z = 0.25 * (w0[11]["z"] + w0[12]["z"] + w0[23]["z"] + w0[24]["z"])
        self.assertLess(w0[15]["z"], torso_z + 0.05)

    def test_rsi_downstream_carry_inverted_spine_gating_and_rig_signals(self):
        # 1. Downstream carry in _apply_2d_guided_alignment & apply_profile_config
        wlm, l2d = _make_standing_actor(hand_dz=-0.06, foot_dz=-0.14)
        # Perturb wrist 15 and ankle 27 in 3D relative to 2D so 2D alignment applies a real shift
        wlm[15]["x"] += 0.12
        wlm[15]["y"] -= 0.10
        wlm[27]["x"] -= 0.10
        wlm[27]["y"] += 0.08
        orig_hand_vec = (wlm[19]["x"] - wlm[15]["x"], wlm[19]["y"] - wlm[15]["y"])
        orig_foot_vec = (wlm[31]["x"] - wlm[27]["x"], wlm[31]["y"] - wlm[27]["y"])

        seq = [{"t": i * 0.05, "cut": i == 0, "worldLandmarks": [copy.deepcopy(wlm)], "landmarks": [copy.deepcopy(l2d)]} for i in range(4)]
        aligned = rsi_engine._apply_2d_guided_alignment(seq, aspect=16.0 / 9.0, blend=0.85)
        aw = aligned[0]["worldLandmarks"][0]
        new_hand_vec = (aw[19]["x"] - aw[15]["x"], aw[19]["y"] - aw[15]["y"])
        new_foot_vec = (aw[31]["x"] - aw[27]["x"], aw[31]["y"] - aw[27]["y"])
        self.assertAlmostEqual(new_hand_vec[0], orig_hand_vec[0], places=2)
        self.assertAlmostEqual(new_hand_vec[1], orig_hand_vec[1], places=2)
        self.assertAlmostEqual(new_foot_vec[0], orig_foot_vec[0], places=2)
        self.assertAlmostEqual(new_foot_vec[1], orig_foot_vec[1], places=2)

        # apply_profile_config carries hand Z bias matching wrist Z bias
        orig_hand_dz = seq[0]["worldLandmarks"][0][19]["z"] - seq[0]["worldLandmarks"][0][15]["z"]
        biased = rsi_engine.apply_profile_config(seq, {"arm_z_bias": 0.15, "z_scale": 1.0, "actor_z_sep": 0.35})
        bw = biased[0]["worldLandmarks"][0]
        self.assertAlmostEqual(bw[19]["z"] - bw[15]["z"], orig_hand_dz, places=3)

        # 2. Inverted-spine 2D gating in evaluate_sequence
        w_inv_both, l_inv_both = _make_standing_actor(inverted_both=True)
        w_inv_bad, l_inv_bad = _make_standing_actor(inverted_3d_upright_2d=True)
        seq_both = [{"t": i * 0.05, "cut": i == 0, "worldLandmarks": [copy.deepcopy(w_inv_both)], "landmarks": [copy.deepcopy(l_inv_both)]} for i in range(4)]
        seq_bad = [{"t": i * 0.05, "cut": i == 0, "worldLandmarks": [copy.deepcopy(w_inv_bad)], "landmarks": [copy.deepcopy(l_inv_bad)]} for i in range(4)]
        m_both = rsi_engine.evaluate_sequence(seq_both)
        m_bad = rsi_engine.evaluate_sequence(seq_bad)
        self.assertGreater(m_both["anatomy"], m_bad["anatomy"], "Legitimate handstand/inverted 2D+3D must not be penalized like corrupted upright-2D/inverted-3D")

        # 3. Full run_rsi_refinement with temp rsi_memory.json + rigSignals validation
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mem_path = td_path / "rsi_memory.json"
            frames_bgr = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(5)]
            raw_frames = []
            for i in range(5):
                w, l = _make_standing_actor(hand_dz=-0.05, foot_dz=-0.10)
                if i == 2:
                    w[19]["x"] += 0.45  # hand spike to test despike/one-euro on 17..22
                raw_frames.append({"t": i * 0.05, "cut": i == 0, "worldLandmarks": [w], "landmarks": [l]})

            refined, summary = rsi_engine.run_rsi_refinement(
                raw_frames, frames_bgr, 320, 180, mem_path=mem_path, diag_dir=td_path
            )
            self.assertTrue(mem_path.is_file())
            self.assertIn("final_score", summary)
            self.assertEqual(len(refined), 5)

            for fr in refined:
                self.assertIn("rigSignals", fr)
                self.assertEqual(len(fr["rigSignals"]), 1)
                rs = fr["rigSignals"][0]
                for req_key in ("spine3", "neckHead", "clavicles", "hands", "feet", "poles", "dofBudgets"):
                    self.assertIn(req_key, rs)
                for vk in ("pelvisUp", "midUp", "chestUp", "pelvisLeft", "chestLeft"):
                    v = rs["spine3"][vk]
                    self.assertTrue(all(math.isfinite(x) for x in v))
                    self.assertAlmostEqual(_vec_norm(v), 1.0, places=2)
                for vk in ("neckUp", "headForward", "headLeft"):
                    v = rs["neckHead"][vk]
                    self.assertTrue(all(math.isfinite(x) for x in v))
                    self.assertAlmostEqual(_vec_norm(v), 1.0, places=2)
                for side in ("L", "R"):
                    for vk in ("dir", "palmNormal"):
                        v = rs["hands"][side][vk]
                        self.assertAlmostEqual(_vec_norm(v), 1.0, places=2)
                    for vk in ("heelToToe", "ankleUp"):
                        v = rs["feet"][side][vk]
                        self.assertAlmostEqual(_vec_norm(v), 1.0, places=2)
                for pk in ("armL", "armR", "legL", "legR"):
                    self.assertAlmostEqual(_vec_norm(rs["poles"][pk]), 1.0, places=2)

    def test_server_coco133_hands_and_single_frame_rig_signals(self):
        # Verify COCO-133 hand slots 17..22 are mapped cleanly in server.run_rtmw3d_on_bgr
        kp2d = np.zeros((1, 133, 2), dtype=np.float32)
        kp3d = np.zeros((1, 133, 3), dtype=np.float32)
        scores = np.full((1, 133), 0.92, dtype=np.float32)

        # Populate COCO-17 body + feet + COCO-133 hand keypoints (91..132)
        coords_px = {
            0: (320, 90), 1: (328, 84), 2: (312, 84), 3: (336, 88), 4: (304, 88),
            5: (360, 140), 6: (280, 140), 7: (375, 200), 8: (265, 200),
            9: (380, 255), 10: (260, 255),
            11: (342, 240), 12: (298, 240), 13: (344, 310), 14: (296, 310),
            15: (344, 380), 16: (296, 380),
            17: (344, 395), 19: (344, 390), 20: (296, 395), 22: (296, 390),
            # Left hand: 91=wrist, 95=thumb4, 96=forefinger1, 108=pinky1
            91: (380, 255), 95: (372, 268), 96: (386, 275), 108: (392, 273),
            # Right hand: 112=wrist, 116=thumb4, 117=forefinger1, 129=pinky1
            112: (260, 255), 116: (268, 268), 117: (254, 275), 129: (248, 273),
        }
        for c_idx, (px, py) in coords_px.items():
            kp2d[0, c_idx] = [px, py]
            kp3d[0, c_idx] = [0.0, 0.0, -0.05 if c_idx >= 91 else 0.0]

        det_mock = lambda _img: [[240.0, 60.0, 400.0, 410.0]]
        pose_mock = lambda _img, bboxes=None: (kp3d, scores, None, kp2d)

        img = np.zeros((420, 640, 3), dtype=np.uint8)
        w_list, l_list, _boxes = server.run_rtmw3d_on_bgr(det_mock, pose_mock, img, max_actors=1)
        self.assertEqual(len(w_list), 1)
        w0 = w_list[0]
        l0 = l_list[0]
        self.assertEqual(len(w0), 33)
        for slot in (17, 18, 19, 20, 21, 22):
            self.assertGreater(l0[slot]["visibility"], 0.5, f"Hand slot {slot} not populated")
            self.assertTrue(all(math.isfinite(w0[slot][c]) for c in ("x", "y", "z")))

        # Verify analyze_media_bytes emits rigSignals even on single-image & use_rsi=False scans
        ok, png_buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        raw_png = png_buf.tobytes()

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            orig_get = server.get_rtmw3d_models
            orig_depth = server.DEPTH_ENGINE
            orig_mem = server.RSI_MEMORY_FILE
            orig_dir = server.AI_MEM_DIR
            try:
                server.get_rtmw3d_models = lambda: (det_mock, pose_mock)
                server.DEPTH_ENGINE = None
                server.RSI_MEMORY_FILE = td_path / "rsi_memory.json"
                server.AI_MEM_DIR = td_path

                res_single = server.analyze_media_bytes("frame.png", raw_png, max_actors=1, use_rsi=False, use_depth=False)
                self.assertTrue(res_single["ok"])
                self.assertEqual(res_single["detected_frames"], 1)
                self.assertIn("rigSignals", res_single["frames"][0])
                self.assertEqual(len(res_single["frames"][0]["rigSignals"]), 1)
            finally:
                server.get_rtmw3d_models = orig_get
                server.DEPTH_ENGINE = orig_depth
                server.RSI_MEMORY_FILE = orig_mem
                server.AI_MEM_DIR = orig_dir


if __name__ == "__main__":
    unittest.main(verbosity=2)
