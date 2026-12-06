import copy
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import motion_filters as mf
import rsi_engine


def _axis_angle_quat(axis, angle_rad):
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(1e-12, float(np.linalg.norm(ax)))
    half = 0.5 * angle_rad
    s = math.sin(half)
    return (float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), float(math.cos(half)))


def _make_standing_frame(t: float, root_x: float = 0.0, root_y: float = 0.0, l_foot_y: float = -0.80,
                         r_foot_y: float = -0.80, l_foot_drift_x: float = 0.0,
                         foot_contact=None, cut: bool = False):
    """Build a synthetic 33-landmark frame in MediaPipe worldLandmarks + 2D landmarks."""
    wlm = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(33)]
    l2d = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0} for _ in range(33)]

    def set_pt(idx, sx, sy, sz, vis=0.96):
        # Stage (+X left, +Y up, +Z front) -> MediaPipe worldLandmarks (x, -y, -z)
        wlm[idx] = {"x": float(sx), "y": float(-sy), "z": float(-sz), "visibility": vis}
        # Map root_x into 2D hip anchor_x so _approx_stage_root returns ~root_x
        l2d[idx] = {
            "x": float(0.5 + (sx + root_x) * 0.21),
            "y": float(0.60 - (sy + root_y) * 0.35),
            "z": float(-sz),
            "visibility": vis,
        }

    set_pt(0, 0.0, 0.80, 0.10)
    set_pt(11, 0.20, 0.50, 0.0)
    set_pt(12, -0.20, 0.50, 0.0)
    set_pt(13, 0.22, 0.22, 0.0)
    set_pt(14, -0.22, 0.22, 0.0)
    set_pt(15, 0.22, -0.02, 0.02)
    set_pt(16, -0.22, -0.02, 0.02)
    # Hips, knees, ankles, heels, toes (local relative to root)
    set_pt(23, 0.11, 0.0, 0.0)
    set_pt(24, -0.11, 0.0, 0.0)
    set_pt(25, 0.11, -0.38, 0.06)
    set_pt(26, -0.11, -0.38, 0.06)
    set_pt(27, 0.11 + l_foot_drift_x, l_foot_y, 0.0)
    set_pt(28, -0.11, r_foot_y, 0.0)
    set_pt(29, 0.11 + l_foot_drift_x, l_foot_y - 0.04, -0.05)
    set_pt(30, -0.11, r_foot_y - 0.04, -0.05)
    set_pt(31, 0.11 + l_foot_drift_x, l_foot_y - 0.04, 0.12)
    set_pt(32, -0.11, r_foot_y - 0.04, 0.12)

    fr = {
        "t": round(t, 4),
        "cut": cut,
        "worldLandmarks": [wlm],
        "landmarks": [l2d],
    }
    if foot_contact is not None:
        fr["foot_contact"] = foot_contact
    return fr


class TestMotionFiltersPhase2(unittest.TestCase):
    def test_quaternion_one_euro_cross_pi_no_sign_flip_spike(self):
        """Smooth 720-deg sweep across +/-pi with deliberate sign-flips has max step <= 15 deg/frame."""
        dt = 1.0 / 30.0
        n = 180
        raw_quats = []
        times = []
        for i in range(n):
            ang = (i / 45.0) * math.pi  # 4 deg/frame, crosses +/-pi multiple times
            q = _axis_angle_quat([0.0, 1.0, 0.25], ang)
            # Inject deliberate antipodal sign flips (-q) every few frames and right at +/-pi
            if i % 7 == 0 or abs((ang % (2 * math.pi)) - math.pi) < 0.2:
                q = (-q[0], -q[1], -q[2], -q[3])
            raw_quats.append(q)
            times.append(i * dt)

        filtered = mf.filter_quaternions_1e(raw_quats, times, min_cutoff=1.0, beta=0.8, d_cutoff=1.0)
        self.assertEqual(len(filtered), n)

        max_step_deg = 0.0
        for i in range(n):
            norm = math.sqrt(sum(c * c for c in filtered[i]))
            self.assertAlmostEqual(norm, 1.0, places=5)
            if i > 0:
                step_deg = math.degrees(mf.quat_angle_rad(filtered[i - 1], filtered[i]))
                max_step_deg = max(max_step_deg, step_deg)
                self.assertLessEqual(
                    step_deg, 15.0,
                    f"Spike {step_deg:.2f} deg > 15 deg at frame {i}"
                )
        self.assertLess(max_step_deg, 10.0)

    def test_quaternion_one_euro_static_jitter_reduction_70pct(self):
        """Static pose + high-frequency jitter: One-Euro reduces angular jitter RMS by >= 70%."""
        rng = np.random.default_rng(42)
        dt = 1.0 / 30.0
        n = 180
        base_q = _axis_angle_quat([0.0, 1.0, 0.0], 0.4)
        noisy = []
        times = []
        for i in range(n):
            noise_ang = float(rng.normal(0.0, math.radians(2.5)))
            noise_ax = rng.normal(0.0, 1.0, size=3)
            dq = _axis_angle_quat(noise_ax, noise_ang)
            noisy.append(mf.quat_mul(base_q, dq))
            times.append(i * dt)

        flt = mf.QuaternionOneEuroFilter(min_cutoff=0.5, beta=0.4, d_cutoff=1.0)
        out = [flt.filter(q, t=t) for q, t in zip(noisy, times)]

        # Measure RMS error vs ground-truth base_q after 20-frame warmup
        raw_errs = [math.degrees(mf.quat_angle_rad(base_q, q)) for q in noisy[20:]]
        flt_errs = [math.degrees(mf.quat_angle_rad(base_q, q)) for q in out[20:]]
        rms_raw = math.sqrt(sum(e * e for e in raw_errs) / len(raw_errs))
        rms_flt = math.sqrt(sum(e * e for e in flt_errs) / len(flt_errs))
        reduction = 1.0 - (rms_flt / max(1e-9, rms_raw))
        self.assertGreaterEqual(
            reduction, 0.70,
            f"Expected >= 70% static jitter reduction, got {reduction * 100:.1f}% (raw={rms_raw:.3f} deg, flt={rms_flt:.3f} deg)"
        )

    def test_quaternion_one_euro_fast_impulse_lag_under_2_frames(self):
        """Fast 90-deg punch/jump impulse: One-Euro tracks past 50% target within < 2 frames."""
        dt = 1.0 / 30.0
        q0 = _axis_angle_quat([1.0, 0.0, 0.0], 0.0)
        q1 = _axis_angle_quat([1.0, 0.0, 0.0], math.radians(90.0))
        flt = mf.QuaternionOneEuroFilter(min_cutoff=0.8, beta=1.8, d_cutoff=1.0)

        # Warmup at rest
        for i in range(20):
            flt.filter(q0, t=i * dt)

        # Fast step at frame 20
        lag_frames = None
        for step in range(10):
            q_out = flt.filter(q1, t=(20 + step) * dt)
            rem_deg = math.degrees(mf.quat_angle_rad(q_out, q1))
            if rem_deg < 45.0:  # crossed 50% of 90-deg step
                lag_frames = step
                break

        self.assertIsNotNone(lag_frames)
        self.assertLess(lag_frames, 2, f"Expected fast impulse lag < 2 frames, got {lag_frames}")

    def test_quaternion_one_euro_edge_cases(self):
        """Handles NaN, Inf, zero quat, and reset() without crashing or emitting NaN."""
        flt = mf.QuaternionOneEuroFilter(min_cutoff=1.0, beta=0.5, d_cutoff=1.0)
        q_nan = flt.filter([float("nan"), 0.0, 0.0, 1.0], t=0.0)
        self.assertTrue(all(math.isfinite(c) for c in q_nan))
        q_zero = flt.filter([0.0, 0.0, 0.0, 0.0], t=0.033)
        self.assertAlmostEqual(math.sqrt(sum(c * c for c in q_zero)), 1.0, places=5)
        flt.reset()
        q_after = flt.filter([0.0, 0.7071, 0.0, 0.7071], t=0.1)
        self.assertAlmostEqual(math.sqrt(sum(c * c for c in q_after)), 1.0, places=5)

    def test_two_bone_leg_ik_exact_reach_and_bone_lengths(self):
        """Analytical 2-bone IK hits target < 1e-6 and preserves upper/lower bone lengths."""
        hip = np.array([0.11, 0.0, 0.0])
        knee = np.array([0.11, -0.40, 0.08])
        ankle = np.array([0.11, -0.80, 0.0])
        l1 = float(np.linalg.norm(knee - hip))
        l2 = float(np.linalg.norm(ankle - knee))

        target = np.array([0.15, -0.72, 0.14])
        res = mf.solve_two_bone_leg_ik(hip, knee, ankle, target)
        self.assertTrue(res["reached"])
        self.assertLess(float(np.linalg.norm(res["ankle"] - target)), 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(res["knee"] - hip)), l1, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(res["ankle"] - res["knee"])), l2, places=5)

        # Over-reach target: should clamp cleanly without NaN and report stretch > 0
        far_target = np.array([0.11, -1.50, 0.0])
        res_far = mf.solve_two_bone_leg_ik(hip, knee, ankle, far_target)
        self.assertFalse(res_far["reached"])
        self.assertGreater(res_far["stretch"], 0.5)
        self.assertTrue(np.all(np.isfinite(res_far["knee"])))
        self.assertTrue(np.all(np.isfinite(res_far["ankle"])))

    def test_two_bone_foot_lock_stance_slip_under_0_01_and_smooth_hip_transition(self):
        """
        Full stance -> swing sequence with SMPL foot_contact:
        - Foot slip during stance < 0.01 spatial units
        - No sudden hip (LowerTorso rootDelta) jump during stance -> swing transition
        """
        dt = 1.0 / 30.0
        frames = []
        for i in range(30):
            # Frames 0..14: left foot in stance, raw foot tries to drift +0.015/frame in X
            # Frames 15..29: left foot lifts into swing
            in_stance = i < 15
            drift_x = 0.012 * i if in_stance else 0.18 + 0.015 * (i - 14)
            l_y = -0.80 if in_stance else -0.80 + 0.04 * min(8, i - 14)
            # Also lift hip slightly during late stance to trigger hip height adjustment
            root_y = 0.08 if (8 <= i < 15) else 0.0
            frames.append(
                _make_standing_frame(
                    t=i * dt,
                    root_x=0.0,
                    root_y=root_y,
                    l_foot_y=l_y,
                    r_foot_y=-0.80,
                    l_foot_drift_x=drift_x,
                    foot_contact=[1.0 if in_stance else 0.0, 1.0],
                )
            )

        out, stats = mf.apply_two_bone_foot_lock(copy.deepcopy(frames), z_scale=0.92, transition_frames=4)
        self.assertGreater(stats["contact_frames"], 10)
        self.assertGreater(stats["ik_frames"], 10)

        # Measure left ankle stage-space slip during stance frames (0..14)
        stance_ankles = []
        for i in range(15):
            wlm = out[i]["worldLandmarks"][0]
            l2d = out[i]["landmarks"][0]
            root = mf._approx_stage_root(l2d, wlm)
            rd = out[i]["footLock"][0]["rootDelta"]
            ank_local = mf._r15_xyz(wlm[27], 0.92)
            ank_stage = np.array([
                root[0] + rd[0] + ank_local[0],
                root[1] + rd[1] + ank_local[1],
                root[2] + rd[2] + ank_local[2],
            ])
            stance_ankles.append(ank_stage)

        ref_ank = stance_ankles[0]
        max_slip = max(float(np.linalg.norm(p - ref_ank)) for p in stance_ankles)
        self.assertLess(
            max_slip, 0.01,
            f"Expected foot slip < 0.01 during stance, got {max_slip:.5f}"
        )

        # Check hip rootDelta continuity across stance -> swing transition (frames 13..22)
        root_deltas = [np.array(out[i]["footLock"][0]["rootDelta"]) for i in range(len(out))]
        max_hip_jump = 0.0
        for i in range(13, 23):
            jump = float(np.linalg.norm(root_deltas[i] - root_deltas[i - 1]))
            max_hip_jump = max(max_hip_jump, jump)
        self.assertLess(
            max_hip_jump, 0.05,
            f"Expected smooth hip transition without sudden jump, got {max_hip_jump:.4f}"
        )

    def test_two_bone_foot_lock_rtmw3d_fallback_and_cut_reset(self):
        """RTMW3D height+velocity detection works without foot_contact and resets cleanly on scene cut."""
        dt = 1.0 / 30.0
        frames = []
        for i in range(20):
            frames.append(
                _make_standing_frame(
                    t=i * dt,
                    l_foot_y=-0.80,
                    r_foot_y=-0.80,
                    l_foot_drift_x=0.002 * i,
                    foot_contact=None,
                    cut=(i == 10),
                )
            )
        out, stats = rsi_engine.apply_foot_lock(frames, z_scale=0.92)
        self.assertGreater(stats["contact_frames"], 5)
        self.assertEqual(len(out), 20)
        for fr in out:
            self.assertIn("footLock", fr)
            rd = fr["footLock"][0]["rootDelta"]
            self.assertTrue(all(math.isfinite(c) for c in rd))

    def test_quaternion_one_euro_single_config_static_and_fast_plus_dup_timestamp(self):
        """A single One-Euro config achieves >=70% static jitter reduction AND <2 frame fast lag, and handles duplicate timestamps."""
        rng = np.random.default_rng(42)
        dt = 1.0 / 30.0
        base_q = _axis_angle_quat([0.0, 1.0, 0.0], 0.4)
        noisy = [
            mf.quat_mul(base_q, _axis_angle_quat(rng.normal(0, 1, 3), float(rng.normal(0, math.radians(2.5)))))
            for _ in range(180)
        ]
        cfg = dict(min_cutoff=0.4, beta=1.0, d_cutoff=0.8)

        flt_s = mf.QuaternionOneEuroFilter(**cfg)
        out_s = [flt_s.filter(q, t=i * dt) for i, q in enumerate(noisy)]
        rms_raw = math.sqrt(sum(math.degrees(mf.quat_angle_rad(base_q, q)) ** 2 for q in noisy[20:]) / 160.0)
        rms_flt = math.sqrt(sum(math.degrees(mf.quat_angle_rad(base_q, q)) ** 2 for q in out_s[20:]) / 160.0)
        self.assertGreaterEqual(1.0 - rms_flt / rms_raw, 0.70)

        flt_f = mf.QuaternionOneEuroFilter(**cfg)
        q0 = _axis_angle_quat([1.0, 0.0, 0.0], 0.0)
        q1 = _axis_angle_quat([1.0, 0.0, 0.0], math.radians(90.0))
        for i in range(20):
            flt_f.filter(q0, t=i * dt)
        lag = next(
            (s for s in range(10) if math.degrees(mf.quat_angle_rad(flt_f.filter(q1, t=(20 + s) * dt), q1)) < 45.0),
            99,
        )
        self.assertLess(lag, 2)

        # Duplicate timestamp must not explode angular velocity / next-frame step
        flt_d = mf.QuaternionOneEuroFilter(**cfg)
        flt_d.filter(q0, t=0.0)
        q_small = _axis_angle_quat([0.0, 1.0, 0.0], math.radians(5.0))
        q_out_dup = flt_d.filter(q_small, t=0.0)
        self.assertLess(math.degrees(mf.quat_angle_rad(q0, q_out_dup)), 5.0)
        self.assertTrue(all(math.isfinite(c) for c in q_out_dup))

    def test_two_bone_foot_lock_chatter_continuity_and_horizontal_reach_pull(self):
        """Rapid 1-frame stance/swing chatter does not teleport ankle, and horizontal over-reach pulls rootDelta.x."""
        dt = 1.0 / 30.0
        fc_seq = [1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1]
        frames_c = [
            _make_standing_frame(
                t=i * dt,
                l_foot_y=-0.80,
                r_foot_y=-0.80,
                l_foot_drift_x=0.03 * i,
                foot_contact=[float(fc), 1.0],
            )
            for i, fc in enumerate(fc_seq)
        ]
        out_c, _ = mf.apply_two_bone_foot_lock(copy.deepcopy(frames_c), z_scale=0.92, transition_frames=4)
        ank_xs = []
        for i in range(len(out_c)):
            wlm = out_c[i]["worldLandmarks"][0]
            l2d = out_c[i]["landmarks"][0]
            root = mf._approx_stage_root(l2d, wlm)
            rd = out_c[i]["footLock"][0]["rootDelta"]
            ank = mf._r15_xyz(wlm[27], 0.92)
            ank_xs.append(root[0] + rd[0] + ank[0])
        # Frame 5->6 and 7->8 chatter re-entries must have zero teleport jump (< 0.03)
        self.assertLess(abs(ank_xs[6] - ank_xs[5]), 0.03)
        self.assertLess(abs(ank_xs[8] - ank_xs[7]), 0.03)

        # Horizontal over-reach: compute_hip_adjustment_3d pulls horizontally when r_horiz > reach
        dx, dy, dz = mf.compute_hip_adjustment_3d([0.0, 0.0, 0.0], [([0.95, -0.10, 0.0], 0.80)])
        self.assertGreater(dx, 0.10)
        self.assertLessEqual(dy, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
