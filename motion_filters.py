"""
Independent motion filtering and physical foot-lock IK module.

Provides:
1. One-Euro Filter for 1D scalars, 3D positions (isotropic velocity), and
   Unit Quaternions (Riemannian SO(3) SLERP with hemisphere continuity).
2. Analytical 2-Bone Leg IK + Stance Detection (SMPL foot_contact or
   RTMW3D height+velocity fallback) + Smooth Ease-In/Ease-Out Foot-Lock.
"""

from __future__ import annotations

import copy
import math
from typing import Iterable, Sequence

import numpy as np

# MediaPipe-33 indices
BODY_IDXS = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FOOT_IDXS = [29, 30, 31, 32]
_FOOT_SIDE = {"L": (29, 31, 27), "R": (30, 32, 28)}
_LEG_SIDE = {"L": (23, 25, 27, 29, 31), "R": (24, 26, 28, 30, 32)}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smoothstep(t: float) -> float:
    x = _clamp(float(t), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def alpha_1e(dt: float, cutoff: float) -> float:
    """Smoothing factor alpha in (0, 1] for One-Euro low-pass filter."""
    c = max(1e-4, float(cutoff))
    d = max(1e-4, float(dt))
    tau = 1.0 / (2.0 * math.pi * c)
    return 1.0 / (1.0 + tau / d)


# ---------------------------------------------------------------------------
# Quaternion primitives ([x, y, z, w] convention matching Three.js / rig_solver)
# ---------------------------------------------------------------------------

def quat_normalize(q: Sequence[float]) -> tuple[float, float, float, float]:
    if q is None or len(q) != 4:
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        return (0.0, 0.0, 0.0, 1.0)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (x * inv, y * inv, z * inv, w * inv)


def quat_dot(q1: Sequence[float], q2: Sequence[float]) -> float:
    return q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]


def quat_conj(q: Sequence[float]) -> tuple[float, float, float, float]:
    return (-q[0], -q[1], -q[2], q[3])


def quat_mul(q1: Sequence[float], q2: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_align_hemisphere(
    q_prev: Sequence[float], q_curr: Sequence[float]
) -> tuple[float, float, float, float]:
    """Ensure hemisphere continuity: if dot(q_prev, q_curr) < 0, negate q_curr."""
    qc = quat_normalize(q_curr)
    if quat_dot(q_prev, qc) < 0.0:
        return (-qc[0], -qc[1], -qc[2], -qc[3])
    return qc


def quat_angle_rad(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Geodesic angular distance in [0, pi] between two unit quaternions."""
    a = quat_normalize(q1)
    b = quat_normalize(q2)
    d = min(1.0, abs(quat_dot(a, b)))
    return 2.0 * math.acos(d)


def quat_slerp(
    q1: Sequence[float], q2: Sequence[float], t: float
) -> tuple[float, float, float, float]:
    """Shortest-path SLERP with guaranteed hemisphere continuity."""
    a = quat_normalize(q1)
    b = quat_align_hemisphere(a, q2)
    t = _clamp(float(t), 0.0, 1.0)
    dot = _clamp(quat_dot(a, b), -1.0, 1.0)
    if dot > 0.9995:
        return quat_normalize((
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return quat_normalize((
        a[0] * s0 + b[0] * s1,
        a[1] * s0 + b[1] * s1,
        a[2] * s0 + b[2] * s1,
        a[3] * s0 + b[3] * s1,
    ))


def quat_angular_velocity(
    q_prev: Sequence[float], q_curr: Sequence[float], dt: float
) -> tuple[float, float, float]:
    """3D angular velocity vector (rad/s) from q_prev to q_curr over dt."""
    dt = max(1e-4, float(dt))
    qp = quat_normalize(q_prev)
    qc = quat_align_hemisphere(qp, q_curr)
    q_rel = quat_normalize(quat_mul(quat_conj(qp), qc))
    if q_rel[3] < 0.0:
        q_rel = (-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3])
    v_norm = math.sqrt(q_rel[0] ** 2 + q_rel[1] ** 2 + q_rel[2] ** 2)
    if v_norm < 1e-9:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.atan2(v_norm, q_rel[3])
    scale = (angle / dt) / v_norm
    return (q_rel[0] * scale, q_rel[1] * scale, q_rel[2] * scale)


# ---------------------------------------------------------------------------
# One-Euro Filters (1D, 3D, Quaternion SLERP)
# ---------------------------------------------------------------------------

class OneEuroFilter1D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_hat: float | None = None
        self._dx_hat: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_hat = None
        self._dx_hat = 0.0
        self._t_prev = None

    def filter(
        self,
        x: float,
        t: float | None = None,
        dt: float | None = None,
        min_cutoff_scale: float = 1.0,
    ) -> float:
        x = float(x)
        if not math.isfinite(x):
            return 0.0 if self._x_hat is None else self._x_hat
        if self._x_hat is None:
            self._x_hat = x
            self._dx_hat = 0.0
            self._t_prev = t
            return x
        if dt is None:
            if t is not None and self._t_prev is not None:
                raw_dt = abs(float(t) - float(self._t_prev))
                dt = raw_dt if raw_dt >= 1e-4 else (1.0 / 30.0)
            else:
                dt = 1.0 / 30.0
        else:
            dt = max(1e-4, float(dt))
        self._t_prev = t
        dx = (x - self._x_hat) / dt
        a_d = alpha_1e(dt, self.d_cutoff)
        self._dx_hat = a_d * dx + (1.0 - a_d) * self._dx_hat
        cutoff = self.min_cutoff * max(0.05, float(min_cutoff_scale)) + self.beta * abs(self._dx_hat)
        a_x = alpha_1e(dt, cutoff)
        self._x_hat = a_x * x + (1.0 - a_x) * self._x_hat
        return self._x_hat


class OneEuroFilter3D:
    """Isotropic 3D position One-Euro filter (shared speed cutoff across XYZ)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._p_hat: np.ndarray | None = None
        self._v_hat: np.ndarray = np.zeros(3, dtype=np.float64)
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._p_hat = None
        self._v_hat = np.zeros(3, dtype=np.float64)
        self._t_prev = None

    def filter(
        self,
        pos: Sequence[float],
        t: float | None = None,
        dt: float | None = None,
        min_cutoff_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        p = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
        if not np.all(np.isfinite(p)):
            if self._p_hat is None:
                return (0.0, 0.0, 0.0)
            return (float(self._p_hat[0]), float(self._p_hat[1]), float(self._p_hat[2]))
        if self._p_hat is None:
            self._p_hat = p.copy()
            self._v_hat = np.zeros(3, dtype=np.float64)
            self._t_prev = t
            return (float(p[0]), float(p[1]), float(p[2]))
        if dt is None:
            if t is not None and self._t_prev is not None:
                raw_dt = abs(float(t) - float(self._t_prev))
                dt = raw_dt if raw_dt >= 1e-4 else (1.0 / 30.0)
            else:
                dt = 1.0 / 30.0
        else:
            dt = max(1e-4, float(dt))
        self._t_prev = t
        v = (p - self._p_hat) / dt
        a_d = alpha_1e(dt, self.d_cutoff)
        self._v_hat = a_d * v + (1.0 - a_d) * self._v_hat
        speed = float(np.linalg.norm(self._v_hat))
        cutoff = self.min_cutoff * max(0.05, float(min_cutoff_scale)) + self.beta * speed
        a_x = alpha_1e(dt, cutoff)
        self._p_hat = a_x * p + (1.0 - a_x) * self._p_hat
        return (float(self._p_hat[0]), float(self._p_hat[1]), float(self._p_hat[2]))


class QuaternionOneEuroFilter:
    """
    Riemannian One-Euro Filter on SO(3) using SLERP with mandatory hemisphere
    continuity (dot(q_prev, q_curr) < 0 -> negate q_curr) to eliminate +/-pi flips.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._q_hat: tuple[float, float, float, float] | None = None
        self._omega_hat: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._q_hat = None
        self._omega_hat = (0.0, 0.0, 0.0)
        self._t_prev = None

    def filter(
        self,
        q: Sequence[float],
        t: float | None = None,
        dt: float | None = None,
        min_cutoff_scale: float = 1.0,
    ) -> tuple[float, float, float, float]:
        qn = quat_normalize(q)
        if self._q_hat is None:
            self._q_hat = qn
            self._omega_hat = (0.0, 0.0, 0.0)
            self._t_prev = t
            return qn
        if dt is None:
            if t is not None and self._t_prev is not None:
                raw_dt = abs(float(t) - float(self._t_prev))
                dt = raw_dt if raw_dt >= 1e-4 else (1.0 / 30.0)
            else:
                dt = 1.0 / 30.0
        else:
            dt = max(1e-4, float(dt))
        self._t_prev = t

        q_hemi = quat_align_hemisphere(self._q_hat, qn)
        omega = quat_angular_velocity(self._q_hat, q_hemi, dt)
        a_d = alpha_1e(dt, self.d_cutoff)
        self._omega_hat = (
            a_d * omega[0] + (1.0 - a_d) * self._omega_hat[0],
            a_d * omega[1] + (1.0 - a_d) * self._omega_hat[1],
            a_d * omega[2] + (1.0 - a_d) * self._omega_hat[2],
        )
        ang_speed = math.sqrt(
            self._omega_hat[0] ** 2 + self._omega_hat[1] ** 2 + self._omega_hat[2] ** 2
        )
        cutoff = self.min_cutoff * max(0.05, float(min_cutoff_scale)) + self.beta * ang_speed
        a_q = alpha_1e(dt, cutoff)
        self._q_hat = quat_slerp(self._q_hat, q_hemi, a_q)
        return self._q_hat


def one_euro_1d(
    vals: Sequence[float],
    times: Sequence[float],
    vis_list: Sequence[float] | None = None,
    min_cutoff: float = 1.0,
    beta: float = 0.5,
    d_cutoff: float = 1.0,
) -> list[float]:
    n = len(vals)
    if n < 2:
        return list(vals)
    flt = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    out = []
    for i in range(n):
        scale = 0.55 if (vis_list is not None and vis_list[i] < 0.50) else 1.0
        dt = None if i == 0 else max(0.016, abs(float(times[i]) - float(times[i - 1])))
        out.append(flt.filter(vals[i], t=float(times[i]), dt=dt, min_cutoff_scale=scale))
    return out


def filter_positions_1e(
    points: Sequence[Sequence[float]],
    times: Sequence[float] | None = None,
    min_cutoff: float = 1.0,
    beta: float = 0.5,
    d_cutoff: float = 1.0,
    bidirectional: bool = False,
) -> list[tuple[float, float, float]]:
    n = len(points)
    if n < 2:
        return [tuple(float(c) for c in p) for p in points]
    ts = list(times) if times is not None else [i / 30.0 for i in range(n)]
    flt_f = OneEuroFilter3D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    fwd = [flt_f.filter(points[i], t=ts[i]) for i in range(n)]
    if not bidirectional:
        return fwd
    flt_b = OneEuroFilter3D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    bwd = [flt_b.filter(points[i], t=ts[i]) for i in range(n - 1, -1, -1)]
    bwd.reverse()
    return [
        (0.5 * (fwd[i][0] + bwd[i][0]), 0.5 * (fwd[i][1] + bwd[i][1]), 0.5 * (fwd[i][2] + bwd[i][2]))
        for i in range(n)
    ]


def filter_quaternions_1e(
    quats: Sequence[Sequence[float]],
    times: Sequence[float] | None = None,
    min_cutoff: float = 1.0,
    beta: float = 0.5,
    d_cutoff: float = 1.0,
    bidirectional: bool = False,
) -> list[tuple[float, float, float, float]]:
    n = len(quats)
    if n < 2:
        return [quat_normalize(q) for q in quats]
    ts = list(times) if times is not None else [i / 30.0 for i in range(n)]
    flt_f = QuaternionOneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    fwd = [flt_f.filter(quats[i], t=ts[i]) for i in range(n)]
    if not bidirectional:
        return fwd
    flt_b = QuaternionOneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    bwd = [flt_b.filter(quats[i], t=ts[i]) for i in range(n - 1, -1, -1)]
    bwd.reverse()
    out = []
    prev = None
    for i in range(n):
        q_mid = quat_slerp(fwd[i], bwd[i], 0.5)
        if prev is not None:
            q_mid = quat_align_hemisphere(prev, q_mid)
        prev = q_mid
        out.append(q_mid)
    return out


def _motion_1e_params(motion_tag: str) -> tuple[float, float, float]:
    if motion_tag == "SLOW_TALK":
        return (0.85, 0.35, 1.0)
    if motion_tag == "FAST_ACTION":
        return (1.95, 1.30, 1.0)
    return (1.35, 0.75, 1.0)


def _frame_actor_ids(fr: dict) -> list[int]:
    wlms = fr.get("worldLandmarks") or []
    aids = fr.get("actor_ids")
    if isinstance(aids, list) and len(aids) == len(wlms):
        return [int(a) for a in aids]
    return list(range(len(wlms)))


def _find_actor_slot(fr: dict, actor_id: int) -> int | None:
    wlms = fr.get("worldLandmarks") or []
    l2ds = fr.get("landmarks") or []
    n_avail = min(len(wlms), len(l2ds))
    if n_avail == 0:
        return None
    aids = fr.get("actor_ids")
    if isinstance(aids, list) and len(aids) == len(wlms):
        for pos, aid in enumerate(aids):
            if int(aid) == actor_id and pos < n_avail:
                return pos
        return None
    return actor_id if 0 <= actor_id < n_avail else None


def apply_bidirectional_one_euro(
    frames: list,
    motion_tag: str = "NORMAL_DANCE",
    min_cutoff: float | None = None,
    beta: float | None = None,
    d_cutoff: float = 1.0,
) -> list:
    """
    Bidirectional One-Euro Filter over 3D worldLandmarks (and optional SMPL
    quaternions) segmented by scene cuts and grouped by stable `actor_id`.
    """
    n = len(frames)
    if n < 3:
        return frames
    def_mc, def_b, def_dc = _motion_1e_params(motion_tag)
    mc = def_mc if min_cutoff is None else float(min_cutoff)
    bt = def_b if beta is None else float(beta)
    dc = def_dc if d_cutoff is None else float(d_cutoff)

    out = copy.deepcopy(frames)
    segments = _split_cut_segments(out)

    for s0, s1 in segments:
        if s1 - s0 < 3:
            continue
        seg_aids = sorted({aid for k in range(s0, s1) for aid in _frame_actor_ids(out[k])})
        for aid in seg_aids:
            run: list[tuple[int, int]] = []
            for k in range(s0, s1 + 1):
                slot = _find_actor_slot(out[k], aid) if k < s1 else None
                if slot is not None:
                    run.append((k, slot))
                else:
                    if len(run) >= 3:
                        _filter_actor_landmark_run_slots(out, run, (*BODY_IDXS, *FOOT_IDXS), mc, bt, dc)
                    run = []

        # Also filter SMPL quaternions per segment if present on frames
        _filter_smpl_segment(out, s0, s1, mc, bt, dc)

    return out


def _split_cut_segments(frames: list) -> list[tuple[int, int]]:
    n = len(frames)
    if n == 0:
        return []
    segments = []
    start_i = 0
    for i in range(1, n):
        if frames[i].get("cut"):
            segments.append((start_i, i))
            start_i = i
    segments.append((start_i, n))
    return segments


def _filter_actor_landmark_run_slots(
    frames: list,
    run_slots: list[tuple[int, int]],
    joint_idxs: Iterable[int],
    min_cutoff: float,
    beta: float,
    d_cutoff: float,
) -> None:
    if not run_slots:
        return
    f0, s0 = run_slots[0]
    w0_len = len(frames[f0]["worldLandmarks"][s0])
    for j in joint_idxs:
        if j >= w0_len:
            continue
        valid_pairs = [
            (idx, slot)
            for idx, slot in run_slots
            if j < len(frames[idx]["landmarks"][slot])
            and float(frames[idx]["landmarks"][slot][j].get("visibility", 0.0)) >= 0.30
        ]
        if len(valid_pairs) < 3:
            continue
        times_v = [float(frames[idx].get("t", idx * 0.05)) for idx, _ in valid_pairs]
        vis_v = [float(frames[idx]["landmarks"][slot][j].get("visibility", 0.0)) for idx, slot in valid_pairs]
        for coord in ("x", "y", "z"):
            raw_v = [float(frames[idx]["worldLandmarks"][slot][j][coord]) for idx, slot in valid_pairs]
            fwd = one_euro_1d(raw_v, times_v, vis_v, min_cutoff, beta, d_cutoff)
            bwd = one_euro_1d(
                list(reversed(raw_v)),
                list(reversed(times_v)),
                list(reversed(vis_v)),
                min_cutoff,
                beta,
                d_cutoff,
            )
            bwd.reverse()
            for pos, (idx, slot) in enumerate(valid_pairs):
                frames[idx]["worldLandmarks"][slot][j][coord] = round(0.5 * (fwd[pos] + bwd[pos]), 4)


def _filter_actor_landmark_run(
    frames: list,
    run: list[int],
    a_idx: int,
    joint_idxs: Iterable[int],
    min_cutoff: float,
    beta: float,
    d_cutoff: float,
) -> None:
    _filter_actor_landmark_run_slots(
        frames, [(idx, a_idx) for idx in run], joint_idxs, min_cutoff, beta, d_cutoff
    )


def _filter_smpl_segment(
    frames: list, s0: int, s1: int, min_cutoff: float, beta: float, d_cutoff: float
) -> None:
    """Filter SMPL quaternion dicts if attached on frames (fr['smpl']['quats'] or fr['smpl_quats'])."""
    smpl_idxs = [
        i for i in range(s0, s1)
        if isinstance(frames[i].get("smpl"), dict) and isinstance(frames[i]["smpl"].get("quats"), dict)
    ]
    if len(smpl_idxs) < 3:
        return
    times = [float(frames[i].get("t", i / 30.0)) for i in smpl_idxs]
    joint_keys = list(frames[smpl_idxs[0]]["smpl"]["quats"].keys())
    for jk in joint_keys:
        seq = []
        valid_pos = []
        for pos, fi in enumerate(smpl_idxs):
            q = frames[fi]["smpl"]["quats"].get(jk)
            if isinstance(q, (list, tuple)) and len(q) == 4:
                seq.append(q)
                valid_pos.append(pos)
        if len(seq) < 3:
            continue
        t_sub = [times[p] for p in valid_pos]
        filtered = filter_quaternions_1e(seq, t_sub, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff, bidirectional=True)
        for p, qf in zip(valid_pos, filtered):
            fi = smpl_idxs[p]
            frames[fi]["smpl"]["quats"][jk] = [round(c, 5) for c in qf]


# ---------------------------------------------------------------------------
# Analytical 2-Bone Leg IK & Foot-Lock Anti-Slide
# ---------------------------------------------------------------------------

def solve_two_bone_leg_ik(
    hip: Sequence[float],
    knee: Sequence[float],
    ankle: Sequence[float],
    target_ankle: Sequence[float],
    pole_hint: Sequence[float] | None = None,
    upper_len: float | None = None,
    lower_len: float | None = None,
) -> dict:
    """
    Analytical 2-bone Leg IK (hip -> knee -> ankle) in 3D stage space (+X left, +Y up, +Z front).
    Preserves thigh/shin bone lengths and guarantees exact target placement when within reach.
    """
    h = np.asarray(hip, dtype=np.float64)
    k = np.asarray(knee, dtype=np.float64)
    a = np.asarray(ankle, dtype=np.float64)
    tgt = np.asarray(target_ankle, dtype=np.float64)

    l1 = float(upper_len) if upper_len is not None else float(np.linalg.norm(k - h))
    l2 = float(lower_len) if lower_len is not None else float(np.linalg.norm(a - k))
    l1 = max(1e-4, l1)
    l2 = max(1e-4, l2)

    vec = tgt - h
    raw_dist = float(np.linalg.norm(vec))
    min_d = abs(l1 - l2) + 1e-4
    max_d = (l1 + l2) - 1e-4
    if raw_dist < 1e-7:
        dir_n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        dir_n = vec / raw_dist

    dist = _clamp(raw_dist, min_d, max_d)
    reached = (min_d <= raw_dist <= max_d)

    # Knee bend pole vector orthogonal to hip->target axis
    if pole_hint is not None:
        pole = np.asarray(pole_hint, dtype=np.float64)
    else:
        pole = k - h
    pole_ortho = pole - np.dot(pole, dir_n) * dir_n
    p_norm = float(np.linalg.norm(pole_ortho))
    if p_norm < 1e-6:
        # Default knee bends forward (+Z in R15 stage space)
        fb = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pole_ortho = fb - np.dot(fb, dir_n) * dir_n
        p_norm = float(np.linalg.norm(pole_ortho))
        if p_norm < 1e-6:
            fb = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            pole_ortho = fb - np.dot(fb, dir_n) * dir_n
            p_norm = float(np.linalg.norm(pole_ortho))
    pole_ortho = pole_ortho / max(1e-9, p_norm)

    cos_a = _clamp((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    new_knee = h + dir_n * (l1 * cos_a) + pole_ortho * (l1 * sin_a)
    new_ankle = h + dir_n * dist
    stretch = max(0.0, raw_dist - max_d)

    return {
        "knee": new_knee,
        "ankle": new_ankle,
        "reached": reached,
        "stretch": stretch,
        "upper_len": l1,
        "lower_len": l2,
    }


def compute_hip_adjustment_3d(
    hip_pos: Sequence[float],
    active_targets: Sequence[tuple[Sequence[float], float]],
    max_drop: float = 0.28,
    max_horiz: float = 0.40,
) -> tuple[float, float, float]:
    """
    Compute 3D LowerTorso/hip offset (dx, dy, dz) so no planted leg is
    stretched past its maximum bone reach (upper_len + lower_len).
    Prefers vertical drop (dy <= 0); when horizontal distance alone exceeds
    reach, also pulls horizontally along the hip->target vector (clamped by max_horiz).
    """
    if not active_targets:
        return (0.0, 0.0, 0.0)
    hx, hy, hz = float(hip_pos[0]), float(hip_pos[1]), float(hip_pos[2])
    need_dx = 0.0
    need_dy = 0.0
    need_dz = 0.0
    for target, max_reach in active_targets:
        tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
        dx = tx - hx
        dy = ty - hy
        dz = tz - hz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        safe_reach = max(1e-3, float(max_reach) * 0.992)
        if dist > safe_reach:
            r_horiz = math.hypot(dx, dz)
            if r_horiz < safe_reach:
                req_y = ty + math.sqrt(max(0.0, safe_reach * safe_reach - r_horiz * r_horiz))
                dy_fix = req_y - hy
                if dy_fix < need_dy:
                    need_dy = dy_fix
            else:
                # Pull horizontally so r_horiz fits comfortably within safe_reach, and drop vertically to match
                pull = r_horiz - safe_reach * 0.96
                ux = dx / max(1e-9, r_horiz)
                uz = dz / max(1e-9, r_horiz)
                px = ux * pull
                pz = uz * pull
                if abs(px) > abs(need_dx):
                    need_dx = px
                if abs(pz) > abs(need_dz):
                    need_dz = pz
                rem_h = max(0.0, r_horiz - pull)
                req_y = ty + math.sqrt(max(0.0, safe_reach * safe_reach - rem_h * rem_h))
                dy_fix = req_y - hy
                if dy_fix < need_dy:
                    need_dy = dy_fix
    return (
        _clamp(need_dx, -abs(max_horiz), abs(max_horiz)),
        _clamp(need_dy, -abs(max_drop), 0.0),
        _clamp(need_dz, -abs(max_horiz), abs(max_horiz)),
    )


def compute_hip_height_adjustment(
    hip_pos: Sequence[float],
    active_targets: Sequence[tuple[Sequence[float], float]],
    max_drop: float = 0.28,
) -> float:
    """
    Compute vertical LowerTorso/hip offset delta_y <= 0 so no planted leg is
    stretched past its maximum bone reach (upper_len + lower_len).
    """
    _, dy, _ = compute_hip_adjustment_3d(hip_pos, active_targets, max_drop=max_drop, max_horiz=0.0)
    return dy


def _lm_vis(lm, idx: int) -> float:
    if not lm or idx >= len(lm):
        return 0.0
    try:
        return float(lm[idx].get("visibility", 0.0))
    except Exception:
        return 0.0


def _r15_xyz(lm, z_scale: float) -> tuple[float, float, float]:
    return (
        float(lm.get("x", 0.0)),
        -float(lm.get("y", 0.0)),
        -float(lm.get("z", 0.0)) * float(z_scale),
    )


def _write_r15_to_wlm(lm_entry: dict, pt_r15: Sequence[float], z_scale: float) -> None:
    zs = max(1e-4, float(z_scale))
    lm_entry["x"] = round(float(pt_r15[0]), 4)
    lm_entry["y"] = round(-float(pt_r15[1]), 4)
    lm_entry["z"] = round(-float(pt_r15[2]) / zs, 4)


def _knee_bend_rad(wlm, hip_i: int, knee_i: int, ank_i: int):
    if any(_lm_vis(wlm, i) < 0.34 for i in (hip_i, knee_i, ank_i)):
        return None
    hip = np.array(_r15_xyz(wlm[hip_i], 1.0))
    knee = np.array(_r15_xyz(wlm[knee_i], 1.0))
    ank = np.array(_r15_xyz(wlm[ank_i], 1.0))
    v1, v2 = hip - knee, ank - knee
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return None
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return max(0.0, math.pi - math.acos(cos))


def _squat_drop(wlm) -> float:
    bends = [b for b in (_knee_bend_rad(wlm, 23, 25, 27), _knee_bend_rad(wlm, 24, 26, 28)) if b is not None]
    if not bends:
        return 0.0
    avg = float(sum(bends) / len(bends))
    return -_clamp((1.0 - math.cos(avg * 0.68)) * 0.72, 0.0, 0.58)


def _approx_stage_root(l2d, wlm):
    if not l2d or _lm_vis(l2d, 23) < 0.36 or _lm_vis(l2d, 24) < 0.36:
        return None
    pts = [p for p in l2d if float(p.get("visibility", 0.0)) > 0.34]
    if not pts:
        return None
    max_y = max(float(p["y"]) for p in pts)
    min_y = min(float(p["y"]) for p in pts)
    h_ratio = _clamp(max_y - min_y, 0.14, 1.0)
    anchor_x = 0.5 * (float(l2d[23]["x"]) + float(l2d[24]["x"]))
    anchor_y = 0.5 * (float(l2d[23]["y"]) + float(l2d[24]["y"]))
    has_feet = _lm_vis(l2d, 27) >= 0.38 or _lm_vis(l2d, 28) >= 0.38
    z_depth = _clamp((max_y - 0.85) * 2.8, -1.8, 0.8) if has_feet else _clamp((0.52 - h_ratio) * 3.8, -2.8, 0.9)
    x_world = (anchor_x - 0.5) * (4.6 + max(0.0, -z_depth) * 0.65)
    y_world = _clamp((0.60 - anchor_y) * 0.55 + _squat_drop(wlm), -0.58, 0.55)
    return (x_world, y_world, z_depth)


def _foot_sample(wlm, l2d, side: str, z_scale: float):
    heel_i, toe_i, ank_i = _FOOT_SIDE[side]
    cands = []
    for kind, idx in (("heel", heel_i), ("toe", toe_i), ("ankle", ank_i)):
        vis = min(_lm_vis(wlm, idx), _lm_vis(l2d, idx) if l2d else 1.0)
        if vis >= 0.34:
            cands.append((kind, _r15_xyz(wlm[idx], z_scale)))
    if not cands:
        return None
    track = next((pt for kind, pt in cands if kind == "ankle"), None)
    if track is None:
        track = next((pt for kind, pt in cands if kind == "heel"), cands[0][1])
    return track, min(pt[1] for _, pt in cands)


def _extract_smpl_foot_contact(fr: dict, a_idx: int) -> dict[str, bool] | None:
    """Read SMPL foot_contact if present on frame (supports [L, R], {'L','R'}, or per-actor list)."""
    raw = fr.get("foot_contact")
    if raw is None and isinstance(fr.get("smpl"), dict):
        raw = fr["smpl"].get("foot_contact")
    if raw is None:
        return None
    if isinstance(raw, list) and raw and isinstance(raw[0], (list, dict)):
        raw = raw[a_idx] if a_idx < len(raw) else None
    if raw is None:
        return None
    if isinstance(raw, dict):
        lv = raw.get("L", raw.get("left", 0.0))
        rv = raw.get("R", raw.get("right", 0.0))
        return {"L": float(lv) >= 0.5, "R": float(rv) >= 0.5}
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return {"L": float(raw[0]) >= 0.5, "R": float(raw[1]) >= 0.5}
    return None


def _blank_foot_lock() -> dict:
    return {
        "groundY": None,
        "rootDelta": [0.0, 0.0, 0.0],
        "contactL": False,
        "contactR": False,
        "blend": 0.0,
        "ikApplied": False,
    }


def _smooth_feet(frames: list, s0: int, s1: int, actor_id: int, motion_tag: str) -> None:
    mc, bt, dc = _motion_1e_params(motion_tag)
    run_slots: list[tuple[int, int]] = []
    for i in range(s0, s1):
        slot = _find_actor_slot(frames[i], actor_id)
        if slot is not None:
            run_slots.append((i, slot))
    if len(run_slots) < 3:
        return
    _filter_actor_landmark_run_slots(frames, run_slots, FOOT_IDXS, mc, bt, dc)


def apply_two_bone_foot_lock(
    frames: list,
    z_scale: float = 0.92,
    motion_tag: str = "NORMAL_DANCE",
    transition_frames: int = 4,
    apply_ik_to_landmarks: bool = True,
) -> tuple[list, dict]:
    """
    2-Bone Foot-Lock IK & Anti-Slide:
    - Detects stance via SMPL `foot_contact` (if present) or height + velocity hysteresis.
    - Pins planted foot in stage space with analytical 2-bone Leg IK (hip->knee->ankle)
      + LowerTorso height adjustment when leg would over-stretch.
    - Uses a smooth ease-in/ease-out transition window (3-5 frames) on stance -> swing
      so hip and knee trajectories never jump abruptly.
    - Groups tracks by stable `actor_id` when present so single-actor occlusion never
      cross-contaminates another actor's foot-lock state.
    """
    z_scale = max(0.85, float(z_scale))
    trans_n = max(3, min(5, int(transition_frames)))
    n = len(frames)
    stats = {"contact_frames": 0, "ik_frames": 0, "mean_abs_delta": 0.0, "actors": 0}
    if n == 0:
        return frames, stats

    segments = _split_cut_segments(frames)
    all_aids = sorted({aid for fr in frames for aid in _frame_actor_ids(fr)})
    abs_sum = 0.0
    abs_n = 0

    enter_h, exit_h = 0.06, 0.12
    enter_v, exit_v = 0.55, 1.15
    hold_n = 2
    lim = (0.40, 0.24, 0.40)

    for fr in frames:
        wlms = fr.get("worldLandmarks") or []
        locks = fr.setdefault("footLock", [])
        while len(locks) < len(wlms):
            locks.append(_blank_foot_lock())

    for aid in all_aids:
        stats["actors"] += 1
        for s0, s1 in segments:
            _smooth_feet(frames, s0, s1, aid, motion_tag)
            heights = []
            for i in range(s0, s1):
                slot = _find_actor_slot(frames[i], aid)
                if slot is None:
                    continue
                wlms = frames[i].get("worldLandmarks") or []
                l2ds = frames[i].get("landmarks") or []
                for side in ("L", "R"):
                    sample = _foot_sample(wlms[slot], l2ds[slot], side, z_scale)
                    if sample is not None:
                        heights.append(sample[1])
            ground_y = float(np.percentile(heights, 12)) if len(heights) >= 4 else None

            state = {
                side: {
                    "on": False,
                    "arm": 0,
                    "exit_arm": 0,
                    "lock": None,
                    "last_tgt": None,
                    "prev": None,
                    "prev_t": None,
                    "spd": 0.0,
                    "release_step": 0,
                    "weight": 0.0,
                }
                for side in ("L", "R")
            }
            prev_ik_root_delta = np.zeros(3, dtype=np.float64)

            for i in range(s0, s1):
                fr = frames[i]
                locks = fr.setdefault("footLock", [])
                wlms = fr.get("worldLandmarks") or []
                l2ds = fr.get("landmarks") or []
                slot = _find_actor_slot(fr, aid)
                present = slot is not None
                if present:
                    while len(locks) <= slot:
                        locks.append(_blank_foot_lock())
                root = _approx_stage_root(l2ds[slot], wlms[slot]) if present else None
                t = float(fr.get("t", i * (1.0 / 30.0)))
                smpl_fc = _extract_smpl_foot_contact(fr, slot) if present else None

                contacts = {"L": False, "R": False}
                side_targets: dict[str, tuple[np.ndarray, float]] = {}

                for side in ("L", "R"):
                    st = state[side]
                    sample = _foot_sample(wlms[slot], l2ds[slot], side, z_scale) if present and root is not None else None
                    if sample is None or root is None or (ground_y is None and smpl_fc is None):
                        if st["on"]:
                            st["on"] = False
                            st["release_step"] = 1
                        st["arm"] = 0
                        st["prev"] = None
                        if st["release_step"] > 0 and st["release_step"] <= trans_n:
                            st["weight"] = smoothstep(1.0 - st["release_step"] / float(trans_n + 1))
                            st["release_step"] += 1
                        else:
                            st["weight"] = 0.0
                            st["release_step"] = 0
                        continue

                    pt, height = sample
                    stage = np.array([root[0] + pt[0], root[1] + pt[1], root[2] + pt[2]], dtype=np.float64)
                    speed = 0.0
                    if st["prev"] is not None and st["prev_t"] is not None:
                        dt = max(1e-3, abs(t - st["prev_t"]))
                        speed = float(np.linalg.norm(stage - st["prev"])) / dt
                    st["spd"] = speed if st["prev"] is None else (0.45 * st["spd"] + 0.55 * speed)

                    if smpl_fc is not None:
                        is_contact = bool(smpl_fc[side])
                        if is_contact and not st["on"]:
                            st["on"] = True
                            # If re-entering stance during active release window (rapid chatter),
                            # preserve continuity from last applied target instead of teleporting.
                            if st["release_step"] > 0 and st["last_tgt"] is not None:
                                st["lock"] = st["last_tgt"].copy()
                            else:
                                st["lock"] = stage.copy()
                            st["release_step"] = 0
                        elif not is_contact and st["on"]:
                            st["on"] = False
                            st["release_step"] = 1
                    else:
                        if not st["on"]:
                            st["exit_arm"] = 0
                            if height <= ground_y + enter_h and st["spd"] <= enter_v:
                                st["arm"] += 1
                            else:
                                st["arm"] = 0
                            if st["arm"] >= hold_n:
                                st["on"] = True
                                if st["release_step"] > 0 and st["last_tgt"] is not None:
                                    st["lock"] = st["last_tgt"].copy()
                                else:
                                    st["lock"] = stage.copy()
                                st["release_step"] = 0
                        elif height > ground_y + exit_h or st["spd"] > exit_v:
                            st["exit_arm"] += 1
                            if st["exit_arm"] >= hold_n:
                                st["on"] = False
                                st["arm"] = 0
                                st["release_step"] = 1
                        else:
                            st["exit_arm"] = 0

                    if st["on"] and st["lock"] is not None:
                        st["weight"] = 1.0
                        contacts[side] = True
                        tgt = st["lock"].copy()
                        st["last_tgt"] = tgt
                        side_targets[side] = (tgt, 1.0)
                    elif st["release_step"] > 0 and st["release_step"] <= trans_n and st["lock"] is not None:
                        w = smoothstep(1.0 - st["release_step"] / float(trans_n + 1))
                        st["weight"] = w
                        st["release_step"] += 1
                        blended_tgt = stage * (1.0 - w) + st["lock"] * w
                        st["last_tgt"] = blended_tgt.copy()
                        side_targets[side] = (blended_tgt, w)
                    else:
                        st["weight"] = 0.0
                        st["release_step"] = 0
                        st["last_tgt"] = None

                    st["prev"] = stage
                    st["prev_t"] = t

                # Compute LowerTorso hip 3D adjustment (primarily vertical drop, plus horizontal
                # pull when extreme horizontal drift exceeds leg reach) so stance legs never over-stretch.
                hip_delta_3d = np.zeros(3, dtype=np.float64)
                if present and root is not None and side_targets:
                    wlm = wlms[slot]
                    root_arr = np.array(root, dtype=np.float64)
                    for side, (tgt_stage, w) in side_targets.items():
                        hip_i, knee_i, ank_i, _, _ = _LEG_SIDE[side]
                        if min(_lm_vis(wlm, hip_i), _lm_vis(wlm, knee_i), _lm_vis(wlm, ank_i)) < 0.34:
                            continue
                        h_stage = root_arr + np.array(_r15_xyz(wlm[hip_i], z_scale), dtype=np.float64)
                        k_stage = root_arr + np.array(_r15_xyz(wlm[knee_i], z_scale), dtype=np.float64)
                        a_stage = root_arr + np.array(_r15_xyz(wlm[ank_i], z_scale), dtype=np.float64)
                        max_reach = float(np.linalg.norm(k_stage - h_stage) + np.linalg.norm(a_stage - k_stage))
                        dx_s, dy_s, dz_s = compute_hip_adjustment_3d(
                            h_stage, [(tgt_stage, max_reach)], max_drop=lim[1], max_horiz=lim[0]
                        )
                        dx_s *= w
                        dy_s *= w
                        dz_s *= w
                        if abs(dx_s) > abs(hip_delta_3d[0]):
                            hip_delta_3d[0] = dx_s
                        if dy_s < hip_delta_3d[1]:
                            hip_delta_3d[1] = dy_s
                        if abs(dz_s) > abs(hip_delta_3d[2]):
                            hip_delta_3d[2] = dz_s

                # Smooth IK rootDelta transition:
                # - During stance, allow immediate reach-preserving adjustment so planted foot stays pinned,
                #   while smoothing recovery smoothly over transition_frames.
                # - Track prev_ik_root_delta separately from squat_shift_y compensation so frame i's
                #   landmark knee-bend squat compensation never leaks into frame i+1.
                target_root_delta = np.array([
                    _clamp(float(hip_delta_3d[0]), -lim[0], lim[0]),
                    _clamp(float(hip_delta_3d[1]), -lim[1], lim[1]),
                    _clamp(float(hip_delta_3d[2]), -lim[2], lim[2]),
                ], dtype=np.float64)
                max_w = max((st["weight"] for st in state.values()), default=0.0)
                if contacts["L"] or contacts["R"]:
                    step_blend = 1.0 / float(trans_n + 1)
                    ik_root_delta = prev_ik_root_delta * (1.0 - step_blend) + target_root_delta * step_blend
                    if target_root_delta[1] < ik_root_delta[1]:
                        ik_root_delta[1] = target_root_delta[1]
                    if abs(target_root_delta[0]) > abs(ik_root_delta[0]):
                        ik_root_delta[0] = target_root_delta[0]
                    if abs(target_root_delta[2]) > abs(ik_root_delta[2]):
                        ik_root_delta[2] = target_root_delta[2]
                elif max_w > 0.0:
                    step_blend = 1.0 / float(trans_n + 1)
                    ik_root_delta = prev_ik_root_delta * (1.0 - step_blend) + target_root_delta * step_blend
                else:
                    ik_root_delta = prev_ik_root_delta * 0.5
                    if float(np.linalg.norm(ik_root_delta)) < 1e-4:
                        ik_root_delta = np.zeros(3, dtype=np.float64)

                prev_ik_root_delta = ik_root_delta.copy()
                emitted_root_delta = ik_root_delta.copy()

                # Apply analytical 2-bone Leg IK in stage space and write back to worldLandmarks
                ik_applied = False
                if apply_ik_to_landmarks and present and root is not None and side_targets:
                    wlm = wlms[slot]
                    old_root_y = float(root[1])
                    adj_root = np.array(root, dtype=np.float64) + ik_root_delta
                    for side, (tgt_stage, w) in side_targets.items():
                        hip_i, knee_i, ank_i, heel_i, toe_i = _LEG_SIDE[side]
                        if min(_lm_vis(wlm, hip_i), _lm_vis(wlm, knee_i), _lm_vis(wlm, ank_i)) < 0.34:
                            continue
                        h_stage = adj_root + np.array(_r15_xyz(wlm[hip_i], z_scale), dtype=np.float64)
                        k_stage = adj_root + np.array(_r15_xyz(wlm[knee_i], z_scale), dtype=np.float64)
                        a_stage = adj_root + np.array(_r15_xyz(wlm[ank_i], z_scale), dtype=np.float64)

                        ik = solve_two_bone_leg_ik(h_stage, k_stage, a_stage, tgt_stage)
                        new_knee_local = ik["knee"] - adj_root
                        new_ank_local = ik["ankle"] - adj_root
                        ank_shift_local = new_ank_local - (a_stage - adj_root)

                        _write_r15_to_wlm(wlm[knee_i], new_knee_local, z_scale)
                        _write_r15_to_wlm(wlm[ank_i], new_ank_local, z_scale)
                        for f_idx in (heel_i, toe_i):
                            if f_idx < len(wlm) and _lm_vis(wlm, f_idx) >= 0.30:
                                f_local = np.array(_r15_xyz(wlm[f_idx], z_scale), dtype=np.float64) + ank_shift_local
                                _write_r15_to_wlm(wlm[f_idx], f_local, z_scale)
                        ik_applied = True

                    # Compensate emitted rootDelta.y for any change in _approx_stage_root's squat_drop
                    new_root = _approx_stage_root(l2ds[slot], wlm)
                    if new_root is not None:
                        squat_shift_y = float(new_root[1]) - old_root_y
                        emitted_root_delta[1] = _clamp(emitted_root_delta[1] - squat_shift_y, -lim[1], lim[1])

                delta_list = [
                    round(_clamp(float(emitted_root_delta[0]), -lim[0], lim[0]), 4),
                    round(_clamp(float(emitted_root_delta[1]), -lim[1], lim[1]), 4),
                    round(_clamp(float(emitted_root_delta[2]), -lim[2], lim[2]), 4),
                ]
                if present:
                    locks[slot] = {
                        "groundY": None if ground_y is None else round(ground_y, 4),
                        "rootDelta": delta_list,
                        "contactL": contacts["L"],
                        "contactR": contacts["R"],
                        "blend": round(float(max_w), 3),
                        "ikApplied": ik_applied,
                    }
                    if contacts["L"] or contacts["R"]:
                        stats["contact_frames"] += 1
                    if ik_applied:
                        stats["ik_frames"] += 1
                    mag = abs(delta_list[0]) + abs(delta_list[1]) + abs(delta_list[2])
                    if mag > 0:
                        abs_sum += mag / 3.0
                        abs_n += 1

    stats["mean_abs_delta"] = round(abs_sum / abs_n, 4) if abs_n else 0.0
    stats["contact_frames"] = int(stats["contact_frames"])
    stats["ik_frames"] = int(stats["ik_frames"])
    return frames, stats
