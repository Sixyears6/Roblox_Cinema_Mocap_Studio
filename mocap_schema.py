"""
Unified Mocap v2 intermediate data schema (`mocap_v2`).

Supports both:
1. Direct joint rotations (normalized [x, y, z, w] quaternions — Cinema SMPL / GVHMR / WHAM)
2. 3D keypoints with preserved per-joint confidence (Local RTMW3D / MediaPipe)

Fully backward-compatible with legacy `last_mocap.json` (11-joint / 19-joint Euler payloads
and legacy RTMW3D frames with `worldLandmarks` / `landmarks`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from motion_filters import quat_normalize

SCHEMA_VERSION = "mocap_v2"

# Standard MediaPipe-33 landmark names for self-documenting keypoints_3d entries
MP33_JOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

# Compact short key -> canonical R15 joint name (for upgrading legacy last_mocap.json)
LEGACY_SHORT_TO_JOINT: dict[str, str] = {
    "lt": "lowerTorso",
    "mt": "midTorso",
    "ut": "upperTorso",
    "nk": "neck",
    "hd": "head",
    "lc": "leftClavicle",
    "lua": "leftUpperArm",
    "lla": "leftLowerArm",
    "lh": "leftHand",
    "rc": "rightClavicle",
    "rua": "rightUpperArm",
    "rla": "rightLowerArm",
    "rh": "rightHand",
    "lul": "leftUpperLeg",
    "lll": "leftLowerLeg",
    "lf": "leftFoot",
    "rul": "rightUpperLeg",
    "rll": "rightLowerLeg",
    "rf": "rightFoot",
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clamp01(val: Any, default: float = 0.0) -> float:
    v = _safe_float(val, default)
    return max(0.0, min(1.0, v))


def euler_xyz_to_quat(rx: float, ry: float, rz: float) -> list[float]:
    """Convert Three.js XYZ intrinsic Euler radians to normalized [x, y, z, w] quaternion."""
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    w = cx * cy * cz - sx * sy * sz
    q = quat_normalize((x, y, z, w))
    return [round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6)]


def normalize_root_translation(raw: Any) -> list[float]:
    if raw is None:
        return [0.0, 0.0, 0.0]
    if isinstance(raw, dict):
        return [
            round(_safe_float(raw.get("x", 0.0)), 5),
            round(_safe_float(raw.get("y", 0.0)), 5),
            round(_safe_float(raw.get("z", 0.0)), 5),
        ]
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        return [
            round(_safe_float(raw[0]), 5),
            round(_safe_float(raw[1]), 5),
            round(_safe_float(raw[2]), 5),
        ]
    return [0.0, 0.0, 0.0]


def normalize_foot_contact(raw: Any) -> list[float]:
    """Normalize foot_contact to [left_heel, left_toe, right_heel, right_toe] in [0..1]."""
    if raw is None:
        return [0.0, 0.0, 0.0, 0.0]
    if isinstance(raw, dict):
        # Support either explicit heel/toe or footLock dicts {contactL, contactR, blend}
        if "contactL" in raw or "contactR" in raw:
            blend = _clamp01(raw.get("blend", 1.0), 1.0)
            cl = round(blend if raw.get("contactL") else 0.0, 4)
            cr = round(blend if raw.get("contactR") else 0.0, 4)
            return [cl, cl, cr, cr]
        lh = _clamp01(raw.get("left_heel", raw.get("l_heel", raw.get("left", 0.0))))
        lt = _clamp01(raw.get("left_toe", raw.get("l_toe", lh)))
        rh = _clamp01(raw.get("right_heel", raw.get("r_heel", raw.get("right", 0.0))))
        rt = _clamp01(raw.get("right_toe", raw.get("r_toe", rh)))
        return [round(lh, 4), round(lt, 4), round(rh, 4), round(rt, 4)]
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 4:
            return [round(_clamp01(raw[i]), 4) for i in range(4)]
        if len(raw) == 2:
            lv, rv = round(_clamp01(raw[0]), 4), round(_clamp01(raw[1]), 4)
            return [lv, lv, rv, rv]
    return [0.0, 0.0, 0.0, 0.0]


def normalize_joint_rotations(raw: dict[str, Any] | None) -> dict[str, list[float]] | None:
    """
    Normalize a dict of joint quaternions to unit [x, y, z, w].
    Returns None if raw is None or empty (important so keypoints3d frames are not
    misclassified as SMPL frames by studio_bridge.js).
    """
    if not isinstance(raw, dict) or len(raw) == 0:
        return None
    out: dict[str, list[float]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and all(c in v for c in ("x", "y", "z", "w")):
            q = quat_normalize((v["x"], v["y"], v["z"], v["w"]))
        elif isinstance(v, (list, tuple)) and len(v) == 4:
            q = quat_normalize((v[0], v[1], v[2], v[3]))
        elif isinstance(v, (list, tuple)) and len(v) == 3:
            q = tuple(euler_xyz_to_quat(_safe_float(v[0]), _safe_float(v[1]), _safe_float(v[2])))
        else:
            q = (0.0, 0.0, 0.0, 1.0)
        out[str(k)] = [round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6)]
    return out


def build_keypoints_3d_array(
    wlm: Sequence[dict[str, Any]] | None,
    l2d: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Convert 33-point world landmarks into canonical `keypoints_3d` preserving
    full 3D coordinates and raw `confidence` without dropping low-confidence joints.
    """
    if not wlm:
        return []
    out: list[dict[str, Any]] = []
    for idx, pt in enumerate(wlm):
        if not isinstance(pt, dict):
            continue
        p2 = l2d[idx] if (l2d is not None and idx < len(l2d) and isinstance(l2d[idx], dict)) else None
        raw_conf = pt.get("confidence")
        if raw_conf is None:
            raw_conf = pt.get("visibility")
        if raw_conf is None and p2 is not None:
            raw_conf = p2.get("confidence", p2.get("visibility", 0.0))
        conf = round(_clamp01(raw_conf, 0.0), 4)
        vis = round(_clamp01(pt.get("visibility", conf), conf), 4)
        item: dict[str, Any] = {
            "index": idx,
            "name": MP33_JOINT_NAMES[idx] if idx < len(MP33_JOINT_NAMES) else f"joint_{idx}",
            "x": round(_safe_float(pt.get("x", 0.0)), 4),
            "y": round(_safe_float(pt.get("y", 0.0)), 4),
            "z": round(_safe_float(pt.get("z", 0.0)), 4),
            "confidence": conf,
            "visibility": vis,
        }
        if "raw_z" in pt:
            item["raw_z"] = round(_safe_float(pt.get("raw_z", item["z"])), 4)
        out.append(item)
    return out


def estimate_root_translation_from_landmarks(
    wlm: Sequence[dict[str, Any]] | None,
    l2d: Sequence[dict[str, Any]] | None = None,
) -> list[float]:
    """
    Estimate world-space pelvis/hip root translation [x, y, z] (Y-up meters)
    from 3D + 2D landmarks when SMPL world trajectory is unavailable.
    Combines 2D stage position + local 3D hip offset continuously (no threshold jumps).
    """
    if not wlm or len(wlm) <= 24:
        return [0.0, 0.0, 0.0]
    lh, rh = wlm[23], wlm[24]
    cx = 0.5 * (_safe_float(lh.get("x")) + _safe_float(rh.get("x")))
    cy = -0.5 * (_safe_float(lh.get("y")) + _safe_float(rh.get("y")))
    cz = -0.5 * (_safe_float(lh.get("z")) + _safe_float(rh.get("z")))
    if l2d and len(l2d) > 24:
        hx2 = 0.5 * (_safe_float(l2d[23].get("x", 0.5), 0.5) + _safe_float(l2d[24].get("x", 0.5), 0.5))
        hy2 = 0.5 * (_safe_float(l2d[23].get("y", 0.5), 0.5) + _safe_float(l2d[24].get("y", 0.5), 0.5))
        cx = (hx2 - 0.5) * 4.0 + cx
        cy = (0.5 - hy2) * 2.0 + cy
    return [round(cx, 5), round(cy, 5), round(cz, 5)]


def make_mocap_v2_actor(
    actor_id: int,
    *,
    fps: float = 24.0,
    timestamp: float = 0.0,
    root_translation: Any = None,
    joint_rotations: dict[str, Any] | None = None,
    keypoints_3d: Sequence[dict[str, Any]] | None = None,
    foot_contact: Any = None,
    source: str | None = None,
    bbox: Sequence[float] | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Construct a canonical mocap_v2 per-actor frame entry."""
    norm_quats = normalize_joint_rotations(joint_rotations)
    norm_kps = list(keypoints_3d) if keypoints_3d is not None else []
    src = source or ("smpl" if norm_quats is not None else "keypoints3d")
    aid = int(actor_id)
    entry: dict[str, Any] = {
        "actor_id": aid,
        "id": aid,
        "source": src,
        "fps": round(max(0.1, _safe_float(fps, 24.0)), 3),
        "timestamp": round(_safe_float(timestamp, 0.0), 4),
        "root_translation": normalize_root_translation(root_translation),
        "joint_rotations": norm_quats,
        "keypoints_3d": norm_kps,
        "foot_contact": normalize_foot_contact(foot_contact),
    }
    if bbox is not None and len(bbox) >= 4:
        entry["bbox"] = [round(_safe_float(bbox[i]), 2) for i in range(4)]
    if confidence is not None:
        entry["confidence"] = round(_clamp01(confidence, 0.0), 4)
    return entry


def estimate_foot_contact_for_sequence(frames: list[dict[str, Any]]) -> list[list[list[float]]]:
    """
    Estimate per-frame, per-actor foot_contact [left_heel, left_toe, right_heel, right_toe] in [0..1]
    from `footLock` (when Foot-Lock IK ran) or from ankle/heel/toe vertical height + speed.
    """
    n = len(frames)
    if n == 0:
        return []

    out: list[list[list[float]]] = []
    # Track per-actor previous foot positions (keyed by actor_id or slot)
    prev_pos: dict[tuple[int, int], tuple[float, float, float, float]] = {}

    for fi, fr in enumerate(frames):
        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        flocks = fr.get("footLock") or []
        aids = fr.get("actor_ids") or list(range(len(wlms)))
        t_cur = _safe_float(fr.get("t", fr.get("timestamp", fi / 24.0)), fi / 24.0)
        is_cut = bool(fr.get("cut"))
        if is_cut:
            prev_pos.clear()

        frame_contacts: list[list[float]] = []
        for idx, wlm in enumerate(wlms):
            aid = int(aids[idx]) if idx < len(aids) else idx
            l2d = l2ds[idx] if idx < len(l2ds) else None
            flock = flocks[idx] if idx < len(flocks) else None

            if isinstance(flock, dict) and ("contactL" in flock or "contactR" in flock):
                c_vec = normalize_foot_contact(flock)
                frame_contacts.append(c_vec)
                continue

            # Heuristic probability from foot height near actor lowest point + low velocity
            if not wlm or len(wlm) < 33:
                frame_contacts.append([0.0, 0.0, 0.0, 0.0])
                continue

            # In MediaPipe world coords, +Y is down, so max Y is lowest point (closest to ground)
            foot_ys = [
                _safe_float(wlm[j].get("y", 0.0))
                for j in (27, 28, 29, 30, 31, 32)
                if _safe_float(wlm[j].get("confidence", wlm[j].get("visibility", 0.0))) >= 0.25
            ]
            floor_y = max(foot_ys) if foot_ys else 0.8

            channels: list[float] = []
            # Order: [left_heel(29), left_toe(31), right_heel(30), right_toe(32)]
            for j_idx, fallback_ankle in ((29, 27), (31, 27), (30, 28), (32, 28)):
                pt = wlm[j_idx]
                conf = _safe_float(pt.get("confidence", pt.get("visibility", 0.0)))
                if conf < 0.20:
                    pt = wlm[fallback_ankle]
                    conf = _safe_float(pt.get("confidence", pt.get("visibility", 0.0)))
                if conf < 0.20:
                    channels.append(0.0)
                    continue
                px, py, pz = _safe_float(pt.get("x")), _safe_float(pt.get("y")), _safe_float(pt.get("z"))
                height_above_floor = max(0.0, floor_y - py)
                h_score = math.exp(-((height_above_floor / 0.08) ** 2))

                key = (aid, j_idx)
                v_score = 0.75
                if key in prev_pos:
                    ox, oy, oz, ot = prev_pos[key]
                    dt = max(1e-3, t_cur - ot)
                    speed = math.sqrt((px - ox) ** 2 + (py - oy) ** 2 + (pz - oz) ** 2) / dt
                    v_score = math.exp(-((speed / 0.45) ** 2))
                prev_pos[key] = (px, py, pz, t_cur)

                prob = max(0.0, min(1.0, h_score * v_score * min(1.0, conf / 0.5)))
                channels.append(round(prob, 4))

            frame_contacts.append(channels)
        out.append(frame_contacts)
    return out


def attach_mocap_v2_to_frames(
    frames: list[dict[str, Any]],
    fps: float = 24.0,
) -> list[dict[str, Any]]:
    """
    Enrich Local RTMW3D frames in-place with canonical `mocap_v2` fields:
    - frame-level `fps`, `timestamp`, `actors`
    - actor-level `actor_id`, `id`, `fps`, `timestamp`, `root_translation`,
      `joint_rotations` (None for keypoints3d), `keypoints_3d` (with confidence),
      `foot_contact` [lh, lt, rh, rt]
    Preserves legacy `worldLandmarks`, `landmarks`, `footLock`, `rigSignals`, `preview`.
    """
    eff_fps = round(max(0.1, _safe_float(fps, 24.0)), 3)
    contacts_seq = estimate_foot_contact_for_sequence(frames)

    for fi, fr in enumerate(frames):
        t_val = round(_safe_float(fr.get("t", fr.get("timestamp", fi / eff_fps)), fi / eff_fps), 4)
        fr["timestamp"] = t_val
        fr["fps"] = eff_fps
        if "t" not in fr:
            fr["t"] = t_val

        # If frame already has SMPL actors, just ensure fps/timestamp/keypoints_3d are populated
        existing_actors = fr.get("actors")
        if isinstance(existing_actors, list) and existing_actors and any(
            isinstance(a, dict) and (a.get("source") == "smpl" or a.get("joint_rotations"))
            for a in existing_actors
        ):
            for a in existing_actors:
                if isinstance(a, dict):
                    a.setdefault("fps", eff_fps)
                    a.setdefault("timestamp", t_val)
                    a.setdefault("keypoints_3d", [])
                    a["foot_contact"] = normalize_foot_contact(a.get("foot_contact"))
                    a["root_translation"] = normalize_root_translation(a.get("root_translation"))
            continue

        wlms = fr.get("worldLandmarks") or []
        l2ds = fr.get("landmarks") or []
        aids = fr.get("actor_ids") or list(range(len(wlms)))
        bboxes = fr.get("bboxes") or []
        frame_contacts = contacts_seq[fi] if fi < len(contacts_seq) else []

        actors_v2: list[dict[str, Any]] = []
        for idx, wlm in enumerate(wlms):
            aid = int(aids[idx]) if idx < len(aids) else idx
            l2d = l2ds[idx] if idx < len(l2ds) else None
            bbox = bboxes[idx] if idx < len(bboxes) else None
            fc = frame_contacts[idx] if idx < len(frame_contacts) else [0.0, 0.0, 0.0, 0.0]

            kps = build_keypoints_3d_array(wlm, l2d)
            confs = [kp["confidence"] for kp in kps if kp["confidence"] > 0.0]
            mean_conf = (sum(confs) / len(confs)) if confs else 0.0
            root_t = estimate_root_translation_from_landmarks(wlm, l2d)

            actors_v2.append(
                make_mocap_v2_actor(
                    aid,
                    fps=eff_fps,
                    timestamp=t_val,
                    root_translation=root_t,
                    joint_rotations=None,
                    keypoints_3d=kps,
                    foot_contact=fc,
                    source="keypoints3d",
                    bbox=bbox,
                    confidence=mean_conf,
                )
            )
        fr["actors"] = actors_v2
    return frames


def normalize_to_mocap_v2(payload: dict[str, Any], default_fps: float = 24.0) -> dict[str, Any]:
    """
    Upgrade any legacy `last_mocap.json` (11-joint or 19-joint compact Euler/quat)
    or raw RTMW3D / SMPL payload into a canonical `mocap_v2` document while keeping
    legacy fields intact for backward compatibility.
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload mocap phải là dict.")

    out = dict(payload)
    fps = round(max(0.1, _safe_float(out.get("fps", default_fps), default_fps)), 3)
    out["schema_version"] = SCHEMA_VERSION
    out["fps"] = fps

    raw_frames = out.get("frames")
    if not isinstance(raw_frames, list):
        out["frames"] = []
        return out

    norm_frames: list[dict[str, Any]] = []
    for fi, fr in enumerate(raw_frames):
        if not isinstance(fr, dict):
            continue
        fr_copy = dict(fr)
        t_val = round(_safe_float(fr_copy.get("t", fr_copy.get("timestamp", fi / fps)), fi / fps), 4)
        fr_fps = round(max(0.1, _safe_float(fr_copy.get("fps", fps), fps)), 3)
        fr_copy["t"] = t_val
        fr_copy["timestamp"] = t_val
        fr_copy["fps"] = fr_fps

        # Case 1: RTMW3D frame (has worldLandmarks key, even if empty [])
        if "worldLandmarks" in fr_copy and isinstance(fr_copy.get("worldLandmarks"), list):
            norm_frames.append(fr_copy)
            continue

        # Case 2: Explicit `actors` list (preserve empty `actors: []` without inventing phantom actors)
        has_explicit_actors = "actors" in fr_copy and isinstance(fr_copy.get("actors"), list)
        if has_explicit_actors:
            raw_actors = fr_copy["actors"]
        else:
            # Legacy flat single-actor frame (must have at least one pose/root/joint key)
            has_legacy_pose = (
                "root" in fr_copy
                or "rootPos" in fr_copy
                or "root_translation" in fr_copy
                or "joint_rotations" in fr_copy
                or "q" in fr_copy
                or any(sk in fr_copy for sk in LEGACY_SHORT_TO_JOINT)
            )
            raw_actors = [fr_copy] if has_legacy_pose else []

        upgraded_actors: list[dict[str, Any]] = []
        for idx, a in enumerate(raw_actors):
            if not isinstance(a, dict):
                continue
            aid = int(_safe_float(a.get("actor_id", a.get("id", idx)), idx))
            root_raw = a.get("root_translation", a.get("root", a.get("rootPos", [0.0, 0.0, 0.0])))

            # Extract joint_rotations from SMPL dict, compact `q` dict, or legacy short Euler arrays
            from_legacy_r15 = False
            j_rot = normalize_joint_rotations(a.get("joint_rotations"))
            if j_rot is None and isinstance(a.get("q"), dict) and a["q"]:
                q_map: dict[str, Any] = {}
                for sk, qv in a["q"].items():
                    q_map[LEGACY_SHORT_TO_JOINT.get(str(sk), str(sk))] = qv
                j_rot = normalize_joint_rotations(q_map)
                from_legacy_r15 = True
            if j_rot is None:
                euler_map: dict[str, Any] = {}
                for sk, jname in LEGACY_SHORT_TO_JOINT.items():
                    if isinstance(a.get(sk), (list, tuple)) and len(a[sk]) >= 3:
                        euler_map[jname] = euler_xyz_to_quat(
                            _safe_float(a[sk][0]), _safe_float(a[sk][1]), _safe_float(a[sk][2])
                        )
                if euler_map:
                    j_rot = normalize_joint_rotations(euler_map)
                    from_legacy_r15 = True

            kps = a.get("keypoints_3d") if isinstance(a.get("keypoints_3d"), list) else []
            fc = a.get("foot_contact", a.get("footLock"))
            if a.get("source"):
                src = str(a["source"])
            elif from_legacy_r15:
                src = "r15_legacy"
            elif j_rot is not None:
                src = "smpl"
            else:
                src = "keypoints3d"

            upgraded = dict(a)
            canonical = make_mocap_v2_actor(
                aid,
                fps=fr_fps,
                timestamp=t_val,
                root_translation=root_raw,
                joint_rotations=j_rot,
                keypoints_3d=kps,
                foot_contact=fc,
                source=src,
            )
            upgraded.update(canonical)
            upgraded_actors.append(upgraded)

        fr_copy["actors"] = upgraded_actors
        norm_frames.append(fr_copy)

    # Run RTMW3D attachment ONLY on frames that actually have worldLandmarks (including empty [] frames)
    rtm_frames = [fr for fr in norm_frames if "worldLandmarks" in fr and isinstance(fr.get("worldLandmarks"), list)]
    if rtm_frames:
        attach_mocap_v2_to_frames(rtm_frames, fps=fps)

    out["frames"] = norm_frames
    return out


def validate_mocap_v2(doc: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate that a document conforms to the mocap_v2 schema contract."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return False, ["Document must be a dict."]
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Expected schema_version='{SCHEMA_VERSION}', got {doc.get('schema_version')!r}.")

    frames = doc.get("frames")
    if not isinstance(frames, list):
        errors.append("Missing or non-list 'frames'.")
        return False, errors

    for fi, fr in enumerate(frames):
        if not isinstance(fr, dict):
            errors.append(f"Frame {fi} is not a dict.")
            continue
        if "timestamp" not in fr or not math.isfinite(_safe_float(fr.get("timestamp"), float("nan"))):
            errors.append(f"Frame {fi} missing finite 'timestamp'.")
        if "fps" not in fr or _safe_float(fr.get("fps"), 0.0) <= 0.0:
            errors.append(f"Frame {fi} missing positive 'fps'.")

        actors = fr.get("actors")
        if not isinstance(actors, list):
            errors.append(f"Frame {fi} missing list 'actors'.")
            continue

        for ai, a in enumerate(actors):
            if not isinstance(a, dict):
                errors.append(f"Frame {fi} actor {ai} is not a dict.")
                continue
            for req in ("actor_id", "fps", "timestamp", "root_translation", "joint_rotations", "keypoints_3d", "foot_contact"):
                if req not in a:
                    errors.append(f"Frame {fi} actor {ai} missing required key '{req}'.")

            aid_v = a.get("actor_id")
            if isinstance(aid_v, bool) or not isinstance(aid_v, int) or aid_v < 0:
                errors.append(f"Frame {fi} actor {ai} invalid actor_id={aid_v!r}.")
            if _safe_float(a.get("fps"), 0.0) <= 0.0:
                errors.append(f"Frame {fi} actor {ai} missing positive 'fps'.")
            if not math.isfinite(_safe_float(a.get("timestamp"), float("nan"))):
                errors.append(f"Frame {fi} actor {ai} missing finite 'timestamp'.")

            rt = a.get("root_translation")
            if not (isinstance(rt, list) and len(rt) == 3 and all(math.isfinite(_safe_float(c, float("nan"))) for c in rt)):
                errors.append(f"Frame {fi} actor {ai} invalid root_translation={rt!r}.")

            fc = a.get("foot_contact")
            if not (
                isinstance(fc, list)
                and len(fc) == 4
                and all(0.0 <= _safe_float(c, -1.0) <= 1.0 for c in fc)
            ):
                errors.append(f"Frame {fi} actor {ai} invalid foot_contact={fc!r}.")

            jr = a.get("joint_rotations")
            if jr is not None:
                if not isinstance(jr, dict) or len(jr) == 0:
                    errors.append(f"Frame {fi} actor {ai} joint_rotations must be non-empty dict or None.")
                else:
                    for jname, q in jr.items():
                        if not (isinstance(q, list) and len(q) == 4):
                            errors.append(f"Frame {fi} actor {ai} joint '{jname}' quat invalid.")
                            continue
                        norm = math.sqrt(sum(_safe_float(c, float("nan")) ** 2 for c in q))
                        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
                            errors.append(f"Frame {fi} actor {ai} joint '{jname}' quat not unit norm ({norm}).")

            kps = a.get("keypoints_3d")
            if not isinstance(kps, list):
                errors.append(f"Frame {fi} actor {ai} keypoints_3d must be a list.")
            else:
                for ki, kp in enumerate(kps):
                    if not isinstance(kp, dict) or "confidence" not in kp:
                        errors.append(f"Frame {fi} actor {ai} keypoint {ki} missing 'confidence'.")
                        break
                    if not all(math.isfinite(_safe_float(kp.get(c), float("nan"))) for c in ("x", "y", "z", "confidence")):
                        errors.append(f"Frame {fi} actor {ai} keypoint {ki} has non-finite values.")
                        break

    return len(errors) == 0, errors
