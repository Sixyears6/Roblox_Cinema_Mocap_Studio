"""Curriculum Sequential Depth Learning (CSDL).

Học từng clip ngắn, không gộp cả video dài.
Clip đang quét dùng trí nhớ cũ. Clip sau mới dùng thước đo vừa học.
Chỉ mở animation linh hoạt khi gain chiều sâu ổn định qua nhiều clip đã nhận.
"""

from __future__ import annotations

import math

STAGE_LOCK = "LOCK"
STAGE_CALIBRATE = "CALIBRATE"
STAGE_FLEX = "FLEX"

GAIN_LO, GAIN_HI = 0.35, 1.85
SCALE_LO, SCALE_HI = 0.55, 1.45

# Phase 1: Per-joint depth-map Z sign fusion is opt-in experimental (default False).
# Depth maps are only used as auxiliary inter-actor depth separation (actor_z_sep) by default.
EXPERIMENTAL_DEPTH_FUSION_DEFAULT = False


def empty_curriculum() -> dict:
    return {
        "version": 1,
        "stage": STAGE_LOCK,
        "clips_seen": 0,
        "clips_accepted": 0,
        "clips_rejected": 0,
        "depth_gain": 0.85,
        "arm_z_scale": 1.0,
        "leg_z_scale": 1.0,
        "confidence": 0.0,
        "gain_hist": [],
        "replay": [],
    }


def ensure_curriculum(mem: dict) -> dict:
    cur = mem.get("depth_curriculum")
    if (
        isinstance(cur, dict)
        and cur.get("version") == 1
        and isinstance(cur.get("gain_hist"), list)
        and isinstance(cur.get("replay"), list)
    ):
        return cur
    base = empty_curriculum()
    if isinstance(cur, dict):
        base.update({k: v for k, v in cur.items() if k in base or k == "version"})
        if not isinstance(base.get("gain_hist"), list):
            base["gain_hist"] = []
        if not isinstance(base.get("replay"), list):
            base["replay"] = []
    mem["depth_curriculum"] = base
    return base


def clip_difficulty(profile_tags: dict | None) -> int:
    """0 = dễ học sâu nhất. Học khó tăng dần, đừng nhét dance nhanh vào lúc đầu."""
    tags = profile_tags or {}
    shot = tags.get("shot") or "FULL_SOLO"
    motion = tags.get("motion") or "NORMAL_DANCE"
    style = tags.get("style") or "REAL_LIFE"
    score = {"FULL_SOLO": 0, "MEDIUM_SHOT": 1, "CLOSEUP_FACE": 3, "GROUP_MULTI": 4}.get(shot, 2)
    score += {"SLOW_TALK": 0, "NORMAL_DANCE": 1, "FAST_ACTION": 3}.get(motion, 1)
    if style == "ANIME_2D":
        score += 1  # nét phẳng, không đổ bóng: depth map kém tin hơn
    # CG_3D có đổ bóng như người thật nên không cộng thêm độ khó.
    return score


def depth_cfg_for_scan(mem: dict, experimental_depth_fusion: bool = EXPERIMENTAL_DEPTH_FUSION_DEFAULT) -> dict:
    """Tham số áp cho clip SẮP quét. Không dùng số vừa đo trên chính clip đó."""
    cur = ensure_curriculum(mem)
    stage = cur.get("stage") or STAGE_LOCK
    if stage == STAGE_FLEX:
        flex, hold, hi, lo = 0.90, 0.28, 0.08, -0.10
        spine_b, clav_b, extr_b = 1.00, 1.00, 1.00
    elif stage == STAGE_CALIBRATE:
        flex, hold, hi, lo = 0.46, 0.58, 0.13, -0.15
        spine_b, clav_b, extr_b = 0.80, 0.78, 0.72
    else:
        flex, hold, hi, lo = 0.18, 0.82, 0.20, -0.22
        spine_b, clav_b, extr_b = 0.55, 0.50, 0.40
    dg = float(cur.get("depth_gain", 0.85))
    az = float(cur.get("arm_z_scale", 1.0))
    lz = float(cur.get("leg_z_scale", 1.0))
    return {
        "depth_gain": dg if math.isfinite(dg) else 0.85,
        "arm_z_scale": az if math.isfinite(az) else 1.0,
        "leg_z_scale": lz if math.isfinite(lz) else 1.0,
        "flex_budget": flex,
        "spine_flex_budget": spine_b,
        "clavicle_budget": clav_b,
        "extremity_budget": extr_b,
        "z_smooth": hold,
        "sign_flip_hi": hi,
        "sign_flip_lo": lo,
        "stage": stage,
        "experimental_depth_fusion": bool(experimental_depth_fusion),
    }


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _mean(xs: list) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _refresh_stage(cur: dict) -> None:
    gains = [float(g) for g in (cur.get("gain_hist") or []) if isinstance(g, (int, float)) and math.isfinite(float(g))]
    replay = [
        r for r in (cur.get("replay") or [])
        if isinstance(r, dict)
        and isinstance(r.get("corr"), (int, float)) and math.isfinite(float(r.get("corr")))
        and isinstance(r.get("gain"), (int, float)) and math.isfinite(float(r.get("gain")))
    ]
    accepted = int(cur.get("clips_accepted") or 0)
    if len(gains) >= 3:
        mu = max(1e-4, _mean(gains))
        cv = _std(gains) / mu
        stability = _clip(1.0 - (cv / 0.22), 0.0, 1.0)
    else:
        cv = 1.0
        stability = 0.15 * len(gains)
    agreement = _mean([float(r.get("corr") or 0.0) for r in replay]) if replay else 0.0
    confidence = (0.45 * stability) + (0.35 * agreement) + (0.20 * min(1.0, accepted / 4.0))
    if not math.isfinite(confidence):
        confidence = 0.0
    cur["confidence"] = round(_clip(confidence, 0.0, 1.0), 4)
    if accepted >= 4 and confidence >= 0.72 and cv < 0.12:
        cur["stage"] = STAGE_FLEX
    elif accepted >= 2 and confidence >= 0.45:
        cur["stage"] = STAGE_CALIBRATE
    else:
        cur["stage"] = STAGE_LOCK


def _hint(stage: str, difficulty: int) -> str:
    if stage == STAGE_FLEX:
        return "Đã hiểu chiều sâu. Clip sau được vươn tay và nghiêng người; khớp không tin vẫn bị giữ."
    if difficulty >= 3:
        return "Clip này khó (nhanh, cận, hoặc nhiều người). Hãy học clip chậm, một người, thấy cả thân trước."
    if stage == STAGE_CALIBRATE:
        return "Đã có thước đo sâu. Quét thêm clip cùng kiểu, chuyển động vừa, rồi mới tới dance nhanh."
    return "Đang khóa Z cho đỡ dật. Học xong clip chậm, một người, thấy cả người, rồi mới sang clip sau."


def absorb_depth_clip(mem: dict, stats: dict | None, profile_tags: dict | None = None) -> dict:
    """Nhận hoặc từ chối một clip ngắn. Không bao giờ cập nhật nếu clip làm quên thước đo cũ."""
    cur = ensure_curriculum(mem)
    stage_before = cur.get("stage") or STAGE_LOCK
    tags = profile_tags or {}
    difficulty = clip_difficulty(tags)
    cur["clips_seen"] = int(cur.get("clips_seen") or 0) + 1

    def pack(verdict: str, reason: str) -> dict:
        _refresh_stage(cur)
        cfg_next = depth_cfg_for_scan(mem)
        return {
            "stage": cur["stage"],
            "stage_applied": stage_before,
            "confidence": cur["confidence"],
            "clips_seen": cur["clips_seen"],
            "clips_accepted": int(cur["clips_accepted"]),
            "clips_rejected": int(cur["clips_rejected"]),
            "flex_unlocked": cur["stage"] == STAGE_FLEX,
            "verdict": verdict,
            "reason": reason,
            "next_hint": _hint(cur["stage"], difficulty),
            "depth_gain": cur["depth_gain"],
            "arm_z_scale": cur["arm_z_scale"],
            "leg_z_scale": cur["leg_z_scale"],
            "flex_budget_next": cfg_next["flex_budget"],
            "difficulty": difficulty,
        }

    if not stats:
        cur["clips_rejected"] = int(cur.get("clips_rejected") or 0) + 1
        return pack("rejected", "Không đo được depth map trên clip này.")

    # Reject any non-finite (NaN / Inf) numeric stats before mutating curriculum memory
    for k_chk in ("depth_corr", "sign_stability", "depth_mae", "est_depth_gain", "bone_cv", "est_arm_z_scale", "est_leg_z_scale"):
        v_chk = stats.get(k_chk)
        if v_chk is not None:
            try:
                if not math.isfinite(float(v_chk)):
                    cur["clips_rejected"] = int(cur.get("clips_rejected") or 0) + 1
                    return pack("rejected", f"Thống kê chiều sâu không hợp lệ ({k_chk}={v_chk}).")
            except (TypeError, ValueError):
                cur["clips_rejected"] = int(cur.get("clips_rejected") or 0) + 1
                return pack("rejected", f"Thống kê chiều sâu không hợp lệ ({k_chk}).")

    samples = int(stats.get("samples") or 0)
    corr = float(stats.get("depth_corr") or 0.0)
    sign_stab = float(stats.get("sign_stability") or 0.0)
    mae = float(stats.get("depth_mae") if stats.get("depth_mae") is not None else 9.0)
    est_gain = stats.get("est_depth_gain")
    bone_cv = stats.get("bone_cv")
    motion = tags.get("motion") or "NORMAL_DANCE"
    shot = tags.get("shot") or "FULL_SOLO"
    hard = motion == "FAST_ACTION" or shot in ("GROUP_MULTI", "CLOSEUP_FACE")
    min_samples = 18 if hard else 12
    min_corr = 0.42 if hard else 0.32

    if samples < min_samples or est_gain is None:
        cur["clips_rejected"] = int(cur["clips_rejected"]) + 1
        return pack("rejected", "Không đủ khớp bị thu ngắn để học sâu (tay duỗi thẳng, bị che, hoặc clip quá ngắn).")
    if corr < min_corr:
        cur["clips_rejected"] = int(cur["clips_rejected"]) + 1
        return pack("rejected", "Depth map không khớp độ thu ngắn của xương — clip này không dạy được chiều sâu.")
    if sign_stab < 0.62:
        cur["clips_rejected"] = int(cur["clips_rejected"]) + 1
        return pack("rejected", "Dấu trước/sau nhảy giữa các frame. Nhận clip này sẽ làm animation dật.")
    if bone_cv is not None and float(bone_cv) > 0.16:
        cur["clips_rejected"] = int(cur["clips_rejected"]) + 1
        return pack("rejected", "Chiều dài xương thở theo khung hình, Z chưa đáng tin.")

    est_gain_f = float(est_gain)
    lr = 0.30 if int(cur["clips_accepted"]) < 3 else 0.12
    if motion == "FAST_ACTION" or shot == "GROUP_MULTI":
        lr *= 0.45
    elif shot == "CLOSEUP_FACE":
        lr *= 0.35
    trial_gain = _clip((1.0 - lr) * float(cur["depth_gain"]) + lr * est_gain_f, GAIN_LO, GAIN_HI)
    replay = list(cur.get("replay") or [])
    if len(replay) >= 2:
        old_dis = _mean([abs(float(cur["depth_gain"]) - float(r["gain"])) for r in replay])
        new_dis = _mean([abs(trial_gain - float(r["gain"])) for r in replay])
        if new_dis > old_dis * 1.12 + 0.02:
            cur["clips_rejected"] = int(cur["clips_rejected"]) + 1
            return pack("rejected", "Clip mâu thuẫn thước đo sâu đã học. Giữ trí nhớ cũ, không cập nhật.")

    cur["depth_gain"] = round(trial_gain, 4)
    if stats.get("est_arm_z_scale") is not None:
        cur["arm_z_scale"] = round(
            _clip((1.0 - lr) * float(cur["arm_z_scale"]) + lr * float(stats["est_arm_z_scale"]), SCALE_LO, SCALE_HI),
            4,
        )
    if stats.get("est_leg_z_scale") is not None:
        cur["leg_z_scale"] = round(
            _clip((1.0 - lr) * float(cur["leg_z_scale"]) + lr * float(stats["est_leg_z_scale"]), SCALE_LO, SCALE_HI),
            4,
        )
    cur["clips_accepted"] = int(cur["clips_accepted"]) + 1
    cur["gain_hist"] = (list(cur.get("gain_hist") or []) + [round(est_gain_f, 4)])[-8:]
    cur["replay"] = (replay + [{
        "gain": round(est_gain_f, 4),
        "mae": round(mae, 4),
        "n": samples,
        "corr": round(corr, 4),
        "shot": shot,
        "motion": motion,
    }])[-8:]
    return pack("accepted", "Đã học xong clip này. Clip sau dùng thước đo sâu mới.")
