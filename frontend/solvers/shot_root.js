const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const safeNum = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);
const lerp = (a, b, t) => a + (b - a) * t;

export function resetShotRootState(actorState) {
  if (!actorState) return;
  actorState.shotRoot = null;
}

export function updateShotRootPos(actorState, obs = {}, opts = {}) {
  const anchorX = safeNum(obs.anchorX, 0.5);
  const anchorY = safeNum(obs.anchorY, 0.62);
  const shWidth2d = safeNum(obs.shWidth2d, 0);
  const torsoH2d = safeNum(obs.torsoH2d, 0);
  const zRaw = safeNum(obs.zRaw, 0);
  const hasHips = Boolean(obs.hasHips);
  const zConf = safeNum(obs.zConf, 0);
  const isExtremeCloseUp = Boolean(obs.isExtremeCloseUp);
  const squatDrop = safeNum(obs.squatDrop, 0);

  const rawScale = shWidth2d > 0.01 ? shWidth2d : (torsoH2d > 0.01 ? torsoH2d : 0.2);

  const targetZ = isExtremeCloseUp ? 0.0 : zRaw;
  const targetX = isExtremeCloseUp
    ? (anchorX - 0.5) * 1.6
    : (anchorX - 0.5) * (4.6 + Math.max(0, -targetZ) * 0.65);
  const targetY = isExtremeCloseUp
    ? 0.0
    : (hasHips ? clamp((0.60 - anchorY) * 0.55 + squatDrop, -0.58, 0.55) : 0.0);

  if (!actorState || !actorState.shotRoot || !actorState.shotRoot.initialized) {
    const state = {
      refScale: rawScale,
      smoothX: targetX,
      smoothY: targetY,
      smoothZ: (zConf >= 0.45 && !isExtremeCloseUp) ? targetZ : 0.0,
      initialized: true,
    };
    if (actorState) actorState.shotRoot = state;
    return [state.smoothX, state.smoothY, state.smoothZ];
  }

  const st = actorState.shotRoot;
  if (shWidth2d > 0.01 || torsoH2d > 0.01) {
    st.refScale = lerp(st.refScale, rawScale, 0.05);
  }

  const xyAlpha = Number.isFinite(opts.xyAlpha) ? clamp(opts.xyAlpha, 0.05, 1.0) : 0.35;
  const zAlpha = Number.isFinite(opts.zAlpha) ? clamp(opts.zAlpha, 0.05, 1.0) : 0.25;

  st.smoothX = lerp(st.smoothX, targetX, xyAlpha);
  st.smoothY = lerp(st.smoothY, targetY, xyAlpha);

  if (zConf >= 0.45 && !isExtremeCloseUp) {
    st.smoothZ = lerp(st.smoothZ, targetZ, zAlpha);
  }

  return [st.smoothX, st.smoothY, st.smoothZ];
}
