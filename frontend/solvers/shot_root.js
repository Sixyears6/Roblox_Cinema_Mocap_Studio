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

function rotDownY(q, len) {
  if (!q) return -len;
  const x = q.x || 0, z = q.z || 0;
  return -len * (1 - 2 * (x * x + z * z));
}

function mulQ(a, b) {
  if (!a) return b || { x: 0, y: 0, z: 0, w: 1 };
  if (!b) return a;
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

export function computeFloorClampY(quats, rigConfig, baseRootY, currentOffsetY, snapToFloor = false) {
  if (!quats || !rigConfig?.boneLengths) return safeNum(currentOffsetY, 0);
  const bl = rigConfig.boneLengths;
  const rootY = safeNum(baseRootY, bl.baseRootY || 1.0) + safeNum(currentOffsetY, 0);
  const hipY = rootY + (bl.hipOffset ? bl.hipOffset[1] : -0.12);
  const ulLen = bl.UPPER_LEG_LEN || 0.42;
  const llLen = bl.LOWER_LEG_LEN || 0.32;
  const qLower = quats.lowerTorso;

  const qLL_U = mulQ(qLower, quats.leftUpperLeg);
  const qLL_L = mulQ(qLL_U, quats.leftLowerLeg);
  const kneeLY = hipY + rotDownY(qLL_U, ulLen);
  const footLY = kneeLY + rotDownY(qLL_L, llLen);

  const qRL_U = mulQ(qLower, quats.rightUpperLeg);
  const qRL_L = mulQ(qRL_U, quats.rightLowerLeg);
  const kneeRY = hipY + rotDownY(qRL_U, ulLen);
  const footRY = kneeRY + rotDownY(qRL_L, llLen);

  const footClear = Number.isFinite(bl.footBottomOffset) ? bl.footBottomOffset : 0.105;
  const kneeClear = Number.isFinite(bl.kneeBottomOffset) ? bl.kneeBottomOffset : 0.215;
  const minSurfaceY = Math.min(footLY - footClear, footRY - footClear, kneeLY - kneeClear, kneeRY - kneeClear);
  if (minSurfaceY < 0) return safeNum(currentOffsetY, 0) - minSurfaceY;
  if (snapToFloor && minSurfaceY > 0.12) return safeNum(currentOffsetY, 0) - minSurfaceY * 0.75;
  return safeNum(currentOffsetY, 0);
}
