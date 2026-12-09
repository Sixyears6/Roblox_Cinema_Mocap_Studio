const HYSTERESIS_MARGIN = 0.18;
const STRONG_SWITCH_MARGIN = 0.30;
const MIN_SWITCH_FRAMES = 3;

export function resetLimbHypotheses(actorState) {
  if (!actorState) return;
  actorState.limbSideState = {};
  actorState.limbAmbiguous = {};
  actorState.limbPendingSwitch = {};
}

function pointInsideEllipsoidPenalty(pos, ellipsoid) {
  if (!pos || !ellipsoid) return 0;
  const cx = ellipsoid.cx || 0;
  const cy = ellipsoid.cy || 0;
  const cz = ellipsoid.cz || 0;
  const rx = Math.max(1e-4, ellipsoid.rx || 0.22);
  const ry = Math.max(1e-4, ellipsoid.ry || 0.34);
  const rz = Math.max(1e-4, ellipsoid.rz || 0.14);

  const dx = (pos.x - cx) / rx;
  const dy = (pos.y - cy) / ry;
  const dz = (pos.z - cz) / rz;
  const d2 = dx * dx + dy * dy + dz * dz;
  if (d2 >= 1.0) return 0;
  return 1.0 - d2;
}

function scoreCandidate(cand, evalCtx) {
  if (!cand) return Infinity;
  const reprojectErr2D = Number.isFinite(cand.reprojectErr2D) ? cand.reprojectErr2D : 0;
  const limitPenalty = Number.isFinite(cand.limitPenalty) ? cand.limitPenalty : 0;

  let continuityAngle = 0;
  if (evalCtx?.prevQUpper && cand.qUpper) {
    continuityAngle += cand.qUpper.angleTo(evalCtx.prevQUpper);
  }
  if (evalCtx?.prevQLower && cand.qLower) {
    continuityAngle += 0.5 * cand.qLower.angleTo(evalCtx.prevQLower);
  }

  const ellipsoid = evalCtx?.torsoEllipsoid;
  const torsoPenetrationPenalty =
    pointInsideEllipsoidPenalty(cand.wristPos3D, ellipsoid) +
    0.7 * pointInsideEllipsoidPenalty(cand.elbowPos3D, ellipsoid);

  return (
    0.35 * reprojectErr2D +
    0.30 * continuityAngle +
    0.20 * torsoPenetrationPenalty +
    0.15 * limitPenalty
  );
}

export function chooseFrontBackCandidate(actorState, limbKey, candFront, candBack, evalCtx = {}) {
  if (actorState && !actorState.limbSideState) actorState.limbSideState = {};
  if (actorState && !actorState.limbPendingSwitch) actorState.limbPendingSwitch = {};

  const override = evalCtx?.userOverride;
  if (override === 'front' || override === 'back') {
    const candidate = override === 'front' ? candFront : candBack;
    if (actorState?.limbSideState) actorState.limbSideState[limbKey] = override;
    if (actorState?.limbPendingSwitch) actorState.limbPendingSwitch[limbKey] = null;
    return { side: override, candidate, ambiguous: false, scoreDiff: 1.0 };
  }

  const costFront = scoreCandidate(candFront, evalCtx);
  const costBack = scoreCandidate(candBack, evalCtx);
  const scoreDiff = Math.abs(costFront - costBack);
  const hasPrev = Boolean(actorState?.limbSideState?.[limbKey]);
  const prevSide = actorState?.limbSideState?.[limbKey] || 'front';
  const minFrames = Number.isFinite(evalCtx?.minSwitchFrames) ? evalCtx.minSwitchFrames : MIN_SWITCH_FRAMES;

  let side = prevSide;
  let ambiguous = false;
  const wantsSwitch = prevSide === 'front'
    ? (costBack + HYSTERESIS_MARGIN <= costFront)
    : (costFront + HYSTERESIS_MARGIN <= costBack);
  const targetSide = prevSide === 'front' ? 'back' : 'front';

  if (wantsSwitch) {
    if (!hasPrev || scoreDiff >= STRONG_SWITCH_MARGIN || minFrames <= 1) {
      side = targetSide;
      if (actorState?.limbPendingSwitch) actorState.limbPendingSwitch[limbKey] = null;
    } else {
      const pend = actorState?.limbPendingSwitch?.[limbKey];
      const count = (pend && pend.target === targetSide ? pend.count : 0) + 1;
      if (count >= minFrames) {
        side = targetSide;
        if (actorState?.limbPendingSwitch) actorState.limbPendingSwitch[limbKey] = null;
      } else {
        if (actorState?.limbPendingSwitch) actorState.limbPendingSwitch[limbKey] = { target: targetSide, count };
        ambiguous = true;
      }
    }
  } else {
    if (actorState?.limbPendingSwitch) actorState.limbPendingSwitch[limbKey] = null;
    if (scoreDiff < HYSTERESIS_MARGIN) ambiguous = true;
  }

  if (actorState?.limbSideState) actorState.limbSideState[limbKey] = side;
  const candidate = side === 'front' ? candFront : candBack;
  return { side, candidate, ambiguous, scoreDiff };
}
