const HYSTERESIS_MARGIN = 0.18;

export function resetLimbHypotheses(actorState) {
  if (!actorState) return;
  actorState.limbSideState = {};
  actorState.limbAmbiguous = {};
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

  const override = evalCtx?.userOverride;
  if (override === 'front' || override === 'back') {
    const candidate = override === 'front' ? candFront : candBack;
    if (actorState?.limbSideState) actorState.limbSideState[limbKey] = override;
    return { side: override, candidate, ambiguous: false, scoreDiff: 1.0 };
  }

  const costFront = scoreCandidate(candFront, evalCtx);
  const costBack = scoreCandidate(candBack, evalCtx);
  const scoreDiff = Math.abs(costFront - costBack);
  const prevSide = actorState?.limbSideState?.[limbKey] || 'front';

  let side = prevSide;
  let ambiguous = false;

  if (prevSide === 'front') {
    if (costBack + HYSTERESIS_MARGIN <= costFront) {
      side = 'back';
    } else if (scoreDiff < HYSTERESIS_MARGIN) {
      ambiguous = true;
    }
  } else {
    if (costFront + HYSTERESIS_MARGIN <= costBack) {
      side = 'front';
    } else if (scoreDiff < HYSTERESIS_MARGIN) {
      ambiguous = true;
    }
  }

  if (actorState?.limbSideState) actorState.limbSideState[limbKey] = side;
  const candidate = side === 'front' ? candFront : candBack;
  return { side, candidate, ambiguous, scoreDiff };
}
