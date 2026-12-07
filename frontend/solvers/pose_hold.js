export const LIMB_CONF_THRESHOLD = 0.35;
export const HOLD_MAX_FRAMES = 18;
export const DECAY_ALPHA = 0.04;

export const GROUP_JOINTS = {
  head: ['neck', 'head'],
  torso: ['lowerTorso', 'midTorso', 'upperTorso'],
  leftArm: ['leftClavicle', 'leftUpperArm', 'leftLowerArm', 'leftHand'],
  rightArm: ['rightClavicle', 'rightUpperArm', 'rightLowerArm', 'rightHand'],
  leftLeg: ['leftUpperLeg', 'leftLowerLeg', 'leftFoot'],
  rightLeg: ['rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
};

function ensurePoseHoldStore(actorState) {
  if (!actorState.poseHold) actorState.poseHold = {};
  if (!actorState.groupConfidence) {
    actorState.groupConfidence = {};
    for (const g of Object.keys(GROUP_JOINTS)) {
      actorState.groupConfidence[g] = { conf: 0, state: 'rest', missedFrames: 0 };
    }
  }
}

export function resetPoseHoldState(actorState) {
  if (!actorState) return;
  actorState.poseHold = {};
  actorState.groupConfidence = {};
  for (const g of Object.keys(GROUP_JOINTS)) {
    actorState.groupConfidence[g] = { conf: 0, state: 'rest', missedFrames: 0 };
  }
}

export function shouldSolveGroupForShot(groupName, shotType, conf = 1.0) {
  if (!shotType || shotType === 'FULL' || shotType === 'WIDE') return true;
  if (shotType === 'EXTREME_CLOSEUP' || shotType === 'CLOSEUP') {
    if (groupName === 'head') return true;
    if (groupName === 'torso') return (Number.isFinite(conf) ? conf : 0) >= 0.45;
    return false;
  }
  if (shotType === 'MEDIUM') {
    if (groupName === 'leftLeg' || groupName === 'rightLeg') {
      return (Number.isFinite(conf) ? conf : 0) >= 0.45;
    }
    return true;
  }
  return true;
}

export function setGroupConfidenceOnly(actorState, groupName, conf) {
  if (!actorState) return;
  ensurePoseHoldStore(actorState);
  const c = Number.isFinite(conf) ? conf : 0;
  actorState.groupConfidence[groupName] = {
    conf: c,
    state: c >= LIMB_CONF_THRESHOLD ? 'observed' : 'low',
    missedFrames: 0,
  };
}

export function updateGroupHold(actorState, groupName, observedConf, currentQuats, restQuats, adaptiveSlerpFn, opts = {}) {
  if (!actorState || !currentQuats) return;
  ensurePoseHoldStore(actorState);
  const joints = GROUP_JOINTS[groupName];
  if (!joints) return;

  const conf = Number.isFinite(observedConf) ? observedConf : 0;
  const prev = actorState.groupConfidence[groupName] || { conf: 0, state: 'rest', missedFrames: 0 };

  if (conf >= LIMB_CONF_THRESHOLD) {
    const saved = {};
    for (const jk of joints) {
      if (currentQuats[jk]) saved[jk] = currentQuats[jk].clone();
    }
    actorState.poseHold[groupName] = saved;
    actorState.groupConfidence[groupName] = { conf, state: 'observed', missedFrames: 0 };
    return;
  }

  const missedFrames = (prev.missedFrames || 0) + 1;
  const saved = actorState.poseHold[groupName];
  let state = 'rest';

  if (saved) {
    if (missedFrames <= HOLD_MAX_FRAMES) {
      for (const jk of joints) {
        if (currentQuats[jk] && saved[jk]) currentQuats[jk].copy(saved[jk]);
      }
      state = 'held';
    } else {
      for (const jk of joints) {
        const qRest = restQuats?.[jk];
        if (currentQuats[jk] && qRest) currentQuats[jk].slerp(qRest, DECAY_ALPHA).normalize();
      }
      state = 'decaying';
    }
  } else {
    const relaxAlpha = Number.isFinite(opts.relaxAlpha) ? opts.relaxAlpha : 0.18;
    const snapInstant = Boolean(opts.snapInstant);
    for (const jk of joints) {
      const qRest = restQuats?.[jk];
      if (currentQuats[jk] && qRest && typeof adaptiveSlerpFn === 'function') {
        adaptiveSlerpFn(currentQuats[jk], qRest, relaxAlpha, snapInstant);
      }
    }
    state = 'rest';
  }

  actorState.groupConfidence[groupName] = { conf, state, missedFrames };
}
