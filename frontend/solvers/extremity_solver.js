import * as THREE from '../../vendor/three/build/three.module.js';
import rigConfig from '../../rig_config.json' with { type: 'json' };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function solveLowerLimbFromWorldDirection(ctx, vL_world, qUpperWorld, isLeg) {
  const vL_inUpper = vL_world.clone().normalize()
    .applyQuaternion(ctx.sanitizeQuat(qUpperWorld).invert()).normalize();

  if (isLeg) {
    if (vL_inUpper.z > 0.12) {
      vL_inUpper.z = 0.12;
      vL_inUpper.normalize();
    }
  } else if (vL_inUpper.z < -0.22) {
    vL_inUpper.z = -0.22;
    vL_inUpper.normalize();
  }

  let bendRad = Math.acos(clamp(ctx.DOWN_VEC.dot(vL_inUpper), -1, 1));
  if (!isLeg) {
    const maxElbowRad = (150 * Math.PI) / 180;
    if (bendRad > maxElbowRad) {
      bendRad = maxElbowRad;
      const sinE = Math.sin(maxElbowRad);
      const cosE = Math.cos(maxElbowRad);
      const horizLen = Math.hypot(vL_inUpper.x, vL_inUpper.z);
      vL_inUpper.set(
        (horizLen > 1e-6 ? vL_inUpper.x / horizLen : 0) * sinE,
        -cosE,
        (horizLen > 1e-6 ? vL_inUpper.z / horizLen : 1) * sinE
      ).normalize();
    }
  }

  let qLower = ctx.zeroTwistSwing(ctx.DOWN_VEC, vL_inUpper, ctx.FWD_VEC);
  const lowLim = isLeg
    ? rigConfig.anatomicalLimits.leftLowerLeg
    : rigConfig.anatomicalLimits.leftLowerArm;
  const maxSwing = isLeg
    ? lowLim.maxSwingRad
    : Math.min(lowLim.maxSwingRad, (150 * Math.PI) / 180);
  return ctx.clampSwingTwist(
    qLower,
    lowLim.axis,
    maxSwing,
    lowLim.minTwistRad,
    lowLim.maxTwistRad
  );
}

export function solveHandLocal(ctx, wlm, vis, wristIdx, pinkyIdx, indexIdx,
  sideSign, lowerArmWorldQ, rigHandSig, extremityBudget, zScale, handState
) {
  const hasSig = Boolean(rigHandSig && (rigHandSig.conf ?? 0) >= 0.30);
  const hasLm = vis(wristIdx) >= 0.30 && vis(pinkyIdx) >= 0.30 && vis(indexIdx) >= 0.30;
  if (!hasSig && !hasLm) {
    if (!handState?.lastQuaternion) return new THREE.Quaternion();
    if (!handState.dropoutStartQuat) {
      handState.dropoutStartQuat = handState.lastQuaternion.clone();
      handState.dropoutFrames = 0;
    }
    handState.dropoutFrames += 1;
    const fade = clamp((handState.dropoutFrames - 1) / 4, 0, 1);
    const qFaded = handState.dropoutStartQuat.clone().slerp(ctx.ID_QUAT, fade);
    handState.lastQuaternion.copy(qFaded);
    return ctx.sanitizeQuat(qFaded);
  }
  if (handState) {
    handState.dropoutStartQuat = null;
    handState.dropoutFrames = 0;
  }

  const restPalm = new THREE.Vector3(-sideSign, 0, 0);
  let handDirW;
  let palmNormalW;

  if (hasSig) {
    handDirW = ctx.sanitizeVec3(rigHandSig.dir, ctx.DOWN_VEC).normalize();
    palmNormalW = ctx.sanitizeVec3(rigHandSig.palmNormal, restPalm).normalize();
  } else {
    const wr = ctx.mpWorldToR15(wlm[wristIdx], zScale);
    const pnk = ctx.mpWorldToR15(wlm[pinkyIdx], zScale);
    const idx = ctx.mpWorldToR15(wlm[indexIdx], zScale);
    const knuckleMid = new THREE.Vector3().addVectors(idx, pnk).multiplyScalar(0.5);
    handDirW = new THREE.Vector3().subVectors(knuckleMid, wr);
    if (handDirW.lengthSq() < 1e-6) return new THREE.Quaternion();
    handDirW.normalize();
    const vIdx = new THREE.Vector3().subVectors(idx, wr);
    const vPnk = new THREE.Vector3().subVectors(pnk, wr);
    palmNormalW = sideSign > 0
      ? new THREE.Vector3().crossVectors(vPnk, vIdx)
      : new THREE.Vector3().crossVectors(vIdx, vPnk);
    if (palmNormalW.lengthSq() < 1e-7) {
      palmNormalW = restPalm.clone().applyQuaternion(lowerArmWorldQ);
    } else {
      palmNormalW.normalize();
    }
  }

  const invLower = ctx.sanitizeQuat(lowerArmWorldQ).invert();
  const handDirL = handDirW.clone().applyQuaternion(invLower).normalize();
  const palmNormalL = palmNormalW.clone().applyQuaternion(invLower).normalize();
  const prevPoleDir = handState?.palmNormalL || null;
  let poleDir = palmNormalL;
  if (prevPoleDir) {
    const prevOrtho = prevPoleDir.clone().addScaledVector(handDirL, -prevPoleDir.dot(handDirL));
    if (prevOrtho.lengthSq() > 1e-8) {
      prevOrtho.normalize();
      const poleStep = Math.acos(clamp(prevOrtho.dot(palmNormalL), -1, 1));
      if (poleStep < 0.35) {
        poleDir = prevOrtho.lerp(palmNormalL, 0.30);
        poleDir.addScaledVector(handDirL, -poleDir.dot(handDirL));
        if (poleDir.lengthSq() > 1e-8) poleDir.normalize();
        else poleDir = palmNormalL;
      }
    }
  }

  let qHand = ctx.aimWithPole(ctx.DOWN_VEC, handDirL, restPalm, poleDir, prevPoleDir);
  const hLim = sideSign > 0
    ? rigConfig.anatomicalLimits.leftHand
    : rigConfig.anatomicalLimits.rightHand;
  qHand = ctx.clampSwingTwist(
    qHand,
    hLim.axis,
    hLim.maxSwingRad,
    hLim.minTwistRad,
    hLim.maxTwistRad
  );
  if (extremityBudget < 0.999) {
    qHand = new THREE.Quaternion().slerp(qHand, clamp(extremityBudget, 0, 1));
  }
  qHand = ctx.sanitizeQuat(qHand);
  if (handState) {
    handState.palmNormalL = poleDir.clone();
    handState.lastQuaternion = qHand.clone();
  }
  return qHand;
}

export function solveFootLocal(ctx, wlm, vis, kneeIdx, ankleIdx, heelIdx, toeIdx,
  lowerLegWorldQ, rigFootSig, extremityBudget, zScale
) {
  const hasSig = Boolean(rigFootSig && (rigFootSig.conf ?? 0) >= 0.30);
  const hasLm = vis(ankleIdx) >= 0.30 && vis(heelIdx) >= 0.30 && vis(toeIdx) >= 0.30;
  if (!hasSig && !hasLm) return new THREE.Quaternion();

  let heelToToeW;
  let ankleUpW;
  if (hasSig) {
    heelToToeW = ctx.sanitizeVec3(rigFootSig.heelToToe, ctx.FWD_VEC).normalize();
    ankleUpW = ctx.sanitizeVec3(rigFootSig.ankleUp, ctx.UP_VEC).normalize();
  } else {
    const ank = ctx.mpWorldToR15(wlm[ankleIdx], zScale);
    const heel = ctx.mpWorldToR15(wlm[heelIdx], zScale);
    const toe = ctx.mpWorldToR15(wlm[toeIdx], zScale);
    heelToToeW = new THREE.Vector3().subVectors(toe, heel);
    if (heelToToeW.lengthSq() < 1e-6) return new THREE.Quaternion();
    heelToToeW.normalize();

    if (vis(kneeIdx) >= 0.30) {
      const knee = ctx.mpWorldToR15(wlm[kneeIdx], zScale);
      const shinUp = new THREE.Vector3().subVectors(knee, ank);
      if (shinUp.lengthSq() > 1e-6) {
        shinUp.normalize();
        const footLeft = new THREE.Vector3().crossVectors(shinUp, heelToToeW);
        if (footLeft.lengthSq() > 1e-6) {
          ankleUpW = new THREE.Vector3().crossVectors(heelToToeW, footLeft).normalize();
        }
      }
    }
    if (!ankleUpW) ankleUpW = ctx.UP_VEC.clone().applyQuaternion(lowerLegWorldQ);
  }

  const invLower = ctx.sanitizeQuat(lowerLegWorldQ).invert();
  const fwdL = heelToToeW.clone().applyQuaternion(invLower).normalize();
  const upL = ankleUpW.clone().applyQuaternion(invLower).normalize();
  let qFoot = ctx.aimWithPole(ctx.FWD_VEC, fwdL, ctx.UP_VEC, upL);
  const fLim = rigConfig.anatomicalLimits.leftFoot;
  qFoot = ctx.clampSwingTwist(
    qFoot,
    fLim.axis,
    fLim.maxSwingRad,
    fLim.minTwistRad,
    fLim.maxTwistRad
  );
  if (extremityBudget < 0.999) {
    qFoot = new THREE.Quaternion().slerp(qFoot, clamp(extremityBudget, 0, 1));
  }
  return ctx.sanitizeQuat(qFoot);
}

