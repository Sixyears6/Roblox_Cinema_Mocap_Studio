/**
 * Roblox R15 Motor6D Damped Least-Squares 2-Bone IK Solver (MIT-adapted from hildlabs/openrig-studio).
 * Solves 3-DOF upper + 1-DOF hinge lower (elbow [0..150 deg], knee [-150..0 deg]) with
 * wrist/ankle target + soft elbow/knee flare hint so overhead, double-elbow, crossed-X,
 * and deep-kneeling poses stay clean with zero back-face arm flipping.
 */
import * as THREE from '../../vendor/three/build/three.module.js';
import { RIG_CONFIG, solveSingleActorPose, sanitizeQuat, computeScapulaFollow } from './rig_solver.js';
import { computeFloorClampY } from './shot_root.js';

const DEG2RAD = Math.PI / 180;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const safeNum = (v, fb = 0) => (Number.isFinite(v) ? v : fb);

export const OPENRIG_LIMITS_DEG = {
  leftUpperArm:  [[-180, 65], [-65, 65], [-75, 180]],
  rightUpperArm: [[-180, 65], [-65, 65], [-180, 75]],
  leftLowerArm:  [[-150, 0], [0, 0], [0, 0]],
  rightLowerArm: [[-150, 0], [0, 0], [0, 0]],
  leftUpperLeg:  [[-120, 45], [-32, 32], [-20, 60]],
  rightUpperLeg: [[-120, 45], [-32, 32], [-60, 20]],
  leftLowerLeg:  [[0, 150], [0, 0], [0, 0]],
  rightLowerLeg: [[0, 150], [0, 0], [0, 0]],
};

function solve4x4(A, b) {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-10) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[4] / row[i]);
}

function fkLimbLocal(angles, uLen, lLen) {
  const qU = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(angles[0] * DEG2RAD, angles[1] * DEG2RAD, angles[2] * DEG2RAD, 'XYZ')
  );
  const qL = new THREE.Quaternion().setFromEuler(new THREE.Euler(angles[3] * DEG2RAD, 0, 0, 'XYZ'));
  const el = new THREE.Vector3(0, -uLen, 0).applyQuaternion(qU);
  const wr = el.clone().add(new THREE.Vector3(0, -lLen, 0).applyQuaternion(qU.clone().multiply(qL)));
  return { el, wr, qU, qL };
}

/**
 * Solves 2-bone R15 limb in parent-local Three.js space (+X Left, +Y Up, +Z Front).
 * Optional `elbowHintLocal` resolves swivel ambiguity cleanly (6-residual DLS).
 */
export function solveOpenRig2BoneIK(upperKey, lowerKey, targetLocal, uLen, lLen, initDeg = null, elbowHintLocal = null) {
  const uLim = OPENRIG_LIMITS_DEG[upperKey] || [[-180, 180], [-65, 65], [-180, 180]];
  const lLim = OPENRIG_LIMITS_DEG[lowerKey] || [[0, 150], [0, 0], [0, 0]];
  const lims = [uLim[0], uLim[1], uLim[2], lLim[0]];
  const isLeg = upperKey.includes('Leg');
  const reach = uLen + lLen;

  // Smart warm-start: overhead straight arm starts near +170 deg X (keeps RED FRONT forward!)
  let state;
  if (Array.isArray(initDeg) && initDeg.length === 4) {
    state = initDeg.map((v, i) => clamp(v, lims[i][0], lims[i][1]));
  } else if (!isLeg && targetLocal.y > reach * 0.45) {
    // Overhead raise via Z rotation keeps RED +Z FRONT facing the camera!
    const zInit = upperKey === 'leftUpperArm' ? 168 : -168;
    state = [-8, 0, zInit, -8].map((v, i) => clamp(v, lims[i][0], lims[i][1]));
  } else if (!isLeg && Math.abs(targetLocal.x) < 0.25 && targetLocal.z > 0.12) {
    // Cross-body / in-front-of-chest warm start
    const yInit = upperKey === 'leftUpperArm' ? -35 : 35;
    state = [-45, yInit, 0, -75].map((v, i) => clamp(v, lims[i][0], lims[i][1]));
  } else {
    state = [isLeg ? -20 : -25, 0, 0, isLeg ? 25 : -40].map((v, i) => clamp(v, lims[i][0], lims[i][1]));
  }

  const wEl = elbowHintLocal ? 0.32 : 0.0;
  const residual = (s) => {
    const fk = fkLimbLocal(s, uLen, lLen);
    const out = [targetLocal.x - fk.wr.x, targetLocal.y - fk.wr.y, targetLocal.z - fk.wr.z];
    if (elbowHintLocal) {
      out.push(
        (elbowHintLocal.x - fk.el.x) * wEl,
        (elbowHintLocal.y - fk.el.y) * wEl,
        (elbowHintLocal.z - fk.el.z) * wEl
      );
    }
    return out;
  };

  let e = residual(state);
  const norm = (arr) => Math.hypot(...arr);
  let en = norm(e);
  let lambda = 18;
  const m = e.length;

  for (let it = 0; it < 65 && en > 0.004; it++) {
    const fk0 = fkLimbLocal(state, uLen, lLen);
    const J = [0, 1, 2, 3].map((idx) => {
      const s = [...state];
      const v = s[idx];
      s[idx] = clamp(v + 0.5, lims[idx][0], lims[idx][1]);
      if (s[idx] === v) s[idx] = clamp(v - 0.5, lims[idx][0], lims[idx][1]);
      const dh = s[idx] - v;
      if (Math.abs(dh) < 1e-6) return new Array(m).fill(0);
      const fk1 = fkLimbLocal(s, uLen, lLen);
      const col = [(fk1.wr.x - fk0.wr.x) / dh, (fk1.wr.y - fk0.wr.y) / dh, (fk1.wr.z - fk0.wr.z) / dh];
      if (elbowHintLocal) {
        col.push(
          ((fk1.el.x - fk0.el.x) * wEl) / dh,
          ((fk1.el.y - fk0.el.y) * wEl) / dh,
          ((fk1.el.z - fk0.el.z) * wEl) / dh
        );
      }
      return col;
    });

    const A = [0, 1, 2, 3].map((a) =>
      [0, 1, 2, 3].map((b) => {
        let sum = 0;
        for (let k = 0; k < m; k++) sum += J[a][k] * J[b][k];
        return sum + (a === b ? lambda * 1e-4 : 0);
      })
    );
    const g = [0, 1, 2, 3].map((a) => {
      let sum = 0;
      for (let k = 0; k < m; k++) sum += J[a][k] * e[k];
      return sum;
    });

    const delta = solve4x4(A, g);
    if (!delta) break;

    const next = state.map((v, i) => clamp(v + clamp(delta[i], -22, 22), lims[i][0], lims[i][1]));
    const ne = residual(next);
    const nen = norm(ne);
    if (nen < en) {
      state = next; e = ne; en = nen; lambda = Math.max(1, lambda * 0.5);
    } else {
      lambda *= 4;
      if (lambda > 1e6) break;
    }
  }

  const final = fkLimbLocal(state, uLen, lLen);
  const wristErr = final.wr.distanceTo(targetLocal);
  return { qUpper: final.qU.normalize(), qLower: final.qL.normalize(), anglesDeg: state, error: wristErr };
}

function wlmVec(wlm, idx) {
  const p = wlm?.[idx];
  if (!p) return null;
  // MediaPipe/RTMW3D world (+X Left, +Y Down, +Z Back) -> Three.js R15 (+X Left, +Y Up, +Z Front)
  return new THREE.Vector3(safeNum(p.x), -safeNum(p.y), -safeNum(p.z));
}

/**
 * Full-body R15 pose solver combining rig_solver torso/head/pose_hold with
 * OpenRig 2-Bone 1-DOF-hinge IK on all observed arms and legs.
 */
export function solveSingleActorOpenRigIK(actorState, wlm, lm2d = null, opts = {}) {
  const baseMeta = solveSingleActorPose(actorState, wlm, lm2d, opts);
  if (!baseMeta || !Array.isArray(wlm) || wlm.length < 29) return baseMeta;

  const BL = RIG_CONFIG.boneLengths;
  const Q = actorState.quats;
  if (!actorState.openRigPrevDeg || opts.isCut) actorState.openRigPrevDeg = {};

  const qLowerW = sanitizeQuat(Q.lowerTorso);
  const qUpperW = qLowerW.clone().multiply(sanitizeQuat(Q.midTorso)).multiply(sanitizeQuat(Q.upperTorso));
  const invUpperW = qUpperW.clone().invert();
  const invLowerW = qLowerW.clone().invert();
  const alpha = opts.snapInstant ? 1.0 : clamp(safeNum(opts.alpha, 0.8), 0.15, 1.0);

  const refineLimb = (group, upperKey, lowerKey, distalKey, aIdx, bIdx, cIdx, uLen, lLen, invParentW) => {
    if (actorState.groupConfidence?.[group]?.state !== 'observed') return;
    const pA = wlmVec(wlm, aIdx), pB = wlmVec(wlm, bIdx), pC = wlmVec(wlm, cIdx);
    if (!pA || !pB || !pC) return;

    const vAB = pB.clone().sub(pA);
    const vBC = pC.clone().sub(pB);
    const humanLen = vAB.length() + vBC.length();
    if (humanLen < 1e-4) return;
    const scale = (uLen + lLen) / humanLen;

    const elLocal = vAB.clone().multiplyScalar(scale).applyQuaternion(invParentW);
    const wrLocal = pC.clone().sub(pA).multiplyScalar(scale).applyQuaternion(invParentW);

    const prev = opts.isCut ? null : (actorState.openRigPrevDeg[group] || null);
    const ik = solveOpenRig2BoneIK(upperKey, lowerKey, wrLocal, uLen, lLen, prev, elLocal);
    actorState.openRigPrevDeg[group] = ik.anglesDeg;

    if (alpha >= 0.96 || opts.isCut) {
      Q[upperKey].copy(ik.qUpper);
      Q[lowerKey].copy(ik.qLower);
    } else {
      Q[upperKey].slerp(ik.qUpper, alpha).normalize();
      Q[lowerKey].slerp(ik.qLower, alpha).normalize();
    }
    Q[distalKey].set(0, 0, 0, 1);

    for (const k of [upperKey, lowerKey, distalKey]) {
      const e = new THREE.Euler().setFromQuaternion(Q[k], 'XYZ');
      actorState.pose[k] = [safeNum(e.x), safeNum(e.y), safeNum(e.z)];
      if (actorState.rig?.[k]) actorState.rig[k].quaternion.copy(Q[k]);
      if (baseMeta.quatsCopy) baseMeta.quatsCopy[k] = Q[k].clone();
    }
  };

  refineLimb('leftArm',  'leftUpperArm',  'leftLowerArm',  'leftHand',  11, 13, 15, BL.UPPER_ARM_LEN, BL.LOWER_ARM_LEN, invUpperW);
  refineLimb('rightArm', 'rightUpperArm', 'rightLowerArm', 'rightHand', 12, 14, 16, BL.UPPER_ARM_LEN, BL.LOWER_ARM_LEN, invUpperW);
  refineLimb('leftLeg',  'leftUpperLeg',  'leftLowerLeg',  'leftFoot',  23, 25, 27, BL.UPPER_LEG_LEN, BL.LOWER_LEG_LEN, invLowerW);
  refineLimb('rightLeg', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 24, 26, 28, BL.UPPER_LEG_LEN, BL.LOWER_LEG_LEN, invLowerW);

  // Re-ground floor after leg IK
  if (Array.isArray(actorState.pose.rootPos)) {
    const newY = computeFloorClampY(Q, RIG_CONFIG, actorState.baseRootY, actorState.pose.rootPos[1], false);
    actorState.pose.rootPos[1] = Number(newY.toFixed(4));
    if (actorState.rig?.root) {
      const baseRootY = safeNum(actorState.baseRootY, BL.baseRootY);
      actorState.rig.root.position.y = baseRootY + actorState.pose.rootPos[1];
    }
  }
  computeScapulaFollow(actorState.rig);
  actorState.poseSource = 'openrig_ik';
  return baseMeta;
}
