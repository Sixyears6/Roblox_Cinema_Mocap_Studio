import * as THREE from '../../vendor/three/build/three.module.js';
import rigConfig from '../../rig_config.json' with { type: 'json' };
import { QuaternionOneEuroFilter, smoothstep } from './motion_filters.js';
import { LIMB_CONF_THRESHOLD, resetPoseHoldState, shouldSolveGroupForShot, updateGroupHold } from './pose_hold.js';
import { resetShotRootState, updateShotRootPos, computeFloorClampY } from './shot_root.js';
import { resetLimbHypotheses, chooseFrontBackCandidate } from './limb_hypothesis.js';
import { isLandmarkInFrame, solveBlockyArmBasis } from './blocky_arm_solver.js';
import { applyR15AnatomyFixes } from './r15_anatomy_fix.js';
import { applySelfCollisionSolidContact } from './self_collision_solver.js';
import { newLegPushBudget } from './leg_separation.js';
import { clampTwistSafe, decomposeSwingTwist, guardTwist } from './twist_guard.js';
import {
  solveFootLocal,
  solveHandLocal,
  solveLowerLimbFromWorldDirection,
} from './extremity_solver.js';
export { clampTwistSafe, guardTwist };
export const swingTwistDecompose = decomposeSwingTwist;

export const RIG_CONFIG = rigConfig;
export const ROBLOX_STUD_SCALE = rigConfig.ROBLOX_STUD_SCALE;
export const RIG_SCALE = rigConfig.RIG_SCALE;

export const COMPACT_KEY_MAP = Object.freeze({ ...rigConfig.COMPACT_KEY_MAP });
export const R15_CORE_JOINTS = Object.freeze([...rigConfig.R15_CORE_JOINTS]);

export const SHORT_TO_JOINT_MAP = Object.freeze(
  Object.fromEntries(Object.entries(COMPACT_KEY_MAP).map(([k, v]) => [v, k]))
);

export const JOINT_KEYS = Object.freeze(Object.keys(COMPACT_KEY_MAP));
export const COMPACT_JOINT_KEYS = Object.freeze(Object.values(COMPACT_KEY_MAP));
export const LEGACY_JOINT_KEYS = Object.freeze([
  'lowerTorso',
  'upperTorso',
  'head',
  'leftUpperArm',
  'leftLowerArm',
  'rightUpperArm',
  'rightLowerArm',
  'leftUpperLeg',
  'leftLowerLeg',
  'rightUpperLeg',
  'rightLowerLeg',
]);

export const UP_VEC = new THREE.Vector3(0, 1, 0);
export const DOWN_VEC = new THREE.Vector3(0, -1, 0);
export const LEFT_VEC = new THREE.Vector3(1, 0, 0);
export const FWD_VEC = new THREE.Vector3(0, 0, 1);
export const ID_QUAT = new THREE.Quaternion(0, 0, 0, 1);

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;
const safeNum = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);
const POLE_TEMPORAL_MAX_STEP_RAD = clamp(
  safeNum(rigConfig.limbSolver?.poleTemporalMaxStepRad, 0.2),
  0,
  Math.PI
);
const LOWER_BODY_JOINTS = new Set([
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
  'rightUpperLeg', 'rightLowerLeg', 'rightFoot',
]);

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vD = new THREE.Vector3();
const _qA = new THREE.Quaternion();
const _qB = new THREE.Quaternion();
const _m4 = new THREE.Matrix4();

export function sanitizeVec3(v, fallback = [0, 1, 0]) {
  const fb = Array.isArray(fallback)
    ? fallback
    : [fallback?.x ?? 0, fallback?.y ?? 1, fallback?.z ?? 0];
  let x, y, z;
  if (Array.isArray(v)) {
    x = v[0]; y = v[1]; z = v[2];
  } else if (v && typeof v === 'object') {
    x = v.x; y = v.y; z = v.z;
  }
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return new THREE.Vector3(safeNum(fb[0], 0), safeNum(fb[1], 1), safeNum(fb[2], 0));
  }
  return new THREE.Vector3(x, y, z);
}

export function sanitizeQuat(q, fallback = ID_QUAT) {
  let x, y, z, w;
  if (Array.isArray(q)) {
    x = q[0]; y = q[1]; z = q[2]; w = q[3];
  } else if (q && typeof q === 'object') {
    x = q.x; y = q.y; z = q.z; w = q.w;
  }
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(w)) {
    return new THREE.Quaternion(fallback.x, fallback.y, fallback.z, fallback.w).normalize();
  }
  const lenSq = x * x + y * y + z * z + w * w;
  if (lenSq < 1e-12) {
    return new THREE.Quaternion(fallback.x, fallback.y, fallback.z, fallback.w).normalize();
  }
  const inv = 1 / Math.sqrt(lenSq);
  return new THREE.Quaternion(x * inv, y * inv, z * inv, w * inv);
}

export function clampSwingTwist(qIn, axisIn, maxSwingRad, minTwistRad, maxTwistRad) {
  const ax = sanitizeVec3(axisIn, UP_VEC);
  if (ax.lengthSq() < 1e-12) ax.set(0, 1, 0);
  ax.normalize();

  const { swing, twistAngle } = swingTwistDecompose(qIn, ax);
  if (swing.w < 0) swing.set(-swing.x, -swing.y, -swing.z, -swing.w);

  const vLen = Math.hypot(swing.x, swing.y, swing.z);
  const swingAngle = 2 * Math.atan2(vLen, swing.w);
  if (swingAngle > maxSwingRad && vLen > 1e-8) {
    const half = maxSwingRad * 0.5;
    const s = Math.sin(half) / vLen;
    swing.set(swing.x * s, swing.y * s, swing.z * s, Math.cos(half));
  }

  const clampedTwist = clamp(twistAngle, minTwistRad, maxTwistRad);
  const twist = new THREE.Quaternion().setFromAxisAngle(ax, clampedTwist);
  return sanitizeQuat(swing.multiply(twist));
}

export function clampSwingCone(qIn, axisIn, maxSwingRad) {
  return clampSwingTwist(qIn, axisIn, maxSwingRad, -Math.PI, Math.PI);
}

export function aimWithPole(boneRestAxis, targetDir, frontRestAxis, poleDir, prevPoleDir = null) {
  const r1 = sanitizeVec3(boneRestAxis, DOWN_VEC);
  if (r1.lengthSq() < 1e-12) r1.set(0, -1, 0);
  r1.normalize();

  const r2 = sanitizeVec3(frontRestAxis, FWD_VEC);
  r2.addScaledVector(r1, -r2.dot(r1));
  if (r2.lengthSq() < 1e-8) {
    r2.set(Math.abs(r1.z) < 0.9 ? 0 : 1, 0, Math.abs(r1.z) < 0.9 ? 1 : 0);
    r2.addScaledVector(r1, -r2.dot(r1));
  }
  r2.normalize();
  const r3 = new THREE.Vector3().crossVectors(r1, r2).normalize();

  const t1 = sanitizeVec3(targetDir, r1);
  if (t1.lengthSq() < 1e-12) t1.copy(r1);
  t1.normalize();

  const t2 = sanitizeVec3(poleDir, r2);
  if (t2.lengthSq() > 1e-12) t2.normalize();
  t2.addScaledVector(t1, -t2.dot(t1));
  const rawProjLen = t2.length();

  if (prevPoleDir && rawProjLen < 0.28) {
    const prevOrtho = sanitizeVec3(prevPoleDir, r2);
    prevOrtho.addScaledVector(t1, -prevOrtho.dot(t1));
    if (prevOrtho.lengthSq() > 1e-8) {
      prevOrtho.normalize();
      if (rawProjLen < 1e-4) {
        t2.copy(prevOrtho);
      } else {
        const curN = t2.clone().divideScalar(rawProjLen);
        const w = smoothstep((rawProjLen - 0.05) / 0.23);

        if (curN.dot(prevOrtho) < -0.5 && rawProjLen < 0.14) {
          t2.copy(prevOrtho);
        } else {
          t2.lerpVectors(prevOrtho, curN, w);
          t2.addScaledVector(t1, -t2.dot(t1));
          if (t2.lengthSq() < 1e-8) t2.copy(prevOrtho);
        }
      }
    }
  }

  if (t2.lengthSq() < 1e-8) {
    t2.copy(r2).addScaledVector(t1, -r2.dot(t1));
    if (t2.lengthSq() < 1e-8) {
      t2.set(Math.abs(t1.x) < 0.9 ? 1 : 0, Math.abs(t1.x) < 0.9 ? 0 : 1, 0);
      t2.addScaledVector(t1, -t2.dot(t1));
    }
  }
  t2.normalize();
  const t3 = new THREE.Vector3().crossVectors(t1, t2).normalize();

  const b11 = t1.x * r1.x + t2.x * r2.x + t3.x * r3.x;
  const b12 = t1.x * r1.y + t2.x * r2.y + t3.x * r3.y;
  const b13 = t1.x * r1.z + t2.x * r2.z + t3.x * r3.z;
  const b21 = t1.y * r1.x + t2.y * r2.x + t3.y * r3.x;
  const b22 = t1.y * r1.y + t2.y * r2.y + t3.y * r3.y;
  const b23 = t1.y * r1.z + t2.y * r2.z + t3.y * r3.z;
  const b31 = t1.z * r1.x + t2.z * r2.x + t3.z * r3.x;
  const b32 = t1.z * r1.y + t2.z * r2.y + t3.z * r3.y;
  const b33 = t1.z * r1.z + t2.z * r2.z + t3.z * r3.z;

  _m4.set(
    b11, b12, b13, 0,
    b21, b22, b23, 0,
    b31, b32, b33, 0,
    0, 0, 0, 1
  );
  return sanitizeQuat(new THREE.Quaternion().setFromRotationMatrix(_m4));
}

export function basisQuatFromLeftUp(leftVec, upVec) {
  const yAxis = sanitizeVec3(upVec, UP_VEC);
  if (yAxis.lengthSq() < 1e-8) return new THREE.Quaternion();
  yAxis.normalize();

  const xTemp = sanitizeVec3(leftVec, LEFT_VEC);
  if (xTemp.lengthSq() < 1e-8) return new THREE.Quaternion();
  xTemp.normalize();

  const zAxis = new THREE.Vector3().crossVectors(xTemp, yAxis);
  if (zAxis.lengthSq() < 1e-8) {

    const alt = Math.abs(yAxis.z) < 0.9 ? FWD_VEC : LEFT_VEC;
    zAxis.crossVectors(alt, yAxis);
    if (zAxis.lengthSq() < 1e-8) return new THREE.Quaternion();
  }
  zAxis.normalize();
  const xAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize();
  _m4.makeBasis(xAxis, yAxis, zAxis);
  return sanitizeQuat(new THREE.Quaternion().setFromRotationMatrix(_m4));
}

export function clampForwardElevation(qIn, maxElevationRad = 0.35) {
  const q = sanitizeQuat(qIn);
  const maxElevation = Math.sin(clamp(maxElevationRad, 0, Math.PI / 2));
  const forward = FWD_VEC.clone().applyQuaternion(q).normalize();
  if (forward.y <= maxElevation) return q;

  const horizontal = Math.hypot(forward.x, forward.z);
  if (horizontal < 1e-8) {
    forward.set(0, maxElevation, Math.sqrt(Math.max(0, 1 - maxElevation * maxElevation)));
  } else {
    const horizontalScale = Math.sqrt(Math.max(0, 1 - maxElevation * maxElevation)) / horizontal;
    forward.set(forward.x * horizontalScale, maxElevation, forward.z * horizontalScale);
  }

  const left = LEFT_VEC.clone().applyQuaternion(q);
  left.addScaledVector(forward, -left.dot(forward));
  if (left.lengthSq() < 1e-8) {
    left.set(1, 0, 0).addScaledVector(forward, -forward.x).normalize();
  } else {
    left.normalize();
  }
  const up = new THREE.Vector3().crossVectors(forward, left).normalize();
  return basisQuatFromLeftUp(left, up);
}

export function createSkeletonHierarchy(ThreeNs = THREE, slotIndex = 0) {
  const T = ThreeNs;
  const bl = rigConfig.boneLengths;
  const root = new T.Group();
  root.position.set(0, bl.baseRootY, 0);
  root.visible = slotIndex === 0;

  const lowerTorso = new T.Group();
  lowerTorso.position.set(0, 0, 0);
  root.add(lowerTorso);

  const midTorso = new T.Group();
  midTorso.position.set(0, bl.midTorsoY, 0);
  lowerTorso.add(midTorso);

  const upperTorso = new T.Group();
  upperTorso.position.set(0, bl.upperTorsoY, 0);
  midTorso.add(upperTorso);

  const neck = new T.Group();
  neck.position.set(0, bl.neckY, 0);
  upperTorso.add(neck);

  const head = new T.Group();
  head.position.set(0, 0.0, 0);
  neck.add(head);

  const leftClavicle = new T.Group();
  leftClavicle.position.set(bl.clavicleOffset[0], bl.clavicleOffset[1], bl.clavicleOffset[2]);
  upperTorso.add(leftClavicle);

  const leftUpperArm = new T.Group();
  leftUpperArm.position.set(bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]);
  leftUpperArm.userData.restPos = [...bl.upperArmRestOffset];
  leftClavicle.add(leftUpperArm);

  const leftLowerArm = new T.Group();
  leftLowerArm.position.set(0, -bl.UPPER_ARM_LEN, 0);
  leftUpperArm.add(leftLowerArm);

  const leftHand = new T.Group();
  leftHand.position.set(0, -bl.LOWER_ARM_LEN, 0);
  leftLowerArm.add(leftHand);

  const rightClavicle = new T.Group();
  rightClavicle.position.set(-bl.clavicleOffset[0], bl.clavicleOffset[1], bl.clavicleOffset[2]);
  upperTorso.add(rightClavicle);

  const rightUpperArm = new T.Group();
  rightUpperArm.position.set(-bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]);
  rightUpperArm.userData.restPos = [-bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]];
  rightClavicle.add(rightUpperArm);

  const rightLowerArm = new T.Group();
  rightLowerArm.position.set(0, -bl.UPPER_ARM_LEN, 0);
  rightUpperArm.add(rightLowerArm);

  const rightHand = new T.Group();
  rightHand.position.set(0, -bl.LOWER_ARM_LEN, 0);
  rightLowerArm.add(rightHand);

  const leftUpperLeg = new T.Group();
  leftUpperLeg.position.set(bl.hipOffset[0], bl.hipOffset[1], bl.hipOffset[2]);
  lowerTorso.add(leftUpperLeg);

  const leftLowerLeg = new T.Group();
  leftLowerLeg.position.set(0, -bl.UPPER_LEG_LEN, 0);
  leftUpperLeg.add(leftLowerLeg);

  const leftFoot = new T.Group();
  leftFoot.position.set(0, -bl.LOWER_LEG_LEN, 0);
  leftLowerLeg.add(leftFoot);

  const rightUpperLeg = new T.Group();
  rightUpperLeg.position.set(-bl.hipOffset[0], bl.hipOffset[1], bl.hipOffset[2]);
  lowerTorso.add(rightUpperLeg);

  const rightLowerLeg = new T.Group();
  rightLowerLeg.position.set(0, -bl.UPPER_LEG_LEN, 0);
  rightUpperLeg.add(rightLowerLeg);

  const rightFoot = new T.Group();
  rightFoot.position.set(0, -bl.LOWER_LEG_LEN, 0);
  rightLowerLeg.add(rightFoot);

  const quats = {};
  const pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    quats[k] = new T.Quaternion();
    pose[k] = [0, 0, 0];
  }

  return {
    id: slotIndex,
    baseRootY: rigConfig.boneLengths.baseRootY,
    lastHip2dX: 0.5,
    active: slotIndex === 0,
    customNodes: [],
    clavLocL: [0, 0, 0],
    clavLocR: [0, 0, 0],
    rig: {
      root,
      lowerTorso,
      midTorso,
      upperTorso,
      neck,
      head,
      leftClavicle,
      leftUpperArm,
      leftLowerArm,
      leftHand,
      rightClavicle,
      rightUpperArm,
      rightLowerArm,
      rightHand,
      leftUpperLeg,
      leftLowerLeg,
      leftFoot,
      rightUpperLeg,
      rightLowerLeg,
      rightFoot,
      placeholderMeshes: [],
    },
    quats,
    pose,
  };
}

export function computeScapulaFollow(rig) {
  const out = { clavLocL: [0, 0, 0], clavLocR: [0, 0, 0] };
  if (!rig) return out;
  for (const armKey of ['leftUpperArm', 'rightUpperArm']) {
    const arm = rig[armKey];
    if (!arm) continue;
    const rp = arm.userData?.restPos;
    if (Array.isArray(rp) && rp.length === 3 && rp.every(Number.isFinite)) {
      arm.position.set(rp[0], rp[1], rp[2]);
    }
  }
  return out;
}

function adaptiveSlerp(curQ, targetQ, baseAlpha, snapInstant = false) {
  const tgt = sanitizeQuat(targetQ);
  if (snapInstant || baseAlpha >= 0.96) {
    curQ.copy(tgt);
    return;
  }
  const diff = curQ.angleTo(tgt);
  let dynamicAlpha = baseAlpha;
  if (diff < 0.05) dynamicAlpha = baseAlpha * 0.55;
  else if (diff > 1.15) dynamicAlpha = clamp(baseAlpha * 0.72, 0.22, 0.58);
  else if (diff > 0.35) dynamicAlpha = clamp(baseAlpha + diff * 0.55, baseAlpha, 0.90);
  else dynamicAlpha = clamp(baseAlpha + diff * 0.32, baseAlpha, 0.88);
  curQ.slerp(tgt, dynamicAlpha);
  curQ.normalize();
}

function lerpVec3(cur, target, alpha) {
  cur[0] = lerp(safeNum(cur[0]), safeNum(target[0]), alpha);
  cur[1] = lerp(safeNum(cur[1]), safeNum(target[1]), alpha);
  cur[2] = lerp(safeNum(cur[2]), safeNum(target[2]), alpha);
}

function quatToEulerArr(q) {
  const e = new THREE.Euler().setFromQuaternion(sanitizeQuat(q), 'XYZ');
  return [safeNum(e.x), safeNum(e.y), safeNum(e.z)];
}

function mpWorldToR15(lm, zScale) {
  if (!lm) return new THREE.Vector3();
  return new THREE.Vector3(safeNum(lm.x), -safeNum(lm.y), -safeNum(lm.z) * zScale);
}

const EXTREMITY_CTX = {
  DOWN_VEC,
  FWD_VEC,
  ID_QUAT,
  UP_VEC,
  sanitizeVec3,
  sanitizeQuat,
  mpWorldToR15,
  aimWithPole,
  clampSwingTwist,
  zeroTwistSwing,
};

function rebuildMidJoint(pA, pB, pC, isKnee) {
  const upper = pA.distanceTo(pB);
  const lower = pB.distanceTo(pC);
  const span = pA.distanceTo(pC);
  const ratio = upper / Math.max(lower, 1e-4);
  const stretched = ratio < 0.42 || ratio > 2.35 || upper < 1e-3 || lower < 1e-3 || span < 1e-3;
  if (!stretched) return pB.clone();
  const mid = pA.clone().lerp(pC, 0.52);
  const along = new THREE.Vector3().subVectors(pC, pA);
  const alongN = along.lengthSq() > 1e-8 ? along.normalize() : new THREE.Vector3(0, -1, 0);
  const pole = isKnee ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, -0.65, -0.75);
  const bend = pole.clone().addScaledVector(alongN, -pole.dot(alongN));
  if (bend.lengthSq() < 1e-8) bend.set(0, 0, isKnee ? 1 : -1);
  bend.normalize().multiplyScalar(Math.max(span, 0.2) * (isKnee ? 0.22 : 0.16));
  return mid.add(bend);
}

function zeroTwistSwing(fromVec, toVec, hintPole = null) {
  const d = fromVec.dot(toVec);
  if (d > 0.999999) return new THREE.Quaternion();
  if (d < -0.999999) {
    let ax = null;
    if (hintPole && hintPole.lengthSq() > 1e-8) {
      const c = new THREE.Vector3().crossVectors(fromVec, hintPole);
      if (c.lengthSq() > 1e-8) ax = c.normalize();
    }
    if (!ax) {
      ax = Math.abs(fromVec.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
      ax.addScaledVector(fromVec, -ax.dot(fromVec)).normalize();
    }
    return new THREE.Quaternion().setFromAxisAngle(ax, Math.PI);
  }
  return new THREE.Quaternion().setFromUnitVectors(fromVec, toVec);
}

function alignLimbPointsTo2D(pA, pB, pC, lmA, lmB, lmC, hasLower, alignOpts = {}) {
  const outB = pB.clone();
  const outC = pC.clone();
  const trust2d = Boolean(alignOpts.trust2d);
  const alignSeg = (a3, b3, a2, b2) => {
    if (!a2 || !b2) return b3;
    const visPair = Math.min(a2.visibility ?? (trust2d ? 0.5 : 0), b2.visibility ?? (trust2d ? 0.5 : 0));
    const wVis = smoothstep((visPair - (trust2d ? 0.12 : 0.35)) / (trust2d ? 0.2 : 0.25));
    if (!trust2d && wVis <= 1e-4) return b3;
    const dx2 = safeNum(b2.x) - safeNum(a2.x);
    const dy2 = -(safeNum(b2.y) - safeNum(a2.y));
    const n2 = Math.hypot(dx2, dy2);
    const dx3 = b3.x - a3.x;
    const dy3 = b3.y - a3.y;
    const n3 = Math.hypot(dx3, dy3);
    if (n2 < 0.025) return b3;
    if (!trust2d && n3 < 0.025) return b3;
    const collapsed = n3 < 0.04;
    const len = Math.max(n3, trust2d ? 0.24 : 0);
    const tx = (dx2 / n2) * len;
    const ty = (dy2 / n2) * len;
    let w = 0;
    if (trust2d && collapsed) w = 1;
    else if (n3 >= 0.025) {
      const cosAng = clamp((dx2 * dx3 + dy2 * dy3) / (n2 * n3), -1, 1);
      const disagree = smoothstep((0.90 - cosAng) / 0.25);
      const imageUp = dy2 / n2;
      const worldUp = dy3 / n3;
      if (trust2d && imageUp > 0.45 && worldUp < 0.2) w = 1;
      else w = trust2d ? Math.max(disagree * 0.92, disagree > 0.35 ? 0.92 : 0) * Math.max(wVis, 0.8) : 0.88 * disagree * wVis;
    }
    if (w <= 1e-4) return b3;
    return new THREE.Vector3(
      a3.x + lerp(dx3, tx, w),
      a3.y + lerp(dy3, ty, w),
      trust2d && collapsed ? a3.z + 0.05 : b3.z
    );
  };
  const newB = alignSeg(pA, outB, lmA, lmB);
  const shift = new THREE.Vector3().subVectors(newB, outB);
  outB.copy(newB);
  outC.add(shift);
  if (hasLower) {
    outC.copy(alignSeg(outB, outC, lmB, lmC));
  }
  return { pB: outB, pC: outC };
}

function solveTwoBoneLimb(pA, pB, pC, parentWorldQuat, opts = {}) {
  const isLeg = Boolean(opts.isLeg);
  const hasLower = opts.hasLower !== false;
  const debugTwist = Boolean(opts.debugTwist);
  const poleWorldHint = opts.poleWorldHint || null;
  const lastPoleLocal = opts.lastPoleLocal || null;

  const invParent = sanitizeQuat(parentWorldQuat).invert();
  const midPt = hasLower ? rebuildMidJoint(pA, pB, pC, isLeg) : pB;
  const vU_world = new THREE.Vector3().subVectors(midPt, pA);
  if (vU_world.lengthSq() < 1e-6) {
    const poleLocal = new THREE.Vector3(0, 0, 1);
    return { qUpper: new THREE.Quaternion(), qLower: new THREE.Quaternion(), bendRad: 0, poleLocal, clampedPoleLocal: poleLocal.clone() };
  }

  const vU_local = vU_world.clone().normalize().applyQuaternion(invParent).normalize();

  let priorPole = null;
  if (lastPoleLocal && lastPoleLocal.lengthSq() > 1e-6) {
    priorPole = lastPoleLocal.clone().addScaledVector(vU_local, -lastPoleLocal.dot(vU_local));
    if (priorPole.lengthSq() < 1e-6) priorPole = null;
    else priorPole.normalize();
  }
  const qSwing0 = zeroTwistSwing(DOWN_VEC, vU_local, priorPole || FWD_VEC);
  const zeroTwistPole = FWD_VEC.clone().applyQuaternion(qSwing0);
  zeroTwistPole.addScaledVector(vU_local, -zeroTwistPole.dot(vU_local));
  if (zeroTwistPole.lengthSq() < 1e-6) zeroTwistPole.set(0, 0, 1);
  zeroTwistPole.normalize();

  if (!priorPole && poleWorldHint && poleWorldHint.lengthSq() > 1e-6) {
    const pLocal = poleWorldHint.clone().applyQuaternion(invParent);
    if (!isLeg) pLocal.negate();
    pLocal.addScaledVector(vU_local, -pLocal.dot(vU_local));
    if (pLocal.lengthSq() > 1e-5) priorPole = pLocal.normalize();
  }
  if (!priorPole) priorPole = zeroTwistPole.clone();

  const rotatePoleToward = (fromP, toP, maxStepRad) => {
    const sinA = new THREE.Vector3().crossVectors(fromP, toP).dot(vU_local);
    const cosA = clamp(fromP.dot(toP), -1, 1);
    const step = clamp(Math.atan2(sinA, cosA), -maxStepRad, maxStepRad);
    return fromP.clone().applyAxisAngle(vU_local, step).normalize();
  };

  let poleRef = priorPole.clone();
  let bendRad = 0;
  let bendDeg = 0;
  const hasTemporalPrior = Boolean(lastPoleLocal && lastPoleLocal.lengthSq() > 1e-6);

  if (hasLower) {
    const vL_world = new THREE.Vector3().subVectors(pC, midPt);
    if (vL_world.lengthSq() > 1e-6) {
      const vL_local = vL_world.clone().normalize().applyQuaternion(invParent).normalize();
      bendRad = Math.acos(clamp(vU_local.dot(vL_local), -1, 1));
      bendDeg = (bendRad * 180) / Math.PI;
      const minBendForPole = isLeg ? 18 : 10;
      const t3 = new THREE.Vector3().crossVectors(vU_local, vL_local);
      if (bendDeg > minBendForPole && t3.lengthSq() > 1e-5) {
        t3.normalize();
        if (isLeg) t3.negate();
        const targetPole = new THREE.Vector3().crossVectors(t3, vU_local).normalize();
        const conf = smoothstep((bendDeg - minBendForPole) / 22);
        const maxStep = hasTemporalPrior ? (POLE_TEMPORAL_MAX_STEP_RAD * conf) : (Math.PI * conf);
        poleRef = rotatePoleToward(priorPole, targetPole, maxStep);
      } else if (vU_local.dot(DOWN_VEC) > -0.8) {
        const sinZ = new THREE.Vector3().crossVectors(priorPole, zeroTwistPole).dot(vU_local);
        const cosZ = clamp(priorPole.dot(zeroTwistPole), -1, 1);
        poleRef = priorPole.clone().applyAxisAngle(vU_local, Math.atan2(sinZ, cosZ) * 0.05).normalize();
      }
    }
  } else if (vU_local.dot(DOWN_VEC) > -0.8) {
    const sinZ = new THREE.Vector3().crossVectors(priorPole, zeroTwistPole).dot(vU_local);
    const cosZ = clamp(priorPole.dot(zeroTwistPole), -1, 1);
    poleRef = priorPole.clone().applyAxisAngle(vU_local, Math.atan2(sinZ, cosZ) * 0.05).normalize();
  }

  let qUpper = aimWithPole(DOWN_VEC, vU_local, FWD_VEC, poleRef, priorPole);
  const upLim = isLeg ? rigConfig.anatomicalLimits.leftUpperLeg : rigConfig.anatomicalLimits.leftUpperArm;
  const dotDown = vU_local.dot(DOWN_VEC);
  let twCap = Math.PI;
  if (isLeg) {
    const bendW = smoothstep((bendDeg - 15) / 30);
    twCap = lerp(0.30, 0.80, bendW);
    if (dotDown < -0.80) twCap = lerp(twCap, Math.PI, smoothstep((-0.80 - dotDown) / 0.18));
  }
  qUpper = clampSwingTwist(qUpper, upLim.axis, upLim.maxSwingRad, -twCap, twCap);
  let twistDebug;
  if (debugTwist) {
    const { swing, twistAngle, twistLenSq } = swingTwistDecompose(qUpper, upLim.axis);
    if (swing.w < 0) swing.set(-swing.x, -swing.y, -swing.z, -swing.w);
    twistDebug = {
      dotDown,
      twCap,
      twistAngleDeg: (twistAngle * 180) / Math.PI,
      sqrtTwistLenSq: Math.sqrt(twistLenSq),
      swingAngleDeg: (2 * Math.atan2(Math.hypot(swing.x, swing.y, swing.z), swing.w) * 180) / Math.PI,
      bendDeg,
    };
  }

  const clampedPoleLocal = FWD_VEC.clone().applyQuaternion(qUpper).normalize();

  if (!hasLower) {
    return { qUpper, qLower: new THREE.Quaternion(), bendRad: 0, poleLocal: poleRef.clone(), clampedPoleLocal, twistDebug };
  }
  const vL_world = new THREE.Vector3().subVectors(pC, midPt);
  if (vL_world.lengthSq() < 1e-6) {
    return { qUpper, qLower: new THREE.Quaternion(), bendRad: 0, poleLocal: poleRef.clone(), clampedPoleLocal, twistDebug };
  }

  const qUpperWorld = sanitizeQuat(parentWorldQuat).multiply(qUpper);
  const qLower = solveLowerLimbFromWorldDirection(EXTREMITY_CTX, vL_world, qUpperWorld, isLeg);

  return { qUpper, qLower, bendRad, poleLocal: poleRef.clone(), clampedPoleLocal, twistDebug };
}

const SMPL_TO_R15_REST_OFFSETS = Object.freeze(
  Object.fromEntries(
    Object.entries(rigConfig.restPoseCalibration.smplToR15RestOffsets).map(([k, q]) => [
      k,
      sanitizeQuat(q),
    ])
  )
);

function parseSmplRotation(val, opts = {}) {
  if (!val) return new THREE.Quaternion();
  if (val instanceof THREE.Quaternion) return sanitizeQuat(val);
  if (Array.isArray(val)) {
    if (val.length === 9 || (val.length === 3 && Array.isArray(val[0]))) {
      const matrix = val.length === 9 ? val : val.flat();
      if (matrix.length !== 9 || !matrix.every(Number.isFinite)) return new THREE.Quaternion();
      _m4.set(
        matrix[0], matrix[1], matrix[2], 0,
        matrix[3], matrix[4], matrix[5], 0,
        matrix[6], matrix[7], matrix[8], 0,
        0, 0, 0, 1
      );
      return sanitizeQuat(new THREE.Quaternion().setFromRotationMatrix(_m4));
    }
    if (val.length === 4) {
      // Quaternion arrays use xyzw by default; opts.quatOrder='wxyz' accepts the alternate order.
      return sanitizeQuat(opts.quatOrder === 'wxyz'
        ? [val[1], val[2], val[3], val[0]]
        : val);
    }
    if (val.length === 3) {
      const rx = safeNum(val[0], 0);
      const ry = safeNum(val[1], 0);
      const rz = safeNum(val[2], 0);
      const ang = Math.hypot(rx, ry, rz);
      if (ang < 1e-8) return new THREE.Quaternion();
      return sanitizeQuat(
        new THREE.Quaternion().setFromAxisAngle(
          new THREE.Vector3(rx / ang, ry / ang, rz / ang),
          ang
        )
      );
    }
  }
  if (typeof val === 'object' && ('w' in val || 'x' in val)) {
    return sanitizeQuat(val);
  }
  return new THREE.Quaternion();
}

function extractSmplQuatMap(smplInput, opts = {}) {
  const out = {};
  if (!smplInput || typeof smplInput !== 'object') return out;
  const names = rigConfig.restPoseCalibration.smpl24Names || [];

  const srcDict = smplInput.quats && typeof smplInput.quats === 'object' ? smplInput.quats : smplInput;
  for (const [k, v] of Object.entries(srcDict)) {
    if (k === 'transl' || k === 'rootPos' || k === 'foot_contact' || k === 'body_pose' || k === 'rotvecs' || k === 'quats') {
      continue;
    }
    if (v && (v instanceof THREE.Quaternion || Array.isArray(v) || typeof v === 'object')) {
      out[k] = parseSmplRotation(v, opts);
    }
  }

  const arr = Array.isArray(smplInput.rotvecs)
    ? smplInput.rotvecs
    : Array.isArray(smplInput.body_pose)
      ? smplInput.body_pose
      : null;
  if (arr && arr.length > 0) {
    if (typeof arr[0] === 'number') {
      if (arr.length === 69 || arr.length === 92) {
        const stride = arr.length === 69 ? 3 : 4;
        if (smplInput.global_orient) out.pelvis = parseSmplRotation(smplInput.global_orient, opts);
        for (let i = 0; i < 23 && i + 1 < names.length; i++) {
          out[names[i + 1]] = parseSmplRotation(arr.slice(i * stride, (i + 1) * stride), opts);
        }
      } else if (arr.length === 72 || arr.length === 96) {
        const stride = arr.length === 72 ? 3 : 4;
        for (let i = 0; i < 24 && i < names.length; i++) {
          out[names[i]] = parseSmplRotation(arr.slice(i * stride, (i + 1) * stride), opts);
        }
      }
    } else if (arr.length >= 24) {
      for (let i = 0; i < Math.min(arr.length, names.length); i++) {
        out[names[i]] = parseSmplRotation(arr[i], opts);
      }
    } else if (arr.length === 23) {
      if (smplInput.global_orient) out.pelvis = parseSmplRotation(smplInput.global_orient, opts);
      for (let i = 0; i < 23 && i + 1 < names.length; i++) {
        out[names[i + 1]] = parseSmplRotation(arr[i], opts);
      }
    }
  }
  if (smplInput.global_orient && !out.pelvis) {
    out.pelvis = parseSmplRotation(smplInput.global_orient, opts);
  }
  return out;
}

export function toR15Local(qSrc, jointKey) {
  const parentMap = rigConfig.restPoseCalibration.r15ParentMap || {};
  const bChild = SMPL_TO_R15_REST_OFFSETS[jointKey] || ID_QUAT;
  const pKey = parentMap[jointKey];
  const bParent = (pKey && SMPL_TO_R15_REST_OFFSETS[pKey]) || ID_QUAT;
  return sanitizeQuat(bParent.clone().invert().multiply(sanitizeQuat(qSrc)).multiply(bChild));
}

export function retargetSmplToR15(smplInput, opts = {}) {
  const applyLimits = opts.applyLimits !== false;
  const smplMap = extractSmplQuatMap(smplInput, opts);
  let warnedMissingPick = false;

  const pick = (...keys) => {
    for (const k of keys) {
      if (smplMap[k]) return smplMap[k].clone();
    }
    if (!warnedMissingPick) {
      console.warn(`SMPL retarget: no input joint found for any of [${keys.join(', ')}]`);
      warnedMissingPick = true;
    }
    return new THREE.Quaternion();
  };

  let qUpperTorsoSmpl = pick('spine2', 'upperTorso');
  if (smplMap.spine2 && smplMap.spine3) {
    qUpperTorsoSmpl = smplMap.spine2.clone().multiply(smplMap.spine3).normalize();
  } else if (!smplMap.spine2 && smplMap.spine3) {
    qUpperTorsoSmpl = smplMap.spine3.clone();
  }

  const rawByR15 = {
    lowerTorso: pick('pelvis', 'global_orient', 'lowerTorso'),
    midTorso: pick('spine1', 'midTorso'),
    upperTorso: qUpperTorsoSmpl,
    neck: pick('neck'),
    head: pick('head'),
    leftClavicle: pick('left_collar', 'leftClavicle'),
    leftUpperArm: pick('left_shoulder', 'leftUpperArm'),
    leftLowerArm: pick('left_elbow', 'leftLowerArm'),
    leftHand: pick('left_wrist', 'left_hand', 'leftHand'),
    rightClavicle: pick('right_collar', 'rightClavicle'),
    rightUpperArm: pick('right_shoulder', 'rightUpperArm'),
    rightLowerArm: pick('right_elbow', 'rightLowerArm'),
    rightHand: pick('right_wrist', 'right_hand', 'rightHand'),
    leftUpperLeg: pick('left_hip', 'leftUpperLeg'),
    leftLowerLeg: pick('left_knee', 'leftLowerLeg'),
    leftFoot: pick('left_ankle', 'left_foot', 'leftFoot'),
    rightUpperLeg: pick('right_hip', 'rightUpperLeg'),
    rightLowerLeg: pick('right_knee', 'rightLowerLeg'),
    rightFoot: pick('right_ankle', 'right_foot', 'rightFoot'),
  };

  const parentMap = rigConfig.restPoseCalibration.r15ParentMap;
  const limits = rigConfig.anatomicalLimits || {};
  const quats = {};

  for (const k of JOINT_KEYS) {
    const qSmpl = sanitizeQuat(rawByR15[k]);
    let qR15 = toR15Local(qSmpl, k);

    if (applyLimits && limits[k]) {
      const lim = limits[k];
      qR15 = clampSwingTwist(qR15, lim.axis, lim.maxSwingRad, lim.minTwistRad, lim.maxTwistRad);
    }
    quats[k] = sanitizeQuat(qR15);
  }
  const extremityRollBlend = clamp(safeNum(opts.extremityRollBlend, 1.0), 0.0, 1.0);
  for (const k of ['leftHand', 'rightHand', 'leftFoot', 'rightFoot']) {
    quats[k] = ID_QUAT.clone().slerp(quats[k], extremityRollBlend).normalize();
  }

  const rawRoot = smplInput?.rootPos || smplInput?.transl || [0, 0, 0];
  const rootPos = [
    safeNum(rawRoot[0], 0),
    safeNum(rawRoot[1], 0),
    safeNum(rawRoot[2], 0),
  ];

  return { quats, rootPos, source: 'smpl' };
}

export function normalizeSmplRootPos(actorState, rawRoot, isCut = false) {
  const raw = Array.isArray(rawRoot) ? rawRoot : [0, 0, 0];
  const root = [
    safeNum(raw[0], 0),
    safeNum(raw[1], 0),
    safeNum(raw[2], 0),
  ];

  if (!actorState || isCut || !Array.isArray(actorState.smplRootAnchor)) {
    if (actorState) actorState.smplRootAnchor = [...root];
    return [0, 0, 0];
  }

  return [
    root[0] - safeNum(actorState.smplRootAnchor[0], 0),
    root[1] - safeNum(actorState.smplRootAnchor[1], 0),
    root[2] - safeNum(actorState.smplRootAnchor[2], 0),
  ];
}

export function solveSingleActorFromSmpl(actorState, smplInput, opts = {}) {
  if (!actorState.quats) actorState.quats = {};
  if (!actorState.pose) actorState.pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    if (!actorState.quats[k]) actorState.quats[k] = new THREE.Quaternion();
    if (!actorState.pose[k]) actorState.pose[k] = [0, 0, 0];
  }
  if (!actorState.pose.rootPos) actorState.pose.rootPos = [0, 0, 0];

  const snapInstant = Boolean(opts.snapInstant);
  const isCut = Boolean(opts.isCut);
  const useOneEuro = Boolean(opts.useOneEuro);
  const alpha = snapInstant
    ? 1.0
    : opts.alpha !== undefined
      ? clamp(opts.alpha, 0.05, 1.0)
      : 1.0;

  const retargeted = retargetSmplToR15(smplInput, opts);
  const Q = actorState.quats;
  const quatsCopy = {};

  if (useOneEuro) {
    if (!actorState.oneEuroQuats || isCut) {
      actorState.oneEuroQuats = {};
      for (const k of JOINT_KEYS) {
        actorState.oneEuroQuats[k] = new QuaternionOneEuroFilter(
          opts.minCutoff ?? 1.2,
          opts.beta ?? 0.8,
          opts.dCutoff ?? 1.0
        );
      }
    }
  }

  for (const k of JOINT_KEYS) {
    let qNext = retargeted.quats[k];
    if (useOneEuro && !snapInstant) {
      qNext = actorState.oneEuroQuats[k].filter(qNext, opts.t ?? null, opts.dt ?? null);
      Q[k].copy(qNext);
    } else {
      adaptiveSlerp(Q[k], qNext, alpha, snapInstant || isCut);
    }
    Q[k] = sanitizeQuat(Q[k]);
    actorState.pose[k] = quatToEulerArr(Q[k]);
    if (actorState.rig?.[k]) {
      actorState.rig[k].quaternion.copy(Q[k]);
    }
    quatsCopy[k] = Q[k].clone();
  }

  const footLock = opts.footLock || null;
  const d = footLock && Array.isArray(footLock.rootDelta) ? footLock.rootDelta : [0, 0, 0];
  const relativeRoot = normalizeSmplRootPos(actorState, [
    retargeted.rootPos[0] + safeNum(d[0]),
    retargeted.rootPos[1] + safeNum(d[1]),
    retargeted.rootPos[2] + safeNum(d[2]),
  ], isCut);
  relativeRoot[1] = computeFloorClampY(Q, rigConfig, actorState.baseRootY, relativeRoot[1], false);
  lerpVec3(actorState.pose.rootPos, [
    relativeRoot[0],
    relativeRoot[1],
    relativeRoot[2],
  ], snapInstant || isCut ? 1.0 : alpha);

  const { clavLocL, clavLocR } = computeScapulaFollow(actorState.rig);
  actorState.clavLocL = clavLocL;
  actorState.clavLocR = clavLocR;

  if (actorState.rig?.root) {
    const baseRootY = safeNum(actorState.baseRootY, rigConfig.boneLengths.baseRootY);
    actorState.rig.root.position.set(
      actorState.pose.rootPos[0],
      baseRootY + actorState.pose.rootPos[1],
      actorState.pose.rootPos[2]
    );
    actorState.rig.root.visible = true;
  }
  actorState.active = true;
  actorState.poseSource = 'smpl';

  return {
    conf: safeNum(smplInput?.conf, 0.98),
    source: 'smpl',
    quatsCopy,
    clavLocL,
    clavLocR,
  };
}

export function solveSingleActorPose(actorState, wlm, lm2d = null, opts = {}) {
  const smplPayload = opts.smplPose || (opts.source === 'smpl' ? opts.smpl : null);
  if (smplPayload) {
    return solveSingleActorFromSmpl(actorState, smplPayload, opts);
  }
  actorState.poseSource = 'keypoints3d';

  if (!actorState.quats) actorState.quats = {};
  if (!actorState.smoothedQuats || opts.isCut) actorState.smoothedQuats = {};
  if (!actorState.pose) actorState.pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    if (!actorState.quats[k]) actorState.quats[k] = new THREE.Quaternion();
    if (!actorState.smoothedQuats[k]) actorState.smoothedQuats[k] = actorState.quats[k].clone();
    if (!actorState.pose[k]) actorState.pose[k] = [0, 0, 0];
  }
  if (!actorState.pose.rootPos) actorState.pose.rootPos = [0, 0, 0];

  const snapInstant = Boolean(opts.snapInstant);
  const alpha = snapInstant
    ? 1.0
    : opts.alpha !== undefined
      ? clamp(opts.alpha, 0.05, 1.0)
      : opts.smoothAlpha !== undefined
        ? clamp(1 - opts.smoothAlpha, 0.22, 1.0)
        : 1.0;
  const zScale = safeNum(opts.zScale, 0.92);
  const isCut = Boolean(opts.isCut);
  if (!actorState.extremityState || isCut) actorState.extremityState = { hands: {} };
  const footLock = opts.footLock || null;
  const sig = opts.rigSignals || null;

  const vis = (idx) => {
    const p2 = lm2d?.[idx];
    if (p2 && typeof p2.visibility === 'number') return p2.visibility;
    const p3 = wlm?.[idx];
    if (p3 && typeof p3.visibility === 'number') return p3.visibility;
    return (p2 || p3) ? 0.9 : 0;
  };

  const keyIdx = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26];
  const visibleScores = keyIdx.map(vis).filter((v) => v > 0.25);
  const conf = visibleScores.length
    ? visibleScores.reduce((a, b) => a + b, 0) / visibleScores.length
    : 0.35;

  const nose = mpWorldToR15(wlm[0], zScale);
  const lEye = mpWorldToR15(wlm[2], zScale), rEye = mpWorldToR15(wlm[5], zScale);
  const lEar = mpWorldToR15(wlm[7], zScale), rEar = mpWorldToR15(wlm[8], zScale);
  const lSh = mpWorldToR15(wlm[11], zScale), rSh = mpWorldToR15(wlm[12], zScale);
  const lEl = mpWorldToR15(wlm[13], zScale), rEl = mpWorldToR15(wlm[14], zScale);
  const lWr = mpWorldToR15(wlm[15], zScale), rWr = mpWorldToR15(wlm[16], zScale);
  const lHip = mpWorldToR15(wlm[23], zScale), rHip = mpWorldToR15(wlm[24], zScale);
  const lKnee = mpWorldToR15(wlm[25], zScale), rKnee = mpWorldToR15(wlm[26], zScale);
  const lAnk = mpWorldToR15(wlm[27], zScale), rAnk = mpWorldToR15(wlm[28], zScale);

  const hasShoulders = vis(11) >= 0.34 && vis(12) >= 0.34;
  const hasHips = vis(23) >= 0.36 && vis(24) >= 0.36;

  const spineBudget = clamp(sig?.dofBudgets?.spineFlex ?? 1.0, 0.0, 1.0);
  const clavBudget = clamp(sig?.dofBudgets?.clavicle ?? 1.0, 0.0, 1.0);
  const extremityBudget = clamp(sig?.dofBudgets?.extremity ?? 1.0, 0.0, 1.0);
  const extremityRollBlend = clamp(safeNum(opts.extremityRollBlend, 0.0), 0.0, 1.0);
  const wristRollBlend = clamp(safeNum(opts.wristRollBlend, extremityRollBlend), 0.0, 1.0);

  const hipMid = new THREE.Vector3().addVectors(lHip, rHip).multiplyScalar(0.5);
  const shMid = new THREE.Vector3().addVectors(lSh, rSh).multiplyScalar(0.5);
  const rawSpine = new THREE.Vector3().subVectors(shMid, hipMid);
  const validSpine = hasShoulders && hasHips && rawSpine.lengthSq() > 0.005;
  const hasSpineSig = Boolean(sig?.spine3 && (sig.spine3.conf ?? 0) >= 0.30);

  let qLowerTarget = actorState.smoothedQuats.lowerTorso.clone();
  let qMidTarget = actorState.smoothedQuats.midTorso.clone();
  let qUpperTarget = actorState.smoothedQuats.upperTorso.clone();
  let qUpperWorldTarget = qLowerTarget.clone().multiply(qMidTarget).multiply(qUpperTarget);

  if (hasSpineSig && (validSpine || !hasHips)) {
    const s3 = sig.spine3;
    const pelvisUp = sanitizeVec3(s3.pelvisUp, UP_VEC).normalize();
    const midUpRaw = sanitizeVec3(s3.midUp, pelvisUp).normalize();
    const chestUpRaw = sanitizeVec3(s3.chestUp, midUpRaw).normalize();
    const pelvisLeft = sanitizeVec3(s3.pelvisLeft, LEFT_VEC).normalize();
    const chestLeftRaw = sanitizeVec3(s3.chestLeft, pelvisLeft).normalize();

    const midUp = pelvisUp.clone().lerp(midUpRaw, spineBudget).normalize();
    const chestUp = pelvisUp.clone().lerp(chestUpRaw, spineBudget).normalize();
    const chestLeft = pelvisLeft.clone().lerp(chestLeftRaw, spineBudget).normalize();
    const midLeft = pelvisLeft.clone().lerp(chestLeft, 0.5).normalize();

    qLowerTarget = basisQuatFromLeftUp(pelvisLeft, pelvisUp);
    const qMidWorld = basisQuatFromLeftUp(midLeft, midUp);
    qUpperWorldTarget = basisQuatFromLeftUp(chestLeft, chestUp);

    qMidTarget = qLowerTarget.clone().invert().multiply(qMidWorld);
    qUpperTarget = qMidWorld.clone().invert().multiply(qUpperWorldTarget);
  } else if (validSpine) {
    const spineUp = rawSpine.clone().normalize();
    const hipLeft = new THREE.Vector3().subVectors(lHip, rHip);
    if (hipLeft.lengthSq() < 1e-6) hipLeft.set(1, 0, 0);
    hipLeft.normalize();

    const shLeft = new THREE.Vector3().subVectors(lSh, rSh);
    if (shLeft.lengthSq() < 1e-6) shLeft.copy(hipLeft);
    shLeft.normalize();

    qLowerTarget = basisQuatFromLeftUp(hipLeft, spineUp);
    const minTorsoVis = Math.min(vis(11), vis(12), vis(23), vis(24));
    if (minTorsoVis < 0.45) {
      const upVec = UP_VEC.clone().applyQuaternion(qLowerTarget);
      if (upVec.y > 0.7) {
        qLowerTarget = clampSwingCone(qLowerTarget, UP_VEC, 0.65);
      }
    }

    qUpperWorldTarget = basisQuatFromLeftUp(shLeft, spineUp);
    const qSpineDelta = qLowerTarget.clone().invert().multiply(qUpperWorldTarget);
    const scaledDelta = new THREE.Quaternion().slerp(qSpineDelta, spineBudget);
    qMidTarget = new THREE.Quaternion().slerp(scaledDelta, 0.52);
    qUpperTarget = qMidTarget.clone().invert().multiply(scaledDelta);
    qUpperWorldTarget = qLowerTarget.clone().multiply(qMidTarget).multiply(qUpperTarget);
  } else if (hasShoulders) {
    const shLeft = new THREE.Vector3().subVectors(lSh, rSh);
    if (shLeft.lengthSq() < 1e-6) shLeft.set(1, 0, 0);
    shLeft.normalize();
    qUpperWorldTarget = basisQuatFromLeftUp(shLeft, UP_VEC);
    const qDeltaSh = qLowerTarget.clone().invert().multiply(qUpperWorldTarget);
    qMidTarget = new THREE.Quaternion().slerp(qDeltaSh, 0.48 * spineBudget);
    qUpperTarget = qMidTarget.clone().invert().multiply(qDeltaSh);
  }

  if (opts.upperBodyOnly && !hasHips && hasShoulders && lm2d?.[11] && lm2d?.[12]) {
    const dx = lm2d[11].x - lm2d[12].x;
    const dyUp = lm2d[12].y - lm2d[11].y;
    const shoulderRoll = clamp(Math.atan2(dyUp * Math.sign(dx || 1), Math.abs(dx)), -0.5, 0.5);
    const qShoulderRoll = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, shoulderRoll);
    qUpperWorldTarget.premultiply(qShoulderRoll);
    const qSpineDelta = qLowerTarget.clone().invert().multiply(qUpperWorldTarget);
    qMidTarget = new THREE.Quaternion().slerp(qSpineDelta, 0.48 * spineBudget);
    qUpperTarget = qMidTarget.clone().invert().multiply(qSpineDelta);
  }

  qMidTarget = clampSwingTwist(qMidTarget, UP_VEC, 1.45, -1.35, 1.35);
  qUpperTarget = clampSwingTwist(qUpperTarget, UP_VEC, 1.45, -1.35, 1.35);
  qUpperWorldTarget = qLowerTarget.clone().multiply(qMidTarget).multiply(qUpperTarget);
  const chestUpWorld = UP_VEC.clone().applyQuaternion(qUpperWorldTarget).normalize();

  let qNeckTarget = new THREE.Quaternion();
  let qHeadTarget = new THREE.Quaternion();

  const hasNeckSig = Boolean(sig?.neckHead && (sig.neckHead.conf ?? 0) >= 0.30);
  const hasEars = vis(7) >= 0.34 && vis(8) >= 0.34;
  const hasEyes = vis(2) >= 0.34 && vis(5) >= 0.34;

  let qHeadWorldTarget = null;
  if (hasNeckSig) {
    const nh = sig.neckHead;
    const hLeft = sanitizeVec3(nh.headLeft, LEFT_VEC).normalize();
    const hFwd = sanitizeVec3(nh.headForward, FWD_VEC).normalize();
    const hUp = new THREE.Vector3().crossVectors(hFwd, hLeft);
    if (hUp.lengthSq() > 1e-5) {
      hUp.normalize();
      qHeadWorldTarget = basisQuatFromLeftUp(hLeft, hUp);
    }
  } else if (vis(0) >= 0.34 && (hasEars || hasEyes)) {
    const pL = hasEars ? lEar : lEye;
    const pR = hasEars ? rEar : rEye;
    const mid = new THREE.Vector3().addVectors(pL, pR).multiplyScalar(0.5);
    const headLeft = new THREE.Vector3().subVectors(pL, pR);
    const headFwd = new THREE.Vector3().subVectors(nose, mid);
    if (!hasEars && hasEyes) {
      headFwd.addScaledVector(chestUpWorld, headLeft.length() * 0.42);
    }
    if (headLeft.lengthSq() > 1e-5 && headFwd.lengthSq() > 1e-5) {
      const hX = headLeft.clone().normalize();
      const hZ = headFwd.clone().normalize();
      const hY = new THREE.Vector3().crossVectors(hZ, hX);
      if (hY.lengthSq() > 1e-5) {
        hY.normalize();
        if (hY.dot(chestUpWorld) > -0.45) {
          qHeadWorldTarget = basisQuatFromLeftUp(hX, hY);
        }
      }
    }
  } else if (vis(0) >= 0.34 && lm2d) {
    let refIdx = -1;
    let bestV = 0.34;
    for (const cIdx of [7, 8, 2, 5]) {
      if (vis(cIdx) >= bestV) {
        bestV = vis(cIdx);
        refIdx = cIdx;
      }
    }
    if (refIdx >= 0 && lm2d[0] && lm2d[refIdx]) {
      const dx2 = lm2d[0].x - lm2d[refIdx].x;
      const dy2 = lm2d[0].y - lm2d[refIdx].y;
      const yaw = clamp(dx2 * 9.0, -1.4, 1.4);
      const pitch = clamp((dy2 - 0.03) * 1.6, -0.42, 0.42);
      const qYaw = new THREE.Quaternion().setFromAxisAngle(UP_VEC, yaw);
      const qPitch = new THREE.Quaternion().setFromAxisAngle(LEFT_VEC, pitch);
      qHeadWorldTarget = qUpperWorldTarget.clone().multiply(qYaw).multiply(qPitch);
    }
  }

  if (qHeadWorldTarget) {
    qHeadWorldTarget = clampForwardElevation(qHeadWorldTarget);
    let qNeckHeadDelta = qUpperWorldTarget.clone().invert().multiply(qHeadWorldTarget);
    qNeckHeadDelta = clampSwingTwist(qNeckHeadDelta, UP_VEC, 1.35, -1.50, 1.50);
    qNeckTarget = new THREE.Quaternion().slerp(qNeckHeadDelta, 0.40);
    qHeadTarget = qNeckTarget.clone().invert().multiply(qNeckHeadDelta);
  }

  const Q = actorState.smoothedQuats;
  adaptiveSlerp(Q.lowerTorso, qLowerTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.midTorso, qMidTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.upperTorso, qUpperTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.neck, qNeckTarget, alpha * 0.95, snapInstant);
  adaptiveSlerp(Q.head, qHeadTarget, alpha * 0.95, snapInstant);
  const relaxAlpha = snapInstant ? 1.0 : Math.max(0.25, alpha * 0.55);
  if (!actorState.lastPoles || isCut) {
    actorState.lastPoles = { armL: null, armR: null, legL: null, legR: null };
    actorState.hingeState = {};
  }
  if (isCut) {
    resetPoseHoldState(actorState);
    resetShotRootState(actorState);
    resetLimbHypotheses(actorState);
  }
  const shotType = opts.shotType || 'FULL';
  const headConf = shouldSolveGroupForShot('head', shotType, vis(0)) ? vis(0) : 0;
  updateGroupHold(actorState, 'head', headConf, Q, { neck: ID_QUAT, head: ID_QUAT }, adaptiveSlerp, { relaxAlpha, snapInstant });
  const torsoRawConf = opts.upperBodyOnly
    ? Math.min(vis(11), vis(12))
    : Math.min(vis(11), vis(12), vis(23), vis(24));
  const torsoConf = shouldSolveGroupForShot('torso', shotType, torsoRawConf) ? torsoRawConf : 0;
  updateGroupHold(actorState, 'torso', torsoConf, Q, { lowerTorso: ID_QUAT, midTorso: ID_QUAT, upperTorso: ID_QUAT }, adaptiveSlerp, { relaxAlpha, snapInstant });
  const qLowerWorld = Q.lowerTorso.clone();
  const qMidWorld = qLowerWorld.clone().multiply(Q.midTorso);
  const qUpperWorld = qMidWorld.clone().multiply(Q.upperTorso);
  const invUpperWorld = qUpperWorld.clone().invert();

  const restLeftArmQ = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, 0.06);
  const restRightArmQ = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, -0.06);

  const armTwistDebug = {};
  const armTargetDirs = {};
  const previousArmTargetDirs = actorState.lastArmTargetDirs || {};
  const solveArmSide = (side) => {
    const isLeft = side === 'L';
    const sign = isLeft ? 1 : -1;
    const shIdx = isLeft ? 11 : 12;
    const elIdx = isLeft ? 13 : 14;
    const wrIdx = isLeft ? 15 : 16;
    const pnkIdx = isLeft ? 17 : 18;
    const idxIdx = isLeft ? 19 : 20;

    const clavKey = isLeft ? 'leftClavicle' : 'rightClavicle';
    const uaKey = isLeft ? 'leftUpperArm' : 'rightUpperArm';
    const laKey = isLeft ? 'leftLowerArm' : 'rightLowerArm';
    const handKey = isLeft ? 'leftHand' : 'rightHand';
    const poleSlot = isLeft ? 'armL' : 'armR';

    const shPos = isLeft ? lSh : rSh;
    const elPos = isLeft ? lEl : rEl;
    const wrPos = isLeft ? lWr : rWr;

    const armGroup = isLeft ? 'leftArm' : 'rightArm';
    const armRestQuats = {
      [clavKey]: ID_QUAT,
      [uaKey]: isLeft ? restLeftArmQ : restRightArmQ,
      [laKey]: ID_QUAT,
      [handKey]: ID_QUAT,
    };
    const armVis = (idx) => {
      const base = vis(idx);
      if (!opts.trackInFrameArms) return base;
      if (lm2d && !isLandmarkInFrame(lm2d, idx, 0.02)) return base;
      const p2 = lm2d?.[idx];
      const p3 = wlm?.[idx];
      const presence = typeof p2?.presence === 'number'
        ? p2.presence
        : (typeof p3?.presence === 'number' ? p3.presence : null);
      return presence == null ? base : Math.max(base, presence);
    };
    const armMin = (opts.trackInFrameArms || opts.upperBodyOnly) ? 0.18 : LIMB_CONF_THRESHOLD;
    const hasUA = armVis(shIdx) >= armMin && armVis(elIdx) >= armMin && (!lm2d || (isLandmarkInFrame(lm2d, shIdx) && isLandmarkInFrame(lm2d, elIdx)));
    const hasLA = hasUA && armVis(wrIdx) >= armMin && (!lm2d || isLandmarkInFrame(lm2d, wrIdx));
    const allowArm = shouldSolveGroupForShot(armGroup, shotType, Math.min(armVis(shIdx), armVis(elIdx)))
      || (Boolean(opts.trackInFrameArms) && hasUA);

    if (!allowArm || !hasUA) {
      updateGroupHold(actorState, armGroup, 0, Q, armRestQuats, adaptiveSlerp, { relaxAlpha, snapInstant });
      return;
    }

    const aligned = alignLimbPointsTo2D(
      shPos, elPos, wrPos, lm2d?.[shIdx], lm2d?.[elIdx], lm2d?.[wrIdx], hasLA,
      { trust2d: Boolean(opts.trackInFrameArms || opts.upperBodyOnly) }
    );
    const elUse = aligned.pB;
    const wrUse = aligned.pC;

    const vArmInChest = new THREE.Vector3().subVectors(elUse, shPos);
    if (vArmInChest.lengthSq() > 1e-6) vArmInChest.normalize().applyQuaternion(invUpperWorld).normalize();
    else vArmInChest.set(0, -1, 0);
    armTargetDirs[uaKey] = vArmInChest.clone().applyQuaternion(qUpperWorld).normalize();

    let elevRad = clamp((vArmInChest.y + 0.20) / 1.20, 0, 1) * 0.36;
    let protractRad = clamp(vArmInChest.z, -1, 1) * 0.22;

    const clavSig = sig?.clavicles?.[side];
    if (clavSig && (clavSig.conf ?? 0) >= 0.30) {
      elevRad = lerp(elevRad, clamp(safeNum(clavSig.elevRad), -0.10, 0.36), 0.5);
      protractRad = lerp(protractRad, clamp(safeNum(clavSig.protractRad), -0.22, 0.22), 0.5);
    }
    elevRad *= clavBudget;
    protractRad *= clavBudget;

    Q[clavKey].set(0, 0, 0, 1);
    const qClavWorld = qUpperWorld.clone();
    const poleSig = sig?.poles?.[poleSlot] ? sanitizeVec3(sig.poles[poleSlot], [0, 0, -1]) : null;
    const limbCfg = { isLeg: false, hasLower: hasLA, poleWorldHint: poleSig, lastPoleLocal: actorState.lastPoles[poleSlot], debugTwist: opts.debugTwist };
    let armRes = opts.useBlockyArm ? (solveBlockyArmBasis(shPos, elUse, wrUse, qClavWorld, actorState.lastPoles[poleSlot], { hasLower: hasLA, depthScale: opts.armDepthScale ?? 0.65 }) || solveTwoBoneLimb(shPos, elUse, wrUse, qClavWorld, limbCfg)) : solveTwoBoneLimb(shPos, elUse, wrUse, qClavWorld, limbCfg);
    if (hasLA && Math.abs(wrPos.x) < 0.18 && Math.abs(wrPos.z) < 0.06 && (vis(wrIdx) < 0.75 || Boolean(opts.limbOverrides?.[armGroup]))) {
      const wrF = wrUse.clone().setZ(Math.abs(wrUse.z) + 0.08);
      const wrB = wrUse.clone().setZ(-Math.abs(wrUse.z) - 0.08);
      const resF = solveTwoBoneLimb(shPos, elUse, wrF, qClavWorld, limbCfg);
      const resB = solveTwoBoneLimb(shPos, elUse, wrB, qClavWorld, limbCfg);
      const picked = chooseFrontBackCandidate(actorState, armGroup, { ...resF, wristPos3D: wrF, elbowPos3D: elUse }, { ...resB, wristPos3D: wrB, elbowPos3D: elUse }, { prevQUpper: Q[uaKey], prevQLower: Q[laKey], torsoEllipsoid: { cx: 0, cy: 0.25, cz: 0, rx: 0.22, ry: 0.34, rz: 0.14 }, userOverride: opts.limbOverrides?.[armGroup] || null });
      armRes = picked.candidate;
      if (!actorState.limbAmbiguous) actorState.limbAmbiguous = {};
      actorState.limbAmbiguous[armGroup] = picked.ambiguous;
    }
    actorState.lastPoles[poleSlot] = armRes.poleLocal || armRes.bendDirLocal;
    const baseArmTw = rigConfig.anatomicalLimits[uaKey]?.baseTwistCapRad ?? 0.65;
    const qUaTarget = opts.useBlockyArm ? clampSwingTwist(armRes.qUpper, DOWN_VEC, Math.PI, -baseArmTw, baseArmTw) : armRes.qUpper;
    armTwistDebug[uaKey] = armRes.twistDebug || null;
    adaptiveSlerp(Q[uaKey], qUaTarget, alpha, snapInstant);
    let qLowerTarget = armRes.qLower;
    const vForearmWorld = new THREE.Vector3().subVectors(wrUse, elUse);
    if (hasLA && vForearmWorld.lengthSq() > 1e-6) {
      const qUpperWorldSmoothed = qClavWorld.clone().multiply(Q[uaKey]).normalize();
      qLowerTarget = solveLowerLimbFromWorldDirection(EXTREMITY_CTX, vForearmWorld, qUpperWorldSmoothed, false);
    }
    adaptiveSlerp(Q[laKey], qLowerTarget, alpha, snapInstant);
    const lowerArmWorldQ = qClavWorld.clone().multiply(Q[uaKey]).multiply(Q[laKey]).normalize();
    const qHand = solveHandLocal(
      EXTREMITY_CTX, wlm, opts.trackInFrameArms ? armVis : vis, wrIdx, pnkIdx, idxIdx, sign, lowerArmWorldQ,
      sig?.hands?.[side], extremityBudget, zScale,
      actorState.extremityState.hands[side] || (actorState.extremityState.hands[side] = {})
    );
    Q[handKey].copy(ID_QUAT).slerp(qHand, wristRollBlend).normalize();
    updateGroupHold(actorState, armGroup, Math.min(armVis(shIdx), armVis(elIdx)), Q, armRestQuats, adaptiveSlerp, { relaxAlpha, snapInstant });
  };

  solveArmSide('L');
  solveArmSide('R');

  const solveLegSide = (side) => {
    const isLeft = side === 'L';
    const hipIdx = isLeft ? 23 : 24;
    const kneeIdx = isLeft ? 25 : 26;
    const ankIdx = isLeft ? 27 : 28;
    const heelIdx = isLeft ? 29 : 30;
    const toeIdx = isLeft ? 31 : 32;

    const ulKey = isLeft ? 'leftUpperLeg' : 'rightUpperLeg';
    const llKey = isLeft ? 'leftLowerLeg' : 'rightLowerLeg';
    const footKey = isLeft ? 'leftFoot' : 'rightFoot';
    const poleSlot = isLeft ? 'legL' : 'legR';

    const hipPos = isLeft ? lHip : rHip;
    const kneePos = isLeft ? lKnee : rKnee;
    const ankPos = isLeft ? lAnk : rAnk;

    const legGroup = isLeft ? 'leftLeg' : 'rightLeg';
    const legRestQuats = { [ulKey]: ID_QUAT, [llKey]: ID_QUAT, [footKey]: ID_QUAT };
    if (opts.upperBodyOnly) {
      if (!actorState.poseHold) actorState.poseHold = {};
      if (!actorState.groupConfidence) actorState.groupConfidence = {};
      actorState.poseHold[legGroup] = null;
      actorState.groupConfidence[legGroup] = { conf: 0, state: 'rest', missedFrames: 0 };
      Q[ulKey].identity();
      Q[llKey].identity();
      Q[footKey].identity();
      return 0;
    }
    const hasUL = vis(hipIdx) >= LIMB_CONF_THRESHOLD && vis(kneeIdx) >= LIMB_CONF_THRESHOLD && (!lm2d || (isLandmarkInFrame(lm2d, hipIdx) && isLandmarkInFrame(lm2d, kneeIdx)));
    const hasLL = hasUL && vis(ankIdx) >= LIMB_CONF_THRESHOLD;
    const allowLeg = shouldSolveGroupForShot(legGroup, shotType, Math.min(vis(hipIdx), vis(kneeIdx)));

    if (!allowLeg || !hasUL) {
      updateGroupHold(actorState, legGroup, 0, Q, legRestQuats, adaptiveSlerp, { relaxAlpha, snapInstant });
      return 0;
    }

    const alignedLeg = alignLimbPointsTo2D(hipPos, kneePos, ankPos, lm2d?.[hipIdx], lm2d?.[kneeIdx], lm2d?.[ankIdx], hasLL);
    const poleSig = sig?.poles?.[poleSlot] ? sanitizeVec3(sig.poles[poleSlot], [0, 0, 1]) : null;
    const legRes = solveTwoBoneLimb(hipPos, alignedLeg.pB, alignedLeg.pC, qLowerWorld, {
      isLeg: true,
      hasLower: hasLL,
      poleWorldHint: poleSig,
      lastPoleLocal: actorState.lastPoles[poleSlot],
    });
    actorState.lastPoles[poleSlot] = legRes.poleLocal;

    adaptiveSlerp(Q[ulKey], legRes.qUpper, alpha, snapInstant);
    adaptiveSlerp(Q[llKey], legRes.qLower, alpha, snapInstant);

    const lowerLegWorldQ = qLowerWorld.clone().multiply(Q[ulKey]).multiply(Q[llKey]).normalize();
    const qFoot = solveFootLocal(
      EXTREMITY_CTX, wlm, vis, kneeIdx, ankIdx, heelIdx, toeIdx, lowerLegWorldQ,
      sig?.feet?.[side], extremityBudget, zScale
    );
    Q[footKey].copy(ID_QUAT).slerp(qFoot, extremityRollBlend).normalize();
    updateGroupHold(actorState, legGroup, Math.min(vis(hipIdx), vis(kneeIdx)), Q, legRestQuats, adaptiveSlerp, { relaxAlpha, snapInstant });
    return legRes.bendRad;
  };

  const lKneeBend = solveLegSide('L');
  const rKneeBend = solveLegSide('R');
  // Tách chân: chân trụ không bị đẩy; đùi + ống chân dùng chung ngân sách 0.25 rad mỗi chân mỗi frame.
  const Qout = actorState.quats;
  for (const k of JOINT_KEYS) Qout[k].copy(Q[k]);
  const solvedWrists = wristRollBlend > 0
    ? { leftHand: Qout.leftHand.clone(), rightHand: Qout.rightHand.clone() }
    : null;
  const legCtx = { footContact: footLock ? { L: Boolean(footLock.contactL), R: Boolean(footLock.contactR) } : null, budget: newLegPushBudget() };
  applyR15AnatomyFixes(Qout, lm2d, rigConfig, { ...legCtx, hingeState: actorState.hingeState, extremityRollBlend });
  const scState = actorState.selfCollisionState || (actorState.selfCollisionState = { frontArmLayer: null });
  scState.isHardCut = isCut; scState.rootPos = actorState.pose.rootPos; scState.legCtx = legCtx; scState.extremityRollBlend = extremityRollBlend;
  applySelfCollisionSolidContact(Qout, rigConfig, scState, opts.otherActors || []);
  if (solvedWrists && !(extremityRollBlend > 0)) {
    Qout.leftHand.copy(solvedWrists.leftHand);
    Qout.rightHand.copy(solvedWrists.rightHand);
  }
  if (opts.upperBodyOnly) {
    for (const k of LOWER_BODY_JOINTS) Qout[k].identity();
  }
  let minY = 1, maxY = 0, minX = 1, maxX = 0;
  for (const p of (lm2d || [])) {
    if ((p?.visibility ?? 0) > 0.34) {
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
    }
  }
  if (maxY <= minY) { minY = 0.2; maxY = 0.8; minX = 0.35; maxX = 0.65; }
  const hRatio = clamp(maxY - minY, 0.14, 1.0);
  const anchorX = hasHips
    ? ((lm2d?.[23]?.x ?? 0.5) + (lm2d?.[24]?.x ?? 0.5)) * 0.5
    : hasShoulders ? ((lm2d?.[11]?.x ?? 0.5) + (lm2d?.[12]?.x ?? 0.5)) * 0.5 : (minX + maxX) * 0.5;
  const anchorY = hasHips
    ? ((lm2d?.[23]?.y ?? 0.62) + (lm2d?.[24]?.y ?? 0.62)) * 0.5
    : 0.62;
  actorState.lastHip2dX = anchorX;

  const hasFeet = vis(27) >= 0.38 || vis(28) >= 0.38;
  const isExtremeCloseUp = !hasShoulders && !hasHips;
  const zRaw = isExtremeCloseUp
    ? 0.0
    : hasFeet
      ? clamp((maxY - 0.85) * 2.8, -1.8, 0.8)
      : clamp((0.52 - hRatio) * 3.8, -2.8, 0.9);
  const avgKnee = 0.5 * (lKneeBend + rKneeBend);
  const squatDrop = ((vis(23) >= 0.36 && vis(25) >= 0.36) || (vis(24) >= 0.36 && vis(26) >= 0.36)) ? -clamp((1 - Math.cos(avgKnee * 0.68)) * 0.72, 0.0, 0.58) : 0.0;
  let [xWorld, yWorld, zDepth] = updateShotRootPos(actorState, {
    anchorX: isExtremeCloseUp ? (lm2d?.[0]?.x ?? 0.5) : anchorX,
    anchorY, zRaw, hasHips, hasShoulders, isExtremeCloseUp, squatDrop,
    shWidth2d: hasShoulders ? Math.abs((lm2d?.[11]?.x ?? 0.5) - (lm2d?.[12]?.x ?? 0.5)) : 0,
    torsoH2d: (hasShoulders && hasHips) ? Math.abs(anchorY - (((lm2d?.[11]?.y ?? 0.35) + (lm2d?.[12]?.y ?? 0.35)) * 0.5)) : 0,
    zConf: hasFeet ? Math.max(vis(27), vis(28)) : (hasHips ? Math.min(vis(23), vis(24)) : 0),
  });
  yWorld = computeFloorClampY(Qout, rigConfig, actorState.baseRootY, yWorld, false);

  const d = footLock && Array.isArray(footLock.rootDelta) ? footLock.rootDelta : [0, 0, 0];
  lerpVec3(actorState.pose.rootPos, [
    xWorld + safeNum(d[0]),
    yWorld + safeNum(d[1]),
    zDepth + safeNum(d[2]),
  ], snapInstant ? 1.0 : alpha);

  const quatsCopy = {};
  const SPIKE_TORSO = (125 * Math.PI) / 180;
  const SPIKE_LIMB_SWING = (80 * Math.PI) / 180;
  const SPIKE_LIMB_TWIST = (20 * Math.PI) / 180;
  // Rate-limit upper-arm flips only while the observed target direction is itself moving smoothly.
  const ARM_CONTINUITY_MAX_STEP = (9 * Math.PI) / 180;
  const ARM_CONTINUITY_MAX_TARGET_STEP = (8 * Math.PI) / 180;
  const LIMB_SET = new Set(['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm', 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg']);
  if (!actorState.lastStableQuats) actorState.lastStableQuats = {};
  let spikesHeld = 0;

  for (const k of JOINT_KEYS) {
    if (opts.upperBodyOnly && LOWER_BODY_JOINTS.has(k)) {
      Qout[k] = ID_QUAT.clone();
      actorState.lastStableQuats[k] = Qout[k].clone();
      actorState.pose[k] = quatToEulerArr(Qout[k], THREE);
      if (actorState.rig?.[k]) actorState.rig[k].quaternion.copy(Qout[k]);
      quatsCopy[k] = Qout[k].clone();
      continue;
    }
    Qout[k] = sanitizeQuat(Qout[k]);
    const prevQ = actorState.lastStableQuats[k];
    const isLimb = LIMB_SET.has(k);
    const lim = rigConfig.anatomicalLimits?.[k];
    if (isLimb && lim) {
      Qout[k] = clampTwistSafe(Qout[k], lim.axis, lim.maxSwingRad, lim.minTwistRad, lim.maxTwistRad, prevQ);
    }
    if (!isCut && prevQ) {
      if (isLimb) {
        Qout[k] = guardTwist(prevQ, Qout[k], DOWN_VEC);
        const qDelta = prevQ.clone().invert().multiply(Qout[k]).normalize();
        const { swing, swingAngle, twistAngle } = decomposeSwingTwist(qDelta, DOWN_VEC, prevQ);
        const boundedSwing = swingAngle > SPIKE_LIMB_SWING
          ? new THREE.Quaternion().slerp(swing, SPIKE_LIMB_SWING / swingAngle).normalize()
          : swing;
        const boundedTwist = clamp(twistAngle, -SPIKE_LIMB_TWIST, SPIKE_LIMB_TWIST);
        if (swingAngle > SPIKE_LIMB_SWING || Math.abs(twistAngle) > SPIKE_LIMB_TWIST) {
          Qout[k].copy(prevQ)
            .multiply(boundedSwing)
            .multiply(new THREE.Quaternion().setFromAxisAngle(DOWN_VEC, boundedTwist))
            .normalize();
          spikesHeld += 1;
        }
      } else {
        const ang = prevQ.angleTo(Qout[k]);
        if (ang > SPIKE_TORSO) {
          const targetQ = Qout[k].clone();
          Qout[k].copy(prevQ).slerp(targetQ, SPIKE_TORSO / ang).normalize();
          spikesHeld += 1;
        }
      }
    }
    if (k === 'leftUpperArm' || k === 'rightUpperArm') {
      const currentTargetDir = armTargetDirs[k];
      const previousTargetDir = previousArmTargetDirs[k];
      const clavKey = k === 'leftUpperArm' ? 'leftClavicle' : 'rightClavicle';
      const parentWorld = Qout.lowerTorso.clone()
        .multiply(Qout.midTorso)
        .multiply(Qout.upperTorso)
        .multiply(Qout[clavKey])
        .normalize();
      let armWorld = parentWorld.clone().multiply(Qout[k]).normalize();
      const previousWorld = actorState.lastArmWorldQuats?.[k];
      if (!isCut && currentTargetDir && previousTargetDir && previousWorld &&
          previousTargetDir.angleTo(currentTargetDir) < ARM_CONTINUITY_MAX_TARGET_STEP) {
        const worldStep = previousWorld.angleTo(armWorld);
        if (worldStep > ARM_CONTINUITY_MAX_STEP) {
          armWorld = previousWorld.clone().slerp(armWorld, ARM_CONTINUITY_MAX_STEP / worldStep).normalize();
          Qout[k].copy(parentWorld.invert().multiply(armWorld)).normalize();
        }
      }
      if (!actorState.lastArmWorldQuats) actorState.lastArmWorldQuats = {};
      actorState.lastArmWorldQuats[k] = armWorld.clone();
    }
    actorState.lastStableQuats[k] = Qout[k].clone();
    actorState.pose[k] = quatToEulerArr(Qout[k]);
    if (actorState.rig?.[k]) actorState.rig[k].quaternion.copy(Qout[k]);
    quatsCopy[k] = Qout[k].clone();
  }
  actorState.lastArmTargetDirs = armTargetDirs;
  actorState.spikesHeld = spikesHeld;

  if (opts.debugTwist) {
    if (!actorState.debugTwistPrevWorld) actorState.debugTwistPrevWorld = {};
    const qTorsoWorld = Qout.lowerTorso.clone().multiply(Qout.midTorso).multiply(Qout.upperTorso);
    for (const [side, uaKey, clavKey] of [
      ['left', 'leftUpperArm', 'leftClavicle'],
      ['right', 'rightUpperArm', 'rightClavicle'],
    ]) {
      const qArmWorld = qTorsoWorld.clone().multiply(Qout[clavKey]).multiply(Qout[uaKey]).normalize();
      const prevWorld = actorState.debugTwistPrevWorld[uaKey];
      const worldStepDeg = prevWorld ? (prevWorld.angleTo(qArmWorld) * 180) / Math.PI : null;
      actorState.debugTwistPrevWorld[uaKey] = qArmWorld.clone();
      console.debug('[rig_solver] debugTwist', {
        frame: opts.frame ?? opts.t ?? null,
        actorId: actorState.id ?? null,
        arm: side,
        ...(armTwistDebug[uaKey] || {
          dotDown: null,
          twCap: null,
          twistAngleDeg: null,
          sqrtTwistLenSq: null,
          swingAngleDeg: null,
          bendDeg: null,
        }),
        worldStepDeg,
      });
    }
  }

  const { clavLocL, clavLocR } = computeScapulaFollow(actorState.rig);
  actorState.clavLocL = clavLocL;
  actorState.clavLocR = clavLocR;

  if (actorState.rig?.root) {
    const baseRootY = safeNum(actorState.baseRootY, rigConfig.boneLengths.baseRootY);
    actorState.rig.root.position.set(
      actorState.pose.rootPos[0],
      baseRootY + actorState.pose.rootPos[1],
      actorState.pose.rootPos[2]
    );
    actorState.rig.root.visible = true;
  }
  actorState.active = true;

  const shWidth2d = hasShoulders && lm2d?.[11] && lm2d?.[12] ? Math.abs(lm2d[11].x - lm2d[12].x) : 0;
  const torsoH2d = (hasShoulders && hasHips && lm2d?.[11] && lm2d?.[12] && lm2d?.[23] && lm2d?.[24])
    ? Math.abs(0.5 * (lm2d[23].y + lm2d[24].y) - 0.5 * (lm2d[11].y + lm2d[12].y))
    : 0;

  return {
    conf,
    hRatio,
    minX,
    minY,
    maxX,
    maxY,
    headY2d: lm2d?.[0]?.y ?? 0.3,
    hasShoulders,
    hasHips,
    hasFeet,
    shWidth2d,
    torsoH2d,
    wlm,
    lm2d,
    quatsCopy,
    clavLocL,
    clavLocR,
  };
}

export {
  generateBlenderPythonScriptFromPayload,
  generateRobloxLuaScriptFromPayload,
} from '../exporters/exporters.js';