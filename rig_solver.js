import * as THREE from './vendor/three/build/three.module.js';
import rigConfig from './rig_config.json' with { type: 'json' };
import { QuaternionOneEuroFilter, smoothstep } from './motion_filters.js';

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

// Pre-allocated scratch math objects for hot loops (never returned to callers)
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

export function swingTwistDecompose(qIn, axisIn) {
  const q = sanitizeQuat(qIn);
  const ax = sanitizeVec3(axisIn, UP_VEC);
  if (ax.lengthSq() < 1e-12) ax.set(0, 1, 0);
  ax.normalize();

  const dot = q.x * ax.x + q.y * ax.y + q.z * ax.z;
  const px = ax.x * dot;
  const py = ax.y * dot;
  const pz = ax.z * dot;
  const projLenSq = px * px + py * py + pz * pz;
  const twistLenSq = projLenSq + q.w * q.w;

  const twist = new THREE.Quaternion();
  let twistAngle = 0;

  if (twistLenSq > 1e-12) {
    const inv = 1 / Math.sqrt(twistLenSq);
    twist.set(px * inv, py * inv, pz * inv, q.w * inv);
    if (twist.w < 0) twist.set(-twist.x, -twist.y, -twist.z, -twist.w);
    const vNorm = Math.sqrt(twist.x * twist.x + twist.y * twist.y + twist.z * twist.z);
    const sign = (twist.x * ax.x + twist.y * ax.y + twist.z * ax.z) >= 0 ? 1 : -1;
    twistAngle = 2 * Math.atan2(vNorm * sign, twist.w);
  }

  const swing = q.clone().multiply(twist.clone().invert());
  if (swing.lengthSq() < 1e-12) swing.set(0, 0, 0, 1);
  else swing.normalize();

  return { swing, twist, twistAngle };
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

  // Temporal pole-vector continuity near collinear singularity:
  // When poleDir is nearly parallel to targetDir, smoothly interpolate from prevPoleDir.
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
        // Prevent 180-deg flip when noise crosses collinearity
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

  // R = B_tgt * B_rest^T (both right-handed orthonormal bases)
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
    // Fallback when leftVec and upVec are collinear
    const alt = Math.abs(yAxis.z) < 0.9 ? FWD_VEC : LEFT_VEC;
    zAxis.crossVectors(alt, yAxis);
    if (zAxis.lengthSq() < 1e-8) return new THREE.Quaternion();
  }
  zAxis.normalize();
  const xAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize();
  _m4.makeBasis(xAxis, yAxis, zAxis);
  return sanitizeQuat(new THREE.Quaternion().setFromRotationMatrix(_m4));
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

  // Character LEFT = +X, Character RIGHT = -X (when facing +Z)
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
    baseRootY: 1.0,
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
  if (!rig?.leftUpperArm || !rig?.rightUpperArm) return out;

  const sides = [
    { clavKey: 'leftClavicle', armKey: 'leftUpperArm', outKey: 'clavLocL', sign: 1 },
    { clavKey: 'rightClavicle', armKey: 'rightUpperArm', outKey: 'clavLocR', sign: -1 },
  ];

  for (const { clavKey, armKey, outKey, sign } of sides) {
    const qClav = rig[clavKey]?.quaternion || ID_QUAT;
    const qArm = rig[armKey].quaternion || ID_QUAT;
    _qA.copy(qClav).multiply(qArm);
    _vA.copy(DOWN_VEC).applyQuaternion(_qA);

    const raise = clamp(_vA.y, 0, 1);
    const reachOut = clamp(sign * _vA.x, 0, 1);
    const reachFwd = clamp(_vA.z, -0.35, 1);

    let ox = sign * (reachOut * 0.01 - raise * 0.012);
    let oy = raise * 0.018;
    let oz = reachFwd * 0.018;

    const dist = Math.hypot(ox, oy, oz);
    if (dist > 0.018) {
      const s = 0.018 / dist;
      ox *= s; oy *= s; oz *= s;
    }

    const rp = rig[armKey].userData?.restPos || [sign * 0.23, -0.08, 0];
    rig[armKey].position.set(rp[0] + ox, rp[1] + oy, rp[2] + oz);
    out[outKey] = [Number(ox.toFixed(4)), Number(oy.toFixed(4)), Number(oz.toFixed(4))];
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

function zeroTwistSwing(fromVec, toVec) {
  const d = fromVec.dot(toVec);
  if (d > 0.999999) return new THREE.Quaternion();
  if (d < -0.999999) {
    // Deterministic 180-degree rotation around Z (sagittal flip) so overhead never twists wildly
    return new THREE.Quaternion(0, 0, 1, 0);
  }
  return new THREE.Quaternion().setFromUnitVectors(fromVec, toVec);
}

function alignLimbPointsTo2D(pA, pB, pC, lmA, lmB, lmC, hasLower) {
  const outB = pB.clone();
  const outC = pC.clone();
  const alignSeg = (a3, b3, a2, b2) => {
    if (!a2 || !b2 || (a2.visibility ?? 0) < 0.42 || (b2.visibility ?? 0) < 0.42) return b3;
    const dx2 = safeNum(b2.x) - safeNum(a2.x);
    const dy2 = -(safeNum(b2.y) - safeNum(a2.y));
    const n2 = Math.hypot(dx2, dy2);
    const dx3 = b3.x - a3.x;
    const dy3 = b3.y - a3.y;
    const n3 = Math.hypot(dx3, dy3);
    if (n2 < 0.025 || n3 < 0.025) return b3;
    const cosAng = clamp((dx2 * dx3 + dy2 * dy3) / (n2 * n3), -1, 1);
    if (cosAng > 0.90) return b3;
    const tx = (dx2 / n2) * n3;
    const ty = (dy2 / n2) * n3;
    const w = clamp((0.90 - cosAng) / 0.55, 0.35, 0.88);
    return new THREE.Vector3(
      a3.x + lerp(dx3, tx, w),
      a3.y + lerp(dy3, ty, w),
      b3.z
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
  const poleWorldHint = opts.poleWorldHint || null;
  const lastPoleLocal = opts.lastPoleLocal || null;

  const invParent = sanitizeQuat(parentWorldQuat).invert();
  const midPt = hasLower ? rebuildMidJoint(pA, pB, pC, isLeg) : pB;
  const vU_world = new THREE.Vector3().subVectors(midPt, pA);
  if (vU_world.lengthSq() < 1e-6) {
    return { qUpper: new THREE.Quaternion(), qLower: new THREE.Quaternion(), bendRad: 0, poleLocal: new THREE.Vector3(0, 0, 1) };
  }

  const vU_local = vU_world.clone().normalize().applyQuaternion(invParent).normalize();

  // Compute zero-twist fallback front axis from swing or transported previous pole
  let priorPole = null;
  if (lastPoleLocal && lastPoleLocal.lengthSq() > 1e-6) {
    priorPole = lastPoleLocal.clone().addScaledVector(vU_local, -lastPoleLocal.dot(vU_local));
    if (priorPole.lengthSq() < 1e-6) priorPole = null;
    else priorPole.normalize();
  }
  if (!priorPole) {
    if (poleWorldHint && poleWorldHint.lengthSq() > 1e-6) {
      const pLocal = poleWorldHint.clone().applyQuaternion(invParent);
      // Keep the measured elbow side. Flipping -Z to +Z locked both arms onto the same front hinge.
      pLocal.addScaledVector(vU_local, -pLocal.dot(vU_local));
      if (pLocal.lengthSq() > 1e-5) priorPole = pLocal.normalize();
    }
  }
  if (!priorPole) {
    const qSwing0 = zeroTwistSwing(DOWN_VEC, vU_local);
    priorPole = FWD_VEC.clone().applyQuaternion(qSwing0);
    priorPole.addScaledVector(vU_local, -priorPole.dot(vU_local));
    if (priorPole.lengthSq() < 1e-6) priorPole.set(0, 0, 1);
    priorPole.normalize();
  }

  let poleRef = priorPole.clone();
  let bendRad = 0;

  if (hasLower) {
    const chord = new THREE.Vector3().subVectors(pC, pA);
    const vL_world = new THREE.Vector3().subVectors(pC, midPt);
    if (vL_world.lengthSq() > 1e-6) {
      const uN = vU_world.clone().normalize();
      const lN = vL_world.clone().normalize();
      bendRad = Math.acos(clamp(uN.dot(lN), -1, 1));
      const bendDeg = (bendRad * 180) / Math.PI;

      if (chord.lengthSq() > 1e-5 && bendDeg > 4) {
        const chordN = chord.clone().normalize();
        const ab = new THREE.Vector3().subVectors(midPt, pA);
        const geomWorld = ab.clone().addScaledVector(chordN, -ab.dot(chordN));
        // Arm hinge follows the measured elbow. Do not mirror it to +Z.
        if (geomWorld.lengthSq() > 1e-6) {
          const geomLocal = geomWorld.applyQuaternion(invParent);
          geomLocal.addScaledVector(vU_local, -geomLocal.dot(vU_local));
          if (geomLocal.lengthSq() > 1e-6) {
            geomLocal.normalize();
            const wGeom = smoothstep((bendDeg - 5) / 17);
            // Keep pole hemisphere consistent with priorPole if nearly opposite during noisy near-straight frames
            if (geomLocal.dot(priorPole) < -0.35 && bendDeg < 34) {
              // stay smooth unless genuine clear bend
              poleRef.copy(priorPole);
            } else {
              poleRef.lerpVectors(priorPole, geomLocal, wGeom);
              poleRef.addScaledVector(vU_local, -poleRef.dot(vU_local));
              if (poleRef.lengthSq() < 1e-6) poleRef.copy(priorPole);
              else poleRef.normalize();
            }
          }
        }
      }
    }
  }

  let qUpper = aimWithPole(DOWN_VEC, vU_local, FWD_VEC, poleRef, priorPole);
  const upLim = isLeg ? rigConfig.anatomicalLimits.leftUpperLeg : rigConfig.anatomicalLimits.leftUpperArm;
  qUpper = clampSwingTwist(qUpper, upLim.axis, upLim.maxSwingRad, upLim.minTwistRad, upLim.maxTwistRad);

  const outPoleLocal = FWD_VEC.clone().applyQuaternion(qUpper).normalize();

  if (!hasLower) {
    return { qUpper, qLower: new THREE.Quaternion(), bendRad: 0, poleLocal: outPoleLocal };
  }

  const vL_world = new THREE.Vector3().subVectors(pC, midPt);
  if (vL_world.lengthSq() < 1e-6) {
    return { qUpper, qLower: new THREE.Quaternion(), bendRad: 0, poleLocal: outPoleLocal };
  }

  const qUpperWorld = sanitizeQuat(parentWorldQuat).multiply(qUpper);
  const vL_inUpper = vL_world.clone().normalize().applyQuaternion(qUpperWorld.clone().invert()).normalize();

  if (isLeg) {
    // Knee flexes backward (-Z in upperLeg local space)
    if (vL_inUpper.z > 0.12) {
      vL_inUpper.z = 0.12;
      vL_inUpper.normalize();
    }
  } else {
    // Continuous anatomical elbow clamp: prevent backward hyperextension without discontinuous Z teleport.
    if (vL_inUpper.z < -0.22) {
      vL_inUpper.z = -0.22;
      vL_inUpper.normalize();
    }
  }

  bendRad = Math.acos(clamp(DOWN_VEC.dot(vL_inUpper), -1, 1));
  if (!isLeg) {
    // Clamp elbow flexion strictly to [0, 150] degrees
    const maxElbowRad = (150 * Math.PI) / 180;
    if (bendRad > maxElbowRad) {
      bendRad = maxElbowRad;
      const sinE = Math.sin(maxElbowRad);
      const cosE = Math.cos(maxElbowRad);
      const horizLen = Math.hypot(vL_inUpper.x, vL_inUpper.z);
      const hx = horizLen > 1e-6 ? vL_inUpper.x / horizLen : 0;
      const hz = horizLen > 1e-6 ? vL_inUpper.z / horizLen : 1;
      vL_inUpper.set(hx * sinE, -cosE, hz * sinE).normalize();
    }
  }
  let qLower = aimWithPole(DOWN_VEC, vL_inUpper, FWD_VEC, FWD_VEC);
  const lowLim = isLeg ? rigConfig.anatomicalLimits.leftLowerLeg : rigConfig.anatomicalLimits.leftLowerArm;
  const maxSwing = isLeg ? lowLim.maxSwingRad : Math.min(lowLim.maxSwingRad, (150 * Math.PI) / 180);
  qLower = clampSwingTwist(qLower, lowLim.axis, maxSwing, lowLim.minTwistRad, lowLim.maxTwistRad);

  return { qUpper, qLower, bendRad, poleLocal: outPoleLocal };
}

function solveHandLocal(
  wlm, lm2d, vis, wristIdx, pinkyIdx, indexIdx, sideSign, lowerArmWorldQ, rigHandSig, extremityBudget, zScale
) {
  const hasSig = Boolean(rigHandSig && (rigHandSig.conf ?? 0) >= 0.30);
  const hasLm = vis(wristIdx) >= 0.30 && vis(pinkyIdx) >= 0.30 && vis(indexIdx) >= 0.30;
  if (!hasSig && !hasLm) return new THREE.Quaternion();

  const restPalm = new THREE.Vector3(-sideSign, 0, 0); // L: [-1,0,0], R: [+1,0,0]
  let handDirW;
  let palmNormalW;

  if (hasSig) {
    handDirW = sanitizeVec3(rigHandSig.dir, DOWN_VEC).normalize();
    palmNormalW = sanitizeVec3(rigHandSig.palmNormal, restPalm).normalize();
  } else {
    const wr = mpWorldToR15(wlm[wristIdx], zScale);
    const pnk = mpWorldToR15(wlm[pinkyIdx], zScale);
    const idx = mpWorldToR15(wlm[indexIdx], zScale);
    const knuckleMid = new THREE.Vector3().addVectors(idx, pnk).multiplyScalar(0.5);
    handDirW = new THREE.Vector3().subVectors(knuckleMid, wr);
    if (handDirW.lengthSq() < 1e-6) return new THREE.Quaternion();
    handDirW.normalize();

    const vIdx = new THREE.Vector3().subVectors(idx, wr);
    const vPnk = new THREE.Vector3().subVectors(pnk, wr);
    // Left (+X): (pinky - wrist) x (index - wrist) -> -X inward; Right (-X): (index - wrist) x (pinky - wrist) -> +X inward
    palmNormalW = sideSign > 0
      ? new THREE.Vector3().crossVectors(vPnk, vIdx)
      : new THREE.Vector3().crossVectors(vIdx, vPnk);
    if (palmNormalW.lengthSq() < 1e-7) {
      palmNormalW = restPalm.clone().applyQuaternion(lowerArmWorldQ);
    } else {
      palmNormalW.normalize();
    }
  }

  const invLower = sanitizeQuat(lowerArmWorldQ).invert();
  const handDirL = handDirW.clone().applyQuaternion(invLower).normalize();
  const palmNormalL = palmNormalW.clone().applyQuaternion(invLower).normalize();

  let qHand = aimWithPole(DOWN_VEC, handDirL, restPalm, palmNormalL);
  const hLim = sideSign > 0 ? rigConfig.anatomicalLimits.leftHand : rigConfig.anatomicalLimits.rightHand;
  qHand = clampSwingTwist(qHand, hLim.axis, hLim.maxSwingRad, hLim.minTwistRad, hLim.maxTwistRad);
  if (extremityBudget < 0.999) {
    qHand = new THREE.Quaternion().slerp(qHand, clamp(extremityBudget, 0, 1));
  }
  return sanitizeQuat(qHand);
}

function solveFootLocal(
  wlm, lm2d, vis, kneeIdx, ankleIdx, heelIdx, toeIdx, lowerLegWorldQ, rigFootSig, extremityBudget, zScale
) {
  const hasSig = Boolean(rigFootSig && (rigFootSig.conf ?? 0) >= 0.30);
  const hasLm = vis(ankleIdx) >= 0.30 && vis(heelIdx) >= 0.30 && vis(toeIdx) >= 0.30;
  if (!hasSig && !hasLm) return new THREE.Quaternion();

  let heelToToeW;
  let ankleUpW;

  if (hasSig) {
    heelToToeW = sanitizeVec3(rigFootSig.heelToToe, FWD_VEC).normalize();
    ankleUpW = sanitizeVec3(rigFootSig.ankleUp, UP_VEC).normalize();
  } else {
    const ank = mpWorldToR15(wlm[ankleIdx], zScale);
    const heel = mpWorldToR15(wlm[heelIdx], zScale);
    const toe = mpWorldToR15(wlm[toeIdx], zScale);
    heelToToeW = new THREE.Vector3().subVectors(toe, heel);
    if (heelToToeW.lengthSq() < 1e-6) return new THREE.Quaternion();
    heelToToeW.normalize();

    if (vis(kneeIdx) >= 0.30) {
      const knee = mpWorldToR15(wlm[kneeIdx], zScale);
      const shinUp = new THREE.Vector3().subVectors(knee, ank);
      if (shinUp.lengthSq() > 1e-6) {
        shinUp.normalize();
        const footLeft = new THREE.Vector3().crossVectors(shinUp, heelToToeW);
        if (footLeft.lengthSq() > 1e-6) {
          ankleUpW = new THREE.Vector3().crossVectors(heelToToeW, footLeft).normalize();
        }
      }
    }
    if (!ankleUpW) {
      ankleUpW = UP_VEC.clone().applyQuaternion(lowerLegWorldQ);
    }
  }

  const invLower = sanitizeQuat(lowerLegWorldQ).invert();
  const fwdL = heelToToeW.clone().applyQuaternion(invLower).normalize();
  const upL = ankleUpW.clone().applyQuaternion(invLower).normalize();

  let qFoot = aimWithPole(FWD_VEC, fwdL, UP_VEC, upL);
  const fLim = rigConfig.anatomicalLimits.leftFoot;
  qFoot = clampSwingTwist(qFoot, fLim.axis, fLim.maxSwingRad, fLim.minTwistRad, fLim.maxTwistRad);
  if (extremityBudget < 0.999) {
    qFoot = new THREE.Quaternion().slerp(qFoot, clamp(extremityBudget, 0, 1));
  }
  return sanitizeQuat(qFoot);
}

// ------------------------------------------------------------------
// Rotation-to-Rotation Retargeting: SMPL -> Roblox R15
// ------------------------------------------------------------------
const SMPL_TO_R15_REST_OFFSETS = Object.freeze(
  Object.fromEntries(
    Object.entries(rigConfig.restPoseCalibration.smplToR15RestOffsets).map(([k, q]) => [
      k,
      sanitizeQuat(q),
    ])
  )
);

function parseSmplRotation(val) {
  if (!val) return new THREE.Quaternion();
  if (val instanceof THREE.Quaternion) return sanitizeQuat(val);
  if (Array.isArray(val)) {
    if (val.length === 4) return sanitizeQuat(val);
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

function extractSmplQuatMap(smplInput) {
  const out = {};
  if (!smplInput || typeof smplInput !== 'object') return out;
  const names = rigConfig.restPoseCalibration.smpl24Names || [];

  // Format A: smplInput.quats (dict keyed by SMPL or R15 names)
  const srcDict = smplInput.quats && typeof smplInput.quats === 'object' ? smplInput.quats : smplInput;
  for (const [k, v] of Object.entries(srcDict)) {
    if (k === 'transl' || k === 'rootPos' || k === 'foot_contact' || k === 'body_pose' || k === 'rotvecs' || k === 'quats') {
      continue;
    }
    if (v && (v instanceof THREE.Quaternion || Array.isArray(v) || typeof v === 'object')) {
      out[k] = parseSmplRotation(v);
    }
  }

  // Format B: smplInput.body_pose / smplInput.rotvecs
  // Supports nested [[rx,ry,rz],...] (23 or 24 entries) AND flat numeric arrays
  // (69 = 23*3 rotvecs, 72 = 24*3 rotvecs, 92 = 23*4 quats, 96 = 24*4 quats).
  const arr = Array.isArray(smplInput.rotvecs)
    ? smplInput.rotvecs
    : Array.isArray(smplInput.body_pose)
      ? smplInput.body_pose
      : null;
  if (arr && arr.length > 0) {
    if (typeof arr[0] === 'number') {
      if (arr.length === 69 || arr.length === 92) {
        const stride = arr.length === 69 ? 3 : 4;
        if (smplInput.global_orient) out.pelvis = parseSmplRotation(smplInput.global_orient);
        for (let i = 0; i < 23 && i + 1 < names.length; i++) {
          out[names[i + 1]] = parseSmplRotation(arr.slice(i * stride, (i + 1) * stride));
        }
      } else if (arr.length === 72 || arr.length === 96) {
        const stride = arr.length === 72 ? 3 : 4;
        for (let i = 0; i < 24 && i < names.length; i++) {
          out[names[i]] = parseSmplRotation(arr.slice(i * stride, (i + 1) * stride));
        }
      }
    } else if (arr.length >= 24) {
      for (let i = 0; i < Math.min(arr.length, names.length); i++) {
        out[names[i]] = parseSmplRotation(arr[i]);
      }
    } else if (arr.length === 23) {
      if (smplInput.global_orient) out.pelvis = parseSmplRotation(smplInput.global_orient);
      for (let i = 0; i < 23 && i + 1 < names.length; i++) {
        out[names[i + 1]] = parseSmplRotation(arr[i]);
      }
    }
  }
  if (smplInput.global_orient && !out.pelvis) {
    out.pelvis = parseSmplRotation(smplInput.global_orient);
  }
  return out;
}

/**
 * Direct Rotation-to-Rotation retargeting from SMPL local joint rotations to
 * Roblox R15 local quaternions with exact rest-pose basis conjugation:
 *   q_r15_local = B_parent^-1 * q_smpl_local * B_child
 * Bypasses aimWithPole; applies only clampSwingTwist anatomical safety limits.
 */
export function retargetSmplToR15(smplInput, opts = {}) {
  const applyLimits = opts.applyLimits !== false;
  const smplMap = extractSmplQuatMap(smplInput);

  const pick = (...keys) => {
    for (const k of keys) {
      if (smplMap[k]) return smplMap[k].clone();
    }
    return new THREE.Quaternion();
  };

  // Compose spine2 * spine3 onto upperTorso when both exist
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
    const bChild = SMPL_TO_R15_REST_OFFSETS[k] || ID_QUAT;
    const pKey = parentMap[k];
    const bParent = (pKey && SMPL_TO_R15_REST_OFFSETS[pKey]) || ID_QUAT;

    let qR15 = bParent.clone().invert().multiply(qSmpl).multiply(bChild);
    qR15 = sanitizeQuat(qR15);

    if (applyLimits && limits[k]) {
      const lim = limits[k];
      qR15 = clampSwingTwist(qR15, lim.axis, lim.maxSwingRad, lim.minTwistRad, lim.maxTwistRad);
    }
    quats[k] = sanitizeQuat(qR15);
  }

  const rawRoot = smplInput?.rootPos || smplInput?.transl || [0, 0, 0];
  const rootPos = [
    safeNum(rawRoot[0], 0),
    safeNum(rawRoot[1], 0),
    safeNum(rawRoot[2], 0),
  ];

  return { quats, rootPos, source: 'smpl' };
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
  lerpVec3(actorState.pose.rootPos, [
    retargeted.rootPos[0] + safeNum(d[0]),
    retargeted.rootPos[1] + safeNum(d[1]),
    retargeted.rootPos[2] + safeNum(d[2]),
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
  if (!actorState.pose) actorState.pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    if (!actorState.quats[k]) actorState.quats[k] = new THREE.Quaternion();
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

  // ------------------------------------------------------------------
  // 1. 3-SEGMENT SPINE + PELVIS (lowerTorso, midTorso, upperTorso)
  // ------------------------------------------------------------------
  const hipMid = new THREE.Vector3().addVectors(lHip, rHip).multiplyScalar(0.5);
  const shMid = new THREE.Vector3().addVectors(lSh, rSh).multiplyScalar(0.5);
  const rawSpine = new THREE.Vector3().subVectors(shMid, hipMid);
  const validSpine = hasShoulders && hasHips && rawSpine.lengthSq() > 0.005;
  const hasSpineSig = Boolean(sig?.spine3 && (sig.spine3.conf ?? 0) >= 0.30);

  let qLowerTarget = new THREE.Quaternion();
  let qMidTarget = new THREE.Quaternion();
  let qUpperTarget = new THREE.Quaternion();
  let qUpperWorldTarget = new THREE.Quaternion();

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
    qLowerTarget = new THREE.Quaternion();
    qUpperWorldTarget = basisQuatFromLeftUp(shLeft, UP_VEC);
    qMidTarget = new THREE.Quaternion().slerp(qUpperWorldTarget, 0.48 * spineBudget);
    qUpperTarget = qMidTarget.clone().invert().multiply(qUpperWorldTarget);
  }

  qMidTarget = clampSwingTwist(qMidTarget, UP_VEC, 1.45, -1.35, 1.35);
  qUpperTarget = clampSwingTwist(qUpperTarget, UP_VEC, 1.45, -1.35, 1.35);
  qUpperWorldTarget = qLowerTarget.clone().multiply(qMidTarget).multiply(qUpperTarget);
  const chestUpWorld = UP_VEC.clone().applyQuaternion(qUpperWorldTarget).normalize();

  // ------------------------------------------------------------------
  // 2. NECK & HEAD (neck 40% + head 60%, relative to chestUpWorld)
  // ------------------------------------------------------------------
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
      const yaw = (dx2 < 0 ? -1 : 1) * clamp(Math.abs(dx2) * 5.5 + 0.55, 0.65, 1.40);
      const pitch = clamp((dy2 - 0.03) * 1.6, -0.42, 0.42);
      const qYaw = new THREE.Quaternion().setFromAxisAngle(UP_VEC, yaw);
      const qPitch = new THREE.Quaternion().setFromAxisAngle(LEFT_VEC, pitch);
      qHeadWorldTarget = qUpperWorldTarget.clone().multiply(qYaw).multiply(qPitch);
    }
  }

  if (qHeadWorldTarget) {
    let qNeckHeadDelta = qUpperWorldTarget.clone().invert().multiply(qHeadWorldTarget);
    qNeckHeadDelta = clampSwingTwist(qNeckHeadDelta, UP_VEC, 1.35, -1.50, 1.50);
    qNeckTarget = new THREE.Quaternion().slerp(qNeckHeadDelta, 0.40);
    qHeadTarget = qNeckTarget.clone().invert().multiply(qNeckHeadDelta);
  }

  // Smooth spine & neck/head onto actorState.quats
  const Q = actorState.quats;
  adaptiveSlerp(Q.lowerTorso, qLowerTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.midTorso, qMidTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.upperTorso, qUpperTarget, alpha * 0.9, snapInstant);
  adaptiveSlerp(Q.neck, qNeckTarget, alpha * 0.95, snapInstant);
  adaptiveSlerp(Q.head, qHeadTarget, alpha * 0.95, snapInstant);

  const qLowerWorld = Q.lowerTorso.clone();
  const qMidWorld = qLowerWorld.clone().multiply(Q.midTorso);
  const qUpperWorld = qMidWorld.clone().multiply(Q.upperTorso);
  const invUpperWorld = qUpperWorld.clone().invert();
  const relaxAlpha = snapInstant ? 1.0 : Math.max(0.25, alpha * 0.55);

  if (!actorState.lastPoles || isCut) {
    actorState.lastPoles = { armL: null, armR: null, legL: null, legR: null };
  }

  // ------------------------------------------------------------------
  // 3. CLAVICLES + 2-BONE POLE-VECTOR ARMS + HANDS
  // ------------------------------------------------------------------
  const restLeftArmQ = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, 0.06);
  const restRightArmQ = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, -0.06);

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

    const hasUA = vis(shIdx) >= 0.34 && vis(elIdx) >= 0.34;
    const hasLA = hasUA && vis(wrIdx) >= 0.34;

    if (!hasUA) {
      adaptiveSlerp(Q[clavKey], ID_QUAT, relaxAlpha, snapInstant);
      adaptiveSlerp(Q[uaKey], isLeft ? restLeftArmQ : restRightArmQ, relaxAlpha, snapInstant);
      adaptiveSlerp(Q[laKey], ID_QUAT, relaxAlpha, snapInstant);
      adaptiveSlerp(Q[handKey], ID_QUAT, relaxAlpha, snapInstant);
      return;
    }

    const aligned = alignLimbPointsTo2D(shPos, elPos, wrPos, lm2d?.[shIdx], lm2d?.[elIdx], lm2d?.[wrIdx], hasLA);
    const elUse = aligned.pB;
    const wrUse = aligned.pC;

    // Clavicle elevation & protraction from chest-local upper arm direction
    const vArmInChest = new THREE.Vector3().subVectors(elUse, shPos);
    if (vArmInChest.lengthSq() > 1e-6) vArmInChest.normalize().applyQuaternion(invUpperWorld).normalize();
    else vArmInChest.set(0, -1, 0);

    let elevRad = clamp((vArmInChest.y + 0.20) / 1.20, 0, 1) * 0.36;
    let protractRad = clamp(vArmInChest.z, -1, 1) * 0.22;

    const clavSig = sig?.clavicles?.[side];
    if (clavSig && (clavSig.conf ?? 0) >= 0.30) {
      elevRad = lerp(elevRad, clamp(safeNum(clavSig.elevRad), -0.10, 0.36), 0.5);
      protractRad = lerp(protractRad, clamp(safeNum(clavSig.protractRad), -0.22, 0.22), 0.5);
    }
    elevRad *= clavBudget;
    protractRad *= clavBudget;

    const qProtract = new THREE.Quaternion().setFromAxisAngle(UP_VEC, -sign * protractRad);
    const qElev = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, sign * elevRad);
    const qClavTarget = qProtract.multiply(qElev);
    adaptiveSlerp(Q[clavKey], qClavTarget, alpha, snapInstant);

    const qClavWorld = qUpperWorld.clone().multiply(Q[clavKey]);
    const poleSig = sig?.poles?.[poleSlot] ? sanitizeVec3(sig.poles[poleSlot], [0, 0, -1]) : null;
    const armRes = solveTwoBoneLimb(shPos, elUse, wrUse, qClavWorld, {
      isLeg: false,
      hasLower: hasLA,
      poleWorldHint: poleSig,
      lastPoleLocal: actorState.lastPoles[poleSlot],
    });
    actorState.lastPoles[poleSlot] = armRes.poleLocal;

    let qUpperArmTarget = armRes.qUpper;
    let qLowerArmTarget = armRes.qLower;

    // Solve hand wrist flexion & inward palm orientation; share forearm pronation/supination twist
    const qPreLowerWorld = qClavWorld.clone().multiply(qUpperArmTarget).multiply(qLowerArmTarget);
    const handSig = sig?.hands?.[side] || null;
    let qHandTarget = solveHandLocal(
      wlm, lm2d, vis, wrIdx, pnkIdx, idxIdx, sign, qPreLowerWorld, handSig, extremityBudget, zScale
    );

    if (hasLA && extremityBudget > 0.05) {
      const { twistAngle } = swingTwistDecompose(qHandTarget, DOWN_VEC);
      if (Math.abs(twistAngle) > 0.08) {
        const share = clamp(twistAngle * 0.55, -1.39, 1.39);
        const qForearmTwist = new THREE.Quaternion().setFromAxisAngle(DOWN_VEC, share);
        qLowerArmTarget = clampSwingTwist(qLowerArmTarget.clone().multiply(qForearmTwist), DOWN_VEC, 2.68, -1.40, 1.40);
        const qPostLowerWorld = qClavWorld.clone().multiply(qUpperArmTarget).multiply(qLowerArmTarget);
        qHandTarget = solveHandLocal(
          wlm, lm2d, vis, wrIdx, pnkIdx, idxIdx, sign, qPostLowerWorld, handSig, extremityBudget, zScale
        );
      }
    }

    adaptiveSlerp(Q[uaKey], qUpperArmTarget, alpha, snapInstant);
    adaptiveSlerp(Q[laKey], qLowerArmTarget, alpha, snapInstant);
    adaptiveSlerp(Q[handKey], qHandTarget, alpha, snapInstant);
  };

  solveArmSide('L');
  solveArmSide('R');

  // ------------------------------------------------------------------
  // 4. 2-BONE POLE-VECTOR LEGS + FEET
  // ------------------------------------------------------------------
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

    const hasUL = vis(hipIdx) >= 0.36 && vis(kneeIdx) >= 0.36;
    const hasLL = hasUL && vis(ankIdx) >= 0.36;

    if (!hasUL) {
      adaptiveSlerp(Q[ulKey], ID_QUAT, relaxAlpha, snapInstant);
      adaptiveSlerp(Q[llKey], ID_QUAT, relaxAlpha, snapInstant);
      adaptiveSlerp(Q[footKey], ID_QUAT, relaxAlpha, snapInstant);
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

    const qLowerLegWorld = qLowerWorld.clone().multiply(Q[ulKey]).multiply(Q[llKey]);
    const footSig = sig?.feet?.[side] || null;
    const qFootTarget = solveFootLocal(
      wlm, lm2d, vis, kneeIdx, ankIdx, heelIdx, toeIdx, qLowerLegWorld, footSig, extremityBudget, zScale
    );
    adaptiveSlerp(Q[footKey], qFootTarget, alpha, snapInstant);
    return legRes.bendRad;
  };

  const lKneeBend = solveLegSide('L');
  const rKneeBend = solveLegSide('R');

  // ------------------------------------------------------------------
  // 5. ROOT POSITION & FLOOR ALIGNMENT
  // ------------------------------------------------------------------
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
  const zDepth = isExtremeCloseUp
    ? 0.0
    : hasFeet
      ? clamp((maxY - 0.85) * 2.8, -1.8, 0.8)
      : clamp((0.52 - hRatio) * 3.8, -2.8, 0.9);
  const xWorld = isExtremeCloseUp
    ? (lm2d?.[0]?.x !== undefined ? (lm2d[0].x - 0.5) * 1.6 : 0)
    : (anchorX - 0.5) * (4.6 + Math.max(0, -zDepth) * 0.65);

  const avgKnee = 0.5 * (lKneeBend + rKneeBend);
  const hasLUL = vis(23) >= 0.36 && vis(25) >= 0.36;
  const hasRUL = vis(24) >= 0.36 && vis(26) >= 0.36;
  const squatDrop = (hasLUL || hasRUL) ? -clamp((1 - Math.cos(avgKnee * 0.68)) * 0.72, 0.0, 0.58) : 0.0;
  const yWorld = isExtremeCloseUp ? 0.0 : (hasHips ? clamp((0.60 - anchorY) * 0.55 + squatDrop, -0.58, 0.55) : 0.0);

  const d = footLock && Array.isArray(footLock.rootDelta) ? footLock.rootDelta : [0, 0, 0];
  lerpVec3(actorState.pose.rootPos, [
    xWorld + safeNum(d[0]),
    yWorld + safeNum(d[1]),
    zDepth + safeNum(d[2]),
  ], snapInstant ? 1.0 : alpha);

  // ------------------------------------------------------------------
  // 6. SANITIZE, SPIKE GUARD, SYNC TO RIG & SCAPULA FOLLOW
  // ------------------------------------------------------------------
  const quatsCopy = {};
  const SPIKE_MAX = (125 * Math.PI) / 180;
  if (!actorState.lastStableQuats) actorState.lastStableQuats = {};
  let spikesHeld = 0;

  for (const k of JOINT_KEYS) {
    Q[k] = sanitizeQuat(Q[k]);
    const prevQ = actorState.lastStableQuats[k];
    if (!isCut && prevQ) {
      const ang = prevQ.angleTo(Q[k]);
      if (ang > SPIKE_MAX) {
        Q[k].copy(prevQ).slerp(Q[k], SPIKE_MAX / ang).normalize();
        spikesHeld += 1;
      }
    }
    actorState.lastStableQuats[k] = Q[k].clone();
    actorState.pose[k] = quatToEulerArr(Q[k]);
    if (actorState.rig?.[k]) {
      actorState.rig[k].quaternion.copy(Q[k]);
    }
    quatsCopy[k] = Q[k].clone();
  }
  actorState.spikesHeld = spikesHeld;

  const { clavLocL, clavLocR } = computeScapulaFollow(actorState.rig);
  actorState.clavLocL = clavLocL;
  actorState.clavLocR = clavLocR;

  if (actorState.rig?.root) {
    const baseRootY = safeNum(actorState.baseRootY, 1.0);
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

export function generateBlenderPythonScriptFromPayload(payload = {}, config = {}) {
  const frames = payload.frames || [];
  const maxActors = Math.max(1, payload.maxActors || 1);
  const isShorts = Boolean(payload.isShorts);
  const useAutoCam = Boolean(config.useAutoCam);
  const assetPathJson = JSON.stringify(config.assetPath || '');
  const assetExtJson = JSON.stringify(config.assetExt || '');
  const sceneSetJson = JSON.stringify(config.sceneSet || null);
  const playFps = Math.max(24, Number(config.playFps) || 24);
  const moodHex = config.moodHex || { sky: '#393939', floor: '#333333', key: '#FFF7EB' };

  return `# ==============================================================================
# ROBLOX CINEMA MOCAP STUDIO v9.0 — 19-JOINT ARTICULATED R15 + DIRECT QUATERNIONS
# Calibrated for MrXen0_R15RIG_v1.2.blend (5.0u tall, +Y Front, FK/IK retargeted)
# Zero bpy.ops/context dependency · Separate Action per R15 Actor · Anti-Flip F-Curves
# ==============================================================================
import bpy, bmesh, math, os
from mathutils import Euler, Matrix, Quaternion, Vector

null, true, false = None, True, False
FRAMES_DATA = ${JSON.stringify(frames)}
MAX_ACTORS = max(1, ${maxActors}, max((len(fr.get("actors", [])) for fr in FRAMES_DATA), default=1))
IS_SHORTS = ${isShorts ? 'True' : 'False'}
USE_AUTO_CAM = ${useAutoCam ? 'True' : 'False'}
ROBLOX_ASSET_PATH = ${assetPathJson}
ROBLOX_ASSET_EXT = ${assetExtJson}
SCENE_SET = ${sceneSetJson}
AUTO_MOOD = ${JSON.stringify(moodHex)}

# Exact rigid rotation P (det=+1): Three.js (+X Left, +Y Up, +Z Front) -> Blender (-X Left, +Y Front, +Z Up)
P = Matrix(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
P_T = P.transposed()
RIG_SCALE = ${RIG_SCALE}

def three_to_blender_vec(v3, scale=RIG_SCALE):
    return Vector((-v3[0] * scale, v3[2] * scale, v3[1] * scale))

def three_quat_to_bone_quat(q_xyzw, bone_rest_m3):
    r_t = Quaternion((q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])).normalized().to_matrix()
    r_b_world = P @ r_t @ P_T
    return (bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3).to_quaternion()

def three_euler_to_bone_quat(r_xyz, bone_rest_m3):
    r_t = Euler((r_xyz[0], r_xyz[1], r_xyz[2]), 'XYZ').to_matrix()
    r_b_world = P @ r_t @ P_T
    r_basis = bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3
    return r_basis.to_quaternion()

def get_three_quat(a_data, key):
    q_map = a_data.get("q")
    if isinstance(q_map, dict) and key in q_map:
        qx, qy, qz, qw = q_map[key]
        return Quaternion((qw, qx, qy, qz)).normalized()
    if key in a_data:
        rx, ry, rz = a_data[key]
        return Euler((rx, ry, rz), 'XYZ').to_quaternion()
    return Quaternion((1.0, 0.0, 0.0, 0.0))

def three_q_to_bone_quat(q_t, bone_rest_m3):
    r_t = q_t.normalized().to_matrix()
    r_b_world = P @ r_t @ P_T
    return (bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3).to_quaternion()

def hex_rgba(h):
    h = h.lstrip('#')
    return (int(h[0:2],16)/255.0, int(h[2:4],16)/255.0, int(h[4:6],16)/255.0, 1.0)

def remove_obj_safe(obj):
    if not obj: return
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and getattr(data, "users", 1) == 0:
        try:
            if isinstance(data, bpy.types.Mesh): bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Armature): bpy.data.armatures.remove(data)
            elif isinstance(data, bpy.types.Camera): bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light): bpy.data.lights.remove(data)
        except Exception:
            pass

USING_BLEND_RIG = (ROBLOX_ASSET_EXT == ".blend" and ROBLOX_ASSET_PATH and os.path.exists(ROBLOX_ASSET_PATH))
existing_base = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE' and "_Actor" not in o.name), None)

if USING_BLEND_RIG and existing_base is None:
    bpy.ops.wm.open_mainfile(filepath=ROBLOX_ASSET_PATH)
elif not USING_BLEND_RIG and existing_base is None:
    for o in list(bpy.data.objects):
        remove_obj_safe(o)

scene = bpy.context.scene

for old_col_name in [c.name for c in list(bpy.data.collections) if c.name.startswith("Actor_") or c.name == "AI_3D_Scene_Set"]:
    col = bpy.data.collections.get(old_col_name)
    if col:
        for o in list(col.objects):
            remove_obj_safe(o)
        bpy.data.collections.remove(col)

for o in list(bpy.data.objects):
    if (
        "_Actor" in o.name
        or o.name.startswith("Plane")
        or o.name in ("Studio_Floor", "Cinema_Cam", "Cinema_Cam_Target", "Cinema_Key_Light", "Cinema_Fill_Light", "Cinema_Rim_Light")
    ):
        remove_obj_safe(o)

for act in list(bpy.data.actions):
    if act.name.startswith("Mocap_Actor") or act.name.startswith("Mocap_Cam"):
        bpy.data.actions.remove(act)

scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items else 'BLENDER_EEVEE'
scene.render.fps = ${playFps}
scene.render.resolution_x = 1080 if IS_SHORTS else 1920
scene.render.resolution_y = 1920 if IS_SHORTS else 1080
scene.eevee.taa_render_samples = 32
scene.render.use_simplify = True
scene.render.simplify_subdivision = 1
scene.view_settings.view_transform = 'AgX'

world = scene.world or bpy.data.worlds.new("CinemaWorld")
scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
sky_hex = (SCENE_SET.get("world", {}).get("skyColor") if SCENE_SET else None) or AUTO_MOOD["sky"]
if bg:
    bg.inputs[0].default_value = hex_rgba(sky_hex)
    bg.inputs[1].default_value = 0.55

def create_bmesh_object(name, build_fn, loc=(0, 0, 0), rot_euler=(0, 0, 0), col=None):
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    build_fn(bm)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    (col or scene.collection).objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot_euler
    return obj

fl = create_bmesh_object(
    "Studio_Floor",
    lambda bm: bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=40.0),
    loc=(0, 0, 0),
)
fm = bpy.data.materials.new("FloorMat"); fm.use_nodes = True
fl_hex = (SCENE_SET.get("world", {}).get("floorColor") if SCENE_SET else None) or AUTO_MOOD["floor"]
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = hex_rgba(fl_hex)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
fl.data.materials.append(fm)

def add_light(name, loc, target_loc, energy, color, size=6.0):
    ld = bpy.data.lights.new(name=name, type='AREA')
    ld.energy, ld.color, ld.size = energy, color[:3], size
    lo = bpy.data.objects.new(name=name, object_data=ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    direction = Vector(target_loc) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

add_light("Cinema_Key_Light", (-8.0, 10.0, 12.0), (0, 0, 3.0), 1400, hex_rgba(AUTO_MOOD["key"]), 7.0)
add_light("Cinema_Fill_Light", (9.5, 7.5, 6.5), (0, 0, 3.0), 500, (0.86, 0.92, 1.0), 9.0)
add_light("Cinema_Rim_Light", (4.5, -10.0, 9.5), (0, 0, 3.5), 1800, (1.0, 1.0, 1.0), 5.0)

if SCENE_SET and SCENE_SET.get("props"):
    set_col = bpy.data.collections.new("AI_3D_Scene_Set")
    scene.collection.children.link(set_col)
    for idx, p in enumerate(SCENE_SET["props"]):
        bloc = tuple(three_to_blender_vec(p.get("pos", [0, 0.5, -2])))
        sz = [v * RIG_SCALE for v in p.get("size", [1, 1, 1])]
        ptype = p.get("type", "box")
        if ptype == "point_light":
            ld = bpy.data.lights.new(name=f"SetLight_{idx}", type='POINT')
            ld.energy = p.get("energy", 80) * 180
            ld.color = hex_rgba(p.get("color", "#FFF3D6"))[:3]
            lo = bpy.data.objects.new(name=f"SetLight_{idx}", object_data=ld)
            set_col.objects.link(lo); lo.location = bloc
            continue
        rot_e = (0, 0, math.radians(p["rotY"])) if p.get("rotY") else (0, 0, 0)
        label = p.get("label", f"Prop_{idx}")
        if ptype == "cylinder":
            obj = create_bmesh_object(label, lambda bm, s=sz: bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=s[0]*0.5, radius2=s[0]*0.5, depth=s[1]), bloc, rot_e, set_col)
        elif ptype == "sphere":
            obj = create_bmesh_object(label, lambda bm, s=sz: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=s[0]*0.5), bloc, rot_e, set_col)
        else:
            def _make_box(bm, s=sz):
                bmesh.ops.create_cube(bm, size=1.0)
                bmesh.ops.scale(bm, vec=(s[0], s[2], s[1]), verts=bm.verts)
            obj = create_bmesh_object(label, _make_box, bloc, rot_e, set_col)
            bev = obj.modifiers.new("Bevel", type='BEVEL')
            bev.width = min(0.08, min(sz)*0.08); bev.segments = 2
        m = bpy.data.materials.new(f"SetMat_{idx}"); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = hex_rgba(p.get("color", "#D6D1C4"))
        b.inputs["Roughness"].default_value = p.get("roughness", 0.65)
        obj.data.materials.append(m)

base_arm = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
actor_arms = []
actor_Visual_Groups = []

if base_arm:
    base_arm.animation_data_create()
    base_arm.animation_data.action = None
    base_arm.location = (0.0, 0.0, 0.0)
    base_arm.rotation_euler = (0.0, 0.0, 0.0)
    base_arm.scale = (1.0, 1.0, 1.0)
    for pb in base_arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    base_meshes = [
        o for o in bpy.data.objects
        if o.type == 'MESH' and "_Actor" not in o.name and not o.name.startswith("WGT") and (
            o.parent == base_arm
            or any(m.type == 'ARMATURE' and m.object == base_arm for m in o.modifiers)
        )
    ]
    actor_arms.append(base_arm)
    actor_Visual_Groups.append([base_arm] + base_meshes)

    for ai in range(1, MAX_ACTORS):
        act_col = bpy.data.collections.new(f"Actor_{ai+1}_R15")
        scene.collection.children.link(act_col)

        dup_arm = base_arm.copy()
        dup_arm.data = base_arm.data.copy()
        dup_arm.name = f"Roblox_R15_Actor{ai+1}"
        dup_arm.animation_data_create()
        dup_arm.animation_data.action = None
        act_col.objects.link(dup_arm)

        if dup_arm.animation_data.drivers:
            for fc in dup_arm.animation_data.drivers:
                for var in fc.driver.variables:
                    for tgt in var.targets:
                        if tgt.id == base_arm:
                            tgt.id = dup_arm

        dup_group = [dup_arm]
        for bm in base_meshes:
            dm = bm.copy()
            dm.data = bm.data.copy()
            dm.name = f"{bm.name}_Actor{ai+1}"
            if bm.animation_data:
                dm.animation_data_clear()
            if bm.parent == base_arm:
                dm.parent = dup_arm
                dm.parent_type = bm.parent_type
                dm.parent_bone = bm.parent_bone
                dm.matrix_parent_inverse = bm.matrix_parent_inverse.copy()
            for mod in dm.modifiers:
                if mod.type == 'ARMATURE' and mod.object == base_arm:
                    mod.object = dup_arm
            act_col.objects.link(dm)
            dup_group.append(dm)

        actor_arms.append(dup_arm)
        actor_Visual_Groups.append(dup_group)

MRXENO_EXACT_MAP = {
    "lt": "TORSO",
    "mt": "LowTorso",
    "ut": "UpTorso",
    "hd": "HEAD",
    "lua": "FK_UpperArm.L", "lla": "FK_LowerArm.L", "lh": "FK_Hand.L",
    "rua": "FK_UpperArm.R", "rla": "FK_LowerArm.R", "rh": "FK_Hand.R",
    "lul": "FK_UpperLeg.L", "lll": "FK_LowerLeg.L", "lf": "FK_Foot.L",
    "rul": "FK_UpperLeg.R", "rll": "FK_LowerLeg.R", "rf": "FK_Foot.R",
}

arm_rest_m3 = []
for ai, arm_obj in enumerate(actor_arms):
    arm_obj.show_in_front = False
    arm_obj.animation_data_create()
    unique_act = bpy.data.actions.new(name=f"Mocap_Actor{ai+1}_Action")
    arm_obj.animation_data.action = unique_act

    props_bone = arm_obj.pose.bones.get("PROPERTIES")
    if props_bone:
        for pk in ("ARM_IK_FK.L", "ARM_IK_FK.R", "LEG_IK_FK.L", "LEG_IK_FK.R"):
            if pk in props_bone.keys():
                props_bone[pk] = 0.0
                props_bone.keyframe_insert(data_path=f'["{pk}"]', frame=1)
        if "HEAD_FOLLOW" in props_bone.keys():
            props_bone["HEAD_FOLLOW"] = 1.0

    m3_map = {}
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        m3_map[pb.name] = pb.bone.matrix_local.to_3x3().normalized()
        if pb.name.startswith("MCH_SWITCH_"):
            for c in pb.constraints:
                if "IK" in c.name.upper():
                    c.driver_remove("influence")
                    c.influence = 0.0
                    c.mute = True
    arm_rest_m3.append(m3_map)

wgt_col = bpy.data.collections.get("WGTS")
if wgt_col:
    wgt_col.hide_viewport = True
    wgt_col.hide_render = True

cam_target = bpy.data.objects.new("Cinema_Cam_Target", None)
scene.collection.objects.link(cam_target)
cam_target.location = (0, 0, 1.35 * RIG_SCALE)
cam_target.animation_data_create()
cam_target.animation_data.action = bpy.data.actions.new(name="Mocap_CamTarget_Action")

cd = bpy.data.cameras.new("Cinema_Cam"); cd.lens = 45; cd.dof.use_dof = True; cd.dof.focus_object = cam_target; cd.dof.aperture_fstop = 4.0
cd.animation_data_create()
cd.animation_data.action = bpy.data.actions.new(name="Mocap_CamLens_Action")

co = bpy.data.objects.new("Cinema_Cam", cd); scene.collection.objects.link(co); scene.camera = co
co.animation_data_create()
co.animation_data.action = bpy.data.actions.new(name="Mocap_Cam_Action")
tr = co.constraints.new(type='TRACK_TO'); tr.target = cam_target; tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y'

prev_quats = [{} for _ in actor_arms]
prev_vis = [None for _ in actor_arms]
cut_frames = set()
max_f = 1
t0_offset = FRAMES_DATA[0]["t"] if FRAMES_DATA else 0.0

def insert_bone_quat(arm_obj, m3_map, q_hist, bname, q_three, f, is_cut):
    pb = arm_obj.pose.bones.get(bname)
    if not pb or bname not in m3_map:
        return None
    q = three_q_to_bone_quat(q_three, m3_map[bname])
    if not is_cut and bname in q_hist and q_hist[bname].dot(q) < 0.0:
        q.negate()
    q_hist[bname] = q.copy()
    pb.rotation_quaternion = q
    pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
    return pb

for idx_it, it in enumerate(FRAMES_DATA):
    f = max(1, int(round((it.get("t", 0.0) - t0_offset) * ${playFps})) + 1)
    if f > max_f: max_f = f
    is_cut = bool(it.get("cut", False)) and idx_it > 0
    if is_cut:
        cut_frames.add(f)

    present_ids = {}
    for rank, a_data in enumerate(it.get("actors", [])):
        aid = a_data.get("id", rank)
        if 0 <= aid < len(actor_arms):
            present_ids[aid] = a_data

    for aid, arm_obj in enumerate(actor_arms):
        is_present = aid in present_ids
        if prev_vis[aid] != is_present:
            hide_flag = not is_present
            for g_obj in actor_Visual_Groups[aid]:
                if g_obj != arm_obj:
                    g_obj.hide_viewport = hide_flag
                    g_obj.hide_render = hide_flag
                    g_obj.keyframe_insert(data_path="hide_viewport", frame=f)
                    g_obj.keyframe_insert(data_path="hide_render", frame=f)
            prev_vis[aid] = is_present

        if not is_present:
            continue

        a_data = present_ids[aid]
        m3_map = arm_rest_m3[aid]
        q_hist = prev_quats[aid]

        if "root" in a_data:
            arm_obj.location = three_to_blender_vec(a_data["root"], RIG_SCALE)
            arm_obj.keyframe_insert(data_path="location", frame=f)

        q_lt = get_three_quat(a_data, "lt")
        q_mt = get_three_quat(a_data, "mt")
        q_ut = get_three_quat(a_data, "ut")
        q_nk = get_three_quat(a_data, "nk")
        q_hd = get_three_quat(a_data, "hd")
        q_lc = get_three_quat(a_data, "lc")
        q_lua = get_three_quat(a_data, "lua")
        q_rc = get_three_quat(a_data, "rc")
        q_rua = get_three_quat(a_data, "rua")

        # Explicit composed-quaternion rules for MrXen0_R15RIG_v1.2.blend hierarchy
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["lt"], q_lt @ q_mt, f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["mt"], q_mt.inverted(), f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["ut"], q_ut, f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["hd"], q_nk @ q_hd, f, is_cut)

        pb_ua_l = insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["lua"], q_lc @ q_lua, f, is_cut)
        if pb_ua_l and "clavLocL" in a_data:
            pb_ua_l.location = m3_map[MRXENO_EXACT_MAP["lua"]].transposed() @ three_to_blender_vec(a_data["clavLocL"], RIG_SCALE)
            pb_ua_l.keyframe_insert(data_path="location", frame=f)

        pb_ua_r = insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["rua"], q_rc @ q_rua, f, is_cut)
        if pb_ua_r and "clavLocR" in a_data:
            pb_ua_r.location = m3_map[MRXENO_EXACT_MAP["rua"]].transposed() @ three_to_blender_vec(a_data["clavLocR"], RIG_SCALE)
            pb_ua_r.keyframe_insert(data_path="location", frame=f)

        for k in ("lla", "lh", "rla", "rh", "lul", "lll", "lf", "rul", "rll", "rf"):
            bname = MRXENO_EXACT_MAP[k]
            insert_bone_quat(arm_obj, m3_map, q_hist, bname, get_three_quat(a_data, k), f, is_cut)

    if USE_AUTO_CAM and "cam" in it:
        c = it["cam"]
        co.location = three_to_blender_vec([c["panX"], c["tiltY"], c["distZ"]], RIG_SCALE)
        co.keyframe_insert(data_path="location", frame=f)
        cam_target.location = three_to_blender_vec([c.get("targetX", 0), max(0.85, c["tiltY"] - 0.15), c.get("targetZ", 0)], RIG_SCALE)
        cam_target.keyframe_insert(data_path="location", frame=f)
        cd.lens = c["focal"]; cd.keyframe_insert(data_path="lens", frame=f)

def iter_action_fcurves(act):
    if not act: return
    if hasattr(act, "fcurves") and len(act.fcurves) > 0:
        for fc in act.fcurves: yield fc
    elif hasattr(act, "layers"):
        for layer in act.layers:
            for strip in getattr(layer, "strips", []):
                for cb in getattr(strip, "channelbags", []):
                    for fc in getattr(cb, "fcurves", []):
                        yield fc

for act in bpy.data.actions:
    if act.name.startswith("Mocap_"):
        for fc in iter_action_fcurves(act):
            is_hide = "hide_" in getattr(fc, "data_path", "")
            kps = fc.keyframe_points
            n_kp = len(kps)
            for idx_kp, kp in enumerate(kps):
                if is_hide:
                    kp.interpolation = 'CONSTANT'
                elif idx_kp + 1 < n_kp and int(round(kps[idx_kp + 1].co.x)) in cut_frames:
                    kp.interpolation = 'CONSTANT'
                else:
                    kp.interpolation = 'LINEAR'

scene.frame_start, scene.frame_end = 1, max_f
scene.frame_set(1)

if getattr(bpy.context, "window_manager", None):
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.type = 'MATERIAL'
                        if space.region_3d:
                            space.region_3d.view_perspective = 'CAMERA'

print(f"EXACT MRXEN0 MULTI-ACTOR v9.0 ({len(actor_arms)} R15 · {max_f} frames · 19-Joint Actions) IMPORTED OK!")
`;
}

export function generateRobloxLuaScriptFromPayload(payload = {}, sceneName = 'scene_01') {
  const safeName = String(sceneName || 'scene_01').replace(/[^a-zA-Z0-9_-]/g, '_') || 'scene_01';
  const frames = payload.frames || [];

  const getQ = (aData, shortKey) => {
    if (aData?.q && Array.isArray(aData.q[shortKey])) {
      return sanitizeQuat(aData.q[shortKey]);
    }
    if (Array.isArray(aData?.[shortKey])) {
      const [rx, ry, rz] = aData[shortKey];
      return sanitizeQuat(
        new THREE.Quaternion().setFromEuler(new THREE.Euler(safeNum(rx), safeNum(ry), safeNum(rz), 'XYZ'))
      );
    }
    return new THREE.Quaternion(0, 0, 0, 1);
  };

  // Conjugate Three.js quaternion (+X Left, +Y Up, +Z Front) by R_y(pi) -> Roblox R15 (-X Left, +Y Up, -Z Front)
  const toRobloxQuatArr = (q) => {
    const nq = sanitizeQuat(q);
    return [
      Number((-nq.x).toFixed(5)),
      Number(nq.y.toFixed(5)),
      Number((-nq.z).toFixed(5)),
      Number(nq.w.toFixed(5)),
    ];
  };

  const fmtQ = (q) => `{${toRobloxQuatArr(q).join(',')}}`;

  const rows = frames.map((fr) => {
    const a = (fr.actors && fr.actors[0]) || fr;
    const r = Array.isArray(a.root) ? a.root : [0, 0, 0];
    const tx = Number((-safeNum(r[0]) * ROBLOX_STUD_SCALE).toFixed(4));
    const ty = Number((safeNum(r[1]) * ROBLOX_STUD_SCALE).toFixed(4));
    const tz = Number((-safeNum(r[2]) * ROBLOX_STUD_SCALE).toFixed(4));

    const qLt = getQ(a, 'lt');
    const qMt = getQ(a, 'mt');
    const qUt = getQ(a, 'ut');
    const qNk = getQ(a, 'nk');
    const qHd = getQ(a, 'hd');
    const qLc = getQ(a, 'lc');
    const qLua = getQ(a, 'lua');
    const qRc = getQ(a, 'rc');
    const qRua = getQ(a, 'rua');

    const qUtCombined = qMt.clone().multiply(qUt);
    const qHdCombined = qNk.clone().multiply(qHd);
    const qLuaCombined = qLc.clone().multiply(qLua);
    const qRuaCombined = qRc.clone().multiply(qRua);

    const fields = [
      `t=${Number(safeNum(fr.t).toFixed(3))}`,
      `pos={${tx},${ty},${tz}}`,
      `lt=${fmtQ(qLt)}`,
      `ut=${fmtQ(qUtCombined)}`,
      `hd=${fmtQ(qHdCombined)}`,
      `lua=${fmtQ(qLuaCombined)}`,
      `lla=${fmtQ(getQ(a, 'lla'))}`,
      `lh=${fmtQ(getQ(a, 'lh'))}`,
      `rua=${fmtQ(qRuaCombined)}`,
      `rla=${fmtQ(getQ(a, 'rla'))}`,
      `rh=${fmtQ(getQ(a, 'rh'))}`,
      `lul=${fmtQ(getQ(a, 'lul'))}`,
      `lll=${fmtQ(getQ(a, 'lll'))}`,
      `lf=${fmtQ(getQ(a, 'lf'))}`,
      `rul=${fmtQ(getQ(a, 'rul'))}`,
      `rll=${fmtQ(getQ(a, 'rll'))}`,
      `rf=${fmtQ(getQ(a, 'rf'))}`,
    ];
    return `  {${fields.join(', ')}}`;
  }).join(',\n');

  return `-- ROBLOX CINEMA MOCAP v5.0 (15-PART R15 KEYFRAMESEQUENCE · QUATERNION + STUD SCALE)
local ServerStorage = game:GetService("ServerStorage")
local frames = {
${rows}
}
local ks = Instance.new("KeyframeSequence")
ks.Name = "CinemaMocap_${safeName}"
ks.Loop = false
ks.Priority = Enum.AnimationPriority.Action2
local function makePose(name, q, parent, pos)
	local p = Instance.new("Pose")
	p.Name = name
	p.Weight = 1
	local tx, ty, tz = 0, 0, 0
	if pos then
		tx, ty, tz = pos[1], pos[2], pos[3]
	end
	p.CFrame = CFrame.new(tx, ty, tz, q[1], q[2], q[3], q[4])
	p.Parent = parent
	return p
end
for _, f in ipairs(frames) do
	local kf = Instance.new("Keyframe")
	kf.Time = f.t
	local hrp = Instance.new("Pose")
	hrp.Name = "HumanoidRootPart"
	hrp.CFrame = CFrame.new()
	hrp.Parent = kf
	local lt = makePose("LowerTorso", f.lt, hrp, f.pos)
	local ut = makePose("UpperTorso", f.ut, lt)
	makePose("Head", f.hd, ut)
	local lua = makePose("LeftUpperArm", f.lua, ut)
	local lla = makePose("LeftLowerArm", f.lla, lua)
	makePose("LeftHand", f.lh, lla)
	local rua = makePose("RightUpperArm", f.rua, ut)
	local rla = makePose("RightLowerArm", f.rla, rua)
	makePose("RightHand", f.rh, rla)
	local lul = makePose("LeftUpperLeg", f.lul, lt)
	local lll = makePose("LeftLowerLeg", f.lll, lul)
	makePose("LeftFoot", f.lf, lll)
	local rul = makePose("RightUpperLeg", f.rul, lt)
	local rll = makePose("RightLowerLeg", f.rll, rul)
	makePose("RightFoot", f.rf, rll)
	kf.Parent = ks
end
ks.Parent = ServerStorage
print("Da tao xong KeyframeSequence: ServerStorage." .. ks.Name)
`;
}
