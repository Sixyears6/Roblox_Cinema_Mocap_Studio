import * as THREE from '../../vendor/three/build/three.module.js';
import {
  collisionJointKeys, diagHasIssues, isFiniteVec, isHealthyQuat, isQuatLike, lockDistalJoints,
  newCollisionDiag, repairQuats, restoreSnapshot, snapshotQuats, warnCollisionOnce,
} from './collision_guard.js';

const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const LEFT_VEC = new THREE.Vector3(1, 0, 0);
const FWD_VEC = new THREE.Vector3(0, 0, 1);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

function safeUnitQuat(q) {
  if (!q || !Number.isFinite(q.x) || !Number.isFinite(q.y) || !Number.isFinite(q.z) || !Number.isFinite(q.w)) {
    return new THREE.Quaternion();
  }
  const n = Math.hypot(q.x, q.y, q.z, q.w);
  return n < 1e-8 ? new THREE.Quaternion() : new THREE.Quaternion(q.x / n, q.y / n, q.z / n, q.w / n);
}

// Số hữu hạn (num) / độ dài dương hợp lý (len) lấy từ config; sai kiểu, NaN, <= 1 cm đều dùng mặc định.
const num = (v, fallback) => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
const len = (v, fallback) => (typeof v === 'number' && Number.isFinite(v) && v > 0.01 ? v : fallback);

export function readCollisionDims(rigConfig = {}) {
  const cfg = rigConfig && typeof rigConfig === 'object' ? rigConfig : {};
  const bl = cfg.boneLengths && typeof cfg.boneLengths === 'object' ? cfg.boneLengths : {};
  const te = cfg.torsoEllipsoid && typeof cfg.torsoEllipsoid === 'object' ? cfg.torsoEllipsoid : {};
  // Mảng có phần tử thiếu/null/NaN không được coi là vector hợp lệ chỉ vì Array.isArray() đúng.
  const clav = isFiniteVec(bl.clavicleOffset, 2) ? bl.clavicleOffset : [0.4117, 0.5489];
  const uaOff = isFiniteVec(bl.upperArmRestOffset, 1) ? bl.upperArmRestOffset : [0.2058];
  const hip = isFiniteVec(bl.hipOffset, 2) ? bl.hipOffset : [0.2058, -0.0452];

  return {
    rx: len(te.rx, 0.412),
    ry: len(te.ry, 0.330),
    rz: len(te.rz, 0.206),
    rBevel: 0.035,
    chestY: num(te.chestY, 0.329),
    chestZ: 0.0,
    torsoMargin: clamp(num(te.skinMargin, 0.020), 0.015, 0.025),
    rHead: 0.240,
    neckY: num(bl.neckY, 0.6089),
    headMargin: 0.015,
    rArm: len(bl.rArm, 0.125),
    upperArmLen: len(bl.UPPER_ARM_LEN, 0.2451),
    lowerArmLen: len(bl.LOWER_ARM_LEN, 0.3958),
    shoulderX: Math.abs(clav[0]) + Math.abs(uaOff[0]),
    clavY: clav[1],
    limbMargin: 0.010,
    rLeg: len(bl.rLeg, 0.145),
    upperLegLen: len(bl.UPPER_LEG_LEN, 0.3252),
    lowerLegLen: len(bl.LOWER_LEG_LEN, 0.4303),
    hipX: Math.abs(hip[0]),
    hipY: hip[1],
    baseRootY: num(bl.baseRootY, 0.9057),
    midTorsoY: num(bl.midTorsoY, 0.0576),
    upperTorsoY: num(bl.upperTorsoY, 0.0576),
  };
}

const ARM_KEYS = { L: ['leftUpperArm', 'leftLowerArm'], R: ['rightUpperArm', 'rightLowerArm'] };
const LEG_KEYS = ['leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'];
const hasQuats = (Q, keys) => keys.every((k) => isQuatLike(Q[k]));

export function roundedBoxSdf(p, cx, cy, cz, rx, ry, rz, rBevel) {
  const bx = Math.max(rx - rBevel, 1e-4);
  const by = Math.max(ry - rBevel, 1e-4);
  const bz = Math.max(rz - rBevel, 1e-4);
  const qx = Math.abs(p.x - cx) - bx;
  const qy = Math.abs(p.y - cy) - by;
  const qz = Math.abs(p.z - cz) - bz;
  const outLen = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  const inDist = Math.min(Math.max(qx, qy, qz), 0);
  return outLen + inDist - rBevel;
}

function closestSegmentPair(a0, a1, b0, b1) {
  const d1 = new THREE.Vector3().subVectors(a1, a0);
  const d2 = new THREE.Vector3().subVectors(b1, b0);
  const r = new THREE.Vector3().subVectors(a0, b0);
  const a = d1.dot(d1);
  const e = d2.dot(d2);
  const f = d2.dot(r);
  let s = 0;
  let t = 0;
  if (a <= 1e-8 && e <= 1e-8) {
    return { pA: a0.clone(), pB: b0.clone(), dist: a0.distanceTo(b0), s: 0, t: 0 };
  }
  if (a <= 1e-8) {
    t = clamp(f / e, 0, 1);
  } else {
    const c = d1.dot(r);
    if (e <= 1e-8) {
      s = clamp(-c / a, 0, 1);
    } else {
      const b = d1.dot(d2);
      const denom = a * e - b * b;
      s = denom > 1e-8 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  const pA = a0.clone().addScaledVector(d1, s);
  const pB = b0.clone().addScaledVector(d2, t);
  return { pA, pB, dist: pA.distanceTo(pB), s, t };
}

function closestPointOnSegment(a, b, pt) {
  const ab = new THREE.Vector3().subVectors(b, a);
  const lenSq = ab.lengthSq();
  if (lenSq < 1e-8) return a.clone();
  const t = clamp(new THREE.Vector3().subVectors(pt, a).dot(ab) / lenSq, 0, 1);
  return a.clone().addScaledVector(ab, t);
}

function buildArmSamples(Q, side, d) {
  const isLeft = side === 'L';
  const sign = isLeft ? 1 : -1;
  const uaKey = isLeft ? 'leftUpperArm' : 'rightUpperArm';
  const laKey = isLeft ? 'leftLowerArm' : 'rightLowerArm';
  const qUA = safeUnitQuat(Q[uaKey]);
  const qLA = safeUnitQuat(Q[laKey]);
  const qLAInTorso = qUA.clone().multiply(qLA).normalize();

  const pSh = new THREE.Vector3(sign * d.shoulderX, d.clavY, 0);
  const pEl = pSh.clone().add(DOWN_VEC.clone().multiplyScalar(d.upperArmLen).applyQuaternion(qUA));
  const pMid = pEl.clone().add(DOWN_VEC.clone().multiplyScalar(0.5 * d.lowerArmLen).applyQuaternion(qLAInTorso));
  const pWr = pEl.clone().add(DOWN_VEC.clone().multiplyScalar(d.lowerArmLen).applyQuaternion(qLAInTorso));

  const axX = LEFT_VEC.clone().applyQuaternion(qLAInTorso).multiplyScalar(d.rArm * 0.65);
  const axZ = FWD_VEC.clone().applyQuaternion(qLAInTorso).multiplyScalar(d.rArm * 0.65);
  const corners = [
    pMid.clone().add(axX).add(axZ),
    pMid.clone().add(axX).sub(axZ),
    pMid.clone().sub(axX).add(axZ),
    pMid.clone().sub(axX).sub(axZ),
  ];
  return { side, isLeft, sign, uaKey, laKey, pSh, pEl, pMid, pWr, corners };
}

/**
 * Step 2: Anatomical Push-Out.
 * Deep interior points crossing inside chest width (|x| < rx - 0.04) are rescued forward (+Z)
 * even when occluded 3D depth sinks down to z = -0.15m, preventing lateral wing-flaring.
 */
function computeTorsoPushDelta(p, rSample, margin, sideSign, d, isWristOrMid = false) {
  const sdfBox = roundedBoxSdf(p, 0, d.chestY, d.chestZ, d.rx, d.ry, d.rz, d.rBevel);
  const dist = sdfBox - (rSample + margin);
  if (dist >= 0.025) return null;

  const isFrontY = Math.abs(p.y - d.chestY) <= d.ry + 0.08;
  const hardPen = dist < 0 ? -dist : 0;
  const softCushion = (dist >= 0 && isFrontY && Math.abs(p.x) < d.rx) ? (1 - smoothstep(0.0, 0.025, dist)) * 0.003 : 0;
  const pushMag = hardPen + softCushion;
  if (pushMag < 1e-5) return null;

  const xSign = Math.abs(p.x) > 0.02 ? Math.sign(p.x) : sideSign;
  const deepMedial = isWristOrMid && (sideSign * p.x < d.rx - 0.05);
  const zFloor0 = deepMedial ? -0.16 : -0.06;
  const zFloor1 = deepMedial ? -0.06 : -0.015;

  const inChestX = 1 - smoothstep(d.rx + 0.02, d.rx + 0.16, Math.abs(p.x));
  const inFrontZ = smoothstep(zFloor0, zFloor1, p.z);
  const frontWeight = isFrontY ? (inChestX * inFrontZ) : 0;

  if (frontWeight > 0.01) {
    const zMin = d.rz + rSample + d.torsoMargin;
    const dzFront = hardPen > 0 ? Math.max(zMin - p.z, pushMag) : pushMag;
    const sideDir = new THREE.Vector3(xSign * pushMag, 0, 0);
    const frontDir = new THREE.Vector3(0, 0, dzFront);
    return sideDir.lerp(frontDir, frontWeight);
  }
  if (p.z < -d.rz * 0.65 && Math.abs(p.x) < d.rx) {
    return new THREE.Vector3(0, 0, -pushMag);
  }
  return new THREE.Vector3(xSign * pushMag, 0, 0);
}

function computeHeadPushDelta(pEl, pWr, sideSign, d) {
  const cHead = new THREE.Vector3(0, d.neckY + 0.15, 0);
  const closest = closestPointOnSegment(pEl, pWr, cHead);
  const minDist = d.rHead + d.rArm + d.headMargin;
  const diff = new THREE.Vector3().subVectors(closest, cHead);
  const dist = diff.length();
  if (dist >= minDist + 0.025) return null;

  const hardPen = dist < minDist ? (minDist - dist) : 0;
  const softCushion = dist >= minDist ? (1 - smoothstep(0.0, 0.025, dist - minDist)) * 0.003 : 0;
  const pushMag = hardPen + softCushion;
  if (pushMag < 1e-5) return null;

  const radial = dist > 1e-5 ? diff.clone().multiplyScalar(1 / dist) : new THREE.Vector3(sideSign * 0.2, 0.6, 0.8).normalize();
  const faceMask = 1 - smoothstep(0.14, 0.32, Math.abs(closest.x));
  const glide = new THREE.Vector3(Math.abs(closest.x) > 0.10 ? Math.sign(closest.x) * 0.25 : 0, 0.6, 0.8).normalize();
  return radial.lerp(glide, faceMask * 0.65).normalize().multiplyScalar(pushMag);
}

export function solveAnalyticTwoBoneArmIK(pSh, pElHint, pWrTarget, L1, L2, sideSign, d, qPrevUA = null) {
  const crossAmount = clamp((0.35 - sideSign * pWrTarget.x) / 0.55, 0, 1) * clamp((pWrTarget.z - 0.08) / 0.25, 0, 1);
  const overheadAmount = clamp((pWrTarget.y - (d.clavY + 0.16)) / 0.35, 0, 1);
  const protractBlend = Math.max(crossAmount, overheadAmount);
  const protractZ = protractBlend > 0.01 ? (0.03 + 0.03 * protractBlend) * protractBlend : 0;

  // Virtual clavicle forward shift (+Z) gives extra reach across thick R15 chest without detaching mesh
  const pShVirtual = new THREE.Vector3(pSh.x, pSh.y, pSh.z + protractZ * 0.50);
  const toTarget = new THREE.Vector3().subVectors(pWrTarget, pShVirtual);
  const rawDist = toTarget.length();
  const dist = clamp(rawDist, Math.abs(L1 - L2) + 1e-3, 0.998 * (L1 + L2));
  const dirT = rawDist > 1e-6 ? toTarget.clone().multiplyScalar(1 / rawDist) : DOWN_VEC.clone();

  const cosA = clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1);
  const cosB = clamp((L1 * L1 + L2 * L2 - dist * dist) / (2 * L1 * L2), -1, 1);
  const alpha = Math.acos(cosA);
  const bendRad = clamp(Math.PI - Math.acos(cosB), 0, 2.55);

  const poleVec = new THREE.Vector3().subVectors(pElHint, pShVirtual);
  // Prevent pole vector from pointing abnormally upward when wrist is below shoulder
  if (pWrTarget.y < pSh.y + 0.05 && poleVec.y > 0.08) {
    poleVec.y = 0.08;
  }
  let bendDir = poleVec.clone().addScaledVector(dirT, -poleVec.dot(dirT));
  if (bendDir.lengthSq() < 1e-6) {
    const fallback = new THREE.Vector3(sideSign * 0.45, -0.35, -0.80).normalize();
    bendDir = fallback.addScaledVector(dirT, -fallback.dot(dirT));
  }
  if (bendDir.lengthSq() < 1e-6) bendDir.set(sideSign, -0.2, -0.8);
  bendDir.normalize();

const dirUA = dirT.clone().multiplyScalar(Math.cos(alpha)).addScaledVector(bendDir, Math.sin(alpha)).normalize();
const pElSolved = pSh.clone().addScaledVector(dirUA, L1);
const qLower = new THREE.Quaternion().setFromAxisAngle(LEFT_VEC, -bendRad).normalize();
const qBase = safeUnitQuat(qPrevUA);
const curDirUA = DOWN_VEC.clone().applyQuaternion(qBase).normalize();
const qSwing = new THREE.Quaternion().setFromUnitVectors(curDirUA, dirUA);
let qUpper = qSwing.multiply(qBase).normalize();
const dirLA = new THREE.Vector3().subVectors(pShVirtual.clone().addScaledVector(dirT, dist), pShVirtual.clone().addScaledVector(dirUA, L1)).normalize();
if (bendRad > 0.025) {
const desiredFwd = dirLA.clone().addScaledVector(dirUA, -dirLA.dot(dirUA));
const curFwd = FWD_VEC.clone().applyQuaternion(qUpper);
curFwd.addScaledVector(dirUA, -curFwd.dot(dirUA));
if (desiredFwd.lengthSq() > 1e-6 && curFwd.lengthSq() > 1e-6) {
const qTwist = new THREE.Quaternion().setFromUnitVectors(curFwd.normalize(), desiredFwd.normalize());
qUpper = qTwist.multiply(qUpper).normalize();
}
}
const pWrSolved = pElSolved.clone().add(DOWN_VEC.clone().multiplyScalar(L2).applyQuaternion(qUpper.clone().multiply(qLower)));
return { qUpper, qLower, pElSolved, pWrSolved };
}
function resolveArmVsTorsoAndHead(Q, side, d) {
if (!hasQuats(Q, ARM_KEYS[side])) return false;
const arm = buildArmSamples(Q, side, d);
const pElT = arm.pEl.clone();
const pWrT = arm.pWr.clone();
let pushed = false;
const wrDelta = computeTorsoPushDelta(arm.pWr, d.rArm, d.torsoMargin, arm.sign, d, true);
if (wrDelta && wrDelta.lengthSq() > 1e-8) {
pWrT.add(wrDelta);
pushed = true;
}
const midPush = new THREE.Vector3();
const midSamples = [
{ pt: arm.pMid, r: d.rArm, margin: d.torsoMargin, w: 0.75 },
...arm.corners.map((c) => ({ pt: c, r: 0.015, margin: d.limbMargin, w: 0.65 })),
];
for (const s of midSamples) {
const delta = computeTorsoPushDelta(s.pt, s.r, s.margin, arm.sign, d, true);
if (delta) {
delta.multiplyScalar(s.w);
if (delta.lengthSq() > midPush.lengthSq()) midPush.copy(delta);
}
}
if (midPush.lengthSq() > 1e-8) {
pElT.addScaledVector(midPush, 0.55);
if (!wrDelta) pWrT.addScaledVector(midPush, 0.45);
pushed = true;
}
const rElbow = arm.pEl.z > -0.02 ? d.rArm : d.rArm * 0.80;
const elDelta = computeTorsoPushDelta(pElT, rElbow, d.limbMargin, arm.sign, d, false);
if (elDelta && elDelta.lengthSq() > 1e-8) {
pElT.add(elDelta);
pushed = true;
}
const headDelta = computeHeadPushDelta(pElT, pWrT, arm.sign, d);
if (headDelta && headDelta.lengthSq() > 1e-8) {
pWrT.add(headDelta);
pElT.addScaledVector(headDelta, 0.25);
pushed = true;
}
if (pushed) {
let ik = solveAnalyticTwoBoneArmIK(arm.pSh, pElT, pWrT, d.upperArmLen, d.lowerArmLen, arm.sign, d, Q[arm.uaKey]);
const postDelta = computeTorsoPushDelta(ik.pWrSolved, d.rArm, d.torsoMargin, arm.sign, d, true);
if (postDelta && postDelta.lengthSq() > 4e-4) {
const pWr2 = ik.pWrSolved.clone().add(postDelta);
ik = solveAnalyticTwoBoneArmIK(arm.pSh, ik.pElSolved, pWr2, d.upperArmLen, d.lowerArmLen, arm.sign, d, Q[arm.uaKey]);
}
Q[arm.uaKey].copy(ik.qUpper);
Q[arm.laKey].copy(ik.qLower);
}
return pushed;
}
function resolveArmVsArm(Q, d, state) {
if (!hasQuats(Q, ARM_KEYS.L) || !hasQuats(Q, ARM_KEYS.R)) return false;
const armL = buildArmSamples(Q, 'L', d);
const armR = buildArmSamples(Q, 'R', d);
const wrDist = armL.pWr.distanceTo(armR.pWr);
const pair = closestSegmentPair(armL.pEl, armL.pWr, armR.pEl, armR.pWr);
const minArmSep = d.rArm * 1.65 + d.limbMargin;
if (wrDist > 0.08 && pair.dist >= minArmSep + 0.04) {
state.frontArmLayer = null;
return false;
}
if (pair.dist >= minArmSep) return false;
if (state.frontArmLayer !== 'left' && state.frontArmLayer !== 'right') {
state.frontArmLayer = pair.pA.z >= pair.pB.z ? 'left' : 'right';
}
const frontIsLeft = state.frontArmLayer === 'left';
const frontArm = frontIsLeft ? armL : armR;
const backArm = frontIsLeft ? armR : armL;
const frontPt = frontIsLeft ? pair.pA : pair.pB;
const backPt = frontIsLeft ? pair.pB : pair.pA;
const neededZ = clamp(Math.max((backPt.z + 0.035) - frontPt.z, minArmSep - pair.dist), 0.01, 0.12);
const pElFront = frontArm.pEl.clone().add(new THREE.Vector3(0, 0, neededZ * 0.45));
const pWrFront = frontArm.pWr.clone().add(new THREE.Vector3(0, 0, neededZ));
const ikFront = solveAnalyticTwoBoneArmIK(
frontArm.pSh, pElFront, pWrFront, d.upperArmLen, d.lowerArmLen, frontArm.sign, d, Q[frontArm.uaKey]
);
Q[frontArm.uaKey].copy(ikFront.qUpper);
Q[frontArm.laKey].copy(ikFront.qLower);
resolveArmVsTorsoAndHead(Q, backArm.side, d);
resolveArmVsTorsoAndHead(Q, frontArm.side, d);
return true;
}
function resolveLowerLegSeparation(Q, d) {
if (!hasQuats(Q, LEG_KEYS)) return;
const qUL_L = safeUnitQuat(Q.leftUpperLeg);
const qLL_L = safeUnitQuat(Q.leftLowerLeg);
const qUL_R = safeUnitQuat(Q.rightUpperLeg);
const qLL_R = safeUnitQuat(Q.rightLowerLeg);
const pHipL = new THREE.Vector3(d.hipX, d.hipY, 0);
const pHipR = new THREE.Vector3(-d.hipX, d.hipY, 0);
const pKneeL = pHipL.clone().add(DOWN_VEC.clone().multiplyScalar(d.upperLegLen).applyQuaternion(qUL_L));
const pAnkL = pKneeL.clone().add(DOWN_VEC.clone().multiplyScalar(d.lowerLegLen).applyQuaternion(qUL_L.clone().multiply(qLL_L)));
const pKneeR = pHipR.clone().add(DOWN_VEC.clone().multiplyScalar(d.upperLegLen).applyQuaternion(qUL_R));
const pAnkR = pKneeR.clone().add(DOWN_VEC.clone().multiplyScalar(d.lowerLegLen).applyQuaternion(qUL_R.clone().multiply(qLL_R)));
const pair = closestSegmentPair(pKneeL, pAnkL, pKneeR, pAnkR);
const minLegSep = d.rLeg * 2.0 + d.limbMargin;
if (pair.dist >= minLegSep) return;
const halfPush = 0.5 * (minLegSep - pair.dist) + 0.004;
const vL = new THREE.Vector3().subVectors(pair.pA, pHipL);
const vR = new THREE.Vector3().subVectors(pair.pB, pHipR);
if (vL.lengthSq() > 1e-4) {
const vLTarget = vL.clone().add(new THREE.Vector3(halfPush, 0, 0)).normalize();
const qPushL = new THREE.Quaternion().setFromUnitVectors(vL.clone().normalize(), vLTarget);
Q.leftUpperLeg.copy(qPushL.multiply(qUL_L)).normalize();
}
if (vR.lengthSq() > 1e-4) {
const vRTarget = vR.clone().add(new THREE.Vector3(-halfPush, 0, 0)).normalize();
const qPushR = new THREE.Quaternion().setFromUnitVectors(vR.clone().normalize(), vRTarget);
Q.rightUpperLeg.copy(qPushR.multiply(qUL_R)).normalize();
}
}
function resolveMultiActorArmContact(Q, d, state, otherActors, diag) {
if (otherActors.length === 0) return;
const rA = state.rootPos;
if (!isFiniteVec(rA, 3)) {
diag.skipped.push('multiActor: rootPos của nhân vật hiện tại không hợp lệ');
return;
}
const qChestA = safeUnitQuat(Q.lowerTorso).multiply(safeUnitQuat(Q.midTorso)).multiply(safeUnitQuat(Q.upperTorso)).normalize();
const invChestA = qChestA.clone().invert();
const torsoPosA = new THREE.Vector3(rA[0], d.baseRootY + rA[1] + d.midTorsoY + d.upperTorsoY, rA[2]);
for (let i = 0; i < otherActors.length; i += 1) {
const other = otherActors[i];
const rB = other && typeof other === 'object' ? other.rootPos : null;
const qB = other && typeof other === 'object' ? other.Q : null;
if (!isFiniteVec(rB, 3)) { diag.skipped.push(`otherActors[${i}]: rootPos không hợp lệ`); continue; }
if (!qB || typeof qB !== 'object' || !isHealthyQuat(qB.lowerTorso) || !isHealthyQuat(qB.upperTorso)) {
diag.skipped.push(`otherActors[${i}]: thiếu quaternion thân hợp lệ`);
continue;
}
if (Math.hypot(rA[0] - rB[0], rA[1] - rB[1], rA[2] - rB[2]) >= 1.20) continue;
const dB = readCollisionDims(other.rigConfig);
const qChestB = safeUnitQuat(qB.lowerTorso).multiply(safeUnitQuat(qB.midTorso)).multiply(safeUnitQuat(qB.upperTorso)).normalize();
const invChestB = qChestB.clone().invert();
const torsoPosB = new THREE.Vector3(rB[0], dB.baseRootY + rB[1] + dB.midTorsoY + dB.upperTorsoY, rB[2]);
for (const side of ['L', 'R']) {
if (!hasQuats(Q, ARM_KEYS[side])) continue;
const arm = buildArmSamples(Q, side, d);
const pWrWorld = arm.pWr.clone().applyQuaternion(qChestA).add(torsoPosA);
const pWrInB = pWrWorld.clone().sub(torsoPosB).applyQuaternion(invChestB);
const sdf = roundedBoxSdf(pWrInB, 0, dB.chestY, dB.chestZ, dB.rx, dB.ry, dB.rz, dB.rBevel) - (d.rArm + dB.torsoMargin);
if (sdf < 0) {
const pushLocalB = new THREE.Vector3(pWrInB.x, 0, pWrInB.z);
if (pushLocalB.lengthSq() < 1e-6) pushLocalB.set(0, 0, 1);
pushLocalB.normalize().multiplyScalar(-sdf + 0.01);
const pushInA = pushLocalB.applyQuaternion(qChestB).applyQuaternion(invChestA);
const ik = solveAnalyticTwoBoneArmIK(
arm.pSh,
arm.pEl.clone().addScaledVector(pushInA, 0.45),
arm.pWr.clone().add(pushInA),
d.upperArmLen,
d.lowerArmLen,
arm.sign,
d,
Q[arm.uaKey]
);
Q[arm.uaKey].copy(ik.qUpper);
Q[arm.laKey].copy(ik.qLower);
}
}
}
}
/**
 * Đẩy tay/chân ra khỏi thân, đầu, tay kia, chân kia và thân nhân vật khác.
 * Không throw với Q / rigConfig / state / otherActors thiếu hoặc sai dạng. Mỗi lượt sửa được bọc bằng snapshot:
 * khớp nào ra NaN/Infinity/độ dài ~0 được trả về giá trị trước lượt đó; khớp hỏng ngay từ đầu được đặt identity.
 * Chẩn đoán của frame gần nhất nằm ở state.lastCollisionDiag (null nếu không có sự cố).
 */
export function applySelfCollisionSolidContact(Q, rigConfig = {}, state = {}, otherActors = []) {
if (!Q || typeof Q !== 'object' || Array.isArray(Q)) return Q;
const st = state && typeof state === 'object' ? state : {};
const others = Array.isArray(otherActors) ? otherActors : [];
const d = readCollisionDims(rigConfig);
const keys = collisionJointKeys(Q, rigConfig);
const diag = newCollisionDiag();
// Khớp đã hỏng trước khi vào: đặt identity để các lượt sau không đọc NaN.
repairQuats(Q, keys, snapshotQuats(Q, keys), diag, 'input');
if (st.isHardCut === true) st.frontArmLayer = null;
const passes = [
['armTorsoHeadL', () => resolveArmVsTorsoAndHead(Q, 'L', d)],
['armTorsoHeadR', () => resolveArmVsTorsoAndHead(Q, 'R', d)],
['armVsArm', () => resolveArmVsArm(Q, d, st)],
['legSeparation', () => resolveLowerLegSeparation(Q, d)],
['multiActor', () => resolveMultiActorArmContact(Q, d, st, others, diag)],
];
for (const [name, run] of passes) {
const before = snapshotQuats(Q, keys);
try {
run();
} catch (err) {
const message = String(err?.message || err);
diag.errors.push({ pass: name, message });
warnCollisionOnce(`lượt ${name} ném lỗi`, message);
restoreSnapshot(Q, keys, before);
continue;
}
if (repairQuats(Q, keys, before, diag, name)) warnCollisionOnce(`lượt ${name} tạo quaternion hỏng`, 'đã khôi phục khớp về trước lượt này');
}
lockDistalJoints(Q);
st.lastCollisionDiag = diagHasIssues(diag) ? diag : null;
if (st.lastCollisionDiag) st.collisionIssueFrames = (Number.isFinite(st.collisionIssueFrames) ? st.collisionIssueFrames : 0) + 1;
return Q;
}
