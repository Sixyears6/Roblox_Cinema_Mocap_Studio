import * as THREE from '../../vendor/three/build/three.module.js';
import { separateLegs } from './leg_separation.js';
import { isFiniteVec } from './collision_guard.js';

const UP_VEC = new THREE.Vector3(0, 1, 0);
const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const LEFT_VEC = new THREE.Vector3(1, 0, 0);
const FWD_VEC = new THREE.Vector3(0, 0, 1);
const ID_QUAT = new THREE.Quaternion();

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function safeUnitQuat(q) {
  if (!q || !Number.isFinite(q.x) || !Number.isFinite(q.y) || !Number.isFinite(q.z) || !Number.isFinite(q.w)) {
    return new THREE.Quaternion();
  }
  const n = Math.hypot(q.x, q.y, q.z, q.w);
  if (n < 1e-8) return new THREE.Quaternion();
  return new THREE.Quaternion(q.x / n, q.y / n, q.z / n, q.w / n);
}

/**
 * Decompose q = qTwist * qSwing around axis (twist applied in parent space,
 * swing applied in local space) so qYaw * qTilt = q.
 */
function decomposeYawSwing(q) {
  const uq = safeUnitQuat(q);
  const p = new THREE.Vector3(uq.x, uq.y, uq.z);
  const proj = UP_VEC.clone().multiplyScalar(p.dot(UP_VEC));
  const qYaw = new THREE.Quaternion(proj.x, proj.y, proj.z, uq.w);
  if (qYaw.lengthSq() < 1e-10) {
    qYaw.set(0, 0, 0, 1);
  } else {
    qYaw.normalize();
  }
  const qSwing = qYaw.clone().invert().multiply(uq).normalize();
  return { qYaw, qSwing };
}

/**
 * Fix 1: Strict 1-DOF X-hinge projection for R15 elbows and knees.
 * Absorbs sideways bend plane into upper-limb axial twist around DOWN_VEC
 * so the 3D distal direction stays accurate while lowerArm/lowerLeg never
 * bend sideways (Z=0) or twist unnaturally (Y=0).
 */
export function enforceOneDofHinge(qUpperIn, qLowerIn, isLeg) {
  const qUpper = safeUnitQuat(qUpperIn);
  const qLower = safeUnitQuat(qLowerIn);

  const v = DOWN_VEC.clone().applyQuaternion(qLower).normalize();
  const horiz = Math.hypot(v.x, v.z);
  const rawBend = Math.atan2(horiz, clamp(-v.y, -1, 1));
  const maxBend = isLeg ? 2.48 : 2.50;

  if (rawBend < 0.03) {
    return { qUpper, qLower: new THREE.Quaternion() };
  }

  // Prevent 180-deg twist on slight hyperextension (elbow bending backward or knee bending forward)
  const hyperextended = isLeg ? (v.z > 0.04 && Math.abs(v.x) < 0.25 && rawBend < 0.45) : (v.z < -0.04 && Math.abs(v.x) < 0.25 && rawBend < 0.45);
  if (hyperextended) {
    return { qUpper, qLower: new THREE.Quaternion() };
  }

  // Desired hinge angle around local +X:
  // Elbow bends forward (+Z) -> negative X angle; Knee bends backward (-Z) -> positive X angle.
  const theta = isLeg ? clamp(rawBend, 0, maxBend) : -clamp(rawBend, 0, maxBend);

  // Twist angle phi around +Y that aligns local sagittal plane with v's horizontal projection.
  let phi = isLeg ? Math.atan2(-v.x, -v.z) : Math.atan2(v.x, v.z);
  const twistScale = clamp((rawBend - 0.02) / 0.10, 0, 1);
  const maxTwist = isLeg ? 1.85 : 2.80;
  phi = clamp(phi * twistScale, -maxTwist, maxTwist);

  const qTwist = new THREE.Quaternion().setFromAxisAngle(UP_VEC, phi);
  const qUpperOut = qUpper.clone().multiply(qTwist).normalize();
  const qLowerOut = new THREE.Quaternion().setFromAxisAngle(LEFT_VEC, theta).normalize();
  return { qUpper: qUpperOut, qLower: qLowerOut };
}

/**
 * Fix 2: Front-facing monocular depth-flip guard for upper arms.
 * When the actor faces the camera and 2D landmarks show the arm raised or
 * clearly visible in front of the body, prevents noisy negative-Z depth from
 * flipping the arm behind the back (-Z).
 */
export function guardFrontFacingArmDepth(qUpperIn, qUpperWorld, lm2d, side) {
  if (!lm2d) return safeUnitQuat(qUpperIn);
  const qUpper = safeUnitQuat(qUpperIn);
  const chestFwd = FWD_VEC.clone().applyQuaternion(safeUnitQuat(qUpperWorld));
  if (chestFwd.z < 0.35) return qUpper; // Only guard when facing camera

  const isLeft = side === 'L';
  const sh = lm2d[isLeft ? 11 : 12];
  const el = lm2d[isLeft ? 13 : 14];
  const wr = lm2d[isLeft ? 15 : 16];
  if (!sh || !el) return qUpper;

  const elVis = el.visibility ?? 0;
  const wrVis = wr?.visibility ?? 0;
  if (elVis < 0.35) return qUpper;

  const vUA = DOWN_VEC.clone().applyQuaternion(qUpper).normalize();
  if (vUA.z >= -0.32 || vUA.y > 0.82) return qUpper;

  // Raised arm in 2D (y is downward in image coords) or clearly visible wrist
  const isRaised2d = el.y < sh.y + 0.10 || (wr && wrVis >= 0.35 && wr.y < sh.y + 0.08);
  const isClearlyVisible = elVis >= 0.55 && wrVis >= 0.50;
  if (!isRaised2d && !isClearlyVisible) return qUpper;

  const targetZ = isRaised2d ? Math.abs(vUA.z) * 0.45 : -0.14;
  const vFixed = new THREE.Vector3(vUA.x, vUA.y, targetZ);
  if (vFixed.lengthSq() < 1e-6) return qUpper;
  vFixed.normalize();

  const qCorr = new THREE.Quaternion().setFromUnitVectors(vUA, vFixed);
  return qCorr.multiply(qUpper).normalize();
}

/**
 * Fix 3: Distribute torso pitch/roll smoothly across lowerTorso, midTorso, and
 * upperTorso (preserving exact world chest orientation) plus subtle shoulder-vs-hip
 * lateral roll so upperTorso is never stuck at [0, yaw, 0].
 */
export function distributeTorsoArticulation(Q, lm2d) {
  const qLower = safeUnitQuat(Q.lowerTorso);
  const qMid = safeUnitQuat(Q.midTorso);
  const qUpper = safeUnitQuat(Q.upperTorso);
  const qChestWorld = qLower.clone().multiply(qMid).multiply(qUpper).normalize();

  const { qYaw, qSwing } = decomposeYawSwing(qLower);
  const swingAngle = 2 * Math.acos(clamp(Math.abs(qSwing.w), 0, 1));

  if (swingAngle > 0.02) {
    const qLowerNew = qYaw.clone().multiply(ID_QUAT.clone().slerp(qSwing, 0.45)).normalize();
    const qMidWorldTarget = qYaw.clone().multiply(ID_QUAT.clone().slerp(qSwing, 0.72)).multiply(qMid).normalize();
    const qMidNew = qLowerNew.clone().invert().multiply(qMidWorldTarget).normalize();
    const qUpperNew = qMidWorldTarget.clone().invert().multiply(qChestWorld).normalize();
    const qLegComp = qLowerNew.clone().invert().multiply(qLower).normalize();
    Q.lowerTorso.copy(qLowerNew);
    Q.midTorso.copy(qMidNew);
    Q.upperTorso.copy(qUpperNew);
    Q.leftUpperLeg.copy(qLegComp.clone().multiply(safeUnitQuat(Q.leftUpperLeg))).normalize();
    Q.rightUpperLeg.copy(qLegComp.clone().multiply(safeUnitQuat(Q.rightUpperLeg))).normalize();
  }

  // Add gentle 2D shoulder-vs-hip lateral roll delta when visible
  if (lm2d?.[11] && lm2d?.[12] && lm2d?.[23] && lm2d?.[24]) {
    const minVis = Math.min(
      lm2d[11].visibility ?? 0,
      lm2d[12].visibility ?? 0,
      lm2d[23].visibility ?? 0,
      lm2d[24].visibility ?? 0
    );
    if (minVis >= 0.45) {
      const shDx = lm2d[11].x - lm2d[12].x;
      const hipDx = lm2d[23].x - lm2d[24].x;
      if (Math.abs(shDx) > 0.05 && Math.abs(hipDx) > 0.04) {
        const shRoll = Math.atan2(lm2d[11].y - lm2d[12].y, shDx);
        const hipRoll = Math.atan2(lm2d[23].y - lm2d[24].y, hipDx);
        const relRoll = clamp((shRoll - hipRoll) * 0.45, -0.22, 0.22);
        if (Math.abs(relRoll) > 0.015) {
          const qRoll = new THREE.Quaternion().setFromAxisAngle(FWD_VEC, -relRoll);
          Q.upperTorso.multiply(qRoll).normalize();
        }
      }
    }
  }
}

/**
 * Fix 4: Enforce minimum inner-thigh clearance for blocky MrXen0 R15 legs
 * so leftUpperLeg and rightUpperLeg meshes never clip into each other.
 * Đo khoảng cách 3D thật giữa hai đoạn đùi (hông->gối) thay vì chỉ X của gối kèm điều kiện |dz| < 0.24:
 * chân co cao (gối lên theo Y) hoặc đá ra trước (theo Z) không còn bị đẩy; đẩy theo pháp tuyến 3D bằng
 * quaternion ngắn nhất, tối đa 0.25 rad mỗi lượt, không xoắn đùi; chân trụ (opts.footContact) giữ nguyên.
 * Trả { dist, deficit, rotL, rotR }.
 */
export function enforceInnerThighClearance(Q, rigConfig, opts = {}) {
  const bl = rigConfig?.boneLengths || {};
  const hip = isFiniteVec(bl.hipOffset, 2) ? bl.hipOffset : [0.2058, -0.0452];
  const upperLen = Number.isFinite(bl.UPPER_LEG_LEN) && bl.UPPER_LEG_LEN > 0.01 ? bl.UPPER_LEG_LEN : 0.3252;
  const lowerLen = Number.isFinite(bl.LOWER_LEG_LEN) && bl.LOWER_LEG_LEN > 0.01 ? bl.LOWER_LEG_LEN : 0.4303;
  const QL = { upper: safeUnitQuat(Q.leftUpperLeg), lower: safeUnitQuat(Q.leftLowerLeg) };
  const QR = { upper: safeUnitQuat(Q.rightUpperLeg), lower: safeUnitQuat(Q.rightLowerLeg) };
  // MrXen0 thigh half-width ~0.195m; 0.33m keeps clean non-clipping gap (giữ nguyên ngưỡng cũ).
  const res = separateLegs(QL, QR, { hipX: Math.abs(hip[0]), hipY: hip[1], upperLen, lowerLen, minSep: 0.33 },
    { segment: 'thigh', footContact: opts.footContact, budget: opts.budget });
  if (res.rotL > 0) Q.leftUpperLeg.copy(QL.upper);
  if (res.rotR > 0) Q.rightUpperLeg.copy(QR.upper);
  return res;
}

/**
 * Master anatomical post-pass for R15 poses solved from 3D/2D keypoints.
 * Keeps all 4 distal joints (hands, feet) strictly locked to identity.
 */
export function applyR15AnatomyFixes(Q, lm2d, rigConfig, opts = {}) {
  if (!Q) return;

  // 1. Torso pitch/roll distribution into upperTorso
  distributeTorsoArticulation(Q, lm2d);

  // Recompute chest world orientation after torso distribution
  const qUpperWorld = safeUnitQuat(Q.lowerTorso)
    .multiply(safeUnitQuat(Q.midTorso))
    .multiply(safeUnitQuat(Q.upperTorso))
    .normalize();

  // 2. Front-facing arm depth guard + 1-DOF elbow hinge
  for (const side of ['L', 'R']) {
    const uaKey = side === 'L' ? 'leftUpperArm' : 'rightUpperArm';
    const laKey = side === 'L' ? 'leftLowerArm' : 'rightLowerArm';
    const qUaGuarded = guardFrontFacingArmDepth(Q[uaKey], qUpperWorld, lm2d, side);
    const fixedArm = enforceOneDofHinge(qUaGuarded, Q[laKey], false);
    Q[uaKey].copy(fixedArm.qUpper);
    Q[laKey].copy(fixedArm.qLower);
  }

  // 3. 1-DOF knee hinge + blocky inner-thigh separation
  for (const side of ['L', 'R']) {
    const ulKey = side === 'L' ? 'leftUpperLeg' : 'rightUpperLeg';
    const llKey = side === 'L' ? 'leftLowerLeg' : 'rightLowerLeg';
    const fixedLeg = enforceOneDofHinge(Q[ulKey], Q[llKey], true);
    Q[ulKey].copy(fixedLeg.qUpper);
    Q[llKey].copy(fixedLeg.qLower);
  }
  enforceInnerThighClearance(Q, rigConfig, opts);

  // 4. Strictly lock distal joints
  Q.leftHand.set(0, 0, 0, 1);
  Q.rightHand.set(0, 0, 0, 1);
  Q.leftFoot.set(0, 0, 0, 1);
  Q.rightFoot.set(0, 0, 0, 1);
}
