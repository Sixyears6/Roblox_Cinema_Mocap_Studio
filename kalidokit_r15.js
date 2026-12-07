/**
 * Kalidokit -> Roblox R15 (MrXen0_R15RIG_v1.2) Retargeting Adapter.
 *
 * Uses Kalidokit.Pose.solve(wlm, lm2d) (loaded offline via vendor/kalidokit/kalidokit.umd.js
 * or globalThis.Kalidokit) and converts VRM 0.x T-pose rotations into Three.js R15 I-pose
 * unit quaternions (+X Left, +Y Up, +Z Front) with zero axial-twist flipping.
 */
import * as THREE from './vendor/three/build/three.module.js';
import { JOINT_KEYS, sanitizeQuat, clampSwingTwist, computeScapulaFollow, RIG_CONFIG } from './rig_solver.js';

const B_LEFT_ARM = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
const B_LEFT_ARM_INV = B_LEFT_ARM.clone().invert();
const B_RIGHT_ARM = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2);
const B_RIGHT_ARM_INV = B_RIGHT_ARM.clone().invert();

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const safeNum = (v, fb = 0) => (Number.isFinite(v) ? v : fb);

/**
 * Convert a Kalidokit Euler {x, y, z, rotationOrder} from VRM 0.x frame (-X Left, +Y Up, -Z Front)
 * into Three.js R15 world frame (+X Left, +Y Up, +Z Front) via R_y(pi) conjugation: (-x, +y, -z, w).
 */
export function kalidoEulerToR15Quat(rot) {
  if (!rot || typeof rot !== 'object') return new THREE.Quaternion();
  const order = typeof rot.rotationOrder === 'string' ? rot.rotationOrder : 'XYZ';
  const e = new THREE.Euler(safeNum(rot.x), safeNum(rot.y), safeNum(rot.z), order);
  const q = new THREE.Quaternion().setFromEuler(e);
  // Conjugate by R_y(pi) -> flips X and Z components of quaternion
  return sanitizeQuat(new THREE.Quaternion(-q.x, q.y, -q.z, q.w));
}

function clampByConfig(q, jointKey) {
  const lim = RIG_CONFIG?.anatomicalLimits?.[jointKey];
  if (!lim) return sanitizeQuat(q);
  const isLeg = jointKey === 'leftUpperLeg' || jointKey === 'rightUpperLeg';
  const isArm = jointKey === 'leftUpperArm' || jointKey === 'rightUpperArm';
  const minTw = isLeg ? Math.max(lim.minTwistRad, -0.50) : isArm ? Math.max(lim.minTwistRad, -1.15) : lim.minTwistRad;
  const maxTw = isLeg ? Math.min(lim.maxTwistRad, 0.50) : isArm ? Math.min(lim.maxTwistRad, 1.15) : lim.maxTwistRad;
  return clampSwingTwist(q, lim.axis, lim.maxSwingRad, minTw, maxTw);
}

/**
 * Solve a single actor's R15 pose using Kalidokit.Pose.solve().
 * Returns null if Kalidokit is not loaded or pose cannot be solved (caller falls back to rig_solver.js).
 */
export function solveSingleActorKalidokit(actorState, wlm, lm2d = null, opts = {}) {
  const Kalidokit = opts.kalidokit || (typeof globalThis !== 'undefined' ? globalThis.Kalidokit : null);
  if (!Kalidokit?.Pose?.solve || !Array.isArray(wlm) || wlm.length < 29) return null;

  const solved = Kalidokit.Pose.solve(wlm, lm2d || wlm, {
    runtime: 'mediapipe',
    enableLegs: true,
  });
  if (!solved) return null;

  if (!actorState.quats) actorState.quats = {};
  if (!actorState.pose) actorState.pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    if (!actorState.quats[k]) actorState.quats[k] = new THREE.Quaternion();
    if (!actorState.pose[k]) actorState.pose[k] = [0, 0, 0];
  }

  // Spine & Pelvis
  const qLower = clampByConfig(kalidoEulerToR15Quat(solved.Hips?.rotation), 'lowerTorso');
  const qSpine = kalidoEulerToR15Quat(solved.Spine);
  const qMid = clampByConfig(new THREE.Quaternion().slerp(qSpine, 0.45), 'midTorso');
  const qUpper = clampByConfig(new THREE.Quaternion().slerp(qSpine, 0.55), 'upperTorso');

  // Arms: T-pose -> I-pose basis conjugation
  // q_ua_r15 = q_vrm_in_r15 * B_arm
  // q_la_r15 = B_arm^-1 * q_vrm_in_r15 * B_arm
  const qLeftUA = clampByConfig(kalidoEulerToR15Quat(solved.LeftUpperArm).multiply(B_LEFT_ARM), 'leftUpperArm');
  const qLeftLA = clampByConfig(
    B_LEFT_ARM_INV.clone().multiply(kalidoEulerToR15Quat(solved.LeftLowerArm)).multiply(B_LEFT_ARM),
    'leftLowerArm'
  );
  const qRightUA = clampByConfig(kalidoEulerToR15Quat(solved.RightUpperArm).multiply(B_RIGHT_ARM), 'rightUpperArm');
  const qRightLA = clampByConfig(
    B_RIGHT_ARM_INV.clone().multiply(kalidoEulerToR15Quat(solved.RightLowerArm)).multiply(B_RIGHT_ARM),
    'rightLowerArm'
  );

  // Legs (VRM legs already hang straight down along -Y, same rest axis as R15)
  const qLeftUL = clampByConfig(kalidoEulerToR15Quat(solved.LeftUpperLeg), 'leftUpperLeg');
  const qLeftLL = clampByConfig(kalidoEulerToR15Quat(solved.LeftLowerLeg), 'leftLowerLeg');
  const qRightUL = clampByConfig(kalidoEulerToR15Quat(solved.RightUpperLeg), 'rightUpperLeg');
  const qRightLL = clampByConfig(kalidoEulerToR15Quat(solved.RightLowerLeg), 'rightLowerLeg');

  const targets = {
    lowerTorso: qLower,
    midTorso: qMid,
    upperTorso: qUpper,
    neck: new THREE.Quaternion(),
    head: new THREE.Quaternion(),
    leftClavicle: new THREE.Quaternion(),
    leftUpperArm: qLeftUA,
    leftLowerArm: qLeftLA,
    leftHand: new THREE.Quaternion(),
    rightClavicle: new THREE.Quaternion(),
    rightUpperArm: qRightUA,
    rightLowerArm: qRightLA,
    rightHand: new THREE.Quaternion(),
    leftUpperLeg: qLeftUL,
    leftLowerLeg: qLeftLL,
    leftFoot: new THREE.Quaternion(),
    rightUpperLeg: qRightUL,
    rightLowerLeg: qRightLL,
    rightFoot: new THREE.Quaternion(),
  };

  const alpha = opts.snapInstant ? 1.0 : clamp(safeNum(opts.alpha, 0.8), 0.1, 1.0);
  const quatsCopy = {};
  for (const k of JOINT_KEYS) {
    const qT = sanitizeQuat(targets[k]);
    if (alpha >= 0.96 || opts.isCut) {
      actorState.quats[k].copy(qT);
    } else {
      actorState.quats[k].slerp(qT, alpha).normalize();
    }
    const e = new THREE.Euler().setFromQuaternion(actorState.quats[k], 'XYZ');
    actorState.pose[k] = [safeNum(e.x), safeNum(e.y), safeNum(e.z)];
    if (actorState.rig?.[k]) actorState.rig[k].quaternion.copy(actorState.quats[k]);
    quatsCopy[k] = actorState.quats[k].clone();
  }

  // Keep root position grounded from 2D hips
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
  const anchorX = ((lm2d?.[23]?.x ?? 0.5) + (lm2d?.[24]?.x ?? 0.5)) * 0.5;
  const xWorld = (anchorX - 0.5) * 4.6;
  const hp = solved.Hips?.worldPosition;
  const yWorld = clamp(safeNum(hp?.y, 0) * 0.35, -0.45, 0.45);
  actorState.pose.rootPos = [
    Number(xWorld.toFixed(4)),
    Number(yWorld.toFixed(4)),
    0,
  ];
  if (actorState.rig?.root) {
    const baseRootY = safeNum(actorState.baseRootY, RIG_CONFIG.boneLengths.baseRootY);
    actorState.rig.root.position.set(actorState.pose.rootPos[0], baseRootY + actorState.pose.rootPos[1], actorState.pose.rootPos[2]);
    actorState.rig.root.visible = true;
  }
  const { clavLocL, clavLocR } = computeScapulaFollow(actorState.rig);
  actorState.clavLocL = clavLocL;
  actorState.clavLocR = clavLocR;
  actorState.active = true;
  actorState.poseSource = 'kalidokit';

  return {
    conf: 0.92,
    hRatio: clamp(maxY - minY, 0.14, 1.0),
    minX, minY, maxX, maxY,
    hasShoulders: true,
    hasHips: true,
    hasFeet: true,
    shWidth2d: Math.abs((lm2d?.[11]?.x ?? 0.4) - (lm2d?.[12]?.x ?? 0.6)),
    torsoH2d: 0.28,
    wlm, lm2d,
    quatsCopy,
    clavLocL, clavLocR,
  };
}