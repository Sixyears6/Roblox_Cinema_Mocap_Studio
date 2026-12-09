import * as THREE from '../../vendor/three/build/three.module.js';
import { smoothstep } from './motion_filters.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const _vPrev = new THREE.Vector3();
const _vNext = new THREE.Vector3();
const _axis = new THREE.Vector3();

function toUnitAxis(axis) {
  if (Array.isArray(axis)) _axis.set(axis[0] ?? 0, axis[1] ?? -1, axis[2] ?? 0);
  else if (axis && typeof axis === 'object') _axis.set(axis.x ?? 0, axis.y ?? -1, axis.z ?? 0);
  else _axis.set(0, -1, 0);
  if (_axis.lengthSq() < 1e-10) _axis.set(0, -1, 0);
  return _axis.normalize().clone();
}

export function decomposeSwingTwist(q, axis) {
  const ax = toUnitAxis(axis);
  const qn = q.clone().normalize();
  if (qn.w < 0) qn.set(-qn.x, -qn.y, -qn.z, -qn.w);
  const dot = qn.x * ax.x + qn.y * ax.y + qn.z * ax.z;
  const twist = new THREE.Quaternion(ax.x * dot, ax.y * dot, ax.z * dot, qn.w);
  const tLenSq = twist.x * twist.x + twist.y * twist.y + twist.z * twist.z + twist.w * twist.w;
  if (tLenSq < 1e-10) twist.set(0, 0, 0, 1);
  else twist.normalize();
  const swing = qn.clone().multiply(twist.clone().invert()).normalize();
  const tSin = Math.hypot(twist.x, twist.y, twist.z);
  const tSign = (twist.x * ax.x + twist.y * ax.y + twist.z * ax.z) >= 0 ? 1 : -1;
  const twistAngle = 2 * Math.atan2(tSin, Math.abs(twist.w)) * tSign;
  const sSin = Math.hypot(swing.x, swing.y, swing.z);
  const swingAngle = 2 * Math.atan2(sSin, Math.abs(swing.w));
  return { swing, twist, swingAngle, twistAngle };
}

/**
 * Singularity-safe swing-twist clamp: fades axial twist clamp smoothly to 0
 * as swing approaches pi (cos(swing/2) < 0.35) where static-axis twist is ill-conditioned.
 */
export function clampTwistSafe(q, axis, maxSwingRad, minTwistRad, maxTwistRad) {
  const ax = toUnitAxis(axis);
  const { swing, swingAngle, twistAngle } = decomposeSwingTwist(q, ax);
  let s = swing;
  if (Number.isFinite(maxSwingRad) && swingAngle > maxSwingRad && swingAngle > 1e-6) {
    const sSin = Math.hypot(s.x, s.y, s.z);
    if (sSin > 1e-6) {
      const sAxis = new THREE.Vector3(s.x / sSin, s.y / sSin, s.z / sSin);
      s = new THREE.Quaternion().setFromAxisAngle(sAxis, maxSwingRad);
    }
  }
  const cosHalfSwing = Math.cos(0.5 * Math.min(swingAngle, Math.PI));
  const fade = smoothstep((cosHalfSwing - 0.10) / 0.25);
  const clampedTwist = clamp(twistAngle, minTwistRad, maxTwistRad);
  const finalTwist = twistAngle + (clampedTwist - twistAngle) * fade;
  const tQ = new THREE.Quaternion().setFromAxisAngle(ax, finalTwist);
  return s.multiply(tQ).normalize();
}

/**
 * Frame-to-frame twist-flip guard: if bone direction changes < 0.35 rad while
 * quaternion jumps > 1.0 rad, clamp only the axial twist delta to <= maxTwistStepRad.
 */
export function guardTwist(prevQ, nextQ, boneRestAxis = [0, -1, 0], maxTwistStepRad = 0.35) {
  if (!prevQ || !nextQ) return nextQ;
  const ax = toUnitAxis(boneRestAxis);
  _vPrev.copy(ax).applyQuaternion(prevQ).normalize();
  _vNext.copy(ax).applyQuaternion(nextQ).normalize();
  const dirAngle = Math.acos(clamp(_vPrev.dot(_vNext), -1, 1));
  const qAngle = prevQ.angleTo(nextQ);
  if (dirAngle >= 0.35 || qAngle <= 1.0) return nextQ;
  const qRel = prevQ.clone().invert().multiply(nextQ).normalize();
  const { swing, twistAngle } = decomposeSwingTwist(qRel, ax);
  const clampedDelta = clamp(twistAngle, -maxTwistStepRad, maxTwistStepRad);
  const tDelta = new THREE.Quaternion().setFromAxisAngle(ax, clampedDelta);
  return prevQ.clone().multiply(swing).multiply(tDelta).normalize();
}
