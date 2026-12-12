import * as THREE from '../../vendor/three/build/three.module.js';
import { smoothstep } from './motion_filters.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const MIN_QUAT_ANGLE_FOR_TWIST_GUARD = 0.45;
const _vPrev = new THREE.Vector3();
const _vNext = new THREE.Vector3();
const _axis = new THREE.Vector3();

function toUnitAxis(axis) {
  const values = Array.isArray(axis)
    ? axis
    : axis && typeof axis === 'object'
      ? [axis.x, axis.y, axis.z]
      : null;
  if (values?.length >= 3 && values.slice(0, 3).every(Number.isFinite)) {
    _axis.set(values[0], values[1], values[2]);
  } else {
    _axis.set(0, -1, 0);
  }
  if (_axis.lengthSq() < 1e-10) _axis.set(0, -1, 0);
  return _axis.normalize().clone();
}

function unitQuat(q) {
  const values = Array.isArray(q)
    ? q
    : q && typeof q === 'object'
      ? [q.x, q.y, q.z, q.w]
      : null;
  if (!values || values.length < 4 || !values.slice(0, 4).every(Number.isFinite)) return new THREE.Quaternion();
  const result = new THREE.Quaternion(values[0], values[1], values[2], values[3]);
  return result.lengthSq() < 1e-12 ? new THREE.Quaternion() : result.normalize();
}

export function decomposeSwingTwist(q, axis, previousTwist = null) {
  const ax = toUnitAxis(axis);
  const qn = unitQuat(q);
  if (qn.w < 0) qn.set(-qn.x, -qn.y, -qn.z, -qn.w);
  const dot = qn.x * ax.x + qn.y * ax.y + qn.z * ax.z;
  const twistLenSq = dot * dot + qn.w * qn.w;
  let twist;
  if (twistLenSq < 1e-10) {
    const prior = previousTwist ? unitQuat(previousTwist) : null;
    const priorDot = prior ? prior.x * ax.x + prior.y * ax.y + prior.z * ax.z : 0;
    const priorLenSq = priorDot * priorDot + (prior?.w ?? 1) ** 2;
    twist = prior && priorLenSq >= 1e-10
      ? new THREE.Quaternion(
        ax.x * priorDot,
        ax.y * priorDot,
        ax.z * priorDot,
        prior.w
      ).normalize()
      : new THREE.Quaternion();
  } else {
    twist = new THREE.Quaternion(ax.x * dot, ax.y * dot, ax.z * dot, qn.w).normalize();
  }
  if (twist.w < 0) twist.set(-twist.x, -twist.y, -twist.z, -twist.w);
  const swing = qn.clone().multiply(twist.clone().invert()).normalize();
  const tSin = Math.hypot(twist.x, twist.y, twist.z);
  const tSign = (twist.x * ax.x + twist.y * ax.y + twist.z * ax.z) >= 0 ? 1 : -1;
  const twistAngle = 2 * Math.atan2(tSin, Math.abs(twist.w)) * tSign;
  const sSin = Math.hypot(swing.x, swing.y, swing.z);
  const swingAngle = 2 * Math.atan2(sSin, Math.abs(swing.w));
  return { swing, twist, swingAngle, twistAngle, twistLenSq };
}

/**
 * Singularity-safe swing-twist clamp: fades axial twist clamp smoothly to 0
 * as swing approaches pi (cos(swing/2) < 0.35) where static-axis twist is ill-conditioned.
 */
export function clampTwistSafe(q, axis, maxSwingRad, minTwistRad, maxTwistRad, previousTwist = null) {
  const ax = toUnitAxis(axis);
  const { swing, swingAngle, twistAngle } = decomposeSwingTwist(q, ax, previousTwist);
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
 * quaternion jumps > MIN_QUAT_ANGLE_FOR_TWIST_GUARD, clamp only axial twist.
 */
export function guardTwist(prevQ, nextQ, boneRestAxis = [0, -1, 0], maxTwistStepRad = 0.35) {
  if (!prevQ || !nextQ) return nextQ;
  const ax = toUnitAxis(boneRestAxis);
  _vPrev.copy(ax).applyQuaternion(prevQ).normalize();
  _vNext.copy(ax).applyQuaternion(nextQ).normalize();
  const dirAngle = Math.acos(clamp(_vPrev.dot(_vNext), -1, 1));
  const qAngle = prevQ.angleTo(nextQ);
  if (dirAngle >= 0.35 || qAngle <= MIN_QUAT_ANGLE_FOR_TWIST_GUARD) return nextQ;
  const qRel = prevQ.clone().invert().multiply(nextQ).normalize();
  const { swing, twistAngle } = decomposeSwingTwist(qRel, ax, prevQ);
  const clampedDelta = clamp(twistAngle, -maxTwistStepRad, maxTwistStepRad);
  const tDelta = new THREE.Quaternion().setFromAxisAngle(ax, clampedDelta);
  return prevQ.clone().multiply(swing).multiply(tDelta).normalize();
}
