import * as THREE from '../../vendor/three/build/three.module.js';

const axisLimits = (x, y, z) => Object.freeze({
  x: Object.freeze([-x, x]),
  y: Object.freeze([-y, y]),
  z: Object.freeze([-z, z]),
});
const hingeLimits = (minX, maxX) => Object.freeze({
  x: Object.freeze([minX, maxX]),
  y: Object.freeze([0, 0]),
  z: Object.freeze([0, 0]),
});

export const BONE_LIMITS = Object.freeze({
  hips: axisLimits(20, 30, 20),
  spine: axisLimits(25, 20, 15),
  chest: axisLimits(30, 25, 20),
  upperChest: axisLimits(30, 25, 20),
  neck: axisLimits(35, 45, 30),
  head: axisLimits(35, 55, 35),
  leftShoulder: axisLimits(30, 25, 30),
  rightShoulder: axisLimits(30, 25, 30),
  leftUpperArm: axisLimits(100, 45, 70),
  rightUpperArm: axisLimits(100, 45, 70),
  leftLowerArm: hingeLimits(-110, 0),
  rightLowerArm: hingeLimits(-110, 0),
  leftHand: axisLimits(45, 35, 35),
  rightHand: axisLimits(45, 35, 35),
  leftUpperLeg: axisLimits(90, 45, 55),
  rightUpperLeg: axisLimits(90, 45, 55),
  leftLowerLeg: hingeLimits(0, 140),
  rightLowerLeg: hingeLimits(0, 140),
  leftFoot: axisLimits(40, 25, 25),
  rightFoot: axisLimits(40, 25, 25),
});

const DEG_TO_RAD = Math.PI / 180;
const wrapRadians = (angle) => THREE.MathUtils.euclideanModulo(
  angle + Math.PI,
  Math.PI * 2
) - Math.PI;

export function clampBone(boneName, rotation, overrideLimits = null) {
  if (!rotation?.isEuler && !rotation?.isQuaternion) {
    throw new TypeError('Bone rotation must be a THREE.Euler or THREE.Quaternion');
  }
  const limits = overrideLimits || BONE_LIMITS[boneName];
  if (!limits) return rotation.clone();

  const isQuaternion = rotation.isQuaternion;
  const euler = isQuaternion
    ? new THREE.Euler().setFromQuaternion(rotation, 'XYZ')
    : rotation.clone();

  for (const axis of ['x', 'y', 'z']) {
    const [minDegrees, maxDegrees] = limits[axis];
    euler[axis] = THREE.MathUtils.clamp(
      wrapRadians(euler[axis]),
      minDegrees * DEG_TO_RAD,
      maxDegrees * DEG_TO_RAD
    );
  }

  return isQuaternion
    ? new THREE.Quaternion().setFromEuler(euler).normalize()
    : euler;
}
