import * as THREE from '../../vendor/three/build/three.module.js';

const DOWN = new THREE.Vector3(0, -1, 0);
const FWD = new THREE.Vector3(0, 0, 1);
const RIGHT = new THREE.Vector3(1, 0, 0);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function isLandmarkInFrame(lm2d, idx, margin = 0.05) {
  const p = lm2d?.[idx];
  if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
  return p.x > -margin && p.x < 1 + margin && p.y > -margin && p.y < 1 + margin;
}

function projectPerp(vec, unitAxis) {
  return vec.clone().addScaledVector(unitAxis, -vec.dot(unitAxis));
}

export function solveBlockyArmBasis(shPos, elPos, wrPos, parentWorldQuat, prevBendDirLocal = null, opts = {}) {
  const depthScale = Number.isFinite(opts.depthScale) ? opts.depthScale : 0.65;
  const vU_world = new THREE.Vector3(
    elPos.x - shPos.x,
    elPos.y - shPos.y,
    (elPos.z - shPos.z) * depthScale
  );
  if (vU_world.lengthSq() < 1e-6) return null;

  const vF_world = new THREE.Vector3(
    wrPos.x - elPos.x,
    wrPos.y - elPos.y,
    (wrPos.z - elPos.z) * depthScale
  );

  const invParent = parentWorldQuat ? parentWorldQuat.clone().invert() : new THREE.Quaternion();
  const u = vU_world.normalize().applyQuaternion(invParent).normalize();
  const hasLower = opts.hasLower !== false && vF_world.lengthSq() >= 1e-6;
  const f = hasLower ? vF_world.normalize().applyQuaternion(invParent).normalize() : u.clone();

  const bendVec = f.clone().addScaledVector(u, -f.dot(u));
  const bendLen = bendVec.length();
  const bentness = smoothstep(0.15, 0.50, bendLen);

  let fallbackZ = projectPerp(prevBendDirLocal || FWD, u);
  if (fallbackZ.lengthSq() < 1e-8) {
    fallbackZ = projectPerp(FWD, u);
    if (fallbackZ.lengthSq() < 1e-8) fallbackZ = projectPerp(RIGHT, u);
  }
  fallbackZ.normalize();

  let zAxis;
  if (hasLower && bendLen > 1e-4) {
    bendVec.divideScalar(bendLen);
    if (bentness >= 0.99) {
      zAxis = bendVec;
    } else {
      const mixed = fallbackZ.clone().multiplyScalar(1 - bentness).addScaledVector(bendVec, bentness);
      zAxis = mixed.length() < 0.05 ? fallbackZ : mixed.normalize();
    }
  } else {
    zAxis = fallbackZ;
  }

  const _y = u.clone().negate();
  let _x = new THREE.Vector3().crossVectors(_y, zAxis);
  if (_x.lengthSq() < 1e-8) _x = new THREE.Vector3().crossVectors(_y, RIGHT);
  _x.normalize();
  const _z = new THREE.Vector3().crossVectors(_x, _y).normalize();

  const qUpper = new THREE.Quaternion()
    .setFromRotationMatrix(new THREE.Matrix4().makeBasis(_x, _y, _z))
    .normalize();

  let qLower = new THREE.Quaternion();
  if (hasLower) {
    const b = f.clone().applyQuaternion(qUpper.clone().invert()).normalize();
    if (b.z < -0.18) {
      b.z = -0.18;
      b.normalize();
    }
    const maxAngle = (150 * Math.PI) / 180;
    const angle = Math.acos(clamp(DOWN.dot(b), -1, 1));
    if (angle > maxAngle) {
      const axis = new THREE.Vector3().crossVectors(DOWN, b);
      if (axis.lengthSq() > 1e-8) {
        b.copy(DOWN).applyAxisAngle(axis.normalize(), maxAngle).normalize();
      }
    }
    qLower = new THREE.Quaternion().setFromUnitVectors(DOWN, b).normalize();
  }

  const bendDirLocal = _z.clone();
  return { qUpper, qLower, poleLocal: bendDirLocal.clone(), bendDirLocal };
}
