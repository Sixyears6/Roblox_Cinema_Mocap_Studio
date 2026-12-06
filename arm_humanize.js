import * as THREE from './vendor/three/build/three.module.js';
import { aimWithPole, clampSwingTwist, sanitizeQuat } from './rig_solver.js';

const DOWN = new THREE.Vector3(0, -1, 0);
const FWD = new THREE.Vector3(0, 0, 1);
const UPPER_LEN = 0.41;
const LOWER_LEN = 0.32;
const RX = 0.19;
const RY = 0.34;
const RZ = 0.12;
const CHEST_Y = 0.06;

function qOf(actor, key) {
  const q = actor.quats?.[key];
  return q ? sanitizeQuat(q) : new THREE.Quaternion();
}

function writeJoint(actor, frameObj, key, q) {
  const nq = sanitizeQuat(q);
  const e = new THREE.Euler().setFromQuaternion(nq, 'XYZ');
  const arr = [Number(e.x.toFixed(4)), Number(e.y.toFixed(4)), Number(e.z.toFixed(4))];
  if (!actor.pose) actor.pose = {};
  actor.pose[key] = arr;
  if (!actor.quats) actor.quats = {};
  if (actor.quats[key]) actor.quats[key].copy(nq);
  else actor.quats[key] = nq.clone();
  if (actor.id === 0 && frameObj?.pose) frameObj.pose[key] = [...arr];
  if (actor.id === 0 && frameObj?.q) {
    const short = {
      leftUpperArm: 'lua', leftLowerArm: 'lla', leftHand: 'lh',
      rightUpperArm: 'rua', rightLowerArm: 'rla', rightHand: 'rh',
    }[key];
    if (short) {
      frameObj.q[short] = [Number(nq.x.toFixed(5)), Number(nq.y.toFixed(5)), Number(nq.z.toFixed(5)), Number(nq.w.toFixed(5))];
      frameObj[short] = arr;
    }
  }
}

function armChain(actor, side) {
  const sign = side === 'left' ? 1 : -1;
  const qClav = qOf(actor, side === 'left' ? 'leftClavicle' : 'rightClavicle');
  const qUa = qOf(actor, side === 'left' ? 'leftUpperArm' : 'rightUpperArm');
  const qLa = qOf(actor, side === 'left' ? 'leftLowerArm' : 'rightLowerArm');
  const clavPos = new THREE.Vector3(sign * 0.18, 0.30, 0);
  const shoulder = clavPos.clone().add(new THREE.Vector3(sign * 0.23, -0.08, 0).applyQuaternion(qClav));
  const qUaW = qClav.clone().multiply(qUa);
  const elbow = shoulder.clone().add(new THREE.Vector3(0, -UPPER_LEN, 0).applyQuaternion(qUaW));
  const qLaW = qUaW.clone().multiply(qLa);
  const wrist = elbow.clone().add(new THREE.Vector3(0, -LOWER_LEN, 0).applyQuaternion(qLaW));
  return { sign, qClav, qUa, qLa, shoulder, elbow, wrist };
}

function inTorso(p) {
  const y = p.y - CHEST_Y;
  if (p.y < -0.30 || p.y > 0.48) return false;
  const e = (p.x * p.x) / (RX * RX) + (y * y) / (RY * RY) + (p.z * p.z) / (RZ * RZ);
  return e < 0.92;
}

function segmentHitsTorso(a, b) {
  for (let i = 1; i <= 5; i++) {
    if (inTorso(a.clone().lerp(b, i / 6))) return true;
  }
  return false;
}

function forearmLocalZ(qUaW, elbow, wrist) {
  const dir = wrist.clone().sub(elbow);
  if (dir.lengthSq() < 1e-8) return 0;
  return dir.normalize().applyQuaternion(qUaW.clone().invert()).z;
}

function clearWrist(shoulder, wrist, sign) {
  const out = wrist.clone();
  const maxReach = UPPER_LEN + LOWER_LEN - 0.02;
  for (let guard = 0; guard < 12 && segmentHitsTorso(shoulder, out); guard++) {
    if (out.z >= -0.03) out.z += 0.04;
    else out.z -= 0.04;
    if (Math.sign(out.x) !== sign && Math.abs(out.x) < 0.08) out.x += sign * 0.025;
    const reach = out.clone().sub(shoulder);
    if (reach.length() > maxReach) out.copy(shoulder).add(reach.normalize().multiplyScalar(maxReach));
  }
  return out;
}

function solveToWrist(chain, wrist, poleHint) {
  const v = wrist.clone().sub(chain.shoulder);
  let dist = v.length();
  const maxD = UPPER_LEN + LOWER_LEN - 0.015;
  const minD = Math.abs(UPPER_LEN - LOWER_LEN) + 0.025;
  if (dist < 1e-5) v.set(chain.sign * 0.05, -0.25, 0.12);
  dist = Math.min(maxD, Math.max(minD, v.length() || 0.2));
  const n = v.clone().normalize();
  const pole = poleHint.clone();
  pole.addScaledVector(n, -pole.dot(n));
  if (pole.lengthSq() < 1e-8) pole.set(0, 0, 1);
  pole.normalize();
  const cosA = Math.max(-1, Math.min(1, (UPPER_LEN * UPPER_LEN + dist * dist - LOWER_LEN * LOWER_LEN) / (2 * UPPER_LEN * dist)));
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  const elbow = chain.shoulder.clone().addScaledVector(n, cosA * UPPER_LEN).addScaledVector(pole, sinA * UPPER_LEN);
  const wristUse = chain.shoulder.clone().addScaledVector(n, dist);
  const invClav = chain.qClav.clone().invert();
  let qUpper = aimWithPole(DOWN, elbow.clone().sub(chain.shoulder).normalize().applyQuaternion(invClav), FWD, pole.clone().applyQuaternion(invClav));
  qUpper = clampSwingTwist(qUpper, DOWN, Math.PI * 0.98, -1.55, 1.55);
  const qUaW = chain.qClav.clone().multiply(qUpper);
  let forearmL = wristUse.clone().sub(elbow).normalize().applyQuaternion(qUaW.clone().invert());
  if (forearmL.z < 0.02) {
    forearmL.z = 0.08;
    forearmL.normalize();
  }
  let qLower = aimWithPole(DOWN, forearmL, FWD, FWD);
  qLower = clampSwingTwist(qLower, DOWN, 2.5, -1.2, 1.2);
  return { qUpper, qLower, elbow, wrist: wristUse };
}

function handNeedsClamp(qHand) {
  const clamped = clampSwingTwist(qHand, DOWN, 1.35, -0.9, 0.9);
  return Math.abs(qHand.dot(clamped)) < 0.98;
}

/**
 * Only rewrites a side when the arm cuts the chest, the elbow folds backward,
 * or the wrist is past a human range. Dance poses that are already outside the body stay.
 */
export function humanizeActorArms(actor, frameObj = null, prev = null) {
  const report = { left: null, right: null, changed: false };
  if (!actor?.quats) return report;
  for (const side of ['left', 'right']) {
    const chain = armChain(actor, side);
    const ua = side === 'left' ? 'leftUpperArm' : 'rightUpperArm';
    const la = side === 'left' ? 'leftLowerArm' : 'rightLowerArm';
    const ha = side === 'left' ? 'leftHand' : 'rightHand';
    const qUaW = chain.qClav.clone().multiply(chain.qUa);
    const hits = segmentHitsTorso(chain.shoulder, chain.elbow) || segmentHitsTorso(chain.elbow, chain.wrist);
    const back = forearmLocalZ(qUaW, chain.elbow, chain.wrist) < -0.12;
    const handBad = handNeedsClamp(qOf(actor, ha));
    if (!hits && !back && !handBad) {
      report[side] = 'ok';
      continue;
    }
    if (hits) {
      const wrist = clearWrist(chain.shoulder, chain.wrist, chain.sign);
      const chord = wrist.clone().sub(chain.shoulder).normalize();
      let pole = chain.elbow.clone().sub(chain.shoulder);
      pole.addScaledVector(chord, -pole.dot(chord));
      if (pole.lengthSq() < 1e-6) pole = new THREE.Vector3(chain.sign * 0.15, -0.05, 1);
      let solved = solveToWrist(chain, wrist, pole);
      if (segmentHitsTorso(chain.shoulder, solved.elbow) || segmentHitsTorso(solved.elbow, solved.wrist)) {
        solved = solveToWrist(chain, wrist, new THREE.Vector3(chain.sign * 0.25, -0.05, wrist.z >= 0 ? 1 : -0.4));
      }
      writeJoint(actor, frameObj, ua, solved.qUpper);
      writeJoint(actor, frameObj, la, solved.qLower);
      report[side] = 'clip';
    } else if (back) {
      const wrist = chain.wrist.clone();
      const chord = wrist.clone().sub(chain.shoulder);
      const n = chord.lengthSq() > 1e-8 ? chord.normalize() : new THREE.Vector3(0, -1, 0);
      const pole = new THREE.Vector3(0, 0, 1).addScaledVector(n, -n.z);
      if (pole.lengthSq() < 1e-6) pole.set(chain.sign, 0, 0.2);
      const solved = solveToWrist(chain, wrist, pole);
      writeJoint(actor, frameObj, ua, solved.qUpper);
      writeJoint(actor, frameObj, la, solved.qLower);
      report[side] = 'elbow';
    }
    if (handBad || hits || back) {
      let qHand = clampSwingTwist(qOf(actor, ha), DOWN, 1.35, -0.9, 0.9);
      const prevHand = prev?.[side]?.hand;
      if (prevHand && Math.abs(qHand.dot(prevHand)) < 0.2) qHand = prevHand.clone().slerp(qHand, 0.4);
      writeJoint(actor, frameObj, ha, qHand);
      if (!report[side] || report[side] === 'ok') report[side] = 'wrist';
      report.changed = true;
      report[`${side}Hand`] = qHand.clone();
    }
  }
  return report;
}
