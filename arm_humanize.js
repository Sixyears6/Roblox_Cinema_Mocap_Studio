import * as THREE from './vendor/three/build/three.module.js';
import rigConfig from './rig_config.json' with { type: 'json' };
import { aimWithPole, clampSwingTwist, sanitizeQuat } from './rig_solver.js';
import { smoothstep } from './motion_filters.js';

const DOWN = new THREE.Vector3(0, -1, 0);
const FWD = new THREE.Vector3(0, 0, 1);

const BL = rigConfig.boneLengths;
const TE = rigConfig.torsoEllipsoid;
const UPPER_LEN = BL.UPPER_ARM_LEN;
const LOWER_LEN = BL.LOWER_ARM_LEN;
const RX = TE.rx;
const RY = TE.ry;
const RZ = TE.rz;
const CHEST_Y = TE.chestY;
const SOFT_MARGIN = TE.softMargin ?? 0.05;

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
    const short = rigConfig.COMPACT_KEY_MAP[key];
    if (short) {
      frameObj.q[short] = [
        Number(nq.x.toFixed(5)),
        Number(nq.y.toFixed(5)),
        Number(nq.z.toFixed(5)),
        Number(nq.w.toFixed(5)),
      ];
      frameObj[short] = arr;
    }
  }
}

function armChain(actor, side) {
  const sign = side === 'left' ? 1 : -1;
  const qClav = qOf(actor, side === 'left' ? 'leftClavicle' : 'rightClavicle');
  const qUa = qOf(actor, side === 'left' ? 'leftUpperArm' : 'rightUpperArm');
  const qLa = qOf(actor, side === 'left' ? 'leftLowerArm' : 'rightLowerArm');
  const clavPos = new THREE.Vector3(sign * BL.clavicleOffset[0], BL.clavicleOffset[1], BL.clavicleOffset[2]);
  const armRest = new THREE.Vector3(sign * BL.upperArmRestOffset[0], BL.upperArmRestOffset[1], BL.upperArmRestOffset[2]);
  const shoulder = clavPos.clone().add(armRest.applyQuaternion(qClav));
  const qUaW = qClav.clone().multiply(qUa);
  const elbow = shoulder.clone().add(new THREE.Vector3(0, -UPPER_LEN, 0).applyQuaternion(qUaW));
  const qLaW = qUaW.clone().multiply(qLa);
  const wrist = elbow.clone().add(new THREE.Vector3(0, -LOWER_LEN, 0).applyQuaternion(qLaW));
  return { sign, qClav, qUa, qLa, shoulder, elbow, wrist };
}

/**
 * Normalized distance to the torso ellipsoid surface.
 * Values < 1.0 indicate penetration inside the torso volume.
 */
function torsoEllipsoidDist(p) {
  if (p.y < -0.32 || p.y > 0.50) return 2.0;
  const y = p.y - CHEST_Y;
  return Math.sqrt((p.x * p.x) / (RX * RX) + (y * y) / (RY * RY) + (p.z * p.z) / (RZ * RZ));
}

function torsoEllipsoidNormal(p, sign) {
  const y = p.y - CHEST_Y;
  const nx = p.x / (RX * RX);
  const ny = y / (RY * RY);
  const nz = p.z / (RZ * RZ);
  const n = new THREE.Vector3(nx, ny * 0.35, nz);
  if (n.lengthSq() < 1e-8) {
    return new THREE.Vector3(sign * 0.7, 0.0, 0.7).normalize();
  }
  return n.normalize();
}

function measurePenetration(a, b) {
  let minDist = 2.0;
  let deepestPt = null;
  for (let i = 1; i <= 5; i++) {
    const pt = a.clone().lerp(b, i / 6);
    const d = torsoEllipsoidDist(pt);
    if (d < minDist) {
      minDist = d;
      deepestPt = pt;
    }
  }
  return { minDist, deepestPt };
}

/**
 * Soft distance-weighted ellipsoid push-out for a point penetrating the torso.
 */
function softPushPointOut(pt, shoulder, sign) {
  const out = pt.clone();
  const maxReach = UPPER_LEN + LOWER_LEN - 0.015;
  const d = torsoEllipsoidDist(out);
  if (d >= 1.0) return { point: out, weight: 0.0 };

  const pen = 1.0 - d;
  const weight = smoothstep(pen / 0.35);
  const normal = torsoEllipsoidNormal(out, sign);
  const pushDist = (pen * Math.max(RX, RZ) + SOFT_MARGIN) * (0.4 + 0.6 * weight);
  out.addScaledVector(normal, pushDist);

  // Ensure segment clearance with a gentle secondary push if still inside
  if (torsoEllipsoidDist(out) < 1.0) {
    const n2 = torsoEllipsoidNormal(out, sign);
    out.addScaledVector(n2, (1.0 - torsoEllipsoidDist(out)) * Math.max(RX, RZ) + 0.02);
  }

  const reach = out.clone().sub(shoulder);
  if (reach.length() > maxReach) {
    out.copy(shoulder).add(reach.normalize().multiplyScalar(maxReach));
  }
  return { point: out, weight };
}

function solveSoftArmToWrist(chain, targetWrist, poleHint, side) {
  const v = targetWrist.clone().sub(chain.shoulder);
  const maxD = UPPER_LEN + LOWER_LEN - 0.015;
  const minD = Math.abs(UPPER_LEN - LOWER_LEN) + 0.025;
  if (v.lengthSq() < 1e-8) v.set(chain.sign * 0.05, -0.25, 0.12);
  const dist = Math.min(maxD, Math.max(minD, v.length()));
  const n = v.clone().normalize();
  const pole = poleHint.clone();
  pole.addScaledVector(n, -pole.dot(n));
  if (pole.lengthSq() < 1e-8) pole.set(chain.sign * 0.2, 0, 1);
  pole.normalize();

  const cosA = Math.max(-1, Math.min(1, (UPPER_LEN * UPPER_LEN + dist * dist - LOWER_LEN * LOWER_LEN) / (2 * UPPER_LEN * dist)));
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  const elbow = chain.shoulder.clone().addScaledVector(n, cosA * UPPER_LEN).addScaledVector(pole, sinA * UPPER_LEN);
  const wristUse = chain.shoulder.clone().addScaledVector(n, dist);

  const invClav = chain.qClav.clone().invert();
  const uaKey = side === 'left' ? 'leftUpperArm' : 'rightUpperArm';
  const laKey = side === 'left' ? 'leftLowerArm' : 'rightLowerArm';
  const uaLim = rigConfig.anatomicalLimits[uaKey];
  const laLim = rigConfig.anatomicalLimits[laKey];

  let qUpper = aimWithPole(
    DOWN,
    elbow.clone().sub(chain.shoulder).normalize().applyQuaternion(invClav),
    FWD,
    pole.clone().applyQuaternion(invClav)
  );
  qUpper = clampSwingTwist(qUpper, uaLim.axis, uaLim.maxSwingRad, uaLim.minTwistRad, uaLim.maxTwistRad);

  const qUaW = chain.qClav.clone().multiply(qUpper);
  const forearmL = wristUse.clone().sub(elbow).normalize().applyQuaternion(qUaW.clone().invert());
  let qLower = aimWithPole(DOWN, forearmL, FWD, FWD);
  qLower = clampSwingTwist(qLower, laLim.axis, laLim.maxSwingRad, laLim.minTwistRad, laLim.maxTwistRad);
  return { qUpper, qLower };
}

/**
 * Soft distance-weighted ellipsoid torso anti-clipping ONLY.
 * - Bypassed completely when pose source is SMPL (no hard arm forcing).
 * - Never locks elbow angles when arms are already clear of the torso.
 */
export function humanizeActorArms(actor, frameObj = null, prev = null, opts = {}) {
  const report = { left: null, right: null, changed: false };
  if (!actor?.quats) return report;

  if (actor.poseSource === 'smpl' || opts?.source === 'smpl') {
    report.left = 'smpl_bypass';
    report.right = 'smpl_bypass';
    return report;
  }

  for (const side of ['left', 'right']) {
    const chain = armChain(actor, side);
    const ua = side === 'left' ? 'leftUpperArm' : 'rightUpperArm';
    const la = side === 'left' ? 'leftLowerArm' : 'rightLowerArm';
    const ha = side === 'left' ? 'leftHand' : 'rightHand';
    const handLim = rigConfig.anatomicalLimits[ha];

    const penUpper = measurePenetration(chain.shoulder, chain.elbow);
    const penLower = measurePenetration(chain.elbow, chain.wrist);
    const minDist = Math.min(penUpper.minDist, penLower.minDist);

    if (minDist >= 1.0) {
      report[side] = 'ok';
      continue;
    }

    const deepestPt = penUpper.minDist <= penLower.minDist
      ? (penUpper.deepestPt || chain.elbow)
      : (penLower.deepestPt || chain.elbow);
    const penWeight = smoothstep((1.0 - minDist) / 0.35);

    // Push wrist out if wrist itself penetrates, AND nudge wrist forward/outward if
    // the shoulder->wrist chord cuts through the torso (e.g. cross-body reach).
    const pushed = softPushPointOut(chain.wrist, chain.shoulder, chain.sign);
    const targetWrist = pushed.point.clone();
    const chordPen = measurePenetration(chain.shoulder, targetWrist);
    if (chordPen.minDist < 1.0 && chordPen.deepestPt) {
      const cPen = 1.0 - chordPen.minDist;
      const pushDir = torsoEllipsoidNormal(chordPen.deepestPt, chain.sign);
      // Prefer pushing forward (+Z) when arm crosses directly through torso midline
      if (Math.abs(pushDir.z) < 0.45) {
        pushDir.z = (chordPen.deepestPt.z >= 0 ? 1 : -1) * 0.75;
        pushDir.normalize();
      }
      const extraPush = (cPen * Math.max(RX, RZ) + SOFT_MARGIN) * (0.5 + 0.5 * penWeight);
      targetWrist.addScaledVector(pushDir, extraPush);
      const maxReach = UPPER_LEN + LOWER_LEN - 0.015;
      const reach = targetWrist.clone().sub(chain.shoulder);
      if (reach.length() > maxReach) {
        targetWrist.copy(chain.shoulder).add(reach.normalize().multiplyScalar(maxReach));
      }
    }

    // Guide elbow pole outward along ellipsoid normal at the deepest penetration point
    // so the elbow clears the torso instead of folding back inside it.
    const chord = targetWrist.clone().sub(chain.shoulder);
    const chordN = chord.lengthSq() > 1e-8 ? chord.normalize() : new THREE.Vector3(0, -1, 0);
    const outNorm = torsoEllipsoidNormal(deepestPt, chain.sign);
    if (Math.abs(outNorm.z) < 0.35 && Math.abs(deepestPt.x) < RX * 0.75) {
      outNorm.z = (deepestPt.z >= 0 ? 1 : -1) * 0.65;
      outNorm.normalize();
    }
    const curPole = chain.elbow.clone().sub(chain.shoulder);
    curPole.addScaledVector(chordN, -curPole.dot(chordN));
    const outPole = outNorm.clone().addScaledVector(chordN, -outNorm.dot(chordN));
    let pole;
    if (outPole.lengthSq() > 1e-6) {
      outPole.normalize();
      if (curPole.lengthSq() > 1e-6) {
        curPole.normalize();
        // Blend smoothly from natural elbow plane toward outward surface normal by penetration weight
        pole = curPole.lerp(outPole, Math.max(0.55, penWeight)).normalize();
      } else {
        pole = outPole;
      }
    } else if (curPole.lengthSq() > 1e-6) {
      pole = curPole.normalize();
    } else {
      pole = new THREE.Vector3(chain.sign * 0.5, 0, 0.866);
    }

    const solved = solveSoftArmToWrist(chain, targetWrist, pole, side);
    // Soft distance-weighted blend between original pose and cleared pose
    const blendW = Math.max(pushed.weight, penWeight);
    const qUpperOut = chain.qUa.clone().slerp(solved.qUpper, blendW).normalize();
    const qLowerOut = chain.qLa.clone().slerp(solved.qLower, blendW).normalize();

    writeJoint(actor, frameObj, ua, qUpperOut);
    writeJoint(actor, frameObj, la, qLowerOut);

    // Gentle anatomical safety clamp on hand only when arm was adjusted
    const qHand = clampSwingTwist(qOf(actor, ha), handLim.axis, handLim.maxSwingRad, handLim.minTwistRad, handLim.maxTwistRad);
    writeJoint(actor, frameObj, ha, qHand);

    report[side] = 'soft_push';
    report.changed = true;
    report[`${side}Hand`] = qHand.clone();
  }
  return report;
}
