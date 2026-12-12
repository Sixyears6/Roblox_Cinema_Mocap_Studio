import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import {
  enforceOneDofHinge,
  guardFrontFacingArmDepth,
  distributeTorsoArticulation,
  enforceInnerThighClearance,
  applyR15AnatomyFixes,
} from '../frontend/solvers/r15_anatomy_fix.js';

function makeEmptyQuats() {
  const keys = [
    'lowerTorso', 'midTorso', 'upperTorso', 'neck', 'head',
    'leftClavicle', 'leftUpperArm', 'leftLowerArm', 'leftHand',
    'rightClavicle', 'rightUpperArm', 'rightLowerArm', 'rightHand',
    'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
    'rightUpperLeg', 'rightLowerLeg', 'rightFoot',
  ];
  const Q = {};
  for (const k of keys) Q[k] = new THREE.Quaternion();
  return Q;
}

test('Fix 1: Elbows and knees become strict 1-DOF X-hinges (Y=0, Z=0) on real goiloi failure frames', () => {
  // Real goiloi t=4.93s: lla = [0.351, -0.807, 2.67] (153deg sideways Z bend!)
  const qUA = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.3, 0.2, 0.4, 'XYZ'));
  const qLA_bad = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.351, -0.807, 2.67, 'XYZ'));
  const fixedElbow = enforceOneDofHinge(qUA, qLA_bad, false);
  const eElbow = new THREE.Euler().setFromQuaternion(fixedElbow.qLower, 'XYZ');
  assert.ok(eElbow.x <= 0 && eElbow.x >= -2.51, `Expected elbow X in [-2.51, 0], got ${eElbow.x}`);
  assert.ok(Math.abs(eElbow.y) < 1e-5, `Expected elbow Y=0, got ${eElbow.y}`);
  assert.ok(Math.abs(eElbow.z) < 1e-5, `Expected elbow Z=0, got ${eElbow.z}`);

  // Real goiloi t=15.33s: lll = [0.586, -1.081, -2.009] (-115deg sideways knee break!)
  const qUL = new THREE.Quaternion().setFromEuler(new THREE.Euler(-1.1, 0.1, 0.0, 'XYZ'));
  const qLL_bad = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.586, -1.081, -2.009, 'XYZ'));
  const fixedKnee = enforceOneDofHinge(qUL, qLL_bad, true);
  const eKnee = new THREE.Euler().setFromQuaternion(fixedKnee.qLower, 'XYZ');
  assert.ok(eKnee.x >= 0 && eKnee.x <= 2.49, `Expected knee X in [0, 2.49], got ${eKnee.x}`);
  assert.ok(Math.abs(eKnee.y) < 1e-5, `Expected knee Y=0, got ${eKnee.y}`);
  assert.ok(Math.abs(eKnee.z) < 1e-5, `Expected knee Z=0, got ${eKnee.z}`);
});

test('Fix 1: left and right elbows use side-matched upper-arm twist', () => {
  const qUA = new THREE.Quaternion();
  const makeElbow = (side) => {
    const qLA = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(side === 'L' ? 1.15 : 1.15, -0.35, 0.22, 'XYZ')
    );
    return enforceOneDofHinge(qUA, qLA, false, null, side);
  };

  const left = makeElbow('L');
  const right = makeElbow('R');
  assert.ok(Number.isFinite(left.phi) && Number.isFinite(right.phi));
  assert.ok(left.qLower.angleTo(right.qLower) < 1e-6,
    'Left/right distal hinge projection should keep the same strict 1-DOF lower-arm bend');
});

test('Fix 2: Front-facing arm -Z depth flip (t=5.60s) is corrected forward (+Z)', () => {
  const qUpperWorld = new THREE.Quaternion(); // Facing camera (+Z)
  // Real goiloi t=5.60s: lua = [2.291, 0.951, 0.194] -> swings behind back (-Z)
  const qUaBad = new THREE.Quaternion().setFromEuler(new THREE.Euler(2.291, 0.951, 0.194, 'XYZ'));
  const vBefore = new THREE.Vector3(0, -1, 0).applyQuaternion(qUaBad);
  assert.ok(vBefore.z < -0.5, `Precondition: bad arm points backward, got z=${vBefore.z}`);

  const lm2d = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.9 }));
  lm2d[11] = { x: 0.44, y: 0.35, visibility: 0.95 }; // left shoulder
  lm2d[13] = { x: 0.40, y: 0.28, visibility: 0.92 }; // left elbow raised
  lm2d[15] = { x: 0.42, y: 0.18, visibility: 0.90 }; // left wrist raised

  const qUaFixed = guardFrontFacingArmDepth(qUaBad, qUpperWorld, lm2d, 'L');
  const vAfter = new THREE.Vector3(0, -1, 0).applyQuaternion(qUaFixed);
  assert.ok(vAfter.z > 0.1, `Expected fixed raised arm to point forward (+Z), got z=${vAfter.z}`);
});

test('Fix 3: upperTorso receives real pitch and roll instead of staying locked at [0, yaw, 0]', () => {
  const Q = makeEmptyQuats();
  // Simulate rig_solver output where all lean is in lowerTorso and upperTorso is pure yaw
  Q.lowerTorso.setFromEuler(new THREE.Euler(0.45, 0.20, 0.30, 'XYZ'));
  Q.midTorso.setFromEuler(new THREE.Euler(0, 0.10, 0, 'XYZ'));
  Q.upperTorso.setFromEuler(new THREE.Euler(0, 0.10, 0, 'XYZ'));
  const worldBefore = Q.lowerTorso.clone().multiply(Q.midTorso).multiply(Q.upperTorso);

  distributeTorsoArticulation(Q, null);
  const worldAfter = Q.lowerTorso.clone().multiply(Q.midTorso).multiply(Q.upperTorso);
  const eUpper = new THREE.Euler().setFromQuaternion(Q.upperTorso, 'XYZ');

  assert.ok(worldBefore.angleTo(worldAfter) < 1e-4, 'World chest orientation must be preserved');
  assert.ok(Math.abs(eUpper.x) > 0.08, `Expected upperTorso pitch > 0.08 rad, got ${eUpper.x}`);
  assert.ok(Math.abs(eUpper.z) > 0.05, `Expected upperTorso roll > 0.05 rad, got ${eUpper.z}`);
});

test('Fix 4: Inner-thigh clearance separates crossing blocky MrXen0 thighs and locks 4 distal joints', () => {
  const Q = makeEmptyQuats();
  // Both thighs adducted strongly inward toward midline
  Q.leftUpperLeg.setFromEuler(new THREE.Euler(-0.3, 0, -0.45, 'XYZ'));
  Q.rightUpperLeg.setFromEuler(new THREE.Euler(-0.3, 0, 0.45, 'XYZ'));
  Q.leftHand.setFromEuler(new THREE.Euler(0.5, 0.5, 0.5, 'XYZ'));
  Q.rightFoot.setFromEuler(new THREE.Euler(0.5, 0.5, 0.5, 'XYZ'));

  const bl = rigConfig.boneLengths;
  const kneeSep = () => {
    const dL = new THREE.Vector3(0, -bl.UPPER_LEG_LEN, 0).applyQuaternion(Q.leftUpperLeg);
    const dR = new THREE.Vector3(0, -bl.UPPER_LEG_LEN, 0).applyQuaternion(Q.rightUpperLeg);
    return (Math.abs(bl.hipOffset[0]) + dL.x) - (-Math.abs(bl.hipOffset[0]) + dR.x);
  };
  const sep0 = kneeSep();
  const qL0 = Q.leftUpperLeg.clone();
  const qR0 = Q.rightUpperLeg.clone();

  // Hotfix D: mỗi lượt tách đùi xoay tối đa 0.25 rad (trước đây tới 0.48 rad trong một lần, kèm xoắn đùi),
  // nên khoảng cách đạt ngưỡng cũ 0.31m sau 2 frame giữ nguyên tư thế, không phải ngay frame đầu.
  applyR15AnatomyFixes(Q, null, rigConfig);
  const sep1 = kneeSep();
  assert.ok(sep1 > sep0 + 0.05, `first frame must separate knees: ${sep0.toFixed(3)} -> ${sep1.toFixed(3)}`);
  assert.ok(qL0.angleTo(Q.leftUpperLeg) <= 0.25 + 1e-9 && qR0.angleTo(Q.rightUpperLeg) <= 0.25 + 1e-9, 'per-frame thigh correction must be <= 0.25 rad');

  applyR15AnatomyFixes(Q, null, rigConfig);
  const sep = kneeSep();
  assert.ok(sep >= 0.31, `Expected inner-thigh knee separation >= 0.31m after 2 frames, got ${sep.toFixed(3)}m`);

  for (const k of ['leftHand', 'rightHand', 'leftFoot', 'rightFoot']) {
    assert.ok(Q[k].angleTo(new THREE.Quaternion()) < 1e-6, `${k} must stay locked to identity`);
  }
});
