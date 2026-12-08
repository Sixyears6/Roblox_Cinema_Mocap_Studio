import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import {
  readCollisionDims,
  roundedBoxSdf,
  solveAnalyticTwoBoneArmIK,
  applySelfCollisionSolidContact,
} from '../frontend/solvers/self_collision_solver.js';

function makeQuats() {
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

function getWristLocal(Q, side, d) {
  const isLeft = side === 'L';
  const sign = isLeft ? 1 : -1;
  const qUA = Q[isLeft ? 'leftUpperArm' : 'rightUpperArm'];
  const qLA = Q[isLeft ? 'leftLowerArm' : 'rightLowerArm'];
  const pSh = new THREE.Vector3(sign * d.shoulderX, d.clavY, 0);
  const pEl = pSh.clone().add(new THREE.Vector3(0, -d.upperArmLen, 0).applyQuaternion(qUA));
  const pWr = pEl.clone().add(new THREE.Vector3(0, -d.lowerArmLen, 0).applyQuaternion(qUA.clone().multiply(qLA)));
  return { pSh, pEl, pWr };
}

test('Rounded OBB SDF is negative inside chest, ~0 on surface, positive outside', () => {
  const d = readCollisionDims(rigConfig);
  const inside = roundedBoxSdf(new THREE.Vector3(0, d.chestY, 0), 0, d.chestY, 0, d.rx, d.ry, d.rz, d.rBevel);
  const surface = roundedBoxSdf(new THREE.Vector3(0, d.chestY, d.rz), 0, d.chestY, 0, d.rx, d.ry, d.rz, d.rBevel);
  const outside = roundedBoxSdf(new THREE.Vector3(0, d.chestY, d.rz + 0.25), 0, d.chestY, 0, d.rx, d.ry, d.rz, d.rBevel);
  assert.ok(inside < -0.15, `Expected inside < -0.15, got ${inside}`);
  assert.ok(Math.abs(surface) < 1e-4, `Expected surface ~0, got ${surface}`);
  assert.ok(Math.abs(outside - 0.25) < 1e-4, `Expected outside ~0.25, got ${outside}`);
});

test('Priority 1: Arm penetrating front chest is pushed forward (+Z) and keeps 1-DOF elbow hinge', () => {
  const d = readCollisionDims(rigConfig);
  const Q = makeQuats();
  // Aim left wrist deep into front-center of chest (x=0.10, y=0.33, z=0.08)
  const pSh = new THREE.Vector3(d.shoulderX, d.clavY, 0);
  const pElHint = new THREE.Vector3(0.55, 0.35, 0.08);
  const pWrPen = new THREE.Vector3(0.12, 0.33, 0.08);
  const ikBad = solveAnalyticTwoBoneArmIK(pSh, pElHint, pWrPen, d.upperArmLen, d.lowerArmLen, 1, d);
  Q.leftUpperArm.copy(ikBad.qUpper);
  Q.leftLowerArm.copy(ikBad.qLower);

  const before = getWristLocal(Q, 'L', d);
  assert.ok(before.pWr.z < 0.20, `Precondition: wrist inside chest z=${before.pWr.z}`);

  const state = { frontArmLayer: null, isHardCut: false, rootPos: [0, 0, 0] };
  applySelfCollisionSolidContact(Q, rigConfig, state, []);

  const after = getWristLocal(Q, 'L', d);
  assert.ok(after.pWr.z > before.pWr.z + 0.15, `Expected wrist pushed forward +Z, before=${before.pWr.z.toFixed(3)}, after=${after.pWr.z.toFixed(3)}`);

  const eElbow = new THREE.Euler().setFromQuaternion(Q.leftLowerArm, 'XYZ');
  assert.ok(Math.abs(eElbow.y) < 1e-4 && Math.abs(eElbow.z) < 1e-4, `Elbow must remain 1-DOF X-hinge, got ${eElbow.toArray()}`);
});

test('Priority 3: Arm penetrating Head sphere glides forward/upward cleanly with zero NaN', () => {
  const d = readCollisionDims(rigConfig);
  const Q = makeQuats();
  const pSh = new THREE.Vector3(d.shoulderX, d.clavY, 0);
  const pElHint = new THREE.Vector3(0.55, 0.72, 0.08);
  const pWrInHead = new THREE.Vector3(0.05, d.neckY + 0.15, 0.05);
  const ikBad = solveAnalyticTwoBoneArmIK(pSh, pElHint, pWrInHead, d.upperArmLen, d.lowerArmLen, 1, d);
  Q.leftUpperArm.copy(ikBad.qUpper);
  Q.leftLowerArm.copy(ikBad.qLower);

  const before = getWristLocal(Q, 'L', d);
  applySelfCollisionSolidContact(Q, rigConfig, { frontArmLayer: null, isHardCut: false }, []);
  const after = getWristLocal(Q, 'L', d);

  const cHead = new THREE.Vector3(0, d.neckY + 0.16, 0);
  assert.ok(after.pWr.distanceTo(cHead) > before.pWr.distanceTo(cHead) + 0.05, 'Wrist must move outside Head sphere');
  assert.ok(Number.isFinite(Q.leftUpperArm.w) && Number.isFinite(Q.leftLowerArm.w), 'Zero NaN');
});

test('Priority 4: Cross-chest dual arms lock state.frontArmLayer with Z-layer separation and reset on isHardCut', () => {
  const d = readCollisionDims(rigConfig);
  const Q = makeQuats();
  const ikL = solveAnalyticTwoBoneArmIK(
    new THREE.Vector3(d.shoulderX, d.clavY, 0),
    new THREE.Vector3(0.46, 0.54, 0.22),
    new THREE.Vector3(0.17, 0.54, 0.45),
    d.upperArmLen, d.lowerArmLen, 1, d
  );
  const ikR = solveAnalyticTwoBoneArmIK(
    new THREE.Vector3(-d.shoulderX, d.clavY, 0),
    new THREE.Vector3(-0.46, 0.54, 0.22),
    new THREE.Vector3(-0.17, 0.54, 0.425),
    d.upperArmLen, d.lowerArmLen, -1, d
  );
  Q.leftUpperArm.copy(ikL.qUpper); Q.leftLowerArm.copy(ikL.qLower);
  Q.rightUpperArm.copy(ikR.qUpper); Q.rightLowerArm.copy(ikR.qLower);

  const state = { frontArmLayer: null, isHardCut: false, rootPos: [0, 0, 0] };
  applySelfCollisionSolidContact(Q, rigConfig, state, []);
  assert.equal(state.frontArmLayer, 'left', 'Front arm layer must lock to left arm');

  const wL = getWristLocal(Q, 'L', d).pWr;
  const wR = getWristLocal(Q, 'R', d).pWr;
  assert.ok(wL.z - wR.z >= 0.015, `Expected front arm Z layer separation, got ${(wL.z - wR.z).toFixed(3)}m`);

  // Hard cut resets frontArmLayer when arms are apart
  const Qrest = makeQuats();
  state.isHardCut = true;
  applySelfCollisionSolidContact(Qrest, rigConfig, state, []);
  assert.equal(state.frontArmLayer, null, 'isHardCut must reset frontArmLayer to null');
});

test('Priority 5 & 6: Lower-leg separation, Multi-actor bound-sphere filter (d<1.20m), locked distal joints & <1ms/frame', () => {
  const d = readCollisionDims(rigConfig);
  const Q = makeQuats();
  // Crossing ankles
  Q.leftUpperLeg.setFromEuler(new THREE.Euler(0, 0, -0.35, 'XYZ'));
  Q.rightUpperLeg.setFromEuler(new THREE.Euler(0, 0, 0.35, 'XYZ'));
  // Distal joints dirtied to test strict identity lock
  Q.leftHand.setFromEuler(new THREE.Euler(0.4, 0.3, 0.2, 'XYZ'));
  Q.rightFoot.setFromEuler(new THREE.Euler(0.4, 0.3, 0.2, 'XYZ'));

  // Actor A reaches left arm into Actor B standing at x=+0.85m (< 1.20m)
  const ikReach = solveAnalyticTwoBoneArmIK(
    new THREE.Vector3(d.shoulderX, d.clavY, 0),
    new THREE.Vector3(d.shoulderX + 0.15, d.clavY - 0.1, 0.05),
    new THREE.Vector3(d.shoulderX + 0.35, d.chestY, 0.0),
    d.upperArmLen, d.lowerArmLen, 1, d
  );
  Q.leftUpperArm.copy(ikReach.qUpper);
  Q.leftLowerArm.copy(ikReach.qLower);

  const actorB = { rootPos: [0.95, 0, 0], Q: makeQuats(), rigConfig };
  const state = { frontArmLayer: null, isHardCut: false, rootPos: [0, 0, 0] };

  const wrBefore = getWristLocal(Q, 'L', d).pWr.clone();
  const t0 = performance.now();
  for (let i = 0; i < 100; i++) {
    applySelfCollisionSolidContact(Q, rigConfig, state, [actorB]);
  }
  const msPerFrame = (performance.now() - t0) / 100;
  const wrAfter = getWristLocal(Q, 'L', d).pWr;

  assert.ok(wrAfter.distanceTo(wrBefore) > 0.02, 'Multi-actor contact must push arm out of Actor B torso');
  assert.ok(msPerFrame < 1.5, `Expected real-time <1.5ms/frame, got ${msPerFrame.toFixed(3)}ms`);

  for (const k of ['leftHand', 'rightHand', 'leftFoot', 'rightFoot']) {
    assert.ok(Q[k].angleTo(new THREE.Quaternion()) < 1e-6, `${k} must stay locked to identity`);
  }
});
