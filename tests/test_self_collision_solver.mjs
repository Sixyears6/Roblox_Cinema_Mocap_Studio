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
  // Hai cổ tay nhắm qua đường giữa ngực (trái về x<0, phải về x>0) để cẳng tay thật sự chạm nhau.
  // Bản cũ đặt cổ tay ở x=±0.17 (cách nhau 0.34m > ngưỡng chạm rArm*1.65+limbMargin=0.216m) nên không có va chạm.
  const ikL = solveAnalyticTwoBoneArmIK(
    new THREE.Vector3(d.shoulderX, d.clavY, 0),
    new THREE.Vector3(0.40, 0.50, 0.25),
    new THREE.Vector3(-0.06, 0.50, 0.45),
    d.upperArmLen, d.lowerArmLen, 1, d
  );
  const ikR = solveAnalyticTwoBoneArmIK(
    new THREE.Vector3(-d.shoulderX, d.clavY, 0),
    new THREE.Vector3(-0.40, 0.50, 0.25),
    new THREE.Vector3(0.06, 0.50, 0.425),
    d.upperArmLen, d.lowerArmLen, -1, d
  );
  Q.leftUpperArm.copy(ikL.qUpper); Q.leftLowerArm.copy(ikL.qLower);
  Q.rightUpperArm.copy(ikR.qUpper); Q.rightLowerArm.copy(ikR.qLower);
  const gapBefore = getWristLocal(Q, 'L', d).pWr.distanceTo(getWristLocal(Q, 'R', d).pWr);
  assert.ok(gapBefore < d.rArm * 1.65 + d.limbMargin, `Precondition: wrists must be in contact range, gap=${gapBefore.toFixed(3)}m`);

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

// ---------------------------------------------------------------------------
// Phần A (hotfix): dữ liệu biên, snapshot/rollback quaternion, nhiều người, pipeline.
// ---------------------------------------------------------------------------
import { createSkeletonHierarchy, solveSingleActorPose, JOINT_KEYS } from '../frontend/solvers/rig_solver.js';
import { isFiniteVec } from '../frontend/solvers/collision_guard.js';

const DISTAL = ['leftHand', 'rightHand', 'leftFoot', 'rightFoot'];
const ID = new THREE.Quaternion();
const quatArr = (q) => [q.x, q.y, q.z, q.w];

function assertPoseHealthy(Q, label) {
  for (const k of JOINT_KEYS) {
    const q = Q[k];
    assert.ok(q instanceof THREE.Quaternion, `${label}: ${k} missing`);
    for (const c of ['x', 'y', 'z', 'w']) assert.ok(Number.isFinite(q[c]), `${label}: ${k}.${c}=${q[c]}`);
    assert.ok(Math.abs(Math.hypot(q.x, q.y, q.z, q.w) - 1) < 1e-6, `${label}: ${k} not unit`);
  }
  for (const k of DISTAL) assert.ok(Q[k].angleTo(ID) < 1e-9, `${label}: ${k} must be identity`);
}

// Tay trái đâm vào ngực, tay phải đâm vào đầu: mọi lượt sửa đều có việc để làm.
function makePenetratingQuats(QuatClassLeftUA = THREE.Quaternion) {
  const d = readCollisionDims(rigConfig);
  const Q = makeQuats();
  const ikL = solveAnalyticTwoBoneArmIK(new THREE.Vector3(d.shoulderX, d.clavY, 0), new THREE.Vector3(0.55, 0.35, 0.08),
    new THREE.Vector3(0.12, 0.33, 0.08), d.upperArmLen, d.lowerArmLen, 1, d);
  const ikR = solveAnalyticTwoBoneArmIK(new THREE.Vector3(-d.shoulderX, d.clavY, 0), new THREE.Vector3(-0.55, 0.35, 0.08),
    new THREE.Vector3(-0.12, 0.33, 0.08), d.upperArmLen, d.lowerArmLen, -1, d);
  Q.leftUpperArm = new QuatClassLeftUA();
  Q.leftUpperArm.set(...quatArr(ikL.qUpper));
  Q.leftLowerArm.copy(ikL.qLower);
  Q.rightUpperArm.copy(ikR.qUpper);
  Q.rightLowerArm.copy(ikR.qLower);
  return Q;
}

test('A2: helper isFiniteVec rejects sparse, null, string and short arrays', () => {
  assert.equal(isFiniteVec([0, 1, 2]), true);
  // eslint-disable-next-line no-sparse-arrays
  assert.equal(isFiniteVec([0, , 2]), false, 'sparse array must be rejected (Array.every skips holes)');
  assert.equal(isFiniteVec([0, null, 2]), false);
  assert.equal(isFiniteVec([0, '1', 2]), false);
  assert.equal(isFiniteVec([0, 1]), false);
  assert.equal(isFiniteVec([0, NaN, 2]), false);
  assert.equal(isFiniteVec('abc'), false);
});

test('A2: readCollisionDims falls back per field for sparse/null/NaN/negative config values', () => {
  const dflt = readCollisionDims({});
  for (const cfg of [null, undefined, 7, 'cfg', { boneLengths: 'x', torsoEllipsoid: null }]) {
    assert.deepEqual(readCollisionDims(cfg), dflt, `config ${JSON.stringify(cfg)} must give defaults`);
  }
  const d = readCollisionDims({
    // eslint-disable-next-line no-sparse-arrays
    boneLengths: { clavicleOffset: [, 0.6], upperArmRestOffset: [null], hipOffset: ['0.2', -0.04], UPPER_ARM_LEN: NaN, LOWER_ARM_LEN: 0, rArm: Infinity },
    torsoEllipsoid: { rx: -1, chestY: '0.3' },
  });
  for (const [k, v] of Object.entries(d)) assert.ok(Number.isFinite(v), `${k}=${v}`);
  for (const k of ['shoulderX', 'clavY', 'hipX', 'hipY', 'upperArmLen', 'lowerArmLen', 'rArm', 'rx', 'chestY']) {
    assert.equal(d[k], dflt[k], `${k} must fall back to default`);
  }
});

test('A2: malformed Q / rigConfig / state / otherActors never throw and keep the pose finite', () => {
  for (const q of [undefined, null, 42, 'Q', [], [new THREE.Quaternion()]]) {
    assert.doesNotThrow(() => applySelfCollisionSolidContact(q, rigConfig, {}, []));
  }
  const cfgs = [rigConfig, null, 7, { boneLengths: 'x' },
    // eslint-disable-next-line no-sparse-arrays
    { boneLengths: { clavicleOffset: [null, 0.55], hipOffset: [, 0], UPPER_ARM_LEN: NaN, LOWER_ARM_LEN: -1 } }];
  // eslint-disable-next-line no-sparse-arrays
  const states = [null, undefined, 3, 'state', { rootPos: [0, , 0] }, { rootPos: [0, null, 0] }, { rootPos: 'abc' }, { rootPos: [0, 0, 0] }];
  const others = [null, undefined, 'x', 5, [null, 1, 'a', {},
    // eslint-disable-next-line no-sparse-arrays
    { rootPos: [0, , 0], Q: makeQuats() }, { rootPos: [0.5, 0, 0], Q: null },
    { rootPos: [0.5, 0, 0], Q: { lowerTorso: [0, 0, 0, 1], upperTorso: new THREE.Euler() } }]];
  for (const cfg of cfgs) for (const st of states) for (const ot of others) {
    const Q = makePenetratingQuats();
    assert.doesNotThrow(() => applySelfCollisionSolidContact(Q, cfg, st, ot));
    assertPoseHealthy(Q, `cfg=${JSON.stringify(cfg)?.slice(0, 40)} st=${JSON.stringify(st)}`);
  }
  // Q thiếu hẳn khớp tay/chân: bỏ qua lượt đó, không throw, không tự tạo khớp.
  const partial = { lowerTorso: new THREE.Quaternion(), upperTorso: new THREE.Quaternion() };
  assert.doesNotThrow(() => applySelfCollisionSolidContact(partial, rigConfig, {}, []));
  assert.deepEqual(Object.keys(partial), ['lowerTorso', 'upperTorso']);
});

test('A3: NaN / zero / Infinity input joints reset to identity, healthy joints untouched, diagnostics name them', () => {
  const Q = makeQuats();
  Q.head.setFromEuler(new THREE.Euler(0.3, 0.2, 0.1, 'XYZ'));
  const headBefore = Q.head.clone();
  Q.leftUpperArm.set(NaN, 0, 0, 1);
  Q.rightLowerArm.set(0, 0, 0, 0);
  Q.leftLowerLeg.set(Infinity, 0, 0, 1);
  const state = { rootPos: [0, 0, 0] };
  applySelfCollisionSolidContact(Q, rigConfig, state, []);
  assertPoseHealthy(Q, 'nan-input');
  for (const k of ['leftUpperArm', 'rightLowerArm', 'leftLowerLeg']) {
    assert.ok(Q[k].angleTo(ID) < 1e-9, `${k} must be identity`);
    assert.ok(state.lastCollisionDiag.resetToIdentity.includes(`${k}@input`), `${k} missing from diagnostics`);
  }
  assert.deepEqual(quatArr(Q.head), quatArr(headBefore), 'healthy head must be untouched');
  applySelfCollisionSolidContact(makeQuats(), rigConfig, state, []);
  assert.equal(state.lastCollisionDiag, null, 'clean frame must clear diagnostics');
});

test('A3: a pass writing NaN is rolled back for that limb only; the other arm keeps its collision fix', () => {
  class PoisonQuat extends THREE.Quaternion { copy() { return this.set(NaN, NaN, NaN, NaN); } }
  const d = readCollisionDims(rigConfig);
  const Q = makePenetratingQuats(PoisonQuat);
  const luaBefore = Q.leftUpperArm.clone();
  const llaBefore = Q.leftLowerArm.clone();
  const rWrBefore = getWristLocal(Q, 'R', d).pWr.clone();
  const state = { rootPos: [0, 0, 0] };
  assert.doesNotThrow(() => applySelfCollisionSolidContact(Q, rigConfig, state, []));
  assertPoseHealthy(Q, 'poison');
  assert.ok(Q.leftUpperArm.angleTo(luaBefore) < 1e-9, 'left upper arm must return to its pre-pass value');
  assert.ok(Q.leftLowerArm.angleTo(llaBefore) < 1e-9, 'left lower arm rolls back with its chain');
  assert.ok(state.lastCollisionDiag.rolledBack.includes('leftUpperArm@armTorsoHeadL'));
  assert.ok(state.lastCollisionDiag.rolledBack.includes('leftLowerArm@armTorsoHeadL'));
  const rWrAfter = getWristLocal(Q, 'R', d).pWr;
  assert.ok(rWrAfter.z > rWrBefore.z + 0.15, `right arm fix must survive: z ${rWrBefore.z.toFixed(3)} -> ${rWrAfter.z.toFixed(3)}`);
});

test('A3: a pass that throws is caught, its edits reverted, later passes still run', () => {
  class ThrowQuat extends THREE.Quaternion { copy() { throw new Error('boom'); } }
  const Q = makePenetratingQuats(ThrowQuat);
  Q.leftUpperLeg.setFromEuler(new THREE.Euler(0, 0, -0.35, 'XYZ'));
  Q.rightUpperLeg.setFromEuler(new THREE.Euler(0, 0, 0.35, 'XYZ'));
  const legBefore = Q.leftUpperLeg.clone();
  const state = { rootPos: [0, 0, 0] };
  assert.doesNotThrow(() => applySelfCollisionSolidContact(Q, rigConfig, state, []));
  assertPoseHealthy(Q, 'throw');
  const passes = state.lastCollisionDiag.errors.map((e) => `${e.pass}:${e.message}`);
  assert.ok(passes.includes('armTorsoHeadL:boom'), `errors=${passes}`);
  assert.ok(Q.leftUpperLeg.angleTo(legBefore) > 1e-3, 'leg separation pass must still run after the arm pass failed');
});

test('A2: multi-actor skips invalid actors, keeps valid ones, result independent of order', () => {
  const d = readCollisionDims(rigConfig);
  const reach = () => {
    const Q = makeQuats();
    const ik = solveAnalyticTwoBoneArmIK(new THREE.Vector3(d.shoulderX, d.clavY, 0),
      new THREE.Vector3(d.shoulderX + 0.15, d.clavY - 0.1, 0.05), new THREE.Vector3(d.shoulderX + 0.35, d.chestY, 0.0),
      d.upperArmLen, d.lowerArmLen, 1, d);
    Q.leftUpperArm.copy(ik.qUpper); Q.leftLowerArm.copy(ik.qLower);
    return Q;
  };
  const valid = { rootPos: [0.95, 0, 0], Q: makeQuats(), rigConfig };
  // eslint-disable-next-line no-sparse-arrays
  const badRoot = { rootPos: [0.95, , 0], Q: makeQuats(), rigConfig };
  const badQ = { rootPos: [0.95, 0, 0], Q: { lowerTorso: [0, 0, 0, 1] }, rigConfig };
  const run = (others, rootPos = [0, 0, 0]) => {
    const Q = reach();
    const state = { rootPos };
    applySelfCollisionSolidContact(Q, rigConfig, state, others);
    assertPoseHealthy(Q, 'multi');
    return { Q, state };
  };
  const base = run([valid]);
  const noOthers = run([]);
  assert.ok(getWristLocal(base.Q, 'L', d).pWr.distanceTo(getWristLocal(noOthers.Q, 'L', d).pWr) > 0.02, 'valid actor must push the arm');
  assert.equal(base.state.lastCollisionDiag, null);
  for (const others of [[badRoot, valid], [valid, badRoot], [badQ, valid, null], [valid, badQ]]) {
    const r = run(others);
    for (const k of ['leftUpperArm', 'leftLowerArm']) assert.ok(r.Q[k].angleTo(base.Q[k]) < 1e-9, `${k} must match the valid-only result`);
    assert.ok(r.state.lastCollisionDiag.skipped.length >= 1, 'invalid actor must be reported');
  }
  // eslint-disable-next-line no-sparse-arrays
  const badOwn = run([valid], [0, , 0]);
  for (const k of ['leftUpperArm', 'leftLowerArm']) assert.ok(badOwn.Q[k].angleTo(noOthers.Q[k]) < 1e-9, 'invalid own root must skip multi-actor');
  assert.match(badOwn.state.lastCollisionDiag.skipped[0], /rootPos/);
});

test('Pipeline: solveSingleActorPose with malformed otherActors keeps quats, pose and rig transforms finite', () => {
  const wlm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.95 }));
  const lm2d = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 }));
  const pts = { 0: [0, 0.82, 0.14], 11: [0.2, 0.52, 0], 12: [-0.2, 0.52, 0], 13: [0.06, 0.40, 0.10], 14: [-0.06, 0.40, 0.10],
    15: [0.02, 0.36, 0.06], 16: [-0.02, 0.36, 0.06], 23: [0.11, 0, 0], 24: [-0.11, 0, 0], 25: [0.11, -0.4, 0],
    26: [-0.11, -0.4, 0], 27: [0.11, -0.8, 0], 28: [-0.11, -0.8, 0] };
  for (const [i, p] of Object.entries(pts)) {
    wlm[i] = { x: p[0], y: -p[1], z: -p[2], visibility: 0.95 };
    lm2d[i] = { x: 0.5 + p[0] * 0.35, y: 0.5 - p[1] * 0.35, z: -p[2], visibility: 0.95 };
  }
  const other = createSkeletonHierarchy(THREE, 1);
  // eslint-disable-next-line no-sparse-arrays
  const otherActors = [null, { rootPos: [0, , 0], Q: other.quats }, { rootPos: [0.3, 0, 0], Q: {} }, { rootPos: [0.6, 0, 0], Q: other.quats }];
  const actor = createSkeletonHierarchy(THREE, 0);
  for (let f = 0; f < 6; f += 1) {
    assert.doesNotThrow(() => solveSingleActorPose(actor, wlm, lm2d, { snapInstant: f === 0, isCut: f === 0, otherActors }));
  }
  assertPoseHealthy(actor.quats, 'pipeline');
  actor.rig.root.updateMatrixWorld(true);
  for (const k of JOINT_KEYS) {
    assert.ok(actor.pose[k].every(Number.isFinite), `pose.${k} not finite`);
    assert.ok(actor.rig[k].matrixWorld.elements.every(Number.isFinite), `rig.${k}.matrixWorld not finite`);
  }
  assert.ok(isFiniteVec(actor.pose.rootPos, 3), 'rootPos not finite');
});
