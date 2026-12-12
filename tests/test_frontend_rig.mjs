import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import * as rigSolver from '../frontend/solvers/rig_solver.js';
import { humanizeActorArms } from '../frontend/solvers/arm_humanize.js';
import {
  QuaternionAngularVelocityGate,
  QuaternionOneEuroFilter,
} from '../frontend/solvers/motion_filters.js';
import { segmentFramesIntoShots } from '../frontend/solvers/shot_framing.js';
import {
  assignSlotsFromBackendIds,
  buildMocapV2Payload,
  solveFrameActorsV2,
} from '../frontend/solvers/studio_bridge.js';
import { isValidActorDetection, normalizeActorFrameContract } from '../frontend/solvers/frame_contract.js';
import { solveOpenRig2BoneIK } from '../frontend/solvers/openrig_ik_solver.js';
import { resetShotRootState, updateShotRootPos } from '../frontend/solvers/shot_root.js';
import { resetLimbHypotheses, chooseFrontBackCandidate } from '../frontend/solvers/limb_hypothesis.js';
import { isLandmarkInFrame, solveBlockyArmBasis } from '../frontend/solvers/blocky_arm_solver.js';

const {
  RIG_CONFIG,
  ROBLOX_STUD_SCALE,
  COMPACT_KEY_MAP,
  R15_CORE_JOINTS,
  JOINT_KEYS,
  LEGACY_JOINT_KEYS,
  swingTwistDecompose,
  clampForwardElevation,
  clampSwingTwist,
  clampSwingCone,
  aimWithPole,
  retargetSmplToR15,
  solveSingleActorFromSmpl,
  normalizeSmplRootPos,
  solveSingleActorPose,
  createSkeletonHierarchy,
  computeScapulaFollow,
  generateBlenderPythonScriptFromPayload,
  generateRobloxLuaScriptFromPayload,
} = rigSolver;

const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const UP_VEC = new THREE.Vector3(0, 1, 0);
const ID_QUAT = new THREE.Quaternion();

test('head elevation clamp prevents upward gaze while retaining facing direction', () => {
  const yaw = new THREE.Quaternion().setFromAxisAngle(UP_VEC, 0.4);
  const upwardPitch = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    -1.1
  );
  const clamped = clampForwardElevation(yaw.clone().multiply(upwardPitch));
  const forward = new THREE.Vector3(0, 0, 1).applyQuaternion(clamped).normalize();

  assert.ok(forward.y <= Math.sin(0.35) + 1e-6);
  assert.ok(Math.abs(Math.atan2(forward.x, forward.z) - 0.4) < 1e-6);
});

const ALL_19_JOINTS = [
  'lowerTorso', 'midTorso', 'upperTorso', 'neck', 'head',
  'leftClavicle', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightClavicle', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
  'rightUpperLeg', 'rightLowerLeg', 'rightFoot',
];

function createEmpty33(val = 0, vis = 0.95) {
  return Array.from({ length: 33 }, () => ({ x: val, y: val, z: val, visibility: vis }));
}


function buildSyntheticLandmarks(pts, visOverrides = {}) {
  const wlm = createEmpty33(0, 0.0);
  const lm2d = createEmpty33(0.5, 0.0);

  const setPt = (idx, p, vis = 0.96) => {
    const v = visOverrides[idx] ?? vis;
    wlm[idx] = { x: p.x, y: -p.y, z: -p.z, visibility: v };
    lm2d[idx] = {
      x: 0.5 + p.x * 0.35,
      y: 0.5 - p.y * 0.35,
      z: -p.z,
      visibility: v,
    };
  };

  const defaults = {
    0: new THREE.Vector3(0, 0.82, 0.14),
    2: new THREE.Vector3(0.04, 0.85, 0.10),
    5: new THREE.Vector3(-0.04, 0.85, 0.10),
    7: new THREE.Vector3(0.08, 0.83, 0.0),
    8: new THREE.Vector3(-0.08, 0.83, 0.0),
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    12: new THREE.Vector3(-0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.24, 0.0),
    14: new THREE.Vector3(-0.22, 0.24, 0.0),
    15: new THREE.Vector3(0.22, -0.02, 0.02),
    16: new THREE.Vector3(-0.22, -0.02, 0.02),
    17: new THREE.Vector3(0.22, -0.11, -0.02),
    18: new THREE.Vector3(-0.22, -0.11, -0.02),
    19: new THREE.Vector3(0.22, -0.11, 0.05),
    20: new THREE.Vector3(-0.22, -0.11, 0.05),
    21: new THREE.Vector3(0.20, -0.08, 0.07),
    22: new THREE.Vector3(-0.20, -0.08, 0.07),
    23: new THREE.Vector3(0.11, 0.0, 0.0),
    24: new THREE.Vector3(-0.11, 0.0, 0.0),
    25: new THREE.Vector3(0.11, -0.40, 0.0),
    26: new THREE.Vector3(-0.11, -0.40, 0.0),
    27: new THREE.Vector3(0.11, -0.80, 0.0),
    28: new THREE.Vector3(-0.11, -0.80, 0.0),
    29: new THREE.Vector3(0.11, -0.84, -0.05),
    30: new THREE.Vector3(-0.11, -0.84, -0.05),
    31: new THREE.Vector3(0.11, -0.84, 0.14),
    32: new THREE.Vector3(-0.11, -0.84, 0.14),
  };

  for (const [k, defVec] of Object.entries(defaults)) {
    const idx = Number(k);
    setPt(idx, pts[idx] || defVec);
  }
  return { wlm, lm2d };
}

function makeFreshActor() {
  if (typeof createSkeletonHierarchy === 'function') {
    return createSkeletonHierarchy(THREE, 0);
  }
  const quats = {};
  const pose = { rootPos: [0, 0, 0], clavLocL: [0, 0, 0], clavLocR: [0, 0, 0] };
  const rig = { root: new THREE.Group() };
  for (const k of ALL_19_JOINTS) {
    quats[k] = new THREE.Quaternion();
    pose[k] = [0, 0, 0];
    rig[k] = new THREE.Group();
  }
  return { id: 0, baseRootY: RIG_CONFIG.boneLengths.baseRootY, active: true, rig, quats, pose };
}

test('VRM actor solves preserve confident wrist landmarks by default', () => {
  const { wlm, lm2d } = buildSyntheticLandmarks({
    13: new THREE.Vector3(0.22, 0.24, 0),
    15: new THREE.Vector3(0.22, -0.02, 0.02),
    17: new THREE.Vector3(0.16, 0.0, 0.16),
    19: new THREE.Vector3(0.28, 0.0, 0.12),
    21: new THREE.Vector3(0.26, 0.0, 0.10),
  });
  const vrmActor = makeFreshActor();
  vrmActor.isVrmAsset = true;
  const r15Actor = makeFreshActor();

  const rawFrame = { worldLandmarks: [wlm], landmarks: [lm2d] };
  solveFrameActorsV2([vrmActor], rawFrame, { maxAllowed: 1, snapInstant: true, zScale: 1 });
  solveFrameActorsV2([r15Actor], rawFrame, { maxAllowed: 1, snapInstant: true, zScale: 1 });

  assert.ok(vrmActor.quats.leftHand.angleTo(ID_QUAT) > 0.01);
  assert.ok(r15Actor.quats.leftHand.angleTo(ID_QUAT) < 1e-4);
});

test('upper-body-only mode tracks shoulders and arms without hip visibility and locks legs at rest', () => {
  const actor = makeFreshActor();
  const { wlm, lm2d } = buildSyntheticLandmarks(
    {
      11: new THREE.Vector3(0.20, 0.62, 0),
      12: new THREE.Vector3(-0.20, 0.44, 0),
      13: new THREE.Vector3(0.26, 0.82, 0.04),
      15: new THREE.Vector3(0.28, 1.04, 0.08),
    },
    { 23: 0, 24: 0, 25: 0, 26: 0, 27: 0, 28: 0 }
  );
  const solved = solveFrameActorsV2(
    [actor],
    { worldLandmarks: [wlm], landmarks: [lm2d] },
    { maxAllowed: 1, snapInstant: true, zScale: 1, upperBodyOnly: true }
  );

  assert.ok(solved);
  assert.equal(solved.solvedMeta[0].hasHips, false);
  assert.ok(actor.quats.leftUpperArm.angleTo(ID_QUAT) > 0.1);
  assert.ok(actor.quats.midTorso.angleTo(ID_QUAT) > 0.01 || actor.quats.upperTorso.angleTo(ID_QUAT) > 0.01);
  for (const joint of [
    'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
    'rightUpperLeg', 'rightLowerLeg', 'rightFoot',
  ]) {
    assert.ok(actor.quats[joint].angleTo(ID_QUAT) < 1e-8, `${joint} should remain at rest`);
  }
});

test('webcam close-up tracks in-frame arms and wrists without unlocking feet', () => {
  const raised = {
    11: new THREE.Vector3(0.20, 0.62, 0),
    12: new THREE.Vector3(-0.20, 0.44, 0),
    13: new THREE.Vector3(0.26, 0.82, 0.04),
    15: new THREE.Vector3(0.28, 1.04, 0.08),
    17: new THREE.Vector3(0.16, 1.08, 0.18),
    19: new THREE.Vector3(0.36, 1.08, 0.14),
  };
  const hiddenLower = { 23: 0, 24: 0, 25: 0, 26: 0, 27: 0, 28: 0 };
  const { wlm, lm2d } = buildSyntheticLandmarks(raised, hiddenLower);
  const held = makeFreshActor();
  solveFrameActorsV2([held], { worldLandmarks: [wlm], landmarks: [lm2d] }, {
    maxAllowed: 1, snapInstant: true, zScale: 1,
  });
  assert.ok(held.quats.leftUpperArm.angleTo(ID_QUAT) < 0.12, 'close-up video must still hold arms');
  assert.ok(held.quats.leftHand.angleTo(ID_QUAT) < 1e-4, 'R15 wrists stay locked outside webcam');

  const live = makeFreshActor();
  const solved = solveFrameActorsV2([live], { worldLandmarks: [wlm], landmarks: [lm2d] }, {
    maxAllowed: 1, snapInstant: true, zScale: 1,
    trackInFrameArms: true,
    wristRollBlend: 1,
  });
  assert.ok(solved);
  assert.equal(solved.solvedMeta[0].hasHips, false);
  assert.ok(live.quats.leftUpperArm.angleTo(ID_QUAT) > 0.1, 'webcam must rotate the upper arm');
  assert.ok(live.quats.leftLowerArm.angleTo(ID_QUAT) > 0.05, 'webcam must bend the elbow');
  assert.ok(live.quats.leftHand.angleTo(ID_QUAT) > 0.01, 'webcam must rotate the wrist');
  assert.ok(live.quats.leftFoot.angleTo(ID_QUAT) < 1e-4, 'feet stay locked on the blocky rig');

  const weak = buildSyntheticLandmarks(raised, { ...hiddenLower, 13: 0.05, 15: 0.05 });
  weak.lm2d[13].presence = 0.92;
  weak.lm2d[15].presence = 0.9;
  weak.wlm[13].presence = 0.92;
  weak.wlm[15].presence = 0.9;
  const fromPresence = makeFreshActor();
  solveFrameActorsV2([fromPresence], { worldLandmarks: [weak.wlm], landmarks: [weak.lm2d] }, {
    maxAllowed: 1, snapInstant: true, zScale: 1, trackInFrameArms: true, wristRollBlend: 1,
  });
  assert.ok(fromPresence.quats.leftUpperArm.angleTo(ID_QUAT) > 0.1, 'in-frame presence must drive the arm');
});

test('webcam follows a raised 2D arm when MediaPipe world landmarks still point down', () => {
  const { wlm, lm2d } = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.20, 0.52, 0),
    13: new THREE.Vector3(0.24, 0.22, 0.02),
    15: new THREE.Vector3(0.26, -0.02, 0.02),
    12: new THREE.Vector3(-0.20, 0.52, 0),
    14: new THREE.Vector3(-0.22, 0.24, 0),
    16: new THREE.Vector3(-0.22, -0.02, 0),
  }, { 23: 0, 24: 0, 25: 0, 26: 0, 27: 0, 28: 0 });
  lm2d[13].y = lm2d[11].y - 0.22;
  lm2d[15].y = lm2d[11].y - 0.36;
  lm2d[13].x = lm2d[11].x + 0.04;
  lm2d[15].x = lm2d[11].x + 0.02;
  const actor = makeFreshActor();
  solveFrameActorsV2([actor], { worldLandmarks: [wlm], landmarks: [lm2d] }, {
    maxAllowed: 1, snapInstant: true, zScale: 1, upperBodyOnly: true, trackInFrameArms: true, wristRollBlend: 1,
  });
  const aim = new THREE.Vector3(0, -1, 0).applyQuaternion(actor.quats.leftUpperArm);
  assert.ok(aim.y > 0.25, `raised webcam arm must point up, got y=${aim.y.toFixed(3)}`);
});

let maxNormDevSeen = 0;
function assertFiniteUnitQuats(actor, label) {
  for (const k of ALL_19_JOINTS) {
    const q = actor.quats[k];
    assert.ok(q instanceof THREE.Quaternion, `${label}: missing quat ${k}`);
    for (const c of ['x', 'y', 'z', 'w']) {
      assert.ok(Number.isFinite(q[c]), `${label}: ${k}.${c} is not finite (${q[c]})`);
    }
    const norm = Math.hypot(q.x, q.y, q.z, q.w);
    const dev = Math.abs(norm - 1.0);
    if (dev > maxNormDevSeen) maxNormDevSeen = dev;
    assert.ok(dev < 1e-4, `${label}: ${k} not unit norm (${norm})`);
  }
  if (actor.pose?.rootPos) {
    for (let i = 0; i < 3; i++) {
      assert.ok(Number.isFinite(actor.pose.rootPos[i]), `${label}: rootPos[${i}] not finite`);
    }
  }
}


function computeFkWorldQuats(quats) {
  const qLT = (quats.lowerTorso || ID_QUAT).clone();
  const qMT = qLT.clone().multiply(quats.midTorso || ID_QUAT);
  const qUT = qMT.clone().multiply(quats.upperTorso || ID_QUAT);
  const qNK = qUT.clone().multiply(quats.neck || ID_QUAT);
  const qHD = qNK.clone().multiply(quats.head || ID_QUAT);

  const qLC = qUT.clone().multiply(quats.leftClavicle || ID_QUAT);
  const qLUA = qLC.clone().multiply(quats.leftUpperArm || ID_QUAT);
  const qLLA = qLUA.clone().multiply(quats.leftLowerArm || ID_QUAT);
  const qLH = qLLA.clone().multiply(quats.leftHand || ID_QUAT);

  const qRC = qUT.clone().multiply(quats.rightClavicle || ID_QUAT);
  const qRUA = qRC.clone().multiply(quats.rightUpperArm || ID_QUAT);
  const qRLA = qRUA.clone().multiply(quats.rightLowerArm || ID_QUAT);
  const qRH = qRLA.clone().multiply(quats.rightHand || ID_QUAT);

  const qLUL = qLT.clone().multiply(quats.leftUpperLeg || ID_QUAT);
  const qLLL = qLUL.clone().multiply(quats.leftLowerLeg || ID_QUAT);
  const qLF = qLLL.clone().multiply(quats.leftFoot || ID_QUAT);

  const qRUL = qLT.clone().multiply(quats.rightUpperLeg || ID_QUAT);
  const qRLL = qRUL.clone().multiply(quats.rightLowerLeg || ID_QUAT);
  const qRF = qRLL.clone().multiply(quats.rightFoot || ID_QUAT);

  return {
    lowerTorso: qLT, midTorso: qMT, upperTorso: qUT, neck: qNK, head: qHD,
    leftClavicle: qLC, leftUpperArm: qLUA, leftLowerArm: qLLA, leftHand: qLH,
    rightClavicle: qRC, rightUpperArm: qRUA, rightLowerArm: qRLA, rightHand: qRH,
    leftUpperLeg: qLUL, leftLowerLeg: qLLL, leftFoot: qLF,
    rightUpperLeg: qRUL, rightLowerLeg: qRLL, rightFoot: qRF,
  };
}

function angleDeg(vA, vB) {
  const a = vA.clone().normalize();
  const b = vB.clone().normalize();
  return THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(a.dot(b), -1, 1)));
}





function legacySolveSingleActor(wlm, lm2d) {
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const vis = (i) => lm2d[i]?.visibility ?? 0;
  const mp = (lm) => new THREE.Vector3(lm.x, -lm.y, -lm.z);
  const basisQuat = (leftVec, upVec) => {
    const yAxis = upVec.clone().normalize();
    const xTemp = leftVec.clone().normalize();
    const zAxis = new THREE.Vector3().crossVectors(xTemp, yAxis);
    if (zAxis.lengthSq() < 1e-6) return new THREE.Quaternion();
    zAxis.normalize();
    const xAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize();
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis));
  };
  const clampTorso = (q) => {
    const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
    e.x = clamp(e.x, -2.15, 2.15);
    e.z = clamp(e.z, -1.45, 1.45);
    return new THREE.Quaternion().setFromEuler(e);
  };
  const calmTorso = (q) => {
    if (vis(11) < 0.4 || vis(12) < 0.4 || vis(23) < 0.4 || vis(24) < 0.4) return q;
    const shY = 0.5 * (lm2d[11].y + lm2d[12].y);
    const hpY = 0.5 * (lm2d[23].y + lm2d[24].y);
    if (hpY - shY < 0.14) return q;
    const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
    if (Math.abs(e.z) < 0.65 && Math.abs(e.x) < 0.85) return q;
    e.z = clamp(e.z, -0.4, 0.4);
    e.x = clamp(e.x, -0.5, 0.65);
    return new THREE.Quaternion().setFromEuler(e);
  };
  const clampHip = (q) => {
    const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
    e.x = clamp(e.x, -2.15, 1.55);
    e.y = clamp(e.y, -1.05, 1.05);
    e.z = clamp(e.z, -1.35, 1.35);
    return new THREE.Quaternion().setFromEuler(e);
  };
  const clampHead = (q) => {
    const e = new THREE.Euler().setFromQuaternion(q, 'YXZ');
    e.x = clamp(e.x, -0.78, 0.78);
    e.y = clamp(e.y, -1.45, 1.45);
    e.z = clamp(e.z, -0.68, 0.68);
    return new THREE.Quaternion().setFromEuler(e);
  };
  const boneQuatDown = (dir, frontHint) => {
    const bone = dir.clone().normalize();
    const front = (frontHint || new THREE.Vector3(0, 0, 1)).clone();
    front.addScaledVector(bone, -front.dot(bone));
    if (front.lengthSq() < 1e-8) front.set(0, 0, 1);
    front.normalize();
    const yAxis = bone.clone().negate();
    const xAxis = new THREE.Vector3().crossVectors(yAxis, front);
    if (xAxis.lengthSq() < 1e-8) xAxis.set(1, 0, 0);
    xAxis.normalize();
    const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize();
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis));
  };
  const matchArmHeight = (q, sh, el) => {
    if (vis(sh) < 0.4 || vis(el) < 0.4) return q;
    const dx = lm2d[el].x - lm2d[sh].x;
    const dy = lm2d[el].y - lm2d[sh].y;
    const len = Math.hypot(dx, dy);
    if (len < 0.012) return q;
    const dir = new THREE.Vector3(-dx / len, -dy / len, 0.16).normalize();
    return boneQuatDown(dir, new THREE.Vector3(0, 0, 1));
  };
  const solveFlex = (pA, pB, pC, parentW, isKnee) => {
    const invP = parentW.clone().invert();
    const vU = new THREE.Vector3().subVectors(pB, pA);
    if (vU.lengthSq() < 1e-6) return { qU: new THREE.Quaternion(), qL: new THREE.Quaternion() };
    const vUloc = vU.normalize().applyQuaternion(invP).normalize();
    if (DOWN_VEC.dot(vUloc) < -0.96) {
      vUloc.y = 0.96;
      if (Math.hypot(vUloc.x, vUloc.z) < 0.08) vUloc.z = 0.28;
      vUloc.normalize();
    }
    const qU = boneQuatDown(vUloc, new THREE.Vector3(0, 0, 1));
    const vL = new THREE.Vector3().subVectors(pC, pB);
    if (vL.lengthSq() < 1e-6) return { qU, qL: new THREE.Quaternion() };
    const qUW = parentW.clone().multiply(qU);
    const vLinU = vL.normalize().applyQuaternion(qUW.clone().invert()).normalize();
    if (isKnee && vLinU.z > 0.08) { vLinU.z = 0.08; vLinU.normalize(); }
    if (!isKnee && vLinU.z < -0.18) { vLinU.z = -0.18; vLinU.normalize(); }
    if (DOWN_VEC.dot(vLinU) < -0.92) {
      vLinU.y = -0.92;
      if (Math.hypot(vLinU.x, vLinU.z) < 1e-4) vLinU.z = isKnee ? -0.28 : 0.28;
      vLinU.normalize();
    }
    const qL = boneQuatDown(vLinU, new THREE.Vector3(0, 0, 1));
    return { qU, qL };
  };

  const nose = mp(wlm[0]);
  const lEar = mp(wlm[7]), rEar = mp(wlm[8]);
  const lSh = mp(wlm[11]), rSh = mp(wlm[12]);
  const lEl = mp(wlm[13]), rEl = mp(wlm[14]);
  const lWr = mp(wlm[15]), rWr = mp(wlm[16]);
  const lHip = mp(wlm[23]), rHip = mp(wlm[24]);
  const lKnee = mp(wlm[25]), rKnee = mp(wlm[26]);
  const lAnk = mp(wlm[27]), rAnk = mp(wlm[28]);

  const hipMid = new THREE.Vector3().addVectors(lHip, rHip).multiplyScalar(0.5);
  const shMid = new THREE.Vector3().addVectors(lSh, rSh).multiplyScalar(0.5);
  const rawSpine = new THREE.Vector3().subVectors(shMid, hipMid);
  const spineDir = rawSpine.clone().normalize();
  let qLower = new THREE.Quaternion();
  let qUpperLocal = new THREE.Quaternion();
  let qUpperWorld = new THREE.Quaternion();
  if (rawSpine.lengthSq() > 0.01 && spineDir.y > -0.62) {
    const spineUp = rawSpine.normalize();
    const hipLeft = new THREE.Vector3().subVectors(lHip, rHip).normalize();
    const shLeft = new THREE.Vector3().subVectors(lSh, rSh).normalize();
    const sf = spineUp.y < 0.45 ? 0.96 : 0.78;
    const lowerUp = new THREE.Vector3(0, 1, 0).lerp(spineUp, sf).normalize();
    qLower = calmTorso(clampTorso(basisQuat(hipLeft, lowerUp)));
    qUpperWorld = clampTorso(basisQuat(shLeft, spineUp));
    qUpperLocal = clampTorso(qLower.clone().invert().multiply(qUpperWorld));
  }
  const qHeadMid = new THREE.Vector3().addVectors(lEar, rEar).multiplyScalar(0.5);
  const hX = new THREE.Vector3().subVectors(lEar, rEar).normalize();
  const hZ = new THREE.Vector3().subVectors(nose, qHeadMid).normalize();
  const hY = new THREE.Vector3().crossVectors(hZ, hX);
  let qHead = new THREE.Quaternion();
  if (hY.lengthSq() > 1e-5 && hY.normalize().y > 0.1) {
    qHead = clampHead(qUpperWorld.clone().invert().multiply(basisQuat(hX, hY)));
  }

  const la = solveFlex(lSh, lEl, lWr, qUpperWorld, false);
  la.qU = matchArmHeight(la.qU, 11, 13);
  const ra = solveFlex(rSh, rEl, rWr, qUpperWorld, false);
  ra.qU = matchArmHeight(ra.qU, 12, 14);
  const ll = solveFlex(lHip, lKnee, lAnk, qLower, true);
  const rl = solveFlex(rHip, rKnee, rAnk, qLower, true);

  return {
    lowerTorso: qLower,
    midTorso: new THREE.Quaternion(),
    upperTorso: qUpperLocal,
    neck: new THREE.Quaternion(),
    head: qHead,
    leftClavicle: new THREE.Quaternion(),
    leftUpperArm: la.qU,
    leftLowerArm: la.qL,
    leftHand: new THREE.Quaternion(),
    rightClavicle: new THREE.Quaternion(),
    rightUpperArm: ra.qU,
    rightLowerArm: ra.qL,
    rightHand: new THREE.Quaternion(),
    leftUpperLeg: clampHip(ll.qU),
    leftLowerLeg: ll.qL,
    leftFoot: new THREE.Quaternion(),
    rightUpperLeg: clampHip(rl.qU),
    rightLowerLeg: rl.qL,
    rightFoot: new THREE.Quaternion(),
  };
}





test('rig_solver exports required public contract', () => {
  assert.ok(Array.isArray(JOINT_KEYS) && JOINT_KEYS.length >= 19);
  assert.ok(Array.isArray(LEGACY_JOINT_KEYS) && LEGACY_JOINT_KEYS.length === 11);
  assert.equal(typeof swingTwistDecompose, 'function');
  assert.equal(typeof clampSwingTwist, 'function');
  assert.equal(typeof clampSwingCone, 'function');
  assert.equal(typeof aimWithPole, 'function');
  assert.equal(typeof solveSingleActorPose, 'function');
  assert.equal(typeof generateBlenderPythonScriptFromPayload, 'function');
  assert.equal(typeof generateRobloxLuaScriptFromPayload, 'function');
});

test('Mocap export serializes joint rotation from quaternion, not display Euler', () => {
  const pose = { rootPos: [0, 0, 0] };
  const quats = {};
  for (const key of JOINT_KEYS) {
    pose[key] = [0, 0, 0];
    quats[key] = new THREE.Quaternion();
  }
  pose.leftUpperArm = [Math.PI / 2, 0, 0];
  quats.leftUpperArm.setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.6);

  const payload = buildMocapV2Payload([
    { t: 0, actors: [{ id: 0, pose, quats }] },
  ]);
  const exported = new THREE.Quaternion(...payload.frames[0].q.lua);
  assert.ok(exported.angleTo(quats.leftUpperArm) < 1e-4);
});

test('AC1: Boundary poses produce finite unit quaternions, zero NaN/Inf, and independent joint articulation', () => {
  const scenarios = [];


  scenarios.push({
    name: 'overhead_180',
    pts: {
      11: new THREE.Vector3(0.20, 0.52, 0.0),
      13: new THREE.Vector3(0.20, 0.80, 0.02),
      15: new THREE.Vector3(0.20, 1.06, 0.03),
      17: new THREE.Vector3(0.20, 1.15, 0.00),
      19: new THREE.Vector3(0.20, 1.15, 0.06),
      21: new THREE.Vector3(0.18, 1.12, 0.07),
      12: new THREE.Vector3(-0.20, 0.52, 0.0),
      14: new THREE.Vector3(-0.20, 0.80, 0.02),
      16: new THREE.Vector3(-0.20, 1.06, 0.03),
      18: new THREE.Vector3(-0.20, 1.15, 0.00),
      20: new THREE.Vector3(-0.20, 1.15, 0.06),
      22: new THREE.Vector3(-0.18, 1.12, 0.07),
    },
  });


  {
    const rot90 = new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI / 2);
    const rotBend = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(100));
    const rotTwist = new THREE.Quaternion().setFromAxisAngle(UP_VEC, THREE.MathUtils.degToRad(35));
    const chestQ = rot90.clone().multiply(rotBend).multiply(rotTwist);
    const shMid = new THREE.Vector3(0, 0.52, 0).applyQuaternion(rot90.clone().multiply(rotBend));
    const shL = shMid.clone().add(new THREE.Vector3(0.20, 0, 0).applyQuaternion(chestQ));
    const shR = shMid.clone().add(new THREE.Vector3(-0.20, 0, 0).applyQuaternion(chestQ));
    const headBase = shMid.clone().add(new THREE.Vector3(0, 0.25, 0).applyQuaternion(chestQ));
    scenarios.push({
      name: 'yaw90_forward100',
      pts: {
        23: new THREE.Vector3(0.11, 0, 0).applyQuaternion(rot90),
        24: new THREE.Vector3(-0.11, 0, 0).applyQuaternion(rot90),
        11: shL,
        12: shR,
        0: headBase.clone().add(new THREE.Vector3(0, 0.05, 0.14).applyQuaternion(chestQ)),
        7: headBase.clone().add(new THREE.Vector3(0.08, 0.06, 0).applyQuaternion(chestQ)),
        8: headBase.clone().add(new THREE.Vector3(-0.08, 0.06, 0).applyQuaternion(chestQ)),
      },
    });
  }


  {
    const rot180 = new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI);
    const backBend = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(-135));
    const chestQ = rot180.clone().multiply(backBend);
    const shMid = new THREE.Vector3(0, 0.52, 0).applyQuaternion(chestQ);
    const headBase = shMid.clone().add(new THREE.Vector3(0, 0.26, 0).applyQuaternion(chestQ));
    scenarios.push({
      name: 'yaw180_deep_backbend',
      pts: {
        23: new THREE.Vector3(0.11, 0, 0).applyQuaternion(rot180),
        24: new THREE.Vector3(-0.11, 0, 0).applyQuaternion(rot180),
        11: shMid.clone().add(new THREE.Vector3(0.20, 0, 0).applyQuaternion(chestQ)),
        12: shMid.clone().add(new THREE.Vector3(-0.20, 0, 0).applyQuaternion(chestQ)),
        0: headBase.clone().add(new THREE.Vector3(0, 0.04, 0.14).applyQuaternion(chestQ)),
        7: headBase.clone().add(new THREE.Vector3(0.08, 0.05, 0).applyQuaternion(chestQ)),
        8: headBase.clone().add(new THREE.Vector3(-0.08, 0.05, 0).applyQuaternion(chestQ)),
      },
    });
  }


  scenarios.push({
    name: 'deep_squat_140',
    pts: {
      23: new THREE.Vector3(0.12, 0.0, 0.0),
      24: new THREE.Vector3(-0.12, 0.0, 0.0),
      25: new THREE.Vector3(0.14, 0.12, 0.36),
      26: new THREE.Vector3(-0.14, 0.12, 0.36),
      27: new THREE.Vector3(0.13, -0.24, 0.06),
      28: new THREE.Vector3(-0.13, -0.24, 0.06),
      29: new THREE.Vector3(0.13, -0.28, 0.01),
      30: new THREE.Vector3(-0.13, -0.28, 0.01),
      31: new THREE.Vector3(0.13, -0.28, 0.20),
      32: new THREE.Vector3(-0.13, -0.28, 0.20),
    },
  });


  scenarios.push({
    name: 'neck_turn_nod',
    pts: {
      0: new THREE.Vector3(0.10, 0.72, 0.10),
      2: new THREE.Vector3(0.11, 0.77, 0.05),
      5: new THREE.Vector3(0.05, 0.77, 0.11),
      7: new THREE.Vector3(0.06, 0.78, -0.05),
      8: new THREE.Vector3(-0.05, 0.78, 0.06),
    },
  });


  scenarios.push({
    name: 'clavicle_shrug_cross_body',
    pts: {
      11: new THREE.Vector3(0.19, 0.57, 0.05),
      13: new THREE.Vector3(-0.04, 0.56, 0.25),
      15: new THREE.Vector3(-0.24, 0.58, 0.35),
      12: new THREE.Vector3(-0.19, 0.52, 0.0),
      14: new THREE.Vector3(-0.22, 0.26, 0.02),
      16: new THREE.Vector3(-0.22, 0.04, 0.14),
    },
    rigSignals: {
      clavicles: {
        L: { elevRad: 0.42, protractRad: 0.30, conf: 0.9 },
        R: { elevRad: 0.02, protractRad: 0.05, conf: 0.9 },
      },
    },
  });


  scenarios.push({
    name: 'wrist_ankle_flexion',
    pts: {
      13: new THREE.Vector3(0.22, 0.24, 0.0),
      15: new THREE.Vector3(0.22, -0.02, 0.02),
      17: new THREE.Vector3(0.16, -0.04, 0.12),
      19: new THREE.Vector3(0.26, -0.04, 0.12),
      21: new THREE.Vector3(0.26, 0.0, 0.10),
      27: new THREE.Vector3(0.11, -0.80, 0.0),
      29: new THREE.Vector3(0.11, -0.85, -0.04),
      31: new THREE.Vector3(0.11, -0.74, 0.13),
      28: new THREE.Vector3(-0.11, -0.80, 0.0),
      30: new THREE.Vector3(-0.11, -0.80, -0.05),
      32: new THREE.Vector3(-0.11, -0.94, 0.10),
    },
  });

  for (const sc of scenarios) {
    const actor = makeFreshActor();
    const { wlm, lm2d } = buildSyntheticLandmarks(sc.pts);
    solveSingleActorPose(actor, wlm, lm2d, {
      alpha: 1.0,
      snapInstant: true,
      zScale: 1.0,
      rigSignals: sc.rigSignals,
    });
    assertFiniteUnitQuats(actor, sc.name);
  }


  {
    const aYaw = makeFreshActor();
    const scBend = scenarios.find((s) => s.name === 'yaw90_forward100');
    const { wlm, lm2d } = buildSyntheticLandmarks(scBend.pts);
    solveSingleActorPose(aYaw, wlm, lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    assert.ok(aYaw.quats.midTorso.angleTo(ID_QUAT) > 0.15, 'midTorso should rotate during 100deg bend+twist');
    assert.ok(aYaw.quats.upperTorso.angleTo(ID_QUAT) > 0.15, 'upperTorso should rotate during 100deg bend+twist');

    const aNeck = makeFreshActor();
    const scNeck = scenarios.find((s) => s.name === 'neck_turn_nod');
    const lmNeck = buildSyntheticLandmarks(scNeck.pts);
    solveSingleActorPose(aNeck, lmNeck.wlm, lmNeck.lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    assert.ok(aNeck.quats.neck.angleTo(ID_QUAT) > 0.08, 'neck should articulate independently');
    assert.ok(aNeck.quats.head.angleTo(ID_QUAT) > 0.10, 'head should articulate independently');

    const aExt = makeFreshActor();
    const scExt = scenarios.find((s) => s.name === 'wrist_ankle_flexion');
    const lmExt = buildSyntheticLandmarks(scExt.pts);
    solveSingleActorPose(aExt, lmExt.wlm, lmExt.lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    assert.ok(aExt.quats.leftHand.angleTo(ID_QUAT) < 1e-4, 'leftHand is locked to identity for R15 block mesh');
    assert.ok(aExt.quats.rightHand.angleTo(ID_QUAT) < 1e-4, 'rightHand is locked to identity for R15 block mesh');
    assert.ok(aExt.quats.leftFoot.angleTo(ID_QUAT) < 1e-4, 'leftFoot is locked to identity for R15 block mesh');
    assert.ok(aExt.quats.rightFoot.angleTo(ID_QUAT) < 1e-4, 'rightFoot is locked to identity for R15 block mesh');

    const lmExtRoll = buildSyntheticLandmarks({
      ...scExt.pts,
      17: new THREE.Vector3(0.16, 0.0, 0.16),
      19: new THREE.Vector3(0.28, 0.0, 0.12),
    });
    const aExtDefaultRoll = makeFreshActor();
    solveSingleActorPose(aExtDefaultRoll, lmExtRoll.wlm, lmExtRoll.lm2d, {
      alpha: 1.0, snapInstant: true, zScale: 1.0,
    });
    const aExtZero = makeFreshActor();
    solveSingleActorPose(aExtZero, lmExtRoll.wlm, lmExtRoll.lm2d, {
      alpha: 1.0, snapInstant: true, zScale: 1.0, extremityRollBlend: 0,
    });
    for (const k of JOINT_KEYS) {
      assert.deepEqual(aExtDefaultRoll.quats[k].toArray(), aExtZero.quats[k].toArray(), `${k} must match at extremityRollBlend=0`);
    }

    const aExtBlended = makeFreshActor();
    solveSingleActorPose(aExtBlended, lmExtRoll.wlm, lmExtRoll.lm2d, {
      alpha: 1.0, snapInstant: true, zScale: 1.0, extremityRollBlend: 1,
      rigSignals: {
        hands: { L: { conf: 1, dir: [0, 0, 1], palmNormal: [-1, 0, 0] } },
        feet: { L: { conf: 1, heelToToe: [1, 0, 0], ankleUp: [0, 1, 0] } },
      },
    });
    assert.ok(aExtBlended.quats.leftHand.angleTo(ID_QUAT) > 0.01, 'leftHand should use the observed hand orientation when enabled');
    assert.ok(aExtBlended.quats.leftFoot.angleTo(ID_QUAT) > 0.01, 'leftFoot should use the observed foot orientation when enabled');

    const aClav = makeFreshActor();
    const scClav = scenarios.find((s) => s.name === 'clavicle_shrug_cross_body');
    const lmClav = buildSyntheticLandmarks(scClav.pts);
    solveSingleActorPose(aClav, lmClav.wlm, lmClav.lm2d, {
      alpha: 1.0, snapInstant: true, zScale: 1.0, rigSignals: scClav.rigSignals,
    });
    assert.ok(aClav.quats.leftClavicle.angleTo(ID_QUAT) < 1e-4, 'leftClavicle is locked to identity for R15 block mesh');
    if (typeof computeScapulaFollow === 'function' && aClav.rig?.leftUpperArm) {
      computeScapulaFollow(aClav.rig);
      const rest = aClav.rig.leftUpperArm.userData?.restPos;
      if (rest) {
        const restVec = Array.isArray(rest) ? new THREE.Vector3(...rest) : rest;
        const delta = aClav.rig.leftUpperArm.position.distanceTo(restVec);
        assert.ok(delta <= 0.045, `Scapula follow delta ${delta} exceeds 0.04m cap`);
      }
    }
  }
});

test('AC1: Smooth +/-130 deg pitch sweep across +/-90 deg has zero gimbal jumps (< 25 deg per 5 deg step)', () => {

  const actorTorso = makeFreshActor();
  let prevLower = null;
  let prevMid = null;
  let prevUpper = null;
  let maxTorsoStep = 0;
  for (let deg = -130; deg <= 130; deg += 5) {
    const qTilt = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(deg));
    const shMid = new THREE.Vector3(0, 0.52, 0).applyQuaternion(qTilt);
    const { wlm, lm2d } = buildSyntheticLandmarks({
      11: shMid.clone().add(new THREE.Vector3(0.20, 0, 0)),
      12: shMid.clone().add(new THREE.Vector3(-0.20, 0, 0)),
    });
    solveSingleActorPose(actorTorso, wlm, lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    assertFiniteUnitQuats(actorTorso, `torso_sweep_${deg}`);
    if (prevLower) {
      const dLT = THREE.MathUtils.radToDeg(prevLower.angleTo(actorTorso.quats.lowerTorso));
      const dMT = THREE.MathUtils.radToDeg(prevMid.angleTo(actorTorso.quats.midTorso));
      const dUT = THREE.MathUtils.radToDeg(prevUpper.angleTo(actorTorso.quats.upperTorso));
      maxTorsoStep = Math.max(maxTorsoStep, dLT, dMT, dUT);
      assert.ok(dLT < 25, `lowerTorso step jump ${dLT.toFixed(2)}deg at pitch=${deg}deg`);
      assert.ok(dMT < 25, `midTorso step jump ${dMT.toFixed(2)}deg at pitch=${deg}deg`);
      assert.ok(dUT < 25, `upperTorso step jump ${dUT.toFixed(2)}deg at pitch=${deg}deg`);
    }
    prevLower = actorTorso.quats.lowerTorso.clone();
    prevMid = actorTorso.quats.midTorso.clone();
    prevUpper = actorTorso.quats.upperTorso.clone();
  }


  const actorArm = makeFreshActor();
  let prevLUA = null;
  let maxArmStep = 0;
  for (let deg = -10; deg <= 175; deg += 5) {
    const rad = THREE.MathUtils.degToRad(deg);
    const dir = new THREE.Vector3(0.05, -Math.cos(rad), Math.sin(rad)).normalize();
    const sh = new THREE.Vector3(0.20, 0.52, 0.0);
    const el = sh.clone().addScaledVector(dir, 0.28);
    const wr = el.clone().addScaledVector(dir, 0.25).add(new THREE.Vector3(0, 0.04, 0.04));
    const { wlm, lm2d } = buildSyntheticLandmarks({ 11: sh, 13: el, 15: wr });
    solveSingleActorPose(actorArm, wlm, lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    assertFiniteUnitQuats(actorArm, `arm_sweep_${deg}`);
    if (prevLUA) {
      const fk = computeFkWorldQuats(actorArm.quats);
      const jump = THREE.MathUtils.radToDeg(prevLUA.angleTo(fk.leftUpperArm));
      if (jump > maxArmStep) maxArmStep = jump;
      assert.ok(jump < 25, `leftUpperArm step jump ${jump.toFixed(2)}deg at armDeg=${deg}deg`);
      prevLUA = fk.leftUpperArm.clone();
    } else {
      prevLUA = computeFkWorldQuats(actorArm.quats).leftUpperArm.clone();
    }
  }
  console.log(`[AC1 METRICS] maxQuatNormDev=${maxNormDevSeen.toExponential(2)} maxTorsoStepDeg=${maxTorsoStep.toFixed(2)} maxArmStepDeg=${maxArmStep.toFixed(2)}`);
});

test('AC2: New solver achieves >= 40% error reduction vs legacy baseline and < 8 deg mean limb error', () => {
  const dataset = [];


  {
    const lSh = new THREE.Vector3(0.20, 0.52, 0.0);
    const lEl = new THREE.Vector3(0.20, 0.80, 0.06);
    const lWr = new THREE.Vector3(0.18, 1.05, 0.08);
    const rSh = new THREE.Vector3(-0.20, 0.52, 0.0);
    const rEl = new THREE.Vector3(-0.20, 0.80, 0.06);
    const rWr = new THREE.Vector3(-0.18, 1.05, 0.08);
    dataset.push({
      name: 'overhead_reach',
      pts: {
        11: lSh, 13: lEl, 15: lWr,
        17: lWr.clone().add(new THREE.Vector3(0.0, 0.08, -0.02)),
        19: lWr.clone().add(new THREE.Vector3(0.0, 0.08, 0.04)),
        12: rSh, 14: rEl, 16: rWr,
        18: rWr.clone().add(new THREE.Vector3(0.0, 0.08, -0.02)),
        20: rWr.clone().add(new THREE.Vector3(0.0, 0.08, 0.04)),
      },
      targets: {
        leftUpperArm: lEl.clone().sub(lSh),
        leftLowerArm: lWr.clone().sub(lEl),
        rightUpperArm: rEl.clone().sub(rSh),
        rightLowerArm: rWr.clone().sub(rEl),
        leftHand: new THREE.Vector3(0, 1, 0.12),
        rightHand: new THREE.Vector3(0, 1, 0.12),
      },
    });
  }


  {
    const lHip = new THREE.Vector3(0.12, 0.0, 0.0);
    const rHip = new THREE.Vector3(-0.12, 0.0, 0.0);
    const lKnee = new THREE.Vector3(0.14, 0.10, 0.36);
    const rKnee = new THREE.Vector3(-0.14, 0.10, 0.36);
    const lAnk = new THREE.Vector3(0.13, -0.25, 0.06);
    const rAnk = new THREE.Vector3(-0.13, -0.25, 0.06);
    const lSh = new THREE.Vector3(0.20, 0.42, 0.28);
    const rSh = new THREE.Vector3(-0.20, 0.42, 0.28);
    const lEl = new THREE.Vector3(0.22, 0.24, 0.48);
    const lWr = new THREE.Vector3(0.20, 0.36, 0.68);
    dataset.push({
      name: 'deep_squat',
      pts: {
        23: lHip, 24: rHip, 25: lKnee, 26: rKnee, 27: lAnk, 28: rAnk,
        29: lAnk.clone().add(new THREE.Vector3(0, -0.04, -0.05)),
        31: lAnk.clone().add(new THREE.Vector3(0, -0.04, 0.14)),
        30: rAnk.clone().add(new THREE.Vector3(0, -0.04, -0.05)),
        32: rAnk.clone().add(new THREE.Vector3(0, -0.04, 0.14)),
        11: lSh, 12: rSh, 13: lEl, 15: lWr,
      },
      targets: {
        upperTorso: new THREE.Vector3(0, 0.42, 0.28),
        leftUpperLeg: lKnee.clone().sub(lHip),
        leftLowerLeg: lAnk.clone().sub(lKnee),
        rightUpperLeg: rKnee.clone().sub(rHip),
        rightLowerLeg: rAnk.clone().sub(rKnee),
        leftUpperArm: lEl.clone().sub(lSh),
        leftLowerArm: lWr.clone().sub(lEl),
      },
    });
  }


  {
    const rot110 = new THREE.Quaternion().setFromAxisAngle(UP_VEC, THREE.MathUtils.degToRad(110));
    const lSh = new THREE.Vector3(0.20, 0.52, 0).applyQuaternion(rot110);
    const rSh = new THREE.Vector3(-0.20, 0.52, 0).applyQuaternion(rot110);
    const lEl = lSh.clone().add(new THREE.Vector3(0.0, -0.10, 0.26));
    const lWr = lEl.clone().add(new THREE.Vector3(-0.18, 0.12, 0.14));
    const headFwd = new THREE.Vector3(0, 0, 1).applyQuaternion(rot110);
    const headMid = new THREE.Vector3(0, 0.83, 0);
    dataset.push({
      name: 'torso_twist_110',
      pts: {
        23: new THREE.Vector3(0.11, 0, 0),
        24: new THREE.Vector3(-0.11, 0, 0),
        11: lSh, 12: rSh, 13: lEl, 15: lWr,
        0: headMid.clone().addScaledVector(headFwd, 0.14),
        7: headMid.clone().add(new THREE.Vector3(0.08, 0, 0).applyQuaternion(rot110)),
        8: headMid.clone().add(new THREE.Vector3(-0.08, 0, 0).applyQuaternion(rot110)),
      },
      targets: {
        leftUpperArm: lEl.clone().sub(lSh),
        leftLowerArm: lWr.clone().sub(lEl),
        head: headFwd,
      },
      forwardKeys: new Set(['head']),
    });
  }


  {
    const lSh = new THREE.Vector3(0.20, 0.52, 0);
    const lEl = new THREE.Vector3(0.22, 0.26, 0.06);
    const lWr = new THREE.Vector3(0.22, 0.12, 0.28);
    const lHandDir = new THREE.Vector3(0.0, 0.14, 0.12).normalize();
    const lAnk = new THREE.Vector3(0.11, -0.80, 0);
    const lHeel = new THREE.Vector3(0.11, -0.85, -0.04);
    const lToe = new THREE.Vector3(0.11, -0.74, 0.13);
    dataset.push({
      name: 'wrist_ankle_articulation',
      pts: {
        11: lSh, 13: lEl, 15: lWr,
        17: lWr.clone().addScaledVector(lHandDir, 0.09).add(new THREE.Vector3(-0.02, 0, 0)),
        19: lWr.clone().addScaledVector(lHandDir, 0.09).add(new THREE.Vector3(0.02, 0, 0)),
        27: lAnk, 29: lHeel, 31: lToe,
      },
      targets: {
        leftHand: lHandDir,
        leftFoot: lToe.clone().sub(lHeel),
      },
      forwardKeys: new Set(['leftFoot']),
    });
  }


  {
    const rot90 = new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI / 2);
    const lHip = new THREE.Vector3(0.11, 0, 0).applyQuaternion(rot90);
    const rHip = new THREE.Vector3(-0.11, 0, 0).applyQuaternion(rot90);
    const rKnee = rHip.clone().add(new THREE.Vector3(0.36, 0.08, 0.0));
    const rAnk = rKnee.clone().add(new THREE.Vector3(0.35, 0.10, 0.0));
    dataset.push({
      name: 'side_profile_kick',
      pts: {
        23: lHip, 24: rHip,
        11: new THREE.Vector3(0.20, 0.52, 0).applyQuaternion(rot90),
        12: new THREE.Vector3(-0.20, 0.52, 0).applyQuaternion(rot90),
        26: rKnee, 28: rAnk,
        30: rAnk.clone().add(new THREE.Vector3(-0.04, -0.04, 0)),
        32: rAnk.clone().add(new THREE.Vector3(0.12, 0.05, 0)),
      },
      targets: {
        rightUpperLeg: rKnee.clone().sub(rHip),
        rightLowerLeg: rAnk.clone().sub(rKnee),
      },
    });
  }

  const newErrors = [];
  const legacyErrors = [];
  const limbErrorsNew = [];

  const getLocalAxis = (key, poseEntry) => {
    if (poseEntry.forwardKeys?.has(key)) return new THREE.Vector3(0, 0, 1);
    if (key === 'upperTorso' || key === 'lowerTorso' || key === 'midTorso') return UP_VEC.clone();
    return DOWN_VEC.clone();
  };

  for (const entry of dataset) {
    const actor = makeFreshActor();
    const { wlm, lm2d } = buildSyntheticLandmarks(entry.pts);
    solveSingleActorPose(actor, wlm, lm2d, { alpha: 1.0, snapInstant: true, zScale: 1.0 });
    const newFk = computeFkWorldQuats(actor.quats);
    const legQuats = legacySolveSingleActor(wlm, lm2d);
    const legFk = computeFkWorldQuats(legQuats);

    for (const [k, tgtVec] of Object.entries(entry.targets)) {
      const localAxis = getLocalAxis(k, entry);
      const newVec = localAxis.clone().applyQuaternion(newFk[k]);
      const legVec = localAxis.clone().applyQuaternion(legFk[k]);
      const eNew = angleDeg(newVec, tgtVec);
      const eLeg = angleDeg(legVec, tgtVec);
      newErrors.push(eNew);
      legacyErrors.push(eLeg);
      if (['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm', 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'].includes(k)) {
        limbErrorsNew.push(eNew);
      }
    }
  }

  const meanNew = newErrors.reduce((a, b) => a + b, 0) / newErrors.length;
  const meanLegacy = legacyErrors.reduce((a, b) => a + b, 0) / legacyErrors.length;
  const meanLimbNew = limbErrorsNew.reduce((a, b) => a + b, 0) / limbErrorsNew.length;
  const reduction = (meanLegacy - meanNew) / Math.max(1e-6, meanLegacy);
  console.log(`[AC2 METRICS] meanLegacyDeg=${meanLegacy.toFixed(2)} meanNewDeg=${meanNew.toFixed(2)} meanLimbNewDeg=${meanLimbNew.toFixed(2)} reductionPct=${(reduction * 100).toFixed(1)}%`);

  assert.ok(
    meanLimbNew < 8.0,
    `Expected new solver mean limb error < 8 deg, got ${meanLimbNew.toFixed(2)} deg (overall new=${meanNew.toFixed(2)}, legacy=${meanLegacy.toFixed(2)})`
  );
  assert.ok(
    reduction >= 0.40,
    `Expected >= 40% error reduction vs legacy baseline, got ${(reduction * 100).toFixed(1)}% (new=${meanNew.toFixed(2)} deg vs legacy=${meanLegacy.toFixed(2)} deg)`
  );
});

test('AC5: generateRobloxLuaScriptFromPayload emits complete R15 Pose hierarchy with finite CFrames', () => {
  const payload = {
    scene: 'test_r15_scene',
    maxActors: 1,
    frames: [
      {
        frame: 1,
        t: 0.0,
        actors: [
          {
            id: 0,
            root: [0.1, 0.05, -0.2],
            lt: [0.05, 0.1, 0.0],
            mt: [0.08, 0.0, 0.02],
            ut: [0.12, -0.05, 0.0],
            nk: [0.05, 0.15, 0.0],
            hd: [0.1, 0.25, -0.05],
            lc: [0.0, 0.0, 0.2],
            lua: [-0.8, 0.1, 0.3],
            lla: [-0.9, 0.0, 0.0],
            lh: [0.25, 0.1, -0.1],
            rc: [0.0, 0.0, -0.15],
            rua: [-0.4, -0.1, -0.2],
            rla: [-0.6, 0.0, 0.0],
            rh: [-0.2, -0.1, 0.1],
            lul: [-0.3, 0.0, 0.05],
            lll: [0.6, 0.0, 0.0],
            lf: [-0.25, 0.0, 0.0],
            rul: [0.2, 0.0, -0.05],
            rll: [0.4, 0.0, 0.0],
            rf: [0.20, 0.0, 0.0],
            q: {
              lt: [0.025, 0.05, 0.0, 0.9984],
              mt: [0.04, 0.0, 0.01, 0.9991],
              ut: [0.06, -0.025, 0.0, 0.9979],
              nk: [0.025, 0.075, 0.0, 0.9969],
              hd: [0.05, 0.12, -0.02, 0.9913],
              lc: [0.0, 0.0, 0.1, 0.995],
              lua: [-0.38, 0.04, 0.14, 0.9134],
              lla: [-0.435, 0.0, 0.0, 0.9004],
              lh: [0.12, 0.05, -0.05, 0.9903],
              rc: [0.0, 0.0, -0.075, 0.9972],
              rua: [-0.19, -0.05, -0.09, 0.9764],
              rla: [-0.295, 0.0, 0.0, 0.9555],
              rh: [-0.1, -0.05, 0.05, 0.9925],
              lul: [-0.15, 0.0, 0.025, 0.9884],
              lll: [0.295, 0.0, 0.0, 0.9555],
              lf: [-0.12, 0.0, 0.0, 0.9928],
              rul: [0.1, 0.0, -0.025, 0.9947],
              rll: [0.198, 0.0, 0.0, 0.9802],
              rf: [0.1, 0.0, 0.0, 0.995],
            },
          },
        ],
      },
      {
        frame: 2,
        t: 0.083,
        actors: [
          {
            id: 0,
            root: [0, 0, 0],
            lt: [0, 0, 0], mt: [0, 0, 0], ut: [0, 0, 0], nk: [0, 0, 0], hd: [0, 0, 0],
            lc: [0, 0, 0], lua: [0, 0, 0], lla: [0, 0, 0], lh: [0, 0, 0],
            rc: [0, 0, 0], rua: [0, 0, 0], rla: [0, 0, 0], rh: [0, 0, 0],
            lul: [0, 0, 0], lll: [0, 0, 0], lf: [0, 0, 0],
            rul: [0, 0, 0], rll: [0, 0, 0], rf: [0, 0, 0],
          },
        ],
      },
    ],
  };

  const lua = generateRobloxLuaScriptFromPayload(payload, 'test_r15_scene');
  assert.equal(typeof lua, 'string');
  assert.ok(lua.includes('KeyframeSequence'), 'Missing KeyframeSequence');
  assert.ok(lua.includes('"HumanoidRootPart"'), 'Missing HumanoidRootPart');

  const expectedR15Hierarchy = {
    LowerTorso: 'HumanoidRootPart',
    UpperTorso: 'LowerTorso',
    Head: 'UpperTorso',
    LeftUpperArm: 'UpperTorso',
    LeftLowerArm: 'LeftUpperArm',
    LeftHand: 'LeftLowerArm',
    RightUpperArm: 'UpperTorso',
    RightLowerArm: 'RightUpperArm',
    RightHand: 'RightLowerArm',
    LeftUpperLeg: 'LowerTorso',
    LeftLowerLeg: 'LeftUpperLeg',
    LeftFoot: 'LeftLowerLeg',
    RightUpperLeg: 'LowerTorso',
    RightLowerLeg: 'RightUpperLeg',
    RightFoot: 'RightLowerLeg',
  };



  const varToName = { hrp: 'HumanoidRootPart' };
  const detectedParents = {};


  const makePoseRegex = /(?:local\s+(\w+)\s*=\s*)?makePose\(\s*"([^"]+)"\s*,[^,]+,\s*(\w+)(?:\s*,[^)]+)?\)/g;
  for (const m of lua.matchAll(makePoseRegex)) {
    const [, varName, partName, parentVar] = m;
    if (varName) varToName[varName] = partName;
    detectedParents[partName] = varToName[parentVar] || parentVar;
  }

  for (const [part, expectedParent] of Object.entries(expectedR15Hierarchy)) {
    assert.ok(lua.includes(`"${part}"`), `Missing R15 part "${part}" in Lua output`);
    if (detectedParents[part]) {
      assert.equal(
        detectedParents[part],
        expectedParent,
        `Invalid R15 parent for ${part}: expected ${expectedParent}, got ${detectedParents[part]}`
      );
    }
  }
  assert.equal(Object.keys(detectedParents).length, 15, 'Expected all 15 R15 child Pose nodes wired');


  assert.ok(!/\b(NaN|Infinity|undefined|null)\b/.test(lua), 'Lua script contains invalid numeric literal (NaN/Infinity/undefined/null)');
  const numMatches = lua.match(/CFrame\.(?:new|Angles)\(([^)]+)\)/g) || [];
  assert.ok(numMatches.length > 0, 'Expected CFrame.new or CFrame.Angles constructors in Lua');
  for (const cfCall of numMatches) {
    assert.ok(!cfCall.includes('NaN') && !cfCall.includes('Infinity'), `Non-finite CFrame: ${cfCall}`);
  }
});






test('Phase 3: rig_config.json single source of truth contract', () => {
  assert.ok(RIG_CONFIG && typeof RIG_CONFIG === 'object');
  assert.equal(ROBLOX_STUD_SCALE, RIG_CONFIG.ROBLOX_STUD_SCALE);
  assert.equal(Object.keys(COMPACT_KEY_MAP).length, 19);
  assert.equal(R15_CORE_JOINTS.length, 15);
  assert.ok(RIG_CONFIG.boneLengths.UPPER_LEN > 0);
  assert.ok(RIG_CONFIG.boneLengths.LOWER_LEN > 0);
  assert.ok(RIG_CONFIG.anatomicalLimits.leftUpperArm);
  assert.ok(RIG_CONFIG.restPoseCalibration.smplToR15RestOffsets.leftUpperArm);
});

test('SMPL retarget preserves wrist roll and blends extremities from identity', () => {
  const q30 = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 0, 1),
    THREE.MathUtils.degToRad(30)
  );
  const originalWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => warnings.push(args);
  try {
    const fullRoll = retargetSmplToR15({ quats: { left_wrist: q30 } });
    const noRoll = retargetSmplToR15(
      { quats: { left_wrist: q30 } },
      { extremityRollBlend: 0 }
    );
    assert.ok(
      Math.abs(THREE.MathUtils.radToDeg(fullRoll.quats.leftHand.angleTo(ID_QUAT)) - 30) < 1e-3,
      'default blend should preserve the 30deg SMPL wrist rotation'
    );
    assert.ok(noRoll.quats.leftHand.angleTo(ID_QUAT) < 1e-6, 'zero blend should produce identity');
    assert.equal(warnings.length, 2, 'each retarget call should warn only once for missing joints');
  } finally {
    console.warn = originalWarn;
  }
});

test('SMPL world root is re-based to frame zero and preserves later motion', () => {
  const actor = {};
  const first = normalizeSmplRootPos(actor, [12.5, 2.4, -8.0], false);
  assert.deepEqual(first, [0, 0, 0]);

  const second = normalizeSmplRootPos(actor, [12.8, 2.45, -7.7], false);
  assert.ok(Math.abs(second[0] - 0.3) < 1e-6);
  assert.ok(Math.abs(second[1] - 0.05) < 1e-6);
  assert.ok(Math.abs(second[2] - 0.3) < 1e-6);

  const reset = normalizeSmplRootPos(actor, [20.0, 5.0, 1.0], true);
  assert.deepEqual(reset, [0, 0, 0]);
  assert.deepEqual(actor.smplRootAnchor, [20.0, 5.0, 1.0]);
});

test('SMPL retarget parses 3x3 rotation matrices and quaternion order options', () => {
  const matrixNested = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
  const matrixFlat = [0, -1, 0, 1, 0, 0, 0, 0, 1];
  const originalWarn = console.warn;
  console.warn = () => {};
  try {
    for (const matrix of [matrixNested, matrixFlat]) {
      const { quats } = retargetSmplToR15({ pelvis: matrix });
      assert.ok(
        Math.abs(THREE.MathUtils.radToDeg(quats.lowerTorso.angleTo(ID_QUAT)) - 90) < 1e-3,
        '90deg Z rotation matrix should become a 90deg quaternion'
      );
    }

    const half = Math.SQRT1_2;
    const { quats } = retargetSmplToR15(
      { pelvis: [half, 0, 0, half] },
      { quatOrder: 'wxyz' }
    );
    assert.ok(
      Math.abs(THREE.MathUtils.radToDeg(quats.lowerTorso.angleTo(ID_QUAT)) - 90) < 1e-3,
      'wxyz quaternion order should be honored when requested'
    );
  } finally {
    console.warn = originalWarn;
  }
});

test('SMPL retarget warns once when one or more requested joints are missing', () => {
  const originalWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => warnings.push(args);
  try {
    retargetSmplToR15({ quats: {} });
    assert.equal(warnings.length, 1);
    assert.match(warnings[0][0], /no input joint found/i);
  } finally {
    console.warn = originalWarn;
  }
});

test('Phase 3: SMPL -> R15 Rotation-to-Rotation retargeting (T-pose, A-pose, overhead, 90deg elbow, squat)', () => {
  const qAxis = (x, y, z, deg) =>
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(x, y, z).normalize(), THREE.MathUtils.degToRad(deg));

  const checkDir = (fk, jointKey, localAxis, expectedDir, maxErrDeg, label) => {
    const actual = localAxis.clone().applyQuaternion(fk[jointKey]).normalize();
    const err = angleDeg(actual, expectedDir);
    assert.ok(
      err <= maxErrDeg,
      `${label} ${jointKey}: expected dir (${expectedDir.toArray().map((n) => n.toFixed(2))}), got (${actual.toArray().map((n) => n.toFixed(2))}), err=${err.toFixed(2)}deg`
    );
  };


  {
    const actor = makeFreshActor();
    solveSingleActorPose(actor, null, null, { smplPose: { quats: {} }, snapInstant: true });
    assert.equal(actor.poseSource, 'smpl');
    assertFiniteUnitQuats(actor, 'smpl_t_pose');
    const fk = computeFkWorldQuats(actor.quats);
    checkDir(fk, 'lowerTorso', UP_VEC, new THREE.Vector3(0, 1, 0), 1.0, 'T-pose');
    checkDir(fk, 'upperTorso', UP_VEC, new THREE.Vector3(0, 1, 0), 1.0, 'T-pose');
    checkDir(fk, 'head', UP_VEC, new THREE.Vector3(0, 1, 0), 1.0, 'T-pose');
    checkDir(fk, 'leftUpperArm', DOWN_VEC, new THREE.Vector3(1, 0, 0), 1.0, 'T-pose');
    checkDir(fk, 'leftLowerArm', DOWN_VEC, new THREE.Vector3(1, 0, 0), 1.0, 'T-pose');
    checkDir(fk, 'rightUpperArm', DOWN_VEC, new THREE.Vector3(-1, 0, 0), 1.0, 'T-pose');
    checkDir(fk, 'rightLowerArm', DOWN_VEC, new THREE.Vector3(-1, 0, 0), 1.0, 'T-pose');
    checkDir(fk, 'leftUpperLeg', DOWN_VEC, new THREE.Vector3(0, -1, 0), 1.0, 'T-pose');
    checkDir(fk, 'rightUpperLeg', DOWN_VEC, new THREE.Vector3(0, -1, 0), 1.0, 'T-pose');
  }


  {
    const actor = makeFreshActor();
    solveSingleActorFromSmpl(actor, {
      quats: {
        left_shoulder: qAxis(0, 0, 1, -45),
        right_shoulder: qAxis(0, 0, 1, 45),
      },
    }, { snapInstant: true });
    assertFiniteUnitQuats(actor, 'smpl_a_pose');
    const fk = computeFkWorldQuats(actor.quats);
    checkDir(fk, 'leftUpperArm', DOWN_VEC, new THREE.Vector3(1, -1, 0).normalize(), 1.5, 'A-pose');
    checkDir(fk, 'rightUpperArm', DOWN_VEC, new THREE.Vector3(-1, -1, 0).normalize(), 1.5, 'A-pose');
  }


  {
    const actor = makeFreshActor();
    solveSingleActorFromSmpl(actor, {
      quats: {
        left_shoulder: qAxis(0, 0, 1, 90),
        right_shoulder: qAxis(0, 0, 1, -90),
      },
    }, { snapInstant: true });
    assertFiniteUnitQuats(actor, 'smpl_overhead');
    const fk = computeFkWorldQuats(actor.quats);
    checkDir(fk, 'leftUpperArm', DOWN_VEC, new THREE.Vector3(0, 1, 0), 1.5, 'Overhead');
    checkDir(fk, 'leftLowerArm', DOWN_VEC, new THREE.Vector3(0, 1, 0), 1.5, 'Overhead');
    checkDir(fk, 'rightUpperArm', DOWN_VEC, new THREE.Vector3(0, 1, 0), 1.5, 'Overhead');
    checkDir(fk, 'rightLowerArm', DOWN_VEC, new THREE.Vector3(0, 1, 0), 1.5, 'Overhead');
  }


  {
    const actor = makeFreshActor();
    solveSingleActorFromSmpl(actor, {
      quats: {
        left_elbow: qAxis(0, 1, 0, -90),
        right_elbow: qAxis(0, 1, 0, 90),
      },
    }, { snapInstant: true });
    assertFiniteUnitQuats(actor, 'smpl_elbow_90');
    const fk = computeFkWorldQuats(actor.quats);
    checkDir(fk, 'leftUpperArm', DOWN_VEC, new THREE.Vector3(1, 0, 0), 1.5, 'Elbow90');
    checkDir(fk, 'leftLowerArm', DOWN_VEC, new THREE.Vector3(0, 0, 1), 1.5, 'Elbow90');
    checkDir(fk, 'rightUpperArm', DOWN_VEC, new THREE.Vector3(-1, 0, 0), 1.5, 'Elbow90');
    checkDir(fk, 'rightLowerArm', DOWN_VEC, new THREE.Vector3(0, 0, 1), 1.5, 'Elbow90');
  }


  {
    const actor = makeFreshActor();
    const rotvecs = Array.from({ length: 24 }, () => [0, 0, 0]);
    rotvecs[1] = [-Math.PI / 2, 0, 0];
    rotvecs[2] = [-Math.PI / 2, 0, 0];
    rotvecs[4] = [Math.PI / 2, 0, 0];
    rotvecs[5] = [Math.PI / 2, 0, 0];
    solveSingleActorFromSmpl(actor, { rotvecs, transl: [0, -0.35, 0] }, { snapInstant: true });
    assertFiniteUnitQuats(actor, 'smpl_squat');
    const fk = computeFkWorldQuats(actor.quats);
    checkDir(fk, 'leftUpperLeg', DOWN_VEC, new THREE.Vector3(0, 0, 1), 1.5, 'Squat');
    checkDir(fk, 'leftLowerLeg', DOWN_VEC, new THREE.Vector3(0, -1, 0), 1.5, 'Squat');
    checkDir(fk, 'rightUpperLeg', DOWN_VEC, new THREE.Vector3(0, 0, 1), 1.5, 'Squat');
    checkDir(fk, 'rightLowerLeg', DOWN_VEC, new THREE.Vector3(0, -1, 0), 1.5, 'Squat');
  }
});

test('Phase 3: aimWithPole temporal pole-vector continuity near collinear singularity', () => {
  const targetDir = new THREE.Vector3(0, -1, 0);
  const prevPole = new THREE.Vector3(0, 0, 1);
  let prevQ = aimWithPole(DOWN_VEC, targetDir, new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -0.8, 0.6), prevPole);


  const noisyPoles = [
    new THREE.Vector3(0, -0.96, 0.25),
    new THREE.Vector3(0, -0.99, 0.08),
    new THREE.Vector3(0, -1.00, 0.00),
    new THREE.Vector3(0, -0.99, -0.06),
    new THREE.Vector3(0, -0.98, 0.04),
  ];

  for (const pole of noisyPoles) {
    const q = aimWithPole(DOWN_VEC, targetDir, new THREE.Vector3(0, 0, 1), pole, prevPole);
    const stepDeg = THREE.MathUtils.radToDeg(prevQ.angleTo(q));
    assert.ok(stepDeg < 15.0, `Expected smooth pole continuity near collinearity, got jump ${stepDeg.toFixed(2)}deg`);
    prevQ = q;
  }
});

test('Phase 3: arm_humanize bypasses SMPL and applies soft torso push-out only for keypoints3d', () => {

  const smplActor = makeFreshActor();
  solveSingleActorFromSmpl(smplActor, { quats: {} }, { snapInstant: true });
  const beforeQ = smplActor.quats.leftUpperArm.clone();
  const repSmpl = humanizeActorArms(smplActor);
  assert.equal(repSmpl.changed, false);
  assert.equal(repSmpl.left, 'smpl_bypass');
  assert.ok(smplActor.quats.leftUpperArm.angleTo(beforeQ) < 1e-6);


  const kpActor = makeFreshActor();
  kpActor.poseSource = 'keypoints3d';

  kpActor.quats.leftUpperArm = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.95);
  kpActor.quats.leftLowerArm = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.4);
  const repKp = humanizeActorArms(kpActor);
  assert.equal(repKp.left, 'soft_push');
  assert.equal(repKp.changed, true);
  assertFiniteUnitQuats(kpActor, 'soft_push_arm');
});

test('Phase 2 (JS): QuaternionOneEuroFilter crosses +/-pi with sign flips without spikes', () => {
  const flt = new QuaternionOneEuroFilter(1.0, 0.8, 1.0);
  const dt = 1 / 30;
  let prev = null;
  for (let i = 0; i < 120; i++) {
    const ang = (i / 30) * Math.PI;
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), ang);
    if (i % 5 === 0) q.set(-q.x, -q.y, -q.z, -q.w);
    const out = flt.filter(q, i * dt);
    if (prev) {
      const stepDeg = THREE.MathUtils.radToDeg(prev.angleTo(out));
      assert.ok(stepDeg <= 15.0, `JS QuaternionOneEuroFilter spike ${stepDeg.toFixed(2)}deg at frame ${i}`);
    }
    prev = out;
  }
});

test('angular velocity gate rejects a one-frame jump and accepts a consecutive confirmation', () => {
  const gate = new QuaternionAngularVelocityGate(25);
  const rest = new THREE.Quaternion();
  const raised = new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI / 2);
  const dt = 1 / 30;

  assert.ok(gate.filter(rest, 0).angleTo(rest) < 1e-8);
  const rejected = gate.filter(raised, dt);
  assert.ok(rejected.angleTo(rest) < 1e-8, 'An unconfirmed angular jump must hold the last accepted pose');

  const confirmed = gate.filter(raised, 2 * dt);
  assert.ok(confirmed.angleTo(raised) < 1e-8, 'A consecutive matching frame must confirm the new pose');
});

test('SMPL frame pipeline gates quaternion spikes before One-Euro filtering', () => {
  const actor = makeFreshActor();
  const dt = 1 / 30;
  const makeFrame = (t, angle) => {
    const quats = Object.fromEntries(JOINT_KEYS.map((key) => [key, [0, 0, 0, 1]]));
    quats.lowerTorso = new THREE.Quaternion().setFromAxisAngle(UP_VEC, angle).toArray();
    return {
      source: 'smpl',
      t,
      actors: [{ id: 0, smplPose: { quats } }],
    };
  };

  solveFrameActorsV2([actor], makeFrame(0, 0), {
    maxAllowed: 1, snapInstant: true, isCut: true, applyOneEuro: false,
  });
  solveFrameActorsV2([actor], makeFrame(dt, Math.PI / 2), {
    maxAllowed: 1, snapInstant: true, applyOneEuro: false,
  });
  assert.ok(actor.quats.lowerTorso.angleTo(new THREE.Quaternion()) < 1e-8);

  solveFrameActorsV2([actor], makeFrame(2 * dt, Math.PI / 2), {
    maxAllowed: 1, snapInstant: true, applyOneEuro: false,
  });
  assert.ok(
    actor.quats.lowerTorso.angleTo(new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI / 2)) < 1e-8
  );
});

test('Phase 3 regression: flat 69-float SMPL body_pose, non-unit aimWithPole poleDir, and cross-body arm_humanize clearance', () => {

  const flat69 = new Array(69).fill(0);
  flat69[0] = -Math.PI / 2;
  flat69[9] = Math.PI / 2;
  const res69 = retargetSmplToR15({ body_pose: flat69 });
  const legAng = THREE.MathUtils.radToDeg(res69.quats.leftUpperLeg.angleTo(ID_QUAT));
  assert.ok(Math.abs(legAng - 90.0) < 1.5, `Expected 90deg leftUpperLeg from flat 69-float body_pose, got ${legAng.toFixed(2)}deg`);


  const qWithPrev = aimWithPole(DOWN_VEC, new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0.15, 0, 0), new THREE.Vector3(0, 0, 1));
  const qNoPrev = aimWithPole(DOWN_VEC, new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0.15, 0, 0), null);
  const scaleErr = THREE.MathUtils.radToDeg(qWithPrev.angleTo(qNoPrev));
  assert.ok(scaleErr < 1e-3, `aimWithPole non-unit perpendicular poleDir drifted by ${scaleErr.toFixed(3)}deg`);


  const kpActor = makeFreshActor();
  kpActor.poseSource = 'keypoints3d';
  kpActor.quats.leftUpperArm = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.95);
  kpActor.quats.leftLowerArm = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.35);
  const BL = RIG_CONFIG.boneLengths;
  const TE = RIG_CONFIG.torsoEllipsoid;
  const torsoDist = (p) => {
    if (p.y < -0.32 || p.y > 0.50) return 2.0;
    const y = p.y - TE.chestY;
    return Math.sqrt((p.x * p.x) / (TE.rx * TE.rx) + (y * y) / (TE.ry * TE.ry) + (p.z * p.z) / (TE.rz * TE.rz));
  };
  const minArmDist = (a) => {
    const sh = new THREE.Vector3(BL.clavicleOffset[0] + BL.upperArmRestOffset[0], 0.46, 0);
    const el = sh.clone().add(new THREE.Vector3(0, -BL.UPPER_ARM_LEN, 0).applyQuaternion(a.quats.leftUpperArm));
    const wr = el.clone().add(new THREE.Vector3(0, -BL.LOWER_ARM_LEN, 0).applyQuaternion(a.quats.leftUpperArm.clone().multiply(a.quats.leftLowerArm)));
    let m = 2.0;
    for (let i = 1; i <= 5; i++) {
      m = Math.min(m, torsoDist(sh.clone().lerp(el, i / 6)), torsoDist(el.clone().lerp(wr, i / 6)));
    }
    return m;
  };
  const beforeDist = minArmDist(kpActor);
  assert.ok(beforeDist < 0.5, `Expected deep initial penetration, got ${beforeDist.toFixed(3)}`);
  const rep = humanizeActorArms(kpActor);
  assert.equal(rep.left, 'soft_push');
  const afterDist = minArmDist(kpActor);
  assert.ok(afterDist >= 0.85, `Expected torso clearance >= 0.85 after soft push-out, got ${afterDist.toFixed(3)}`);
  assertFiniteUnitQuats(kpActor, 'cross_body_clearance');
});

test('Phase 1a: Confidence-aware Pose Hold holds occluded arm for 10 frames, decays after 18, and resets on isCut', () => {
  const actor = makeFreshActor();
  const raisedPts = {
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  };
  const lmRaised = buildSyntheticLandmarks(raisedPts, { 11: 0.95, 13: 0.95, 15: 0.95 });
  for (let i = 0; i < 3; i++) {
    solveSingleActorPose(actor, lmRaised.wlm, lmRaised.lm2d, { alpha: 1.0, snapInstant: true, isCut: false, zScale: 1.0 });
  }
  const qRaisedUA = actor.quats.leftUpperArm.clone();
  const qRaisedLA = actor.quats.leftLowerArm.clone();
  assert.equal(actor.groupConfidence.leftArm.state, 'observed');
  assert.ok(
    qRaisedUA.angleTo(new THREE.Quaternion()) > 0.4,
    `Expected raised leftUpperArm > 0.4 rad from identity, got ${qRaisedUA.angleTo(new THREE.Quaternion()).toFixed(4)}`
  );

  const lmOccluded = buildSyntheticLandmarks(raisedPts, { 11: 0.05, 13: 0.05, 15: 0.05 });
  for (let i = 0; i < 10; i++) {
    solveSingleActorPose(actor, lmOccluded.wlm, lmOccluded.lm2d, { alpha: 0.4, snapInstant: false, isCut: false, zScale: 1.0 });
  }
  assert.equal(actor.groupConfidence.leftArm.state, 'held');
  assert.equal(actor.groupConfidence.leftArm.missedFrames, 10);
  assert.ok(
    actor.quats.leftUpperArm.angleTo(qRaisedUA) < 0.05,
    `Expected held leftUpperArm within 0.05 rad of qRaisedUA, got ${actor.quats.leftUpperArm.angleTo(qRaisedUA).toFixed(4)}`
  );
  assert.ok(
    actor.quats.leftLowerArm.angleTo(qRaisedLA) < 0.05,
    `Expected held leftLowerArm within 0.05 rad of qRaisedLA, got ${actor.quats.leftLowerArm.angleTo(qRaisedLA).toFixed(4)}`
  );

  for (let i = 0; i < 10; i++) {
    solveSingleActorPose(actor, lmOccluded.wlm, lmOccluded.lm2d, { alpha: 0.4, snapInstant: false, isCut: false, zScale: 1.0 });
  }
  assert.equal(actor.groupConfidence.leftArm.state, 'decaying');
  assert.equal(actor.groupConfidence.leftArm.missedFrames, 20);
  assert.ok(
    actor.quats.leftUpperArm.angleTo(qRaisedUA) > 0.05,
    `Expected decaying leftUpperArm > 0.05 rad from qRaisedUA, got ${actor.quats.leftUpperArm.angleTo(qRaisedUA).toFixed(4)}`
  );

  solveSingleActorPose(actor, lmOccluded.wlm, lmOccluded.lm2d, { alpha: 0.4, snapInstant: true, isCut: true, zScale: 1.0 });
  assert.equal(actor.groupConfidence.leftArm.state, 'rest');
  assert.equal(actor.groupConfidence.leftArm.missedFrames, 1);
  assert.ok(
    actor.quats.leftUpperArm.angleTo(qRaisedUA) > 0.3,
    `Expected reset leftUpperArm > 0.3 rad from qRaisedUA, got ${actor.quats.leftUpperArm.angleTo(qRaisedUA).toFixed(4)}`
  );
});

test('Step 1: segmentFramesIntoShots splits 15 frames into 3 independent shots (CLOSEUP, MEDIUM, FULL)', () => {
  const makeLm2d = (mode) => {
    const arr = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.0 }));
    const setVis = (idx, x, y, vis = 0.95) => { arr[idx] = { x, y, visibility: vis }; };
    // Head + Shoulders
    setVis(0, 0.5, 0.2);
    setVis(11, 0.4, 0.35);
    setVis(12, 0.6, 0.35);
    if (mode === 'MEDIUM' || mode === 'FULL') {
      setVis(23, 0.42, 0.55);
      setVis(24, 0.58, 0.55);
    }
    if (mode === 'FULL') {
      setVis(25, 0.42, 0.72);
      setVis(26, 0.58, 0.72);
      setVis(27, 0.42, 0.88);
      setVis(28, 0.58, 0.88);
    }
    return arr;
  };

  const frames = [];
  for (let i = 0; i < 5; i++) frames.push({ lm2d: makeLm2d('CLOSEUP') });
  for (let i = 0; i < 5; i++) frames.push({ lm2d: makeLm2d('MEDIUM'), cut: i === 0 });
  for (let i = 0; i < 5; i++) frames.push({ lm2d: makeLm2d('FULL'), cut: i === 0 });

  const shots = segmentFramesIntoShots(frames);
  assert.equal(shots.length, 3);
  assert.deepEqual(shots.map((s) => s.shotId), [0, 1, 2]);
  assert.deepEqual(shots.map((s) => s.dominantType), ['CLOSEUP', 'MEDIUM', 'FULL']);
  for (let i = 0; i < 5; i++) {
    assert.equal(frames[i].shotId, 0);
    assert.equal(frames[i].shotType, 'CLOSEUP');
  }
  for (let i = 5; i < 10; i++) {
    assert.equal(frames[i].shotId, 1);
    assert.equal(frames[i].shotType, 'MEDIUM');
  }
  for (let i = 10; i < 15; i++) {
    assert.equal(frames[i].shotId, 2);
    assert.equal(frames[i].shotType, 'FULL');
  }
});

test('Step 2: shotType CLOSEUP holds raised leftArm against noisy off-frame landmarks while head updates', () => {
  const actor = makeFreshActor();
  const lmFull = buildSyntheticLandmarks({
    0: new THREE.Vector3(0.0, 0.78, 0.25),
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  }, { 0: 0.95, 11: 0.95, 13: 0.95, 15: 0.95 });

  for (let i = 0; i < 3; i++) {
    solveSingleActorPose(actor, lmFull.wlm, lmFull.lm2d, {
      alpha: 1.0,
      snapInstant: true,
      isCut: false,
      zScale: 1.0,
      shotType: 'FULL',
    });
  }
  const qRaisedUA = actor.quats.leftUpperArm.clone();
  const qHeadBefore = actor.quats.head.clone();
  assert.equal(actor.groupConfidence.leftArm.state, 'observed');

  const lmCloseupNoisy = buildSyntheticLandmarks({
    0: new THREE.Vector3(0.18, 0.76, 0.12),
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.45, 0.15, -0.35),
    15: new THREE.Vector3(0.55, 0.05, -0.40),
  }, { 0: 0.95, 11: 0.90, 13: 0.90, 15: 0.90 });

  for (let i = 0; i < 5; i++) {
    solveSingleActorPose(actor, lmCloseupNoisy.wlm, lmCloseupNoisy.lm2d, {
      alpha: 0.6,
      snapInstant: false,
      isCut: false,
      zScale: 1.0,
      shotType: 'CLOSEUP',
    });
  }
  assert.equal(actor.groupConfidence.head.state, 'observed');
  assert.ok(
    actor.quats.head.angleTo(qHeadBefore) > 0.05,
    `Expected head to rotate in CLOSEUP, got ${actor.quats.head.angleTo(qHeadBefore).toFixed(4)}`
  );
  assert.equal(actor.groupConfidence.leftArm.state, 'held');
  assert.ok(
    actor.quats.leftUpperArm.angleTo(qRaisedUA) < 0.05,
    `Expected leftUpperArm held within 0.05 rad in CLOSEUP, got ${actor.quats.leftUpperArm.angleTo(qRaisedUA).toFixed(4)}`
  );
});

test('Step 2: torso group holds for 8 occluded frames and resets to rest on isCut', () => {
  const actor = makeFreshActor();
  const lmObserved = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.22, 0.52, 0.0),
    12: new THREE.Vector3(-0.22, 0.52, 0.0),
    23: new THREE.Vector3(0.14, 0.0, 0.0),
    24: new THREE.Vector3(-0.14, 0.0, 0.0),
  }, { 11: 0.95, 12: 0.95, 23: 0.95, 24: 0.95 });

  for (let i = 0; i < 3; i++) {
    solveSingleActorPose(actor, lmObserved.wlm, lmObserved.lm2d, {
      alpha: 1.0,
      snapInstant: true,
      isCut: false,
      zScale: 1.0,
      shotType: 'FULL',
    });
  }
  assert.equal(actor.groupConfidence.torso.state, 'observed');

  const lmOccluded = buildSyntheticLandmarks({}, { 11: 0.05, 12: 0.05, 23: 0.05, 24: 0.05 });
  for (let i = 0; i < 8; i++) {
    solveSingleActorPose(actor, lmOccluded.wlm, lmOccluded.lm2d, {
      alpha: 0.4,
      snapInstant: false,
      isCut: false,
      zScale: 1.0,
      shotType: 'FULL',
    });
  }
  assert.equal(actor.groupConfidence.torso.state, 'held');
  assert.equal(actor.groupConfidence.torso.missedFrames, 8);

  solveSingleActorPose(actor, lmOccluded.wlm, lmOccluded.lm2d, {
    alpha: 0.4,
    snapInstant: true,
    isCut: true,
    zScale: 1.0,
    shotType: 'FULL',
  });
  assert.equal(actor.groupConfidence.torso.state, 'rest');
  assert.equal(actor.groupConfidence.torso.missedFrames, 1);
});

test('Step 3: updateShotRootPos holds zWorld steady when zConf < 0.45', () => {
  const actor = makeFreshActor();
  const [, , zInit] = updateShotRootPos(actor, {
    anchorX: 0.5,
    anchorY: 0.55,
    shWidth2d: 0.25,
    torsoH2d: 0.30,
    zRaw: -1.2,
    hasHips: true,
    hasShoulders: true,
    zConf: 0.9,
    isExtremeCloseUp: false,
    squatDrop: 0,
  });
  assert.ok(Math.abs(zInit - (-1.2)) < 1e-6);

  const [, , zHeld] = updateShotRootPos(actor, {
    anchorX: 0.52,
    anchorY: 0.55,
    shWidth2d: 0.25,
    torsoH2d: 0.30,
    zRaw: 0.8,
    hasHips: true,
    hasShoulders: true,
    zConf: 0.2,
    isExtremeCloseUp: false,
    squatDrop: 0,
  });
  assert.equal(zHeld, zInit);
});

test('Step 3: resetShotRootState clears shotRoot on isCut so new shot does not carry old xWorld/zWorld', () => {
  const actor = makeFreshActor();
  const [x1, , z1] = updateShotRootPos(actor, {
    anchorX: 0.85,
    anchorY: 0.55,
    shWidth2d: 0.22,
    torsoH2d: 0.28,
    zRaw: -1.5,
    hasHips: true,
    hasShoulders: true,
    zConf: 0.9,
    isExtremeCloseUp: false,
    squatDrop: 0,
  });
  assert.ok(x1 > 1.0 && z1 < -1.0);

  resetShotRootState(actor);
  assert.equal(actor.shotRoot, null);

  const [x2, , z2] = updateShotRootPos(actor, {
    anchorX: 0.2,
    anchorY: 0.55,
    shWidth2d: 0.22,
    torsoH2d: 0.28,
    zRaw: 0.4,
    hasHips: true,
    hasShoulders: true,
    zConf: 0.9,
    isExtremeCloseUp: false,
    squatDrop: 0,
  });
  assert.ok(x2 < -1.0, `Expected new shot x2 < -1.0 without carry-over, got ${x2}`);
  assert.ok(Math.abs(z2 - 0.4) < 1e-6, `Expected new shot z2 == 0.4, got ${z2}`);
});

test('Step 4: chooseFrontBackCandidate keeps prevSide and marks ambiguous when scoreDiff < 0.18', () => {
  const actor = makeFreshActor();
  resetLimbHypotheses(actor);
  actor.limbSideState.leftArm = 'front';

  const candFront = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.1, 0.3, 0.25),
    elbowPos3D: new THREE.Vector3(0.25, 0.4, 0.1),
    reprojectErr2D: 0.20,
    limitPenalty: 0.0,
  };
  const candBack = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.1, 0.3, -0.25),
    elbowPos3D: new THREE.Vector3(0.25, 0.4, -0.1),
    reprojectErr2D: 0.05,
    limitPenalty: 0.0,
  };

  const res = chooseFrontBackCandidate(actor, 'leftArm', candFront, candBack, {
    torsoEllipsoid: { cx: 0, cy: 0.25, cz: 0, rx: 0.22, ry: 0.34, rz: 0.14 },
  });
  assert.equal(res.side, 'front');
  assert.equal(res.ambiguous, true);
  assert.ok(res.scoreDiff < 0.18);
});

test('Step 4: chooseFrontBackCandidate respects userOverride = back even when candFront is better', () => {
  const actor = makeFreshActor();
  resetLimbHypotheses(actor);

  const candFront = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.1, 0.3, 0.25),
    elbowPos3D: new THREE.Vector3(0.25, 0.4, 0.1),
    reprojectErr2D: 0.0,
    limitPenalty: 0.0,
  };
  const candBack = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.1, 0.3, -0.25),
    elbowPos3D: new THREE.Vector3(0.25, 0.4, -0.1),
    reprojectErr2D: 2.0,
    limitPenalty: 1.0,
  };

  const res = chooseFrontBackCandidate(actor, 'leftArm', candFront, candBack, {
    userOverride: 'back',
  });
  assert.equal(res.side, 'back');
  assert.equal(res.ambiguous, false);
});

test('BlockyArm: arm hanging straight down -Y produces identity qUpper and qLower', () => {
  const sh = new THREE.Vector3(0.2, 0.5, 0);
  const el = new THREE.Vector3(0.2, 0.2, 0);
  const wr = new THREE.Vector3(0.2, -0.1, 0);
  const res = solveBlockyArmBasis(sh, el, wr, new THREE.Quaternion());
  assert.ok(res.qUpper.angleTo(ID_QUAT) < 0.05, `Expected qUpper near identity, got ${res.qUpper.angleTo(ID_QUAT).toFixed(4)}`);
  assert.ok(res.qLower.angleTo(ID_QUAT) < 0.05, `Expected qLower near identity, got ${res.qLower.angleTo(ID_QUAT).toFixed(4)}`);
});

test('BlockyArm: 90deg forward elbow bend keeps qUpper near identity and bends qLower 1.2..1.7 rad', () => {
  const sh = new THREE.Vector3(0.2, 0.5, 0);
  const el = new THREE.Vector3(0.2, 0.2, 0);
  const wr = new THREE.Vector3(0.2, 0.2, 0.3);
  const res = solveBlockyArmBasis(sh, el, wr, new THREE.Quaternion());
  assert.ok(res.qUpper.angleTo(ID_QUAT) < 0.05, `Expected qUpper not flipped, got ${res.qUpper.angleTo(ID_QUAT).toFixed(4)}`);
  const bendAngle = res.qLower.angleTo(ID_QUAT);
  assert.ok(bendAngle >= 1.2 && bendAngle <= 1.7, `Expected qLower bend in [1.2, 1.7] rad, got ${bendAngle.toFixed(4)}`);
});

test('BlockyArm: isLandmarkInFrame blocks off-screen elbow (x=1.25) even with visibility=0.99', () => {
  const actor = makeFreshActor();
  const lmIn = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  }, { 11: 0.99, 13: 0.99, 15: 0.99 });

  for (let i = 0; i < 3; i++) {
    solveSingleActorPose(actor, lmIn.wlm, lmIn.lm2d, { alpha: 1.0, snapInstant: true, isCut: false, zScale: 1.0 });
  }
  assert.equal(actor.groupConfidence.leftArm.state, 'observed');

  const lmOut = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  }, { 11: 0.99, 13: 0.99, 15: 0.99 });
  lmOut.lm2d[13].x = 1.25;
  assert.equal(isLandmarkInFrame(lmOut.lm2d, 13), false);

  solveSingleActorPose(actor, lmOut.wlm, lmOut.lm2d, { alpha: 0.5, snapInstant: false, isCut: false, zScale: 1.0 });
  assert.equal(actor.groupConfidence.leftArm.state, 'held');
});

test('Step 4: chooseFrontBackCandidate penalizes torso-penetrating candidate vs outside-torso candidate', () => {
  const actor = makeFreshActor();
  resetLimbHypotheses(actor);
  actor.limbSideState.leftArm = 'front';

  const candInside = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.0, 0.25, 0.0),
    elbowPos3D: new THREE.Vector3(0.05, 0.25, 0.02),
    reprojectErr2D: 0.0,
    limitPenalty: 0.0,
  };
  const candOutside = {
    qUpper: new THREE.Quaternion(),
    qLower: new THREE.Quaternion(),
    wristPos3D: new THREE.Vector3(0.0, 0.25, -0.30),
    elbowPos3D: new THREE.Vector3(0.25, 0.35, -0.20),
    reprojectErr2D: 0.0,
    limitPenalty: 0.0,
  };

  const res = chooseFrontBackCandidate(actor, 'leftArm', candInside, candOutside, {
    torsoEllipsoid: { cx: 0, cy: 0.25, cz: 0, rx: 0.22, ry: 0.34, rz: 0.14 },
  });
  assert.equal(res.side, 'back');
  assert.equal(res.ambiguous, false);
});

test('BlockyArm: arm hanging straight down -Y produces identity qUpper and qLower', () => {
  const sh = new THREE.Vector3(0.2, 0.5, 0);
  const el = new THREE.Vector3(0.2, 0.2, 0);
  const wr = new THREE.Vector3(0.2, -0.1, 0);
  const res = solveBlockyArmBasis(sh, el, wr, new THREE.Quaternion());
  assert.ok(res.qUpper.angleTo(ID_QUAT) < 0.05, `Expected qUpper near identity, got ${res.qUpper.angleTo(ID_QUAT).toFixed(4)}`);
  assert.ok(res.qLower.angleTo(ID_QUAT) < 0.05, `Expected qLower near identity, got ${res.qLower.angleTo(ID_QUAT).toFixed(4)}`);
});

test('BlockyArm: 90deg forward elbow bend keeps qUpper near identity and bends qLower 1.2..1.7 rad', () => {
  const sh = new THREE.Vector3(0.2, 0.5, 0);
  const el = new THREE.Vector3(0.2, 0.2, 0);
  const wr = new THREE.Vector3(0.2, 0.2, 0.3);
  const res = solveBlockyArmBasis(sh, el, wr, new THREE.Quaternion());
  assert.ok(res.qUpper.angleTo(ID_QUAT) < 0.05, `Expected qUpper not flipped, got ${res.qUpper.angleTo(ID_QUAT).toFixed(4)}`);
  const bendAngle = res.qLower.angleTo(ID_QUAT);
  assert.ok(bendAngle >= 1.2 && bendAngle <= 1.7, `Expected qLower bend in [1.2, 1.7] rad, got ${bendAngle.toFixed(4)}`);
});

test('BlockyArm: isLandmarkInFrame blocks off-screen elbow (x=1.25) even with visibility=0.99', () => {
  const actor = makeFreshActor();
  const lmIn = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  }, { 11: 0.99, 13: 0.99, 15: 0.99 });

  for (let i = 0; i < 3; i++) {
    solveSingleActorPose(actor, lmIn.wlm, lmIn.lm2d, { alpha: 1.0, snapInstant: true, isCut: false, zScale: 1.0 });
  }
  assert.equal(actor.groupConfidence.leftArm.state, 'observed');

  const lmOut = buildSyntheticLandmarks({
    11: new THREE.Vector3(0.20, 0.52, 0.0),
    13: new THREE.Vector3(0.22, 0.68, 0.25),
    15: new THREE.Vector3(0.22, 0.85, 0.35),
  }, { 11: 0.99, 13: 0.99, 15: 0.99 });
  lmOut.lm2d[13].x = 1.25;
  assert.equal(isLandmarkInFrame(lmOut.lm2d, 13), false);

  solveSingleActorPose(actor, lmOut.wlm, lmOut.lm2d, { alpha: 0.5, snapInstant: false, isCut: false, zScale: 1.0 });
  assert.equal(actor.groupConfidence.leftArm.state, 'held');
});

test('Phase 1 Contract: stable actor_id across reorder, occlusion return, phantom rejection, cut reset & crossing ambiguity', () => {
  const mkTracks = () => [0, 1, 2, 3].map((s) => ({ slot: s, x: 0.5, y: 0.5, h: 0.5, used: false, misses: 0, backendActorId: null }));
  const tracks = mkTracks();

  // 1. Initial frame with A1 (id=0, left) and A2 (id=1, right)
  const d0 = { actor_id: 0, bbox: [100, 100, 220, 400] };
  const d1 = { actor_id: 1, bbox: [320, 140, 420, 400] };
  const s0 = assignSlotsFromBackendIds([d0, d1], tracks, 2, true);
  assert.equal(s0[0]?.actor_id, 0);
  assert.equal(s0[1]?.actor_id, 1);
  assert.equal(s0[0]?.idAmbiguous, false);

  // 2. Detector reverses order -> slots MUST stay pinned to actor_id
  const s1 = assignSlotsFromBackendIds([
    { actor_id: 1, bbox: [322, 140, 422, 400] },
    { actor_id: 0, bbox: [102, 100, 222, 400] },
  ], tracks, 2, false);
  assert.equal(s1[0]?.actor_id, 0);
  assert.equal(s1[1]?.actor_id, 1);

  // 3. Actor 0 disappears for 5 frames, then returns -> still slot 0, no phantom
  for (let i = 0; i < 5; i++) {
    const sMiss = assignSlotsFromBackendIds([{ actor_id: 1, bbox: [322, 140, 422, 400] }], tracks, 2, false);
    assert.equal(sMiss[0], null);
    assert.equal(sMiss[1]?.actor_id, 1);
  }
  const sRet = assignSlotsFromBackendIds([
    { actor_id: 0, bbox: [105, 100, 225, 400] },
    { actor_id: 1, bbox: [322, 140, 422, 400] },
  ], tracks, 2, false);
  assert.equal(sRet[0]?.actor_id, 0);
  assert.equal(sRet[1]?.actor_id, 1);

  // 4. Phantom empty-landmark detection rejected
  assert.equal(isValidActorDetection({ actor_id: 0, wlm: [] }), false);
  const sPhant = assignSlotsFromBackendIds([{ actor_id: 0, wlm: [] }], tracks, 2, false);
  assert.equal(sPhant[0], null);

  // 5. Crossing overlap (IoU >= 0.35) -> flagged idAmbiguous = true instead of silent swap
  const sCross = assignSlotsFromBackendIds([
    { actor_id: 0, bbox: [200, 100, 320, 400] },
    { actor_id: 1, bbox: [215, 110, 330, 400] },
  ], tracks, 2, false);
  assert.equal(sCross[0]?.idAmbiguous, true);
  assert.equal(sCross[1]?.idAmbiguous, true);

  // 6. Hard cut resets tracks & clears ambiguity
  const sCut = assignSlotsFromBackendIds([
    { actor_id: 5, bbox: [100, 100, 220, 400] },
  ], tracks, 2, true);
  assert.equal(sCut[0]?.actor_id, 5);
  assert.equal(sCut[0]?.idAmbiguous, false);
  assert.equal(tracks[1].backendActorId, null);

  // 7. Normalized contract carries required fields
  const c = normalizeActorFrameContract({ t: 1.5, cut: false, shotId: 2, shotType: 'MEDIUM' }, 0, { id: 5, poseSource: 'keypoints3d' }, sCut[0], {});
  assert.equal(c.actor_id, 5);
  assert.equal(c.shotId, 2);
  assert.equal(c.shotType, 'MEDIUM');
  assert.equal(c.idAmbiguous, false);
});

test('Phase 2: zoom, pan, and kneeling do not trigger false shot cuts; explicit hard cut splits shots', () => {
  const mkLm = (cx, yTop, yBot) => {
    const arr = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.0 }));
    const h = yBot - yTop;
    arr[0]  = { x: cx, y: yTop, z: 0, visibility: 0.95 };
    arr[11] = { x: cx + 0.08, y: yTop + h * 0.22, z: 0, visibility: 0.95 };
    arr[12] = { x: cx - 0.08, y: yTop + h * 0.22, z: 0, visibility: 0.95 };
    arr[23] = { x: cx + 0.05, y: yTop + h * 0.52, z: 0, visibility: 0.95 };
    arr[24] = { x: cx - 0.05, y: yTop + h * 0.52, z: 0, visibility: 0.95 };
    arr[25] = { x: cx + 0.05, y: yTop + h * 0.76, z: 0, visibility: 0.95 };
    arr[26] = { x: cx - 0.05, y: yTop + h * 0.76, z: 0, visibility: 0.95 };
    arr[27] = { x: cx + 0.05, y: yBot, z: 0, visibility: 0.95 };
    arr[28] = { x: cx - 0.05, y: yBot, z: 0, visibility: 0.95 };
    return arr;
  };
  const frames = [
    // Standing -> smooth pan -> kneel (same x, shorter height) -> stand back up (ALL shot 0)
    { t: 0.0, cut: false, landmarks: [mkLm(0.45, 0.15, 0.85)] },
    { t: 0.1, cut: false, landmarks: [mkLm(0.48, 0.15, 0.85)] },
    { t: 0.2, cut: false, landmarks: [mkLm(0.49, 0.42, 0.85)] }, // kneel (~39% shorter, same cx)
    { t: 0.3, cut: false, landmarks: [mkLm(0.49, 0.46, 0.85)] }, // deeper kneel
    { t: 0.4, cut: false, landmarks: [mkLm(0.48, 0.18, 0.85)] }, // stand up
    // Hard cut to new shot (shot 1)
    { t: 0.5, cut: true,  landmarks: [mkLm(0.65, 0.10, 0.90)] },
    { t: 0.6, cut: false, landmarks: [mkLm(0.65, 0.10, 0.90)] },
  ];
  const shots = segmentFramesIntoShots(frames);
  assert.equal(shots.length, 2, `Expected 2 shots, got ${shots.length}`);
  for (let i = 0; i < 5; i++) assert.equal(frames[i].shotId, 0, `Frame ${i} should remain in shot 0`);
  assert.equal(frames[5].shotId, 1);
  assert.equal(frames[6].shotId, 1);
});

test('Phase 3 & 5: Kneeling floor grounding prevents sinking below y=0 and OpenRig 2-Bone IK hits crossed-chest target', () => {
  const actor = makeFreshActor();
  const lmKneel = buildSyntheticLandmarks({
    25: new THREE.Vector3(0.14, -0.26, 0.32),
    26: new THREE.Vector3(-0.14, -0.26, 0.32),
    27: new THREE.Vector3(0.12, -0.44, -0.04),
    28: new THREE.Vector3(-0.12, -0.44, -0.04),
  });
  solveSingleActorPose(actor, lmKneel.wlm, lmKneel.lm2d, { alpha: 1.0, snapInstant: true, isCut: true, zScale: 1.0 });
  const BL = RIG_CONFIG.boneLengths;
  const rootY = BL.baseRootY + actor.pose.rootPos[1];
  const hipL = new THREE.Vector3(BL.hipOffset[0], rootY + BL.hipOffset[1], 0);
  const qLLU = actor.quats.lowerTorso.clone().multiply(actor.quats.leftUpperLeg);
  const kneeL = hipL.clone().add(new THREE.Vector3(0, -BL.UPPER_LEG_LEN, 0).applyQuaternion(qLLU));
  const footL = kneeL.clone().add(new THREE.Vector3(0, -BL.LOWER_LEG_LEN, 0).applyQuaternion(qLLU.clone().multiply(actor.quats.leftLowerLeg)));
  assert.ok(Math.min(kneeL.y, footL.y) >= 0.039, `Expected kneeling floor clearance >= 0.04m, got ${Math.min(kneeL.y, footL.y).toFixed(4)}`);

  // OpenRig 2-Bone IK reaches crossed-chest wrist target accurately with pure 1-DOF elbow hinge
  const targetCross = new THREE.Vector3(-0.35, -0.15, 0.32);
  const ikRes = solveOpenRig2BoneIK('leftUpperArm', 'leftLowerArm', targetCross, BL.UPPER_ARM_LEN, BL.LOWER_ARM_LEN);
  assert.ok(ikRes.error < 0.05, `Expected OpenRig IK error < 0.05m, got ${ikRes.error.toFixed(4)}`);
  assert.ok(ikRes.anglesDeg[3] <= 0 && ikRes.anglesDeg[3] >= -150, `Expected Three.js 1-DOF elbow hinge in [-150,0], got ${ikRes.anglesDeg[3]}`);
});
