import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import * as rigSolver from '../rig_solver.js';
import { humanizeActorArms } from '../arm_humanize.js';
import { QuaternionOneEuroFilter } from '../motion_filters.js';

const {
  RIG_CONFIG,
  ROBLOX_STUD_SCALE,
  COMPACT_KEY_MAP,
  R15_CORE_JOINTS,
  JOINT_KEYS,
  LEGACY_JOINT_KEYS,
  swingTwistDecompose,
  clampSwingTwist,
  clampSwingCone,
  aimWithPole,
  retargetSmplToR15,
  solveSingleActorFromSmpl,
  solveSingleActorPose,
  createSkeletonHierarchy,
  computeScapulaFollow,
  generateBlenderPythonScriptFromPayload,
  generateRobloxLuaScriptFromPayload,
} = rigSolver;

const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const UP_VEC = new THREE.Vector3(0, 1, 0);
const ID_QUAT = new THREE.Quaternion();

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

/**
 * Build consistent MediaPipe worldLandmarks (wlm) and normalized 2D landmarks (lm2d)
 * from 3D stage-space joint points (+X character left, +Y up, +Z front).
 * mpWorldToR15 maps (lm.x, -lm.y, -lm.z) -> stage (x, y, z).
 */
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
    0: new THREE.Vector3(0, 0.82, 0.14),    // nose
    2: new THREE.Vector3(0.04, 0.85, 0.10), // lEye
    5: new THREE.Vector3(-0.04, 0.85, 0.10),// rEye
    7: new THREE.Vector3(0.08, 0.83, 0.0),  // lEar
    8: new THREE.Vector3(-0.08, 0.83, 0.0), // rEar
    11: new THREE.Vector3(0.20, 0.52, 0.0), // lSh
    12: new THREE.Vector3(-0.20, 0.52, 0.0),// rSh
    13: new THREE.Vector3(0.22, 0.24, 0.0), // lEl
    14: new THREE.Vector3(-0.22, 0.24, 0.0),// rEl
    15: new THREE.Vector3(0.22, -0.02, 0.02),// lWr
    16: new THREE.Vector3(-0.22, -0.02, 0.02),// rWr
    17: new THREE.Vector3(0.22, -0.11, -0.02),// lPinky
    18: new THREE.Vector3(-0.22, -0.11, -0.02),// rPinky
    19: new THREE.Vector3(0.22, -0.11, 0.05),// lIndex
    20: new THREE.Vector3(-0.22, -0.11, 0.05),// rIndex
    21: new THREE.Vector3(0.20, -0.08, 0.07),// lThumb
    22: new THREE.Vector3(-0.20, -0.08, 0.07),// rThumb
    23: new THREE.Vector3(0.11, 0.0, 0.0),  // lHip
    24: new THREE.Vector3(-0.11, 0.0, 0.0), // rHip
    25: new THREE.Vector3(0.11, -0.40, 0.0),// lKnee
    26: new THREE.Vector3(-0.11, -0.40, 0.0),// rKnee
    27: new THREE.Vector3(0.11, -0.80, 0.0),// lAnk
    28: new THREE.Vector3(-0.11, -0.80, 0.0),// rAnk
    29: new THREE.Vector3(0.11, -0.84, -0.05),// lHeel
    30: new THREE.Vector3(-0.11, -0.84, -0.05),// rHeel
    31: new THREE.Vector3(0.11, -0.84, 0.14),// lToe
    32: new THREE.Vector3(-0.11, -0.84, 0.14),// rToe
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
  return { id: 0, baseRootY: 1.0, active: true, rig, quats, pose };
}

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

/**
 * Forward kinematics world orientations for all 19 joints.
 */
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

// =========================================================================
// Legacy Baseline Solver (self-contained reference from pre-upgrade app.js)
// Used strictly for AC2 accuracy comparison against solveSingleActorPose.
// =========================================================================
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

// =========================================================================
// TESTS
// =========================================================================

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

test('AC1: Boundary poses produce finite unit quaternions, zero NaN/Inf, and independent joint articulation', () => {
  const scenarios = [];

  // (a) Arms straight overhead 180 deg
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

  // (b1) 90 deg torso yaw + 100 deg forward bend + thoracic counter-twist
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

  // (b2) 180 deg torso yaw + deep backbend (spineDir.y < -0.62)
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

  // (c) Deep squat 140 deg knee bend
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

  // (d) Independent neck turn/nod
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

  // (e) Clavicle shrug + cross-body reach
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

  // (f) Hand wrist flexion/deviation & foot dorsiflexion/plantarflexion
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
      31: new THREE.Vector3(0.11, -0.74, 0.13), // dorsiflexed left foot
      28: new THREE.Vector3(-0.11, -0.80, 0.0),
      30: new THREE.Vector3(-0.11, -0.80, -0.05),
      32: new THREE.Vector3(-0.11, -0.94, 0.10), // plantarflexed right foot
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

  // Verify independent joint freedom actually triggers non-identity rotations on the newly freed joints!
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
    assert.ok(aExt.quats.leftHand.angleTo(ID_QUAT) > 0.15, 'leftHand should articulate on wrist flexion');
    assert.ok(aExt.quats.leftFoot.angleTo(ID_QUAT) > 0.10, 'leftFoot should articulate on dorsiflexion');
    assert.ok(aExt.quats.rightFoot.angleTo(ID_QUAT) > 0.10, 'rightFoot should articulate on plantarflexion');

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
  // Sweep torso pitch across -130 deg .. +130 deg in 5 deg steps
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

  // Sweep left arm forward from -170 deg (overhead) through horizontal to +20 deg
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

  // Pose 1: Overhead reach (175 deg up, slightly forward in Z)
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

  // Pose 2: Deep squat (140 deg knee bend + torso pitch)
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

  // Pose 3: 110 deg torso twist + cross-body reach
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
        head: headFwd, // tested via +Z forward axis
      },
      forwardKeys: new Set(['head']),
    });
  }

  // Pose 4: Wrist & ankle articulation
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

  // Pose 5: Side-profile high kick (90 deg yaw)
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

  // Parse Pose parent-child wiring from the generated Luau helper calls / Pose assignments
  // Supports `makePose("PartName", ..., parentVar)` or explicit `.Name = "PartName"` + `.Parent = ...`
  const varToName = { hrp: 'HumanoidRootPart' };
  const detectedParents = {};

  // Match pattern: local <var> = makePose("<PartName>", <expr>, <parentVar>[, <pos>])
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

  // Verify no NaN/Infinity and all numeric literals in frame rows / CFrames are finite
  assert.ok(!/\b(NaN|Infinity|undefined|null)\b/.test(lua), 'Lua script contains invalid numeric literal (NaN/Infinity/undefined/null)');
  const numMatches = lua.match(/CFrame\.(?:new|Angles)\(([^)]+)\)/g) || [];
  assert.ok(numMatches.length > 0, 'Expected CFrame.new or CFrame.Angles constructors in Lua');
  for (const cfCall of numMatches) {
    assert.ok(!cfCall.includes('NaN') && !cfCall.includes('Infinity'), `Non-finite CFrame: ${cfCall}`);
  }
});

// =========================================================================
// PHASE 2 & 3 TESTS: rig_config.json, SMPL -> R15 Retargeting,
// Temporal Pole Continuity, Soft Arm Humanize, and JS Quaternion One-Euro
// =========================================================================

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

  // 1. T-pose (all SMPL rotations = identity)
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

  // 2. A-pose (arms 45 deg down from horizontal)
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

  // 3. Arms raised straight overhead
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

  // 4. Elbow bent 90 deg forward (from T-pose)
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

  // 5. Squat (thighs forward 90 deg, knees bent 90 deg so shins point down)
  {
    const actor = makeFreshActor();
    const rotvecs = Array.from({ length: 24 }, () => [0, 0, 0]);
    rotvecs[1] = [-Math.PI / 2, 0, 0]; // left_hip
    rotvecs[2] = [-Math.PI / 2, 0, 0]; // right_hip
    rotvecs[4] = [Math.PI / 2, 0, 0];  // left_knee
    rotvecs[5] = [Math.PI / 2, 0, 0];  // right_knee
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

  // Sweep noisy pole right through collinearity with targetDir (from +Z to -Z near (0,-1,0))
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
  // 1. SMPL source is bypassed completely
  const smplActor = makeFreshActor();
  solveSingleActorFromSmpl(smplActor, { quats: {} }, { snapInstant: true });
  const beforeQ = smplActor.quats.leftUpperArm.clone();
  const repSmpl = humanizeActorArms(smplActor);
  assert.equal(repSmpl.changed, false);
  assert.equal(repSmpl.left, 'smpl_bypass');
  assert.ok(smplActor.quats.leftUpperArm.angleTo(beforeQ) < 1e-6);

  // 2. Penetrating keypoints3d arm is pushed softly out of torso without NaN
  const kpActor = makeFreshActor();
  kpActor.poseSource = 'keypoints3d';
  // Rotate left upper arm inward across chest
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
    const ang = (i / 30) * Math.PI; // 6 deg/frame across +/-pi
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

test('Phase 3 regression: flat 69-float SMPL body_pose, non-unit aimWithPole poleDir, and cross-body arm_humanize clearance', () => {
  // 1. Flat 69-float SMPL body_pose (23 * 3 axis-angle)
  const flat69 = new Array(69).fill(0);
  flat69[0] = -Math.PI / 2; // left_hip forward 90 deg
  flat69[9] = Math.PI / 2;  // left_knee back 90 deg (index 3 in 23-joint body_pose -> joint 4)
  const res69 = retargetSmplToR15({ body_pose: flat69 });
  const legAng = THREE.MathUtils.radToDeg(res69.quats.leftUpperLeg.angleTo(ID_QUAT));
  assert.ok(Math.abs(legAng - 90.0) < 1.5, `Expected 90deg leftUpperLeg from flat 69-float body_pose, got ${legAng.toFixed(2)}deg`);

  // 2. aimWithPole scale-invariance: short perpendicular poleDir must not wrongly trigger collinearity blend
  const qWithPrev = aimWithPole(DOWN_VEC, new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0.15, 0, 0), new THREE.Vector3(0, 0, 1));
  const qNoPrev = aimWithPole(DOWN_VEC, new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0.15, 0, 0), null);
  const scaleErr = THREE.MathUtils.radToDeg(qWithPrev.angleTo(qNoPrev));
  assert.ok(scaleErr < 1e-3, `aimWithPole non-unit perpendicular poleDir drifted by ${scaleErr.toFixed(3)}deg`);

  // 3. Cross-body arm where elbow/forearm penetrates torso while wrist is outside ellipsoid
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
    const sh = new THREE.Vector3(BL.clavicleOffset[0] + BL.upperArmRestOffset[0], BL.clavicleOffset[1] + BL.upperArmRestOffset[1], 0);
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
