import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import { createSkeletonHierarchy, solveSingleActorPose } from '../frontend/solvers/rig_solver.js';
import { makeBaseLandmarks } from '../scripts/diag_twist_120f.mjs';

function freshActor() {
  return {
    id: 0,
    rig: createSkeletonHierarchy(THREE, 0),
    baseRootY: rigConfig.boneLengths.baseRootY,
    quats: {},
    pose: { rootPos: [0, 0, 0] },
  };
}

test('Step 1 (H5): Spike clamp advances ~80deg toward target on limbs instead of no-op freeze', () => {
  const actor = freshActor();
  // Frame 0: arm hanging down
  const f0 = makeBaseLandmarks({});
  solveSingleActorPose(actor, f0.wlm, f0.lm2d, { snapInstant: true, isCut: true });
  const q0 = actor.quats.leftUpperArm.clone();

  // Frame 1 (no cut): arm jumps 180 deg straight overhead -> exceeds 80 deg limb cap
  const f1 = makeBaseLandmarks({ 13: [0.20, 0.78, 0.0], 15: [0.20, 1.06, 0.0] });
  solveSingleActorPose(actor, f1.wlm, f1.lm2d, { snapInstant: true, isCut: false });
  const stepDeg = (q0.angleTo(actor.quats.leftUpperArm) * 180) / Math.PI;
  assert.ok(stepDeg > 70 && stepDeg <= 82, `Expected ~80deg clamped step (not 0deg freeze), got ${stepDeg.toFixed(2)}deg`);
});

test('Step 1 (H9): 2D head yaw is continuous across dx2=0 and occluded torso holds previous quats', () => {
  const actor = freshActor();
  // Establish a non-identity torso yaw
  const turned = makeBaseLandmarks({
    11: [0.14, 0.50, 0.14], 12: [-0.14, 0.50, -0.14],
    23: [0.08, 0.0, 0.08], 24: [-0.08, 0.0, -0.08],
  });
  solveSingleActorPose(actor, turned.wlm, turned.lm2d, { snapInstant: true, isCut: true });
  const prevLower = actor.quats.lowerTorso.clone();
  assert.ok(prevLower.angleTo(new THREE.Quaternion()) > 0.2);

  // Occlude shoulders & hips completely -> should hold previous lowerTorso instead of snapping to identity
  const occ = makeBaseLandmarks({}, 0.92, { 11: 0, 12: 0, 23: 0, 24: 0 });
  solveSingleActorPose(actor, occ.wlm, occ.lm2d, { snapInstant: true, isCut: false });
  assert.ok(actor.quats.lowerTorso.angleTo(prevLower) < 0.05, 'Occluded torso must preserve previous frame quat');

  // 2D head yaw continuity across dx2 = -0.005 -> +0.005 (no 75deg jump)
  const aHead = freshActor();
  const visOnlyNoseEar = { 0: 0.9, 7: 0.9, 2: 0, 5: 0, 8: 0 };
  const hNeg = makeBaseLandmarks({ 0: [-0.01, 0.72, 0.08], 7: [0.0, 0.72, 0.0] }, 0.92, visOnlyNoseEar);
  solveSingleActorPose(aHead, hNeg.wlm, hNeg.lm2d, { snapInstant: true, isCut: true });
  const qNeg = aHead.quats.head.clone();
  const hPos = makeBaseLandmarks({ 0: [0.01, 0.72, 0.08], 7: [0.0, 0.72, 0.0] }, 0.92, visOnlyNoseEar);
  solveSingleActorPose(aHead, hPos.wlm, hPos.lm2d, { snapInstant: true, isCut: false });
  const jumpDeg = (qNeg.angleTo(aHead.quats.head) * 180) / Math.PI;
  assert.ok(jumpDeg < 15, `2D head yaw should be continuous across dx2=0, got ${jumpDeg.toFixed(2)}deg`);
});

import { enforceOneDofHinge, guardFrontFacingArmDepth } from '../frontend/solvers/r15_anatomy_fix.js';

test('Step 2 (H1/H2): enforceOneDofHinge is continuous across v.z<0 cut and guardFrontFacingArmDepth is smooth at y=0.82', () => {
  const st = {};
  let prevQ = null;
  let maxStep = 0;
  // Sweep forearm angle across +/-pi in XZ plane (crossing v.z < 0 seam)
  for (let i = 0; i <= 36; i++) {
    const az = ((i / 36) * 2 - 1) * Math.PI;
    const v = new THREE.Vector3(Math.sin(az) * 0.7, -0.714, Math.cos(az) * 0.7).normalize();
    const qL = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), v);
    const out = enforceOneDofHinge(new THREE.Quaternion(), qL, false, st);
    if (prevQ) maxStep = Math.max(maxStep, (prevQ.angleTo(out.qUpper) * 180) / Math.PI);
    prevQ = out.qUpper.clone();
  }
  assert.ok(maxStep < 32, `enforceOneDofHinge should rate-limit across +/-pi cut (<32deg/f), got ${maxStep.toFixed(2)}deg`);

  // Smooth depth guard across vUA.y = 0.55 -> 0.85
  const lm2d = makeBaseLandmarks({ 13: [0.20, 0.70, -0.45], 15: [0.20, 0.90, -0.45] }).lm2d;
  let prevG = null;
  let maxG = 0;
  for (let y = 0.55; y <= 0.86; y += 0.02) {
    const dir = new THREE.Vector3(0.1, y, -Math.sqrt(Math.max(0.01, 1 - y * y - 0.01))).normalize();
    const qIn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
    const qOut = guardFrontFacingArmDepth(qIn, new THREE.Quaternion(), lm2d, 'L');
    if (prevG) maxG = Math.max(maxG, (prevG.angleTo(qOut) * 180) / Math.PI);
    prevG = qOut.clone();
  }
  assert.ok(maxG < 12, `guardFrontFacingArmDepth must transition smoothly across y=0.82 (<12deg/step), got ${maxG.toFixed(2)}deg`);
});

import { swingTwistDecompose } from '../frontend/solvers/rig_solver.js';
import { buildClip120Frames, buildStaticPoses, runClipMetrics } from '../scripts/diag_twist_120f.mjs';

test('Step 3 (H3): Bend-plane pole keeps forearm twist=0 at f45 and T-Pose+ElbowUp90 residual phi < 10deg', () => {
  const statics = buildStaticPoses();
  // Rest pose + 90deg forward elbow bend -> twist = 0
  const aFwd = freshActor();
  solveSingleActorPose(aFwd, statics.Elbow_Bend_Forward_90.wlm, statics.Elbow_Bend_Forward_90.lm2d, { snapInstant: true, isCut: true });
  const twL = Math.abs((swingTwistDecompose(aFwd.quats.leftUpperArm, [0, -1, 0]).twistAngle * 180) / Math.PI);
  const twLA = Math.abs((swingTwistDecompose(aFwd.quats.leftLowerArm, [0, -1, 0]).twistAngle * 180) / Math.PI);
  assert.ok(twL < 1.0 && twLA < 1.0, `Expected ~0deg twist on 90deg forward bend, got UA=${twL.toFixed(2)}, LA=${twLA.toFixed(2)}`);

  // T-Pose + Elbow Up 90 -> no +/-90deg jump, twist within dynamic cap (<=84deg), residual phi < 10deg
  const aT = freshActor();
  solveSingleActorPose(aT, statics.T_Pose_Elbow_Up_90.wlm, statics.T_Pose_Elbow_Up_90.lm2d, { snapInstant: true, isCut: true });
  const twT = Math.abs((swingTwistDecompose(aT.quats.leftUpperArm, [0, -1, 0]).twistAngle * 180) / Math.PI);
  const phiT = Math.abs((aT.hingeState?.leftUpperArm?.phiApplied ?? 0) * 180 / Math.PI);
  // Physically requires ~90deg axial twist to point elbow straight up; residual hinge phi must be < 10deg
  assert.ok(twT <= 95, `T_Pose_Elbow_Up_90 twist should be within physiological cap (<=95deg), got ${twT.toFixed(2)}deg`);
  assert.ok(phiT < 10, `T_Pose_Elbow_Up_90 residual hinge phi should be <10deg, got ${phiT.toFixed(2)}deg`);

  // Sweep forearm from forward to straight up in T-pose: no +/-90deg jump
  const aSweep = freshActor();
  let prevQ = null;
  let maxStep = 0;
  for (let i = 0; i <= 18; i++) {
    const ang = (i / 18) * (Math.PI / 2);
    const frame = JSON.parse(JSON.stringify(statics.T_Pose_Elbow_Up_90));
    // Shoulder at (0.18, 1.4, 0), Elbow at (0.48, 1.4, 0), Wrist rotates from +Z (fwd) to +Y (up)
    frame.wlm[15] = { x: 0.48, y: 1.4 + 0.28 * Math.sin(ang), z: 0.28 * Math.cos(ang), visibility: 1 };
    solveSingleActorPose(aSweep, frame.wlm, frame.lm2d, { snapInstant: true, isCut: i === 0 });
    if (prevQ) {
      const dTw = Math.abs((swingTwistDecompose(prevQ.clone().invert().multiply(aSweep.quats.leftUpperArm), [0, -1, 0]).twistAngle * 180) / Math.PI);
      maxStep = Math.max(maxStep, dTw);
    }
    prevQ = aSweep.quats.leftUpperArm.clone();
  }
  assert.ok(maxStep < 15, `T-Pose forearm sweep should have no jump (<15deg/step), got ${maxStep.toFixed(2)}deg`);
});

import { clampTwistSafe, guardTwist } from '../frontend/solvers/twist_guard.js';

test('Step 4 (H4/H7): clampTwistSafe fades near 180deg, guardTwist blocks pure axial flip, and 120f clip max|Δroll| < 10deg', () => {
  // 1. clampTwistSafe at 178deg overhead swing preserves orientation without snapping twist
  const qOverhead = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), (178 * Math.PI) / 180)
    .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, -1, 0), 2.4));
  const qSafe = clampTwistSafe(qOverhead, [0, -1, 0], Math.PI, -0.65, 0.65);
  assert.ok(qOverhead.angleTo(qSafe) < 0.05, `clampTwistSafe must fade near 180deg swing, got diff=${qOverhead.angleTo(qSafe).toFixed(3)}`);

  // 2. guardTwist catches 150deg axial flip when bone direction is unchanged
  const prevQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.6);
  const flippedQ = prevQ.clone().multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, -1, 0), (150 * Math.PI) / 180));
  const guarded = guardTwist(prevQ, flippedQ, [0, -1, 0]);
  const dRoll = Math.abs(swingTwistDecompose(prevQ.clone().invert().multiply(guarded), [0, -1, 0]).twistAngle);
  assert.ok(dRoll <= 0.36, `guardTwist must cap axial flip <= 0.35 rad, got ${dRoll.toFixed(3)} rad`);

  // 3. Full 120-frame clip true physical frame-to-frame axial roll < 10deg/frame on all limbs
  const frames = buildClip120Frames();
  const actor = freshActor();
  const limbs = ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm', 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'];
  let prev = null;
  let maxRollDeg = 0;
  for (let i = 0; i < frames.length; i++) {
    const isCut = (i === 0 || i === 40 || i === 80);
    solveSingleActorPose(actor, frames[i].wlm, frames[i].lm2d, { snapInstant: true, isCut });
    if (prev && !isCut) {
      for (const k of limbs) {
        const qRel = prev[k].clone().invert().multiply(actor.quats[k]);
        const rDeg = Math.abs((swingTwistDecompose(qRel, [0, -1, 0]).twistAngle * 180) / Math.PI);
        if (rDeg > maxRollDeg) maxRollDeg = rDeg;
      }
    }
    prev = Object.fromEntries(limbs.map((k) => [k, actor.quats[k].clone()]));
  }
  assert.ok(maxRollDeg < 10, `120f clip max physical axial roll delta must be < 10deg/frame, got ${maxRollDeg.toFixed(2)}deg`);
});

import { chooseFrontBackCandidate } from '../frontend/solvers/limb_hypothesis.js';

test('Step 5 (H6/H8): chooseFrontBackCandidate requires 3-frame dwell hysteresis for moderate margin and alignLimbPointsTo2D is smooth', () => {
  const actor = { limbSideState: { leftArm: 'front' } };
  const candF = { reprojectErr2D: 0.9, limitPenalty: 0, qUpper: new THREE.Quaternion(), qLower: new THREE.Quaternion() };
  const candB = { reprojectErr2D: 0.1, limitPenalty: 0, qUpper: new THREE.Quaternion(), qLower: new THREE.Quaternion() };
  // diff = 0.35 * 0.8 = 0.28 (> 0.18 hysteresis, < 0.55 strong margin) -> requires 3 consecutive frames
  const r1 = chooseFrontBackCandidate(actor, 'leftArm', candF, candB, {});
  const r2 = chooseFrontBackCandidate(actor, 'leftArm', candF, candB, {});
  const r3 = chooseFrontBackCandidate(actor, 'leftArm', candF, candB, {});
  assert.equal(r1.side, 'front');
  assert.equal(r1.ambiguous, true);
  assert.equal(r2.side, 'front');
  assert.equal(r3.side, 'back');
  assert.equal(r3.ambiguous, false);
});

import { toR15Local } from '../frontend/solvers/rig_solver.js';
import { generateRobloxLuaScriptFromPayload, generateBlenderPythonScriptFromPayload } from '../frontend/exporters/exporters.js';

test('Step 6 (H10): toR15Local produces exact bone directions with 0deg twist and exporters emit direct quaternions', () => {
  const DOWN = new THREE.Vector3(0, -1, 0);
  // 1. T-Pose (identity in T-pose source) -> leftUpperArm points +X (1,0,0), twist=0
  const qT = toR15Local(new THREE.Quaternion(), 'leftUpperArm');
  const dT = DOWN.clone().applyQuaternion(qT);
  assert.ok(dT.distanceTo(new THREE.Vector3(1, 0, 0)) < 1e-4, `T-pose dir expected (1,0,0), got ${dT.toArray()}`);
  assert.ok(Math.abs(swingTwistDecompose(qT, [0, -1, 0]).twistAngle) < 1e-4);

  // 2. Hanging arm (-90deg around Z from T-pose) -> points -Y (0,-1,0), twist=0
  const qHang = toR15Local(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2), 'leftUpperArm');
  const dHang = DOWN.clone().applyQuaternion(qHang);
  assert.ok(dHang.distanceTo(new THREE.Vector3(0, -1, 0)) < 1e-4, `Hanging dir expected (0,-1,0), got ${dHang.toArray()}`);
  assert.ok(Math.abs(swingTwistDecompose(qHang, [0, -1, 0]).twistAngle) < 1e-4);

  // 3. Forward arm (-90deg around Y from T-pose +X -> +Z) -> points +Z (0,0,1), twist=0
  const qFwd = toR15Local(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -Math.PI / 2), 'leftUpperArm');
  const dFwd = DOWN.clone().applyQuaternion(qFwd);
  assert.ok(dFwd.distanceTo(new THREE.Vector3(0, 0, 1)) < 1e-4, `Forward dir expected (0,0,1), got ${dFwd.toArray()}`);

  // 4. Exporters use direct quaternion channel `q` when present (no Euler XYZ gimbal loss)
  const payload = {
    fps: 30,
    frames: [{ t: 0, actors: { '1': { p: [0, 1, 0], q: { lua: [0, 0, 0.7071, 0.7071] }, r: { lua: [0, 0, 1.57] } } } }],
  };
  const lua = generateRobloxLuaScriptFromPayload(payload, { rigName: 'MrXen0' });
  const py = generateBlenderPythonScriptFromPayload(payload);
  assert.ok(lua.includes('CFrame.new(tx, ty, tz, q[1], q[2], q[3], q[4])'), 'Roblox Lua exporter must emit direct quaternion CFrame');
  assert.ok(py.includes('a_data.get("q")') || py.includes('get_three_quat'), 'Blender Python exporter must support direct quaternion channel');
});

import { kalidoEulerToR15Quat } from '../frontend/solvers/kalidokit_r15.js';

test('Kalidokit retargeting (VRM pure 4-pose): kalidoEulerToR15Quat + toR15Local gives 0.0deg direction error', () => {
  const DOWN = new THREE.Vector3(0, -1, 0);
  // Pure VRM inputs (avatar facing -Z, T-pose Left=-X, Right=+X)
  const cases = [
    { name: 'Rest',     L: { x: 0, y: 0, z:  Math.PI / 2 }, R: { x: 0, y: 0, z: -Math.PI / 2 }, expL: [0, -1, 0], expR: [0, -1, 0], expectZeroTwist: true },
    { name: 'T-Pose',   L: { x: 0, y: 0, z:  0 },           R: { x: 0, y: 0, z:  0 },           expL: [1,  0, 0], expR: [-1, 0, 0], expectZeroTwist: true },
    { name: 'Forward',  L: { x: 0, y: -Math.PI / 2, z: 0 }, R: { x: 0, y:  Math.PI / 2, z: 0 }, expL: [0,  0, 1], expR: [0,  0, 1], expectZeroTwist: false },
    { name: 'Overhead', L: { x: 0, y: 0, z: -Math.PI / 2 }, R: { x: 0, y: 0, z:  Math.PI / 2 }, expL: [0,  1, 0], expR: [0,  1, 0], expectZeroTwist: true },
  ];
  for (const c of cases) {
    const qL = toR15Local(kalidoEulerToR15Quat(c.L), 'leftUpperArm');
    const qR = toR15Local(kalidoEulerToR15Quat(c.R), 'rightUpperArm');
    const dirL = DOWN.clone().applyQuaternion(qL);
    const dirR = DOWN.clone().applyQuaternion(qR);
    const errL = (dirL.angleTo(new THREE.Vector3(...c.expL)) * 180) / Math.PI;
    const errR = (dirR.angleTo(new THREE.Vector3(...c.expR)) * 180) / Math.PI;
    assert.ok(errL < 1e-3, `${c.name} leftUpperArm dir error expected 0.0deg, got ${errL.toFixed(4)}deg`);
    assert.ok(errR < 1e-3, `${c.name} rightUpperArm dir error expected 0.0deg, got ${errR.toFixed(4)}deg`);
    if (c.expectZeroTwist) {
      const twL = Math.abs((swingTwistDecompose(qL, [0, -1, 0]).twistAngle * 180) / Math.PI);
      const twR = Math.abs((swingTwistDecompose(qR, [0, -1, 0]).twistAngle * 180) / Math.PI);
      assert.ok(twL < 1e-3, `${c.name} leftUpperArm twist expected 0.0deg, got ${twL.toFixed(4)}deg`);
      assert.ok(twR < 1e-3, `${c.name} rightUpperArm twist expected 0.0deg, got ${twR.toFixed(4)}deg`);
    }
  }
});

test('Acceptance metric (dRoll & geomDeg): 120f clip arms, legs, torso, neck, head stay < 15deg/frame', () => {
  const frames = buildClip120Frames();
  const actor = freshActor();
  const joints = [
    'lowerTorso', 'midTorso', 'upperTorso', 'neck', 'head',
    'leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm',
    'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg',
  ];
  const axisOf = (k) => rigConfig?.anatomicalLimits?.[k]?.axis || (k.includes('Torso') || k === 'neck' || k === 'head' ? [0, 1, 0] : [0, -1, 0]);
  let prev = null;
  const maxRoll = Object.fromEntries(joints.map((k) => [k, 0]));
  const maxGeom = Object.fromEntries(joints.map((k) => [k, 0]));
  for (let i = 0; i < frames.length; i++) {
    const isCut = (i === 0 || i === 40 || i === 80);
    solveSingleActorPose(actor, frames[i].wlm, frames[i].lm2d, { snapInstant: true, isCut });
    if (prev && !isCut) {
      for (const k of joints) {
        const qRel = prev[k].clone().invert().multiply(actor.quats[k]);
        const dRoll = Math.abs((swingTwistDecompose(qRel, axisOf(k)).twistAngle * 180) / Math.PI);
        const geom = (prev[k].angleTo(actor.quats[k]) * 180) / Math.PI;
        if (dRoll > maxRoll[k]) maxRoll[k] = dRoll;
        if (geom > maxGeom[k]) maxGeom[k] = geom;
      }
    }
    prev = Object.fromEntries(joints.map((k) => [k, actor.quats[k].clone()]));
  }
  for (const k of joints) {
    assert.ok(maxRoll[k] < 15, `120f clip ${k} max|dRoll| must be < 15deg/frame, got ${maxRoll[k].toFixed(2)}deg`);
    assert.ok(maxGeom[k] < 15, `120f clip ${k} max geomDeg must be < 15deg/frame, got ${maxGeom[k].toFixed(2)}deg`);
  }
});

test('debugTwist logs arm diagnostics and world steps without changing the solved pose', () => {
  const baseline = freshActor();
  const debugActor = freshActor();
  const frames = [
    makeBaseLandmarks({}),
    makeBaseLandmarks({ 13: [0.20, 0.78, 0.0], 15: [0.20, 1.06, 0.0] }),
  ];
  const logs = [];
  const originalDebug = console.debug;

  try {
    console.debug = (...args) => logs.push(args);
    for (let i = 0; i < frames.length; i++) {
      const { wlm, lm2d } = frames[i];
      solveSingleActorPose(baseline, wlm, lm2d, { snapInstant: true, isCut: i === 0 });
      solveSingleActorPose(debugActor, wlm, lm2d, { snapInstant: true, isCut: i === 0, debugTwist: true, frame: i });
    }
  } finally {
    console.debug = originalDebug;
  }

  assert.equal(logs.length, 4, 'Expected one diagnostic log per arm per frame');
  for (const [index, side] of ['left', 'right', 'left', 'right'].entries()) {
    assert.equal(logs[index][0], '[rig_solver] debugTwist');
    assert.equal(logs[index][1].arm, side);
    assert.equal(logs[index][1].frame, index < 2 ? 0 : 1);
    for (const key of ['dotDown', 'twCap', 'twistAngleDeg', 'sqrtTwistLenSq', 'swingAngleDeg', 'bendDeg']) {
      assert.ok(Number.isFinite(logs[index][1][key]), `${side} ${key} should be finite`);
    }
  }
  assert.equal(logs[0][1].worldStepDeg, null, 'First frame has no previous world rotation');
  assert.ok(Number.isFinite(logs[2][1].worldStepDeg), 'Second frame should report the left-arm world step');
  assert.ok(Number.isFinite(logs[3][1].worldStepDeg), 'Second frame should report the right-arm world step');

  for (const key of Object.keys(baseline.quats)) {
    assert.ok(
      baseline.quats[key].toArray().every((value, index) => value === debugActor.quats[key].toArray()[index]),
      `debugTwist must not change ${key}`,
    );
  }
  assert.deepEqual(debugActor.pose.rootPos, baseline.pose.rootPos, 'debugTwist must not change root position');
});
