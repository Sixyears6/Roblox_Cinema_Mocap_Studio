import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import {
  aimWithPole,
  clampSwingTwist,
  createSkeletonHierarchy,
  solveSingleActorPose,
} from '../frontend/solvers/rig_solver.js';

const DOWN = new THREE.Vector3(0, -1, 0);
const UP = new THREE.Vector3(0, 1, 0);
const FORWARD = new THREE.Vector3(0, 0, 1);
const IDENTITY = new THREE.Quaternion();
const degrees = (rad) => rad * 180 / Math.PI;

function makePose() {
  const points = Array.from({ length: 33 }, () => new THREE.Vector3());
  const visibility = Array(33).fill(0);
  const set = (index, point, vis = 0.95) => {
    points[index] = point.clone();
    visibility[index] = vis;
  };
  const defaults = {
    0: [0, 0.82, 0.14], 2: [0.04, 0.85, 0.10], 5: [-0.04, 0.85, 0.10],
    7: [0.08, 0.83, 0], 8: [-0.08, 0.83, 0],
    11: [0.20, 0.52, 0], 12: [-0.20, 0.52, 0],
    13: [0.22, 0.24, 0], 14: [-0.22, 0.24, 0],
    15: [0.22, -0.02, 0], 16: [-0.22, -0.02, 0],
    17: [0.22, -0.11, -0.02], 18: [-0.22, -0.11, -0.02],
    19: [0.22, -0.11, 0.05], 20: [-0.22, -0.11, 0.05],
    21: [0.20, -0.08, 0.07], 22: [-0.20, -0.08, 0.07],
    23: [0.11, 0, 0], 24: [-0.11, 0, 0],
    25: [0.11, -0.40, 0], 26: [-0.11, -0.40, 0],
    27: [0.11, -0.80, 0], 28: [-0.11, -0.80, 0],
    29: [0.11, -0.84, -0.05], 30: [-0.11, -0.84, -0.05],
    31: [0.11, -0.84, 0.14], 32: [-0.11, -0.84, 0.14],
  };
  for (const [index, point] of Object.entries(defaults)) set(Number(index), new THREE.Vector3(...point));

  const toFrame = () => ({
    wlm: points.map((p, i) => ({ x: p.x, y: -p.y, z: -p.z, visibility: visibility[i] })),
    lm2d: points.map((p, i) => ({
      x: 0.5 + p.x * 0.35, y: 0.5 - p.y * 0.35, z: -p.z, visibility: visibility[i],
    })),
  });
  return { points, visibility, set, toFrame };
}

function makeActor() {
  return {
    id: 0,
    rig: createSkeletonHierarchy(THREE, 0),
    baseRootY: rigConfig.boneLengths.baseRootY,
    quats: {},
    pose: { rootPos: [0, 0, 0] },
  };
}

function solve(actor, frame, rigSignals = {}, options = {}) {
  solveSingleActorPose(actor, frame.wlm, frame.lm2d, {
    alpha: 1, snapInstant: true, zScale: 1, extremityRollBlend: 1,
    rigSignals, ...options,
  });
}

function assertFiniteQuats(actor, label) {
  for (const [key, q] of Object.entries(actor.quats)) {
    assert.ok([q.x, q.y, q.z, q.w].every(Number.isFinite), `${label}: ${key} contains non-finite values`);
    assert.ok(Math.abs(q.length() - 1) < 1e-5, `${label}: ${key} is not a unit quaternion`);
  }
}

test('synthetic palm and foot poles recover 30, 60 and 90 degree rotations', () => {
  const palmRest = new THREE.Vector3(-1, 0, 0);
  const footRestUp = UP.clone();
  for (const angleDeg of [30, 60, 90]) {
    const angle = angleDeg * Math.PI / 180;
    const qHand = aimWithPole(DOWN, DOWN, palmRest, palmRest.clone().applyAxisAngle(DOWN, angle));
    const qFoot = aimWithPole(FORWARD, FORWARD, footRestUp, footRestUp.clone().applyAxisAngle(FORWARD, angle));
    const handExpected = new THREE.Quaternion().setFromAxisAngle(DOWN, angle);
    const footExpected = new THREE.Quaternion().setFromAxisAngle(FORWARD, angle);
    assert.ok(degrees(qHand.angleTo(handExpected)) < 3, `${angleDeg}deg hand error exceeds 3deg`);
    assert.ok(degrees(qFoot.angleTo(footExpected)) < 3, `${angleDeg}deg foot error exceeds 3deg`);
    assertFiniteQuats({ quats: { qHand, qFoot } }, `${angleDeg}deg synthetic pose`);
  }
});

test('small extremity budget returns finite budget-scaled hand and foot rotations', () => {
  const budget = 0.2;
  for (const angleDeg of [30, 60, 90]) {
    const angle = angleDeg * Math.PI / 180;
    const frame = makePose().toFrame();
    const seed = makeActor();
    solve(seed, frame, {}, { isCut: true });
    const qArm = seed.quats.leftClavicle.clone()
      .multiply(seed.quats.leftUpperArm).multiply(seed.quats.leftLowerArm).normalize();
    const qLeg = seed.quats.lowerTorso.clone()
      .multiply(seed.quats.leftUpperLeg).multiply(seed.quats.leftLowerLeg).normalize();
    const actor = makeActor();
    solve(actor, frame, {
      dofBudgets: { extremity: budget },
      hands: { L: {
        conf: 1,
        dir: DOWN.clone().applyQuaternion(qArm).toArray(),
        palmNormal: new THREE.Vector3(-1, 0, 0).applyAxisAngle(DOWN, angle).applyQuaternion(qArm).toArray(),
      } },
      feet: { L: {
        conf: 1,
        heelToToe: FORWARD.clone().applyQuaternion(qLeg).toArray(),
        ankleUp: UP.clone().applyAxisAngle(FORWARD, angle).applyQuaternion(qLeg).toArray(),
      } },
    }, { isCut: true });

    const handLimit = rigConfig.anatomicalLimits.leftHand;
    const footLimit = rigConfig.anatomicalLimits.leftFoot;
    const handFull = clampSwingTwist(
      new THREE.Quaternion().setFromAxisAngle(DOWN, angle),
      handLimit.axis, handLimit.maxSwingRad, handLimit.minTwistRad, handLimit.maxTwistRad,
    );
    const footFull = clampSwingTwist(
      new THREE.Quaternion().setFromAxisAngle(FORWARD, angle),
      footLimit.axis, footLimit.maxSwingRad, footLimit.minTwistRad, footLimit.maxTwistRad,
    );
    const expectedHand = IDENTITY.clone().slerp(handFull, budget);
    const expectedFoot = IDENTITY.clone().slerp(footFull, budget);
    assert.ok(degrees(actor.quats.leftHand.angleTo(expectedHand)) < 3, `${angleDeg}deg low-budget hand differs from expected`);
    assert.ok(degrees(actor.quats.leftFoot.angleTo(expectedFoot)) < 3, `${angleDeg}deg low-budget foot differs from expected`);
    assertFiniteQuats(actor, `${angleDeg}deg small extremity budget`);
  }
});

test('hand pole filtering reduces small noisy landmark twist steps and fades on dropout', () => {
  const actor = makeActor();
  const frame = makePose();
  const wrist = frame.points[15].clone();
  const handDir = DOWN.clone();
  const baseSpread = new THREE.Vector3(0, 0, -1);
  const samples = [0, 8, -7, 6, -8, 7, -6, 8, -7, 5, -6, 7, -8, 6, -5];
  const filteredAngles = [];
  const rawAngles = [];
  let previousFiltered = null;
  let previousRaw = null;

  for (let i = 0; i < samples.length; i++) {
    const jitter = samples[i] * Math.PI / 180;
    const spread = baseSpread.clone().applyAxisAngle(handDir, jitter).multiplyScalar(0.045);
    const mid = wrist.clone().addScaledVector(handDir, 0.08);
    frame.set(17, mid.clone().add(spread));
    frame.set(19, mid.clone().sub(spread));
    const noisy2D = (i % 2 ? 1 : -1) * 0.002;
    frame.points[17].x += noisy2D;
    frame.points[19].y -= noisy2D;
    frame.visibility[15] = frame.visibility[17] = frame.visibility[19] = 0.95;
    const currentFrame = frame.toFrame();

    solve(actor, currentFrame, {}, { isCut: i === 0 });
    const filtered = actor.quats.leftHand.clone();
    const rawActor = makeActor();
    solve(rawActor, currentFrame, {}, { isCut: true });
    const raw = rawActor.quats.leftHand.clone();
    if (previousFiltered && previousRaw) {
      filteredAngles.push(previousFiltered.angleTo(filtered));
      rawAngles.push(previousRaw.angleTo(raw));
    }
    previousFiltered = filtered;
    previousRaw = raw;
  }

  const stdDev = (values) => {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
  };
  assert.ok(
    stdDev(filteredAngles) <= stdDev(rawAngles) * 0.5,
    `filtered step stddev ${stdDev(filteredAngles)} should be <= half raw ${stdDev(rawAngles)}`,
  );

  const beforeDropout = actor.quats.leftHand.clone();
  const hidden = frame.toFrame();
  for (const idx of [15, 17, 19]) {
    hidden.lm2d[idx].visibility = 0.2;
    hidden.wlm[idx].visibility = 0.2;
  }
  solve(actor, hidden);
  const firstDropout = actor.quats.leftHand.clone();
  assert.ok(degrees(beforeDropout.angleTo(firstDropout)) < 0.1, 'first missing frame should hold the previous hand rotation');
  solve(actor, hidden);
  const secondDropout = actor.quats.leftHand.clone();
  assert.ok(secondDropout.angleTo(IDENTITY) < firstDropout.angleTo(IDENTITY), 'dropout should fade toward identity');
  assert.ok(secondDropout.angleTo(IDENTITY) > 0.01, 'dropout must not snap directly to identity');
});
