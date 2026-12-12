import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import { createSkeletonHierarchy, solveSingleActorPose } from '../frontend/solvers/rig_solver.js';
import { makeBaseLandmarks } from '../scripts/diag_twist_120f.mjs';

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const SWEEP_FRAMES = 240;
const ALPHA_DEGREES = [5, 10, 15, 20, 25, 30, 40, 60];

function freshActor() {
  return {
    id: 0,
    rig: createSkeletonHierarchy(THREE, 0),
    baseRootY: rigConfig.boneLengths.baseRootY,
    quats: {},
    pose: { rootPos: [0, 0, 0] },
  };
}

function makeArmSweepFrame(alphaDeg, azimuthDeg) {
  const alpha = alphaDeg * DEG_TO_RAD;
  const azimuth = azimuthDeg * DEG_TO_RAD;
  const shoulder = new THREE.Vector3(0.20, 0.50, 0);
  const upperDir = new THREE.Vector3(
    Math.sin(alpha) * Math.cos(azimuth),
    Math.cos(alpha),
    Math.sin(alpha) * Math.sin(azimuth),
  ).normalize();
  const bendToward = new THREE.Vector3(0, 0, 1)
    .addScaledVector(upperDir, -upperDir.z)
    .normalize();
  const bendRad = 40 * DEG_TO_RAD;
  const lowerDir = upperDir.clone().multiplyScalar(Math.cos(bendRad))
    .addScaledVector(bendToward, Math.sin(bendRad))
    .normalize();
  const upperLen = 0.28;
  const lowerLen = 0.28;
  const elbow = shoulder.clone().addScaledVector(upperDir, upperLen);
  const wrist = elbow.clone().addScaledVector(lowerDir, lowerLen);
  const points = {
    11: shoulder.toArray(),
    13: elbow.toArray(),
    15: wrist.toArray(),
  };
  return makeBaseLandmarks(points);
}

function upperArmWorldQuat(actor) {
  return actor.quats.lowerTorso.clone()
    .multiply(actor.quats.midTorso)
    .multiply(actor.quats.upperTorso)
    .multiply(actor.quats.leftClavicle)
    .multiply(actor.quats.leftUpperArm)
    .normalize();
}

test('raised arm azimuth sweep stays below 10deg world rotation per frame', () => {
  const results = [];

  for (const alphaDeg of ALPHA_DEGREES) {
    const actor = freshActor();
    let previousWorld = null;
    let maxStepDeg = 0;

    for (let frame = 0; frame < SWEEP_FRAMES; frame++) {
      const { wlm, lm2d } = makeArmSweepFrame(alphaDeg, frame * 3);
      solveSingleActorPose(actor, wlm, lm2d, {
        snapInstant: true,
        isCut: frame === 0,
      });

      const currentWorld = upperArmWorldQuat(actor);
      if (previousWorld) {
        maxStepDeg = Math.max(maxStepDeg, previousWorld.angleTo(currentWorld) * RAD_TO_DEG);
      }
      previousWorld = currentWorld;
    }

    results.push({ alphaDeg, maxStepDeg });
  }

  console.log('\nRaised-arm azimuth sweep (240 frames, 3deg/frame, elbow bend 40deg)');
  console.table(results.map(({ alphaDeg, maxStepDeg }) => ({
    'alpha (deg)': alphaDeg,
    'max world step (deg/frame)': Number(maxStepDeg.toFixed(3)),
  })));

  const failures = results.filter(({ maxStepDeg }) => maxStepDeg >= 10);
  assert.deepEqual(
    failures,
    [],
    `Expected every alpha sweep to stay below 10deg/frame; failed alphas: ${failures
      .map(({ alphaDeg, maxStepDeg }) => `${alphaDeg}deg (${maxStepDeg.toFixed(2)}deg)`)
      .join(', ')}`,
  );
});
