import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import { createSkeletonHierarchy, solveSingleActorPose } from '../frontend/solvers/rig_solver.js';
import { makeBaseLandmarks } from '../scripts/diag_twist_120f.mjs';

const RAD_TO_DEG = 180 / Math.PI;

test('smoothed upper arm keeps the steady-state forearm direction aligned with landmarks', () => {
  const actor = {
    id: 0,
    rig: createSkeletonHierarchy(THREE, 0),
    baseRootY: rigConfig.boneLengths.baseRootY,
    quats: {},
    pose: { rootPos: [0, 0, 0] },
  };
  const points = makeBaseLandmarks({
    13: [0.40, 0.75, 0.05],
    15: [0.61, 0.60, 0.21],
  });
  const landmarkDirection = new THREE.Vector3()
    .subVectors(new THREE.Vector3(...points.pts[15]), new THREE.Vector3(...points.pts[13]))
    .normalize();

  for (let frame = 0; frame < 60; frame++) {
    solveSingleActorPose(actor, points.wlm, points.lm2d, {
      alpha: 0.4,
      snapInstant: false,
      isCut: frame === 0,
    });
  }

  const upperArmWorld = actor.quats.lowerTorso.clone()
    .multiply(actor.quats.midTorso)
    .multiply(actor.quats.upperTorso)
    .multiply(actor.quats.leftClavicle)
    .multiply(actor.quats.leftUpperArm)
    .normalize();
  const forearmWorld = new THREE.Vector3(0, -1, 0)
    .applyQuaternion(actor.quats.leftLowerArm)
    .applyQuaternion(upperArmWorld)
    .normalize();
  const errorDeg = forearmWorld.angleTo(landmarkDirection) * RAD_TO_DEG;

  assert.ok(errorDeg < 5, `Expected steady-state forearm error < 5deg, got ${errorDeg.toFixed(2)}deg`);
});
