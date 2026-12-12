import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import { decomposeSwingTwist, guardTwist } from '../frontend/solvers/twist_guard.js';
import { swingTwistDecompose } from '../frontend/solvers/rig_solver.js';

const DOWN = new THREE.Vector3(0, -1, 0);

test('twist guard catches a 0.6rad axial jump but leaves a continuous 15deg turn intact', () => {
  const previous = new THREE.Quaternion();
  const abrupt = new THREE.Quaternion().setFromAxisAngle(DOWN, 0.6);
  const guarded = guardTwist(previous, abrupt, DOWN);
  const guardedTwist = Math.abs(decomposeSwingTwist(guarded, DOWN).twistAngle);
  assert.ok(guardedTwist <= 0.351, `Expected abrupt axial twist <= 0.35rad, got ${guardedTwist.toFixed(3)}rad`);

  const smoothTurn = new THREE.Quaternion().setFromAxisAngle(DOWN, THREE.MathUtils.degToRad(15));
  const unmodified = guardTwist(previous, smoothTurn, DOWN);
  assert.ok(
    unmodified.angleTo(smoothTurn) < 1e-10,
    'A continuous 15deg/frame axial turn must not be clamped by the twist-flip guard',
  );
});

test('swing-twist decomposition retains the prior twist at its 180deg swing singularity', () => {
  const singularSwing = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    Math.PI,
  );
  const previousTwist = new THREE.Quaternion().setFromAxisAngle(DOWN, 0.4);
  const { twistLenSq, twistAngle, twist } = decomposeSwingTwist(singularSwing, DOWN, previousTwist);

  assert.ok(twistLenSq < 1e-10, `Expected singular twist projection, got ${twistLenSq}`);
  assert.ok(Math.abs(twistAngle - 0.4) < 1e-10, `Expected prior twist 0.4rad, got ${twistAngle}`);
  assert.ok(Math.abs(twist.length() - 1) < 1e-10, 'Fallback twist must remain normalized');
  assert.equal(swingTwistDecompose, decomposeSwingTwist, 'The rig solver must reuse the shared decomposition');
});
