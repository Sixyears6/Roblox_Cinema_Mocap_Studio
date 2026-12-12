import test from 'node:test';
import assert from 'node:assert/strict';
import {
  generateBlenderSkirtPhysicsScript,
  SKIRT_PHYSICS_PROFILES,
} from '../frontend/exporters/skirt_physics.js';

test('skirt physics exporter provides soft, medium, and hard Blender profiles', () => {
  assert.deepEqual(Object.keys(SKIRT_PHYSICS_PROFILES), ['soft', 'medium', 'hard']);
  assert.ok(SKIRT_PHYSICS_PROFILES.soft.tension < SKIRT_PHYSICS_PROFILES.medium.tension);
  assert.ok(SKIRT_PHYSICS_PROFILES.medium.tension < SKIRT_PHYSICS_PROFILES.hard.tension);
  assert.ok(SKIRT_PHYSICS_PROFILES.soft.mass < SKIRT_PHYSICS_PROFILES.medium.mass);
  assert.ok(SKIRT_PHYSICS_PROFILES.medium.mass < SKIRT_PHYSICS_PROFILES.hard.mass);
  assert.ok(SKIRT_PHYSICS_PROFILES.soft.damping < SKIRT_PHYSICS_PROFILES.hard.damping);
  assert.ok(SKIRT_PHYSICS_PROFILES.soft.qualitySteps < SKIRT_PHYSICS_PROFILES.medium.qualitySteps);
  assert.ok(SKIRT_PHYSICS_PROFILES.medium.qualitySteps < SKIRT_PHYSICS_PROFILES.hard.qualitySteps);
  assert.ok(SKIRT_PHYSICS_PROFILES.soft.pinStiffness > SKIRT_PHYSICS_PROFILES.hard.pinStiffness);
});

test('generated Blender setup covers leg capsules, skirt constraints, cloth, and self-collision', () => {
  const script = generateBlenderSkirtPhysicsScript('medium');
  for (const fragment of [
    'FK_UpperLeg.L',
    'FK_LowerLeg.L',
    'FK_UpperLeg.R',
    'FK_LowerLeg.R',
    'type="COLLISION"',
    'parent_type = "BONE"',
    'Roblox_R15_Actor',
    'COLLIDER_OVERRIDES',
    'radius_ratio',
    'length_scale',
    'type="LIMIT_DISTANCE"',
    'use_self_collision = False',
    'tension_stiffness = PROFILE["tension"]',
    'mass = PROFILE["mass"]',
    'air_damping = PROFILE["damping"]',
    'settings.compression_stiffness',
    'settings.shear_stiffness',
    'settings.bending_stiffness',
    'settings.quality = PROFILE["qualitySteps"]',
    'Mocap_Skirt_Pin',
    'settings.pin_stiffness',
    'pin_indices',
    'by_depth',
    'add_limit(nearest, upper)',
    'zip(ordered, ordered[1:])',
  ]) {
    assert.ok(script.includes(fragment), `Generated Blender script missing ${fragment}`);
  }
});

test('unknown skirt physics profiles fail explicitly', () => {
  assert.throws(
    () => generateBlenderSkirtPhysicsScript('unknown'),
    { name: 'RangeError', message: 'Unknown skirt physics profile: unknown' },
  );
});
