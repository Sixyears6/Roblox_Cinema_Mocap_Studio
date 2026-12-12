import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import * as THREE from '../vendor/three/build/three.module.js';
import {
  cloneVrmScene,
  isVrmAsset,
  prepareVrmRetarget,
  syncVrmRetarget,
} from '../frontend/retarget/vrm_retarget.js';
import { BONE_LIMITS, clampBone } from '../frontend/retarget/boneLimits.js';
import {
  createVrmColliderHelpers,
  prepareVrmCollisionData,
} from '../frontend/retarget/vrm_colliders.js';
import { fuseMultiEngineSequences } from '../frontend/solvers/multi_engine_fusion.js';
import {
  JOINT_KEYS,
  createSkeletonHierarchy,
  solveSingleActorPose,
} from '../frontend/solvers/rig_solver.js';
import { solveSingleActorKalidokit } from '../frontend/solvers/kalidokit_r15.js';
import { buildStaticPoses } from '../scripts/diag_twist_120f.mjs';

test('three-vrm official package and loader integration are declared', () => {
  const pkg = JSON.parse(fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(pkg.dependencies['@pixiv/three-vrm'], '^3.6.1');

  const indexHtml = fs.readFileSync(new URL('../frontend/index.html', import.meta.url), 'utf8');
  assert.ok(indexHtml.includes('"@pixiv/three-vrm": "/vendor/three-vrm/three-vrm.module.js"'));

  const appSource = fs.readFileSync(new URL('../frontend/app.js', import.meta.url), 'utf8');
  assert.ok(appSource.includes("import { VRMLoaderPlugin } from '@pixiv/three-vrm';"));
  assert.ok(appSource.includes('new VRMLoaderPlugin(parser'));

  const secondaryAnimationSource = fs.readFileSync(
    new URL('../frontend/retarget/vrm_secondary_animation.js', import.meta.url),
    'utf8'
  );
  assert.ok(secondaryAnimationSource.includes("group.kind === 'hair' || group.kind === 'skirt'"));
  const retargetSource = fs.readFileSync(
    new URL('../frontend/retarget/vrm_retarget.js', import.meta.url),
    'utf8'
  );
  assert.ok(retargetSource.includes("actor.vrmSkirtRig.weightedVertices === 0 ? 28 : 34"));
});

test('VRM clones use their own bones and retarget animation without helper errors', () => {
  const source = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'J_Bip_C_Hips';
  const spine = new THREE.Bone();
  spine.name = 'J_Bip_C_Spine';
  spine.position.y = 0.2;
  const chest = new THREE.Bone();
  chest.name = 'J_Bip_C_Chest';
  chest.position.y = 0.2;
  const upperChest = new THREE.Bone();
  upperChest.name = 'J_Bip_C_UpperChest';
  upperChest.position.y = 0.2;
  const neck = new THREE.Bone();
  neck.name = 'J_Bip_C_Neck';
  neck.position.y = 0.1;
  const head = new THREE.Bone();
  head.name = 'J_Bip_C_Head';
  head.position.y = 0.1;
  const shoulder = new THREE.Bone();
  shoulder.name = 'J_Bip_L_Shoulder';
  shoulder.position.set(0.1, 0.1, 0);
  const arm = new THREE.Bone();
  arm.name = 'J_Bip_L_UpperArm';
  arm.position.set(0.1, -0.5, 0.2);
  const forearm = new THREE.Bone();
  forearm.name = 'J_Bip_L_LowerArm';
  forearm.position.set(0.35, -0.3, 0.05);
  const hand = new THREE.Bone();
  hand.name = 'J_Bip_L_Hand';
  hand.position.set(0.2, -0.1, 0);
  const upperLeg = new THREE.Bone();
  upperLeg.name = 'J_Bip_L_UpperLeg';
  upperLeg.position.set(0.1, -0.35, 0);
  const lowerLeg = new THREE.Bone();
  lowerLeg.name = 'J_Bip_L_LowerLeg';
  lowerLeg.position.y = -0.4;
  const foot = new THREE.Bone();
  foot.name = 'J_Bip_L_Foot';
  foot.position.set(0, -0.35, 0.05);
  const sourceArmRest = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    0.2
  );
  const sourceHipsRest = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 0, 1),
    0.15
  );
  hips.quaternion.copy(sourceHipsRest);
  arm.quaternion.copy(sourceArmRest);
  hips.add(spine);
  spine.add(chest);
  chest.add(upperChest);
  upperChest.add(neck, shoulder);
  neck.add(head);
  arm.add(forearm);
  forearm.add(hand);
  shoulder.add(arm);
  hips.add(upperLeg);
  upperLeg.add(lowerLeg);
  lowerLeg.add(foot);
  source.add(hips);

  const mesh = new THREE.SkinnedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshBasicMaterial()
  );
  mesh.name = 'Body';
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([
    hips, spine, chest, upperChest, neck, head, shoulder, arm, forearm, hand,
    upperLeg, lowerLeg, foot,
  ]));

  const clone = cloneVrmScene(source);
  const secondClone = cloneVrmScene(source);
  const clonedMesh = clone.children.find((child) => child.isSkinnedMesh);
  const clonedHips = clone.getObjectByName('J_Bip_C_Hips');
  const clonedSpine = clone.getObjectByName('J_Bip_C_Spine');
  const clonedArm = clone.getObjectByName('J_Bip_L_UpperArm');
  const clonedForearm = clone.getObjectByName('J_Bip_L_LowerArm');
  const clonedHand = clone.getObjectByName('J_Bip_L_Hand');
  const clonedNeck = clone.getObjectByName('J_Bip_C_Neck');
  const clonedUpperChest = clone.getObjectByName('J_Bip_C_UpperChest');
  const clonedShoulder = clone.getObjectByName('J_Bip_L_Shoulder');
  const clonedHead = clone.getObjectByName('J_Bip_C_Head');
  const clonedUpperLeg = clone.getObjectByName('J_Bip_L_UpperLeg');
  const clonedLowerLeg = clone.getObjectByName('J_Bip_L_LowerLeg');
  const clonedFoot = clone.getObjectByName('J_Bip_L_Foot');
  const secondClonedMesh = secondClone.children.find((child) => child.isSkinnedMesh);
  assert.notEqual(clonedHips, hips);
  assert.notEqual(clonedArm, arm);
  assert.notEqual(secondClonedMesh.skeleton.bones[0], clonedHips);
  assert.equal(clonedMesh.skeleton.bones[0], clonedHips);
  assert.equal(clonedMesh.skeleton.bones[1], clonedSpine);

  const rigRoot = new THREE.Group();
  rigRoot.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.5);
  const lowerTorso = new THREE.Group();
  const midTorso = new THREE.Group();
  midTorso.position.y = 0.2;
  lowerTorso.add(midTorso);
  const upperTorso = new THREE.Group();
  upperTorso.position.y = 0.2;
  midTorso.add(upperTorso);
  const neckRig = new THREE.Group();
  neckRig.position.y = 0.2;
  upperTorso.add(neckRig);
  const headRig = new THREE.Group();
  headRig.position.y = 0.1;
  neckRig.add(headRig);
  const clavicle = new THREE.Group();
  clavicle.position.set(0.1, 0.1, 0);
  upperTorso.add(clavicle);
  const upperLegRig = new THREE.Group();
  upperLegRig.position.set(0.1, -0.35, 0);
  lowerTorso.add(upperLegRig);
  const lowerLegRig = new THREE.Group();
  lowerLegRig.position.y = -0.4;
  upperLegRig.add(lowerLegRig);
  const footRig = new THREE.Group();
  footRig.position.set(0, -0.35, 0.05);
  lowerLegRig.add(footRig);
  const rigTorsoRest = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 0, 1),
    -0.1
  );
  lowerTorso.quaternion.copy(rigTorsoRest);
  const upperArm = new THREE.Group();
  const rigArmRest = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 1, 0),
    0.3
  );
  upperArm.quaternion.copy(rigArmRest);
  const lowerArm = new THREE.Group();
  lowerArm.position.set(0, -0.5, 0);
  const handRig = new THREE.Group();
  handRig.position.set(0, -0.4, 0);
  lowerArm.add(handRig);
  upperArm.add(lowerArm);
  clavicle.add(upperArm);
  rigRoot.add(lowerTorso);
  const actor = {
    vrmBoneLimitsEnabled: false,
    rig: {
      root: rigRoot, lowerTorso, midTorso, upperTorso,
      neck: neckRig, head: headRig, leftClavicle: clavicle,
      leftUpperArm: upperArm,
      leftLowerArm: lowerArm, leftHand: handRig,
      leftUpperLeg: upperLegRig, leftLowerLeg: lowerLegRig, leftFoot: footRig,
    },
  };
  rigRoot.updateMatrixWorld(true);
  const sourceArmRestWorld = arm.getWorldQuaternion(new THREE.Quaternion());
  const vrmSpec = {
    humanBones: [
      { bone: 'hips', node: 0 },
      { bone: 'spine', node: 1 },
      { bone: 'chest', node: 2 },
      { bone: 'upperChest', node: 3 },
      { bone: 'neck', node: 4 },
      { bone: 'head', node: 5 },
      { bone: 'leftShoulder', node: 6 },
      { bone: 'leftUpperArm', node: 7 },
      { bone: 'leftLowerArm', node: 8 },
      { bone: 'leftHand', node: 9 },
      { bone: 'leftUpperLeg', node: 10 },
      { bone: 'leftLowerLeg', node: 11 },
      { bone: 'leftFoot', node: 12 },
    ],
  };
  prepareVrmRetarget(actor, clone, vrmSpec, [
    { name: 'J_Bip_C_Hips' },
    { name: 'J_Bip_C_Spine' },
    { name: 'J_Bip_C_Chest' },
    { name: 'J_Bip_C_UpperChest' },
    { name: 'J_Bip_C_Neck' },
    { name: 'J_Bip_C_Head' },
    { name: 'J_Bip_L_Shoulder' },
    { name: 'J_Bip_L_UpperArm' },
    { name: 'J_Bip_L_LowerArm' },
    { name: 'J_Bip_L_Hand' },
    { name: 'J_Bip_L_UpperLeg' },
    { name: 'J_Bip_L_LowerLeg' },
    { name: 'J_Bip_L_Foot' },
  ]);
  const normalizedLookups = [];
  const getNormalizedBoneNode = actor.vrm.humanoid.getNormalizedBoneNode;
  actor.vrm.humanoid.getNormalizedBoneNode = (boneName) => {
    normalizedLookups.push(boneName);
    return getNormalizedBoneNode(boneName);
  };
  assert.equal(actor.riggedAssetBoneMap.leftUpperArm.bone, clonedArm);
  assert.equal(actor.riggedAssetBoneMap.upperTorso.bone, clonedUpperChest);
  assert.equal(actor.riggedAssetBoneMap.leftClavicle.bone, clonedShoulder);
  assert.equal(actor.riggedAssetBoneMap.leftUpperLeg.bone, clonedUpperLeg);
  const mappedBones = [
    clonedHips, clonedSpine, clonedUpperChest, clonedNeck, clonedHead,
    clonedShoulder, clonedArm, clonedForearm, clonedHand, clonedUpperLeg,
    clonedLowerLeg, clonedFoot,
  ];
  const restPositions = mappedBones.map((bone) => bone.position.clone());

  const scene = new THREE.Scene();
  scene.add(rigRoot, clone, actor.vrmSkeletonHelper);
  actor.riggedAssetRoot = clone;
  actor.vrmSkeletonVisible = true;
  const torsoDelta = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    0.25
  );
  const armDelta = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 0, 1),
    0.4
  );
  lowerTorso.quaternion.copy(rigTorsoRest).multiply(torsoDelta);
  upperArm.quaternion.copy(rigArmRest).multiply(armDelta);
  upperLegRig.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.45);
  lowerLegRig.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), -0.75);
  headRig.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), -1.1);
  rigRoot.updateMatrixWorld(true);
  const targetArmDirection = lowerArm.getWorldPosition(new THREE.Vector3())
    .sub(upperArm.getWorldPosition(new THREE.Vector3()))
    .normalize();
  const sourceArmDirection = clonedForearm.getWorldPosition(new THREE.Vector3())
    .sub(clonedArm.getWorldPosition(new THREE.Vector3()))
    .normalize();
  const alignArm = new THREE.Quaternion()
    .setFromUnitVectors(sourceArmDirection, targetArmDirection);
  const expectedArmWorld = alignArm.multiply(sourceArmRestWorld).normalize();
  syncVrmRetarget(actor);
  assert.ok(normalizedLookups.includes('leftUpperArm'));
  assert.ok(normalizedLookups.includes('hips'));

  clone.updateMatrixWorld(true);
  assert.ok(
    clonedArm.getWorldQuaternion(new THREE.Quaternion()).angleTo(expectedArmWorld) < 1e-6
  );
  const vrmArmDirection = clonedForearm.getWorldPosition(new THREE.Vector3())
    .sub(clonedArm.getWorldPosition(new THREE.Vector3()))
    .normalize();
  assert.ok(
    clonedHand.getWorldPosition(new THREE.Vector3())
      .distanceTo(handRig.getWorldPosition(new THREE.Vector3())) > 0.01,
    'retargeting should preserve source proportions instead of forcing R15 bone positions'
  );
  assert.ok(
    clonedHead.getWorldPosition(new THREE.Vector3())
      .distanceTo(headRig.getWorldPosition(new THREE.Vector3())) > 0.01
  );
  mappedBones.forEach((bone, index) => {
    assert.ok(
      bone.position.distanceTo(restPositions[index]) < 1e-8,
      `${bone.name} should retain its source local position`
    );
  });
  const headForward = new THREE.Vector3(0, 0, 1)
    .applyQuaternion(clonedHead.getWorldQuaternion(new THREE.Quaternion()))
    .normalize();
  assert.ok(headForward.y <= Math.sin(0.35) + 1e-6, 'VRM head should not point steeply upward');
  assert.ok(vrmArmDirection.angleTo(targetArmDirection) < 1e-6);

  actor.vrmSkirtRig = { weightedVertices: 0 };
  upperLegRig.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), 1.2);
  rigRoot.updateMatrixWorld(true);
  syncVrmRetarget(actor);
  const guardedHip = clonedUpperLeg.getWorldPosition(new THREE.Vector3());
  const guardedKnee = clonedLowerLeg.getWorldPosition(new THREE.Vector3());
  const characterSide = new THREE.Vector3(1, 0, 0)
    .applyQuaternion(lowerTorso.getWorldQuaternion(new THREE.Quaternion()))
    .normalize();
  const lateralRatio = Math.abs(guardedKnee.clone().sub(guardedHip).dot(characterSide))
    / guardedKnee.distanceTo(guardedHip);
  assert.ok(lateralRatio <= Math.sin(THREE.MathUtils.degToRad(40)) + 1e-6);
  assert.equal(actor.vrmSkeletonHelper.parent, scene);
  assert.equal(actor.vrmSkeletonHelper.visible, true);
});

test('VRM bone limits clamp every Euler axis for Euler and quaternion inputs', () => {
  const overLimitEuler = new THREE.Euler(
    THREE.MathUtils.degToRad(160),
    THREE.MathUtils.degToRad(-80),
    THREE.MathUtils.degToRad(90),
    'XYZ'
  );
  const clampedEuler = clampBone('leftUpperArm', overLimitEuler);
  assert.deepEqual(
    [clampedEuler.x, clampedEuler.y, clampedEuler.z].map((angle) =>
      Math.round(THREE.MathUtils.radToDeg(angle))
    ),
    [100, -45, 70]
  );

  const clampedQuaternion = clampBone(
    'hips',
    new THREE.Quaternion().setFromEuler(overLimitEuler)
  );
  const quaternionEuler = new THREE.Euler().setFromQuaternion(clampedQuaternion, 'XYZ');
  assert.deepEqual(
    [quaternionEuler.x, quaternionEuler.y, quaternionEuler.z].map((angle) =>
      Math.round(THREE.MathUtils.radToDeg(angle))
    ),
    [20, -30, 20]
  );
  assert.deepEqual(BONE_LIMITS.leftShoulder, {
    x: [-30, 30],
    y: [-25, 25],
    z: [-30, 30],
  });
  assert.ok(clampBone('unknownBone', overLimitEuler).equals(overLimitEuler));
});

test('VRM elbows and knees are clamped to their single flexion axis', () => {
  const elbow = clampBone(
    'leftLowerArm',
    new THREE.Euler(THREE.MathUtils.degToRad(-70), 0.3, -0.4)
  );
  const knee = clampBone(
    'leftLowerLeg',
    new THREE.Euler(THREE.MathUtils.degToRad(90), -0.3, 0.4)
  );

  assert.ok(Math.abs(THREE.MathUtils.radToDeg(elbow.x) + 70) < 1e-5);
  assert.ok(Math.abs(elbow.y) < 1e-8 && Math.abs(elbow.z) < 1e-8);
  assert.ok(Math.abs(THREE.MathUtils.radToDeg(knee.x) - 90) < 1e-5);
  assert.ok(Math.abs(knee.y) < 1e-8 && Math.abs(knee.z) < 1e-8);
});

test('main and Kalidokit solvers pass the same static T-pose through normalized VRM bones', () => {
  const sandbox = { window: {}, self: {}, globalThis: {} };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const kalidokitSource = fs.readFileSync(
    new URL('../vendor/kalidokit/kalidokit.umd.js', import.meta.url),
    'utf8'
  );
  vm.runInNewContext(kalidokitSource, sandbox);

  const { wlm, lm2d } = buildStaticPoses().T_Pose_Horiz;
  const expectedLeftDirection = new THREE.Vector3(1, 0, 0);
  const down = new THREE.Vector3(0, -1, 0);
  const runProbe = (solver) => {
    const actor = createSkeletonHierarchy(THREE, 0);
    actor.isVrmAsset = true;
    actor.vrmBoneLimitsEnabled = true;
    const normalizedBone = new THREE.Bone();
    const rigRestWorld = actor.rig.leftUpperArm.getWorldQuaternion(new THREE.Quaternion());
    let normalizedBoneLookups = 0;
    actor.vrm = {
      humanoid: {
        getNormalizedBoneNode(boneName) {
          assert.equal(boneName, 'leftUpperArm');
          normalizedBoneLookups += 1;
          return normalizedBone;
        },
      },
    };
    actor.riggedAssetBoneMap = {
      leftUpperArm: {
        humanBone: 'leftUpperArm',
        bone: normalizedBone,
        restPosition: normalizedBone.position.clone(),
        restWorld: new THREE.Quaternion(),
        rigRestWorld,
      },
    };

    if (solver === 'main') {
      solveSingleActorPose(actor, wlm, lm2d, { snapInstant: true, isCut: true, zScale: 1 });
    } else {
      solveSingleActorKalidokit(actor, wlm, lm2d, {
        snapInstant: true,
        isCut: true,
        zScale: 1,
        kalidokit: sandbox.Kalidokit,
      });
    }
    actor.rig.root.updateMatrixWorld(true);
    syncVrmRetarget(actor);

    const direction = down.clone().applyQuaternion(normalizedBone.quaternion).normalize();
    return {
      error: THREE.MathUtils.radToDeg(direction.angleTo(expectedLeftDirection)),
      normalizedBoneLookups,
    };
  };

  const main = runProbe('main');
  const kalidokit = runProbe('kalidokit');
  assert.equal(main.normalizedBoneLookups, 1);
  assert.equal(kalidokit.normalizedBoneLookups, 1);
  assert.ok(main.error < 21, `Main solver T-pose error should stay within the 70deg VRM arm limit, got ${main.error.toFixed(2)}deg`);
  assert.ok(main.error + 10 < kalidokit.error, `Main solver should not regress against Kalidokit (${main.error.toFixed(2)} vs ${kalidokit.error.toFixed(2)}deg)`);
});

test('VRM retarget clamps normalized humanoid poses and allows disabling the limits', () => {
  const source = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'Hips';
  const arm = new THREE.Bone();
  arm.name = 'LeftUpperArm';
  arm.position.x = 0.2;
  hips.add(arm);
  source.add(hips);
  const mesh = new THREE.SkinnedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshBasicMaterial()
  );
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([hips, arm]));

  const rigRoot = new THREE.Group();
  const lowerTorso = new THREE.Group();
  const upperArm = new THREE.Group();
  upperArm.position.x = 0.2;
  lowerTorso.add(upperArm);
  rigRoot.add(lowerTorso);
  const actor = {
    rig: { root: rigRoot, lowerTorso, leftUpperArm: upperArm },
    vrmBoneLimitsEnabled: true,
  };
  prepareVrmRetarget(actor, source, {
    humanBones: [
      { bone: 'hips', node: 0 },
      { bone: 'leftUpperArm', node: 1 },
    ],
  }, [{ name: 'Hips' }, { name: 'LeftUpperArm' }]);

  upperArm.rotation.x = THREE.MathUtils.degToRad(150);
  rigRoot.updateMatrixWorld(true);
  syncVrmRetarget(actor);
  let armRotation = new THREE.Euler().setFromQuaternion(arm.quaternion, 'XYZ');
  assert.ok(Math.abs(THREE.MathUtils.radToDeg(armRotation.x) - 100) < 1e-5);

  actor.vrm.humanoid.resetNormalizedPose();
  assert.ok(arm.quaternion.angleTo(new THREE.Quaternion()) < 1e-8);
  actor.vrmPoseReset = true;
  syncVrmRetarget(actor);
  assert.ok(arm.quaternion.angleTo(new THREE.Quaternion()) < 1e-8);

  actor.vrmPoseReset = false;
  actor.vrmBoneLimitsEnabled = false;
  syncVrmRetarget(actor);
  armRotation = new THREE.Euler().setFromQuaternion(arm.quaternion, 'XYZ');
  assert.ok(Math.abs(THREE.MathUtils.radToDeg(armRotation.x) - 150) < 1e-5);
});

test('VRM foot skin vertices are lifted above the floor after retargeting', () => {
  const source = new THREE.Group();
  source.position.y = -0.2;
  const hips = new THREE.Bone();
  hips.name = 'Hips';
  const leftFoot = new THREE.Bone();
  leftFoot.name = 'LeftFoot';
  leftFoot.position.y = -0.7;
  hips.add(leftFoot);
  source.add(hips);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    'position',
    new THREE.Float32BufferAttribute([0, -0.03, 0, 0.1, 0, 0, -0.1, 0, 0], 3)
  );
  geometry.setAttribute(
    'skinIndex',
    new THREE.Uint16BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4)
  );
  geometry.setAttribute(
    'skinWeight',
    new THREE.Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4)
  );
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([hips, leftFoot]));

  const actor = createSkeletonHierarchy(THREE, 0);
  prepareVrmRetarget(
    actor,
    source,
    { humanBones: [{ bone: 'hips', node: 0 }, { bone: 'leftFoot', node: 1 }] },
    [{ name: 'Hips' }, { name: 'LeftFoot' }]
  );
  const groundSampleCount = actor.vrmFootGroundVertices
    .reduce((count, sample) => count + sample.indices.length, 0);
  assert.ok(groundSampleCount <= 16, 'Ground correction should cache at most 8 vertices per foot');
  actor.rig.root.attach(source);
  actor.rig.root.updateMatrixWorld(true);

  const measureLowestFootVertex = () => {
    let lowestY = Infinity;
    const point = new THREE.Vector3();
    for (const { mesh: footMesh, indices } of actor.vrmFootGroundVertices) {
      footMesh.skeleton.update();
      for (const index of indices) {
        point.fromBufferAttribute(footMesh.geometry.attributes.position, index);
        footMesh.applyBoneTransform(index, point);
        footMesh.localToWorld(point);
        lowestY = Math.min(lowestY, point.y);
      }
    }
    return lowestY;
  };

  assert.ok(measureLowestFootVertex() < 0, 'Fixture should start with the shoe below the floor');
  syncVrmRetarget(actor);
  assert.ok(measureLowestFootVertex() >= 0.002, 'Retargeting must keep weighted foot vertices above the floor');
  const firstLift = actor.vrmGroundLiftLocal.clone();

  syncVrmRetarget(actor);
  assert.ok(measureLowestFootVertex() >= 0.002, 'Repeated retarget updates must not reintroduce floor penetration');
  assert.ok(actor.vrmGroundLiftLocal.distanceTo(firstLift) < 1e-5, 'Ground correction must not accumulate each update');
});

test('Auto Fusion preserves wrist orientation only when enabled for VRM retargeting', () => {
  const wrist = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 0, 1),
    0.4
  );
  const quats = Object.fromEntries(JOINT_KEYS.map((key) => [key, new THREE.Quaternion()]));
  quats.leftHand = wrist;
  const frames = [{
    t: 0,
    cut: true,
    shotId: 0,
    actors: [{ id: 0, rootPos: [0, 0, 0], quats, groupObs: {} }],
  }];

  const defaultFusion = fuseMultiEngineSequences({ rtmw3dFrames: frames });
  const vrmFusion = fuseMultiEngineSequences(
    { rtmw3dFrames: frames },
    { extremityRollBlend: 1 }
  );

  assert.ok(defaultFusion.frames[0].actors[0].quats.leftHand.angleTo(new THREE.Quaternion()) < 1e-6);
  assert.ok(vrmFusion.frames[0].actors[0].quats.leftHand.angleTo(wrist) < 1e-6);
});

test('VRM secondary bone groups update hair and clothing chains', () => {
  const source = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'hips';
  const head = new THREE.Bone();
  head.name = 'head';
  head.position.y = 0.5;
  const hairRoot = new THREE.Bone();
  hairRoot.name = 'hairRoot';
  hairRoot.position.set(0, -0.1, -0.05);
  const hairMid = new THREE.Bone();
  hairMid.name = 'hairMid';
  hairMid.position.y = -0.3;
  const hairTip = new THREE.Bone();
  hairTip.name = 'hairTip';
  hairTip.position.y = -0.3;
  const skirtRoot = new THREE.Bone();
  skirtRoot.name = 'skirtRoot';
  skirtRoot.position.set(0.1, -0.1, 0);
  const skirtTip = new THREE.Bone();
  skirtTip.name = 'skirtTip';
  skirtTip.position.y = -0.25;
  hips.add(head);
  hips.add(skirtRoot);
  head.add(hairRoot);
  hairRoot.add(hairMid);
  hairMid.add(hairTip);
  skirtRoot.add(skirtTip);
  source.add(hips);

  const mesh = new THREE.SkinnedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshBasicMaterial()
  );
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([hips, head, hairRoot, hairMid, hairTip, skirtRoot, skirtTip]));
  const clone = cloneVrmScene(source);

  const rigRoot = new THREE.Group();
  const lowerTorso = new THREE.Group();
  const headRig = new THREE.Group();
  headRig.position.y = 0.5;
  lowerTorso.add(headRig);
  rigRoot.add(lowerTorso);
  const actor = {
    rig: { root: rigRoot, lowerTorso, head: headRig },
  };
  const nodes = [
    { name: 'hips' },
    { name: 'head' },
    { name: 'hairRoot' },
    { name: 'hairMid' },
    { name: 'hairTip' },
    { name: 'skirtRoot' },
    { name: 'skirtTip' },
  ];
  prepareVrmRetarget(actor, clone, {
    humanBones: [{ bone: 'hips', node: 0 }, { bone: 'head', node: 1 }],
  }, nodes, {
    secondaryAnimation: {
      boneGroups: [2, 5].map((bone) => ({
        bones: [bone],
        center: 0,
        stiffiness: 0,
        gravityPower: 1,
        gravityDir: { x: 1, y: 0, z: 0 },
        dragForce: 0,
        hitRadius: 0,
        colliderGroups: [],
      })),
      colliderGroups: [],
    },
  });

  const originalNow = globalThis.performance.now;
  let nowMs = 1000;
  globalThis.performance.now = () => nowMs;
  try {
    syncVrmRetarget(actor);
    const tip = clone.getObjectByName('hairTip');
    const skirt = clone.getObjectByName('skirtTip');
    const initialX = tip.getWorldPosition(new THREE.Vector3()).x;
    const initialSkirtX = skirt.getWorldPosition(new THREE.Vector3()).x;
    nowMs += 1000 / 60;
    syncVrmRetarget(actor);
    const movedX = tip.getWorldPosition(new THREE.Vector3()).x;
    const movedSkirtX = skirt.getWorldPosition(new THREE.Vector3()).x;
    const lastSpringTip = actor.vrmSecondaryAnimation.groups[0].entries[0].state.current.clone();
    nowMs += 1;
    syncVrmRetarget(actor);

    assert.ok(actor.vrmSecondaryAnimation?.groups[0]?.entries.length >= 2);
    assert.equal(actor.vrmSecondaryAnimation.groups.length, 2);
    assert.ok(movedX > initialX + 0.001, 'default updates should advance the spring simulation');
    assert.ok(movedSkirtX > initialSkirtX + 0.001, 'skirt bones should react to the configured force');
    assert.ok(
      actor.vrmSecondaryAnimation.groups[0].entries[0].state.current.equals(lastSpringTip),
      'repeated render syncs within one display interval must not step physics twice'
    );
  } finally {
    globalThis.performance.now = originalNow;
  }
});

test('generic Vietnamese and English garment bones are prepared as skirt chains', () => {
  const source = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'Hips';
  source.add(hips);
  const roots = [];
  for (const name of ['Dress_Left_Back', 'Vay_Phai_Front', 'Skirt_Center_Side']) {
    const root = new THREE.Bone();
    root.name = name;
    root.position.set(0, -0.1, 0);
    const end = new THREE.Bone();
    end.name = `${name}_end`;
    end.position.y = -0.2;
    root.add(end);
    hips.add(root);
    roots.push(root);
  }
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const vertexCount = geometry.getAttribute('position').count;
  const skinIndices = new Uint16Array(vertexCount * 4);
  const skinWeights = new Float32Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const offset = vertex * 4;
    skinIndices.set([0, 1, 2, 0], offset);
    skinWeights.set([0.2, 0.2, 0.6, 0], offset);
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([hips, ...roots]));

  const lowerTorso = new THREE.Group();
  const rigRoot = new THREE.Group();
  rigRoot.add(lowerTorso);
  const actor = { rig: { root: rigRoot, lowerTorso } };
  const nodes = [{ name: 'Hips' }, ...roots.map((bone) => ({ name: bone.name }))];
  prepareVrmRetarget(actor, source, {
    humanBones: [{ bone: 'hips', node: 0 }],
  }, nodes);

  assert.equal(actor.vrmSkirtRig.chains.length, 3);
  assert.equal(source.getObjectByName('Dress_Left_Back').parent, hips);
  assert.equal(source.getObjectByName('Vay_Phai_Front').parent, hips);
  assert.equal(source.getObjectByName('Skirt_Center_Side').parent, hips);
});

test('VRM 0.x maps assigned sphere colliders and exposes spring hit radii', () => {
  const root = new THREE.Group();
  const hairRoot = new THREE.Bone();
  hairRoot.name = 'hairRoot';
  const hairTip = new THREE.Bone();
  hairTip.name = 'hairTip';
  hairTip.position.y = -0.3;
  hairRoot.add(hairTip);
  const head = new THREE.Bone();
  head.name = 'head';
  root.add(hairRoot, head);
  root.updateMatrixWorld(true);

  const data = prepareVrmCollisionData(root, [
    { name: 'hairRoot' }, { name: 'hairTip' }, { name: 'head' },
  ], {
    specVersion: '0.0',
    secondaryAnimation: {
      boneGroups: [{
        bones: [0, 0],
        colliderGroups: [0],
        hitRadius: 0.02,
        stiffiness: 0.6,
        gravityPower: 1,
        gravityDir: { x: 0, y: -1, z: 0 },
        dragForce: 0.2,
      }],
      colliderGroups: [{
        node: 2,
        colliders: [{ offset: { x: 0, y: -0.1, z: 0 }, radius: 0.12 }],
      }],
    },
  });

  const helpers = createVrmColliderHelpers(data);
  assert.equal(data.version, '0.0');
  assert.equal(data.groups.length, 1);
  assert.equal(data.duplicateBoneCount, 1, 'a spring bone referenced twice has one solver owner');
  assert.equal(data.assignedColliderGroupCount, 1);
  assert.equal(data.groups[0].colliders[0].node, head);
  assert.equal(data.groups[0].entries[0].hitRadius, 0.02);
  assert.equal(helpers.length, 2, 'show both the source collider and spring hit radius');
  assert.ok(helpers.every((helper) => !helper.visible));
});

test('VRM 1.0 uses capsule shapes and per-joint spring settings', () => {
  const root = new THREE.Group();
  const hairRoot = new THREE.Bone();
  hairRoot.name = 'hairRoot';
  const hairTip = new THREE.Bone();
  hairTip.name = 'hairTip';
  hairTip.position.y = -0.3;
  hairRoot.add(hairTip);
  const body = new THREE.Bone();
  body.name = 'body';
  root.add(hairRoot, body);
  root.updateMatrixWorld(true);
  const nodes = [{ name: 'hairRoot' }, { name: 'hairTip' }, { name: 'body' }];
  const vrmSpec = { humanBones: { head: { node: 2 } } };
  assert.ok(isVrmAsset(vrmSpec, nodes), 'VRM 1.0 humanoid bones are an object map');

  const data = prepareVrmCollisionData(root, nodes, null, {
    specVersion: '1.0',
    colliders: [{
      node: 2,
      shape: { capsule: { offset: { x: 0, y: 0, z: 0 }, tail: { x: 0, y: -0.6, z: 0 }, radius: 0.1 } },
    }],
    colliderGroups: [{ name: 'body capsule', colliders: [0] }],
    springs: [{
      name: 'Hair spring',
      colliderGroups: [0],
      joints: [
        { node: 0, hitRadius: 0.025, stiffness: 0.7, gravityPower: 0.8, gravityDir: { y: -1 }, dragForce: 0.3 },
        { node: 1, hitRadius: 0.01, stiffness: 0.2, gravityPower: 0.1, gravityDir: { y: -1 }, dragForce: 0.1 },
      ],
    }],
  });

  const helpers = createVrmColliderHelpers(data);
  assert.equal(data.version, '1.0');
  assert.equal(data.colliderGroups[0].colliders[0].type, 'capsule');
  assert.equal(data.groups[0].colliders[0].type, 'capsule');
  assert.equal(data.groups[0].entries.length, 1);
  assert.equal(data.groups[0].entries[0].stiffness, 0.28);
  assert.equal(data.groups[0].entries[0].hitRadius, 0.025);
  assert.equal(helpers.length, 2, 'show both the source capsule and spring hit radius');
  assert.equal(helpers[0].children.length, 3, 'capsule helper has a body and two end caps');
});

test('VRM skirt spring groups receive capsules along both thigh bones', () => {
  const root = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'J_Bip_C_Hips';
  const spine = new THREE.Bone();
  spine.name = 'J_Bip_C_Spine';
  spine.position.y = 0.25;
  const chest = new THREE.Bone();
  chest.name = 'J_Bip_C_Chest';
  chest.position.y = 0.25;
  hips.add(spine);
  spine.add(chest);
  const thigh = new THREE.Bone();
  thigh.name = 'J_Bip_L_UpperLeg';
  thigh.position.set(0.1, -0.3, 0);
  const knee = new THREE.Bone();
  knee.name = 'J_Bip_L_LowerLeg';
  knee.position.y = -0.45;
  thigh.add(knee);
  const rightThigh = new THREE.Bone();
  rightThigh.name = 'J_Bip_R_UpperLeg';
  rightThigh.position.set(-0.1, -0.3, 0);
  const rightKnee = new THREE.Bone();
  rightKnee.name = 'J_Bip_R_LowerLeg';
  rightKnee.position.y = -0.45;
  rightThigh.add(rightKnee);
  hips.add(thigh, rightThigh);
  const skirtRoot = new THREE.Bone();
  skirtRoot.name = 'J_Sec_L_SkirtFront';
  skirtRoot.position.set(0.1, -0.2, 0.1);
  const skirtTip = new THREE.Bone();
  skirtTip.name = 'J_Sec_L_SkirtFront_end';
  skirtTip.position.y = -0.2;
  skirtRoot.add(skirtTip);
  hips.add(skirtRoot);
  root.add(hips);

  const bones = [hips, spine, chest, thigh, knee, rightThigh, rightKnee, skirtRoot, skirtTip];
  root.updateMatrixWorld(true);
  const capsuleSegments = [
    [hips, spine, 0.08],
    [spine, chest, 0.08],
    [thigh, knee, 0.04],
    [rightThigh, rightKnee, 0.04],
  ];
  for (const [bone, child, radius] of capsuleSegments) {
    const start = bone.getWorldPosition(new THREE.Vector3());
    const end = child.getWorldPosition(new THREE.Vector3());
    const axis = end.clone().sub(start).normalize();
    const side = new THREE.Vector3(1, 0, 0);
    if (Math.abs(axis.dot(side)) > 0.9) side.set(0, 0, 1);
    side.addScaledVector(axis, -side.dot(axis)).normalize();
    const forward = axis.clone().cross(side).normalize();
    const points = [];
    for (const t of [0.1, 0.3, 0.5, 0.7, 0.9]) {
      const center = start.clone().lerp(end, t);
      points.push(
        center.clone().addScaledVector(side, radius),
        center.clone().addScaledVector(side, -radius),
        center.clone().addScaledVector(forward, radius),
        center.clone().addScaledVector(forward, -radius)
      );
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(
      points.flatMap((point) => point.toArray()), 3
    ));
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(
      new Uint16Array(points.length * 4).map((_, index) =>
        index % 4 === 0 ? bones.indexOf(bone) : 0
      ), 4
    ));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(
      new Float32Array(points.length * 4).map((_, index) => index % 4 === 0 ? 1 : 0), 4
    ));
    const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
    root.add(mesh);
    root.updateMatrixWorld(true);
    mesh.bind(new THREE.Skeleton(bones));
  }
  root.scale.setScalar(1.5);
  root.updateMatrixWorld(true);

  const rigRoot = new THREE.Group();
  const lowerTorso = new THREE.Group();
  const leftUpperLeg = new THREE.Group();
  leftUpperLeg.position.set(0.1, -0.3, 0);
  const leftLowerLeg = new THREE.Group();
  leftLowerLeg.position.y = -0.45;
  const rightUpperLeg = new THREE.Group();
  rightUpperLeg.position.set(-0.1, -0.3, 0);
  const rightLowerLeg = new THREE.Group();
  rightLowerLeg.position.y = -0.45;
  lowerTorso.add(leftUpperLeg, rightUpperLeg);
  leftUpperLeg.add(leftLowerLeg);
  rightUpperLeg.add(rightLowerLeg);
  rigRoot.add(lowerTorso);
  rigRoot.updateMatrixWorld(true);
  const actor = {
    rig: {
      root: rigRoot, lowerTorso, leftUpperLeg, leftLowerLeg, rightUpperLeg, rightLowerLeg,
    },
  };
  const nodes = bones.map((bone) => ({ name: bone.name }));

  prepareVrmRetarget(actor, root, {
    humanBones: [
      { bone: 'hips', node: bones.indexOf(hips) },
      { bone: 'spine', node: bones.indexOf(spine) },
      { bone: 'chest', node: bones.indexOf(chest) },
      { bone: 'leftUpperLeg', node: bones.indexOf(thigh) },
      { bone: 'leftLowerLeg', node: bones.indexOf(knee) },
      { bone: 'rightUpperLeg', node: bones.indexOf(rightThigh) },
      { bone: 'rightLowerLeg', node: bones.indexOf(rightKnee) },
    ],
  }, nodes, {
    specVersion: '0.0',
    secondaryAnimation: {
      boneGroups: [{
        bones: [bones.indexOf(skirtRoot)],
        colliderGroups: [0],
        hitRadius: 0.02,
        stiffiness: 0.5,
        gravityPower: 1,
        gravityDir: { y: -1 },
        dragForce: 0.1,
      }],
      colliderGroups: [{
        node: bones.indexOf(thigh),
        colliders: [{ offset: { x: 0, y: 0, z: 0 }, radius: 0.05 }],
      }],
    },
  });

  const thighCapsules = actor.vrmSecondaryAnimation.groups[0].colliders;
  assert.equal(actor.vrmSkirtRig.chains.length, 1);
  assert.equal(thighCapsules.length, 4);
  assert.ok(thighCapsules.every((collider) => collider.type === 'capsule'));
  assert.deepEqual(
    new Set(thighCapsules.map((collider) => collider.source)),
    new Set([
      'generated skirt mesh capsule: hips->spine',
      'generated skirt mesh capsule: spine->chest',
      'generated skirt mesh capsule: leftUpperLeg->leftLowerLeg',
      'generated skirt mesh capsule: rightUpperLeg->rightLowerLeg',
    ])
  );
  assert.equal(actor.vrmSecondaryAnimation.generatedSkirtCapsuleCount, 4);
  assert.ok(thighCapsules.every((collider) => collider.radius > 0 && collider.radius < 0.2));
  for (const collider of thighCapsules) {
    const expectedRadius = collider.source.includes('leftUpperLeg') ||
      collider.source.includes('rightUpperLeg') ? 0.04 : 0.08;
    const scale = collider.node.getWorldScale(new THREE.Vector3());
    const worldRadius = collider.radius * Math.max(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
    assert.ok(Math.abs(worldRadius - expectedRadius * 1.5) < 1e-4);
    assert.ok(collider.offset.length() > 0, 'capsule endpoints are inset from joints');
  }
  assert.equal(actor.vrmSecondaryAnimation.colliderGroups
    .flatMap((group) => group.colliders)
    .some((collider) => collider.source === 'VRM 0.x'), false,
  'replaced skirt thigh spheres are not rendered as active colliders');
});

test('VRM skirt chains are named, pelvis-parented and retain their skin weights', () => {
  const source = new THREE.Group();
  const hips = new THREE.Bone();
  hips.name = 'J_Bip_C_Hips';
  const leftLeg = new THREE.Bone();
  leftLeg.name = 'J_Bip_L_UpperLeg';
  leftLeg.position.set(0.1, -0.3, 0);
  const rightLeg = new THREE.Bone();
  rightLeg.name = 'J_Bip_R_UpperLeg';
  rightLeg.position.set(-0.1, -0.3, 0);
  hips.add(leftLeg, rightLeg);
  source.add(hips);

  const bones = [hips, leftLeg, rightLeg];
  const skirtRoots = [];
  for (const [side, parent] of [['L', leftLeg], ['R', rightLeg]]) {
    for (const direction of ['Back', 'Front', 'Side']) {
      const root = new THREE.Bone();
      root.name = `J_Sec_${side}_Skirt${direction}`;
      root.position.set(side === 'L' ? 0.05 : -0.05, -0.05, direction === 'Front' ? -0.1 : 0.1);
      const end = new THREE.Bone();
      end.name = `${root.name}_end`;
      end.position.set(0, -0.2, 0);
      root.add(end);
      parent.add(root);
      bones.push(root, end);
      skirtRoots.push(root);
    }
  }
  const coatRoot = new THREE.Bone();
  coatRoot.name = 'J_Sec_L_CoatSkirtSide1';
  const coatMiddle = new THREE.Bone();
  coatMiddle.name = 'J_Sec_L_CoatSkirtSide2';
  coatMiddle.position.y = -0.2;
  const coatEnd = new THREE.Bone();
  coatEnd.name = 'J_Sec_L_CoatSkirtSide2_end';
  coatEnd.position.y = -0.2;
  coatRoot.add(coatMiddle);
  coatMiddle.add(coatEnd);
  leftLeg.add(coatRoot);
  bones.push(coatRoot, coatMiddle, coatEnd);

  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const vertexCount = geometry.getAttribute('position').count;
  const skinIndices = new Uint16Array(vertexCount * 4);
  const skinWeights = new Float32Array(vertexCount * 4);
  const weightedRootIndex = bones.indexOf(skirtRoots[0]);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const offset = vertex * 4;
    skinIndices.set([0, 1, weightedRootIndex, 0], offset);
    skinWeights.set([0.2, 0.2, 0.6, 0], offset);
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  source.add(mesh);
  source.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton(bones));
  const clone = cloneVrmScene(source);

  const lowerTorso = new THREE.Group();
  const leftUpperLeg = new THREE.Group();
  const rightUpperLeg = new THREE.Group();
  lowerTorso.add(leftUpperLeg, rightUpperLeg);
  const rigRoot = new THREE.Group();
  rigRoot.add(lowerTorso);
  const actor = {
    rig: { root: rigRoot, lowerTorso, leftUpperLeg, rightUpperLeg },
  };
  const nodes = bones.map((bone) => ({ name: bone.name }));
  clone.updateMatrixWorld(true);
  const expectedSkirtWorldPositions = skirtRoots.map((bone) =>
    clone.getObjectByName(bone.name).getWorldPosition(new THREE.Vector3())
  );
  prepareVrmRetarget(actor, clone, {
    humanBones: [
      { bone: 'hips', node: 0 },
      { bone: 'leftUpperLeg', node: 1 },
      { bone: 'rightUpperLeg', node: 2 },
    ],
  }, nodes);

  const clonedHips = clone.getObjectByName('J_Bip_C_Hips');
  const clonedMesh = clone.children.find((child) => child.isSkinnedMesh);
  assert.equal(actor.vrmSkirtRig.chains.length, 7);
  assert.equal(actor.vrmSkirtRig.weightedVertices, vertexCount);
  clone.updateMatrixWorld(true);
  skirtRoots.forEach((bone, index) => {
    assert.ok(
      clone.getObjectByName(`skirt_${['back', 'front', 'side'][index % 3]}_${index < 3 ? 'L' : 'R'}_01`)
        .getWorldPosition(new THREE.Vector3()).distanceTo(expectedSkirtWorldPositions[index]) < 1e-6,
      'reparenting should preserve the skirt rest pose'
    );
  });
  assert.equal(clone.getObjectByName('skirt_front_L_01').parent, clonedHips);
  assert.equal(clone.getObjectByName('skirt_front_L_02').parent.name, 'skirt_front_L_01');
  assert.equal(clone.getObjectByName('skirt_coat_side_L_01').parent, clonedHips);
  assert.equal(clone.getObjectByName('skirt_coat_side_L_03').parent.name, 'skirt_coat_side_L_02');
  assert.equal(clonedMesh.skeleton.bones[weightedRootIndex].name, 'skirt_back_L_01');
  assert.ok(
    Array.from(clonedMesh.geometry.getAttribute('skinWeight').array)
      .every((weight, index) => weight === skinWeights[index]),
    'existing garment skin weights should remain unchanged'
  );
});
