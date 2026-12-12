import * as THREE from '../../vendor/three/build/three.module.js';
import { clampForwardElevation } from '../solvers/rig_solver.js';
import { clampBone } from './boneLimits.js';
import { prepareVrmCollisionData } from './vrm_colliders.js';
import { nameVrmSkirtChains, prepareVrmSkirtRig } from './vrm_skirt.js';
import { buildCapsules } from './autoCapsules.js';
import { applyVrmFingerPose, prepareVrmFingerRig } from './vrm_fingers.js';

export function cloneVrmScene(source) {
  const clone = source.clone(true);
  const sourceNodes = [];
  const clonedNodes = [];
  source.traverse((node) => sourceNodes.push(node));
  clone.traverse((node) => clonedNodes.push(node));

  if (sourceNodes.length !== clonedNodes.length) {
    throw new Error('Cannot clone VRM: source and cloned scene hierarchies differ');
  }

  const cloneBySource = new Map(
    sourceNodes.map((node, index) => [node, clonedNodes[index]])
  );
  for (const sourceNode of sourceNodes) {
    if (!sourceNode.isSkinnedMesh) continue;

    const clonedMesh = cloneBySource.get(sourceNode);
    if (!sourceNode.skeleton || !clonedMesh?.isSkinnedMesh) {
      throw new Error(`Cannot clone VRM skin "${sourceNode.name || 'unnamed'}"`);
    }

    const clonedBones = sourceNode.skeleton.bones.map((bone) => cloneBySource.get(bone));
    if (clonedBones.some((bone) => !bone)) {
      throw new Error(`Cannot clone VRM skin "${sourceNode.name || 'unnamed'}": a skeleton bone is outside the asset scene`);
    }

    clonedMesh.skeleton = sourceNode.skeleton.clone();
    clonedMesh.skeleton.bones = clonedBones;
    clonedMesh.bind(clonedMesh.skeleton, sourceNode.bindMatrix);
  }

  return clone;
}

export const VRM_RIG_KEY_MAP = Object.freeze({
  hips: 'lowerTorso',
  spine: 'midTorso',
  chest: 'upperTorso',
  upperChest: 'upperTorso',
  neck: 'neck',
  head: 'head',
  leftShoulder: 'leftClavicle',
  rightShoulder: 'rightClavicle',
  leftUpperArm: 'leftUpperArm',
  leftLowerArm: 'leftLowerArm',
  leftHand: 'leftHand',
  rightUpperArm: 'rightUpperArm',
  rightLowerArm: 'rightLowerArm',
  rightHand: 'rightHand',
  leftUpperLeg: 'leftUpperLeg',
  leftLowerLeg: 'leftLowerLeg',
  leftFoot: 'leftFoot',
  rightUpperLeg: 'rightUpperLeg',
  rightLowerLeg: 'rightLowerLeg',
  rightFoot: 'rightFoot',
});

export const VRM_BONE_PATTERNS = Object.freeze({
  lowerTorso: ['hips', 'pelvis', 'hip', 'root'],
  midTorso: ['spine', 'spine1', 'spine2'],
  upperTorso: ['chest', 'upperchest', 'spine3'],
  neck: ['neck'],
  head: ['head'],
  leftClavicle: ['leftshoulder', 'j_bip_l_shoulder'],
  rightClavicle: ['rightshoulder', 'j_bip_r_shoulder'],
  leftUpperArm: ['leftupperarm', 'leftarm', 'j_bip_l_upperarm'],
  leftLowerArm: ['leftlowerarm', 'leftelbow', 'leftforearm', 'j_bip_l_lowerarm'],
  leftHand: ['lefthand', 'leftwrist', 'j_bip_l_hand'],
  rightUpperArm: ['rightupperarm', 'rightarm', 'j_bip_r_upperarm'],
  rightLowerArm: ['rightlowerarm', 'rightelbow', 'rightforearm', 'j_bip_r_lowerarm'],
  rightHand: ['righthand', 'rightwrist', 'j_bip_r_hand'],
  leftUpperLeg: ['leftupperleg', 'leftthigh', 'leftleg', 'j_bip_l_upperleg'],
  leftLowerLeg: ['leftlowerleg', 'leftknee', 'leftshin', 'j_bip_l_lowerleg'],
  leftFoot: ['leftfoot', 'leftankle', 'j_bip_l_foot'],
  rightUpperLeg: ['rightupperleg', 'rightthigh', 'rightleg', 'j_bip_r_upperleg'],
  rightLowerLeg: ['rightlowerleg', 'rightknee', 'rightshin', 'j_bip_r_lowerleg'],
  rightFoot: ['rightfoot', 'rightankle', 'j_bip_r_foot'],
});

const VRM_SEGMENT_CHILD_KEY = Object.freeze({
  leftUpperArm: 'leftLowerArm',
  leftLowerArm: 'leftHand',
  rightUpperArm: 'rightLowerArm',
  rightLowerArm: 'rightHand',
  leftUpperLeg: 'leftLowerLeg',
  leftLowerLeg: 'leftFoot',
  rightUpperLeg: 'rightLowerLeg',
  rightLowerLeg: 'rightFoot',
});

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const VRM_GROUND_CLEARANCE = 0.003;
const VRM_GROUND_SAMPLES_PER_FOOT = 8;

function collectVrmFootGroundVertices(skinned, boneSet, vrmBoneNodes, mapping) {
  const footBones = new Map([
    ['left', new Set()],
    ['right', new Set()],
  ]);
  for (const [humanBone, nodeName] of vrmBoneNodes) {
    const match = /^(left|right)(foot|toes)$/i.exec(humanBone);
    if (!match) continue;
    const bone = [...boneSet].find((candidate) => candidate.name === nodeName);
    if (bone) footBones.get(match[1].toLowerCase()).add(bone);
  }
  for (const side of ['left', 'right']) {
    const bone = mapping[`${side}Foot`]?.bone;
    if (bone) footBones.get(side).add(bone);
  }
  if ([...footBones.values()].every((bones) => bones.size === 0)) return [];

  const candidates = { left: [], right: [] };
  const point = new THREE.Vector3();
  for (const mesh of skinned) {
    const position = mesh.geometry?.attributes?.position;
    const skinIndex = mesh.geometry?.attributes?.skinIndex;
    const skinWeight = mesh.geometry?.attributes?.skinWeight;
    const applyBoneTransform = mesh.applyBoneTransform || mesh.boneTransform;
    if (!position || !skinIndex || !skinWeight || !mesh.skeleton || typeof applyBoneTransform !== 'function') continue;

    mesh.updateWorldMatrix(true, false);
    mesh.skeleton.update();
    for (let vertexIndex = 0; vertexIndex < skinIndex.count; vertexIndex++) {
      let candidateSide = null;
      let candidateWeight = 0.02;
      for (let influence = 0; influence < Math.min(skinIndex.itemSize, skinWeight.itemSize); influence++) {
        const weight = skinWeight.getComponent(vertexIndex, influence);
        const boneIndex = skinIndex.getComponent(vertexIndex, influence);
        const bone = mesh.skeleton.bones[boneIndex];
        for (const side of ['left', 'right']) {
          if (weight > candidateWeight && footBones.get(side).has(bone)) {
            candidateSide = side;
            candidateWeight = weight;
          }
        }
      }
      if (!candidateSide) continue;

      point.fromBufferAttribute(position, vertexIndex);
      applyBoneTransform.call(mesh, vertexIndex, point);
      point.applyMatrix4(mesh.matrixWorld);
      candidates[candidateSide].push({ mesh, index: vertexIndex, y: point.y });
    }
  }

  const result = [];
  for (const side of ['left', 'right']) {
    const selected = candidates[side]
      .sort((a, b) => a.y - b.y)
      .slice(0, VRM_GROUND_SAMPLES_PER_FOOT);
    const byMesh = new Map();
    for (const candidate of selected) {
      if (!byMesh.has(candidate.mesh)) byMesh.set(candidate.mesh, []);
      byMesh.get(candidate.mesh).push(candidate.index);
    }
    for (const [mesh, indices] of byMesh) result.push({ mesh, indices });
  }
  return result;
}

function restoreVrmGroundLift(actor) {
  const root = actor.riggedAssetRoot;
  if (!root || !actor.vrmGroundLiftLocal) return;
  root.position.sub(actor.vrmGroundLiftLocal);
  actor.vrmGroundLiftLocal = null;
  root.updateWorldMatrix(true, true);
}

function clampVrmFeetToGround(actor) {
  const root = actor.riggedAssetRoot;
  if (!root) return;

  const vertices = actor.vrmFootGroundVertices;
  if (!Array.isArray(vertices) || vertices.length === 0) return;

  actor.rig?.root?.updateWorldMatrix(true, true);
  root.updateWorldMatrix(true, true);
  const point = new THREE.Vector3();
  let lowestY = Infinity;
  for (const { mesh, indices } of vertices) {
    mesh.skeleton?.update();
    const position = mesh.geometry?.attributes?.position;
    const applyBoneTransform = mesh.applyBoneTransform || mesh.boneTransform;
    if (!position || typeof applyBoneTransform !== 'function') continue;
    mesh.updateWorldMatrix(true, false);
    for (const index of indices) {
      point.fromBufferAttribute(position, index);
      applyBoneTransform.call(mesh, index, point);
      point.applyMatrix4(mesh.matrixWorld);
      lowestY = Math.min(lowestY, point.y);
    }
  }
  if (!Number.isFinite(lowestY)) return;

  const liftY = Math.max(0, VRM_GROUND_CLEARANCE - lowestY);
  if (liftY <= 1e-6) return;

  const parent = root.parent;
  let localLift = new THREE.Vector3(0, liftY, 0);
  if (parent) {
    parent.updateWorldMatrix(true, false);
    const localOrigin = parent.worldToLocal(new THREE.Vector3(0, 0, 0));
    const localGroundOffset = parent.worldToLocal(new THREE.Vector3(0, liftY, 0));
    localLift = localGroundOffset.sub(localOrigin);
  }
  root.position.add(localLift);
  actor.vrmGroundLiftLocal = localLift;
  root.updateWorldMatrix(true, true);
}

export function resetVrmSecondaryAnimation(actor) {
  if (actor?.vrmOfficial?.springBoneManager) {
    actor.vrmOfficial.springBoneManager.reset();
  }
  const simulation = actor?.vrmSecondaryAnimation;
  if (!simulation) return;
  simulation.lastUpdateMs = null;
  for (const group of simulation.groups) {
    for (const entry of group.entries) {
      entry.state.previous = null;
      entry.state.current = null;
    }
  }
  actor.riggedAssetRoot?.updateMatrixWorld(true);
}

export function updateVrmSecondaryAnimation(actor, deltaTimeSec = null) {
  const simulation = actor?.vrmSecondaryAnimation;
  if (!simulation) return;

  const nowMs = globalThis.performance?.now?.() ?? Date.now();
  const measuredElapsedSec = simulation.lastUpdateMs === null
    ? 1 / 60
    : (nowMs - simulation.lastUpdateMs) / 1000;
  if (!Number.isFinite(deltaTimeSec) && measuredElapsedSec < 1 / 120) return;
  const elapsedSec = Number.isFinite(deltaTimeSec)
    ? deltaTimeSec
    : measuredElapsedSec;
  const dt = clamp(Number.isFinite(elapsedSec) ? elapsedSec : 1 / 60, 0, 0.05);
  simulation.lastUpdateMs = nowMs;

  const worldColliders = new Map();
  for (const group of simulation.groups) {
    const colliders = [];
    for (const collider of group.colliders) {
      if (!collider.node) continue;
      collider.node.updateWorldMatrix(true, false);
      const scale = collider.node.getWorldScale(new THREE.Vector3());
      const radiusScale = Math.max(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
      const start = collider.offset.clone().applyMatrix4(collider.node.matrixWorld);
      const end = collider.type === 'capsule'
        ? collider.tail.clone().applyMatrix4(collider.node.matrixWorld)
        : start.clone();
      colliders.push({
        start,
        end,
        radius: collider.radius * collider.radiusScale * radiusScale,
      });
    }
    worldColliders.set(group, colliders);
  }

  const bonePosition = new THREE.Vector3();
  const tipPosition = new THREE.Vector3();
  const tailDirection = new THREE.Vector3();
  const gravity = new THREE.Vector3();
  const parentWorld = new THREE.Quaternion();
  const boneWorld = new THREE.Quaternion();
  const desiredWorld = new THREE.Quaternion();
  const desiredLocal = new THREE.Quaternion();
  const swing = new THREE.Quaternion();
  const coneSwing = new THREE.Quaternion();

  for (const group of simulation.groups) {
    group.center?.updateWorldMatrix(true, false);
    for (const entry of group.entries) {
      const { bone, child } = entry;
      gravity.copy(entry.gravityDir || group.gravityDir);
      if (group.center) {
        gravity.applyQuaternion(group.center.getWorldQuaternion(new THREE.Quaternion()));
      }
      if (gravity.lengthSq() > 1e-8) {
        gravity.normalize().multiplyScalar((entry.gravityPower ?? group.gravityPower) * 9.81);
      }
      bone.updateWorldMatrix(true, false);
      bone.getWorldPosition(bonePosition);
      bone.getWorldQuaternion(boneWorld);
      tailDirection.copy(entry.tailLocal).applyQuaternion(boneWorld).normalize();
      tipPosition.copy(bonePosition).addScaledVector(tailDirection, entry.tailLength);

      if (dt > 1e-6) {
        if (!entry.state.current) {
          entry.state.previous = tipPosition.clone();
          entry.state.current = tipPosition.clone();
        } else {
          const nextTip = tipPosition.clone();
          const velocity = entry.state.current.clone().sub(entry.state.previous);
          nextTip.addScaledVector(velocity, 1 - (entry.dragForce ?? group.dragForce));
          nextTip.addScaledVector(gravity, dt * dt);
          nextTip.lerp(
            tipPosition,
            clamp((entry.stiffness ?? group.stiffness) * dt * 30, 0, 1)
          );

          tailDirection.copy(nextTip).sub(bonePosition);
          if (tailDirection.lengthSq() < 1e-8) tailDirection.copy(entry.tailLocal).applyQuaternion(boneWorld);
          tailDirection.normalize();
          nextTip.copy(bonePosition).addScaledVector(tailDirection, entry.tailLength);

          for (const collider of worldColliders.get(group) || []) {
            const boneScale = entry.bone.getWorldScale(new THREE.Vector3());
            const hitRadius = entry.hitRadius * group.hitRadiusScale
              * Math.max(Math.abs(boneScale.x), Math.abs(boneScale.y), Math.abs(boneScale.z));
            const minDistance = collider.radius + hitRadius;
            const segment = collider.end.clone().sub(collider.start);
            for (let iteration = 0; iteration < 3; iteration++) {
              const along = segment.lengthSq() > 1e-8
                ? clamp(nextTip.clone().sub(collider.start).dot(segment) / segment.lengthSq(), 0, 1)
                : 0;
              const closest = collider.start.clone().addScaledVector(segment, along);
              const offset = nextTip.clone().sub(closest);
              if (offset.lengthSq() >= minDistance * minDistance) break;
              if (offset.lengthSq() < 1e-8) offset.set(0, 0, 1);
              nextTip.copy(closest).addScaledVector(offset.normalize(), minDistance);
              tailDirection.copy(nextTip).sub(bonePosition).normalize();
              nextTip.copy(bonePosition).addScaledVector(tailDirection, entry.tailLength);
            }
          }

          if (group.kind === 'hair' || group.kind === 'skirt') {
            const restDirection = entry.tailLocal
              .clone()
              .applyQuaternion(boneWorld)
              .normalize();
            tailDirection.copy(nextTip).sub(bonePosition).normalize();
            const angle = restDirection.angleTo(tailDirection);
            const maxAngle = THREE.MathUtils.degToRad(group.kind === 'hair' ? 24 : 34);
            if (angle > maxAngle) {
              coneSwing.setFromUnitVectors(restDirection, tailDirection);
              coneSwing.slerp(new THREE.Quaternion(), 1 - (maxAngle / angle));
              tailDirection.copy(restDirection).applyQuaternion(coneSwing).normalize();
              nextTip.copy(bonePosition).addScaledVector(tailDirection, entry.tailLength);
            }
          }
          entry.state.previous.copy(entry.state.current);
          entry.state.current.copy(nextTip);
          swing.setFromUnitVectors(
            entry.tailLocal.clone().applyQuaternion(boneWorld).normalize(),
            tailDirection
          );
          desiredWorld.copy(swing).multiply(boneWorld).normalize();
          if (bone.parent) {
            bone.parent.updateWorldMatrix(true, false);
            bone.parent.getWorldQuaternion(parentWorld);
            desiredLocal.copy(parentWorld).invert().multiply(desiredWorld).normalize();
            bone.quaternion.copy(desiredLocal);
          } else {
            bone.quaternion.copy(desiredWorld);
          }
          bone.updateWorldMatrix(true, false);
        }
      }
      child.updateWorldMatrix(true, false);
    }
  }
  actor.riggedAssetRoot?.updateMatrixWorld(true);
}

export function isVrmAsset(vrmSpec, vrmNodes) {
  return Boolean(
    vrmSpec?.humanBones &&
    (Array.isArray(vrmSpec.humanBones) || typeof vrmSpec.humanBones === 'object') &&
    Array.isArray(vrmNodes)
  );
}

export function prepareVrmRetarget(
  actor, rootObj, vrmSpec = null, vrmNodes = null, vrmExtension = null, springBoneExtension = null, officialVrm = null
) {
  if (!isVrmAsset(vrmSpec, vrmNodes)) {
    actor.isVrmAsset = false;
    actor.vrm = null;
    actor.riggedAssetBoneMap = null;
    actor.vrmSecondaryAnimation = null;
    actor.vrmSkirtRig = null;
    actor.vrmFingerRig = null;
    return null;
  }

  const skinned = [];
  rootObj.traverse((node) => {
    if (node.isSkinnedMesh) skinned.push(node);
  });
  if (skinned.length === 0) {
    actor.isVrmAsset = false;
    actor.vrm = null;
    actor.riggedAssetBoneMap = null;
    actor.vrmSecondaryAnimation = null;
    actor.vrmSkirtRig = null;
    actor.vrmFingerRig = null;
    return null;
  }

  const boneSet = new Set();
  for (const mesh of skinned) {
    for (const bone of (mesh.skeleton?.bones || [])) boneSet.add(bone);
  }

  const vrmBoneNodes = new Map();
  if (vrmSpec?.humanBones && Array.isArray(vrmNodes)) {
    const humanBones = Array.isArray(vrmSpec.humanBones)
      ? vrmSpec.humanBones.map((entry) => [entry.bone, entry.node])
      : Object.entries(vrmSpec.humanBones).map(([bone, entry]) => [bone, entry?.node]);
    for (const [bone, node] of humanBones) {
      const index = Number(node);
      const nodeName = vrmNodes[index]?.name;
      if (Number.isInteger(index) && nodeName) {
        vrmBoneNodes.set(bone, String(nodeName));
      }
    }
  }

  const mapping = {};
  const normalizedBoneNodes = new Map();
  for (const [rigKey, patterns] of Object.entries(VRM_BONE_PATTERNS)) {
    let sourceBone = null;
    let humanBone = null;

    const humanNames = Object.keys(VRM_RIG_KEY_MAP)
      .filter((humanName) => VRM_RIG_KEY_MAP[humanName] === rigKey);
    if (rigKey === 'upperTorso') {
      humanNames.sort((a, b) => Number(b === 'upperChest') - Number(a === 'upperChest'));
    }
    for (const humanName of humanNames) {
      const nodeName = vrmBoneNodes.get(humanName);
      if (!nodeName) continue;
      for (const candidate of boneSet) {
        if (String(candidate.name || '') === nodeName) {
          sourceBone = candidate;
          humanBone = humanName;
          break;
        }
      }
      if (sourceBone) break;
    }

    if (!sourceBone) {
      for (const candidate of boneSet) {
        const compact = String(candidate.name || '')
          .toLowerCase()
          .replace(/[^a-z0-9]/g, '');
        if (patterns.some((pattern) =>
          compact.includes(pattern.replace(/[^a-z0-9]/g, ''))
        )) {
          sourceBone = candidate;
          humanBone = humanNames[0] || null;
          break;
        }
      }
    }

    if (!sourceBone) continue;

    const rigNode = actor.rig?.[rigKey];
    sourceBone.updateWorldMatrix(true, false);
    rigNode?.updateWorldMatrix(true, false);
    mapping[rigKey] = {
      bone: sourceBone,
      humanBone,
      restWorld: sourceBone.getWorldQuaternion(new THREE.Quaternion()),
      restPosition: sourceBone.position.clone(),
      rigRestWorld: rigNode?.getWorldQuaternion(new THREE.Quaternion()) || new THREE.Quaternion(),
    };
    if (humanBone) normalizedBoneNodes.set(humanBone, sourceBone);
  }
  for (const [humanBone, nodeName] of vrmBoneNodes) {
    const sourceBone = [...boneSet].find((candidate) => String(candidate.name || '') === nodeName);
    if (sourceBone) normalizedBoneNodes.set(humanBone, sourceBone);
  }
  for (const [rigKey, entry] of Object.entries(mapping)) {
    const childRigKey = VRM_SEGMENT_CHILD_KEY[rigKey];
    const childBone = childRigKey ? mapping[childRigKey]?.bone : null;
    if (!childBone) continue;

    entry.childRigKey = childRigKey;
    entry.restSegmentDirection = childBone.getWorldPosition(new THREE.Vector3())
      .sub(entry.bone.getWorldPosition(new THREE.Vector3()));
    if (entry.restSegmentDirection.lengthSq() > 1e-8) {
      entry.restSegmentDirection.normalize();
    } else {
      delete entry.restSegmentDirection;
    }
  }

  const skirtRig = prepareVrmSkirtRig(boneSet, mapping.lowerTorso?.bone, skinned);
  actor.vrmSecondaryAnimation = prepareVrmCollisionData(
    rootObj, vrmNodes, vrmExtension, springBoneExtension
  );
  const getHumanBone = (humanName) => {
    const aliases = {
      hips: ['hips'],
      spine: ['spine', 'upperChest'],
      chest: ['chest', 'upperChest'],
      neck: ['neck'],
      head: ['head'],
      leftUpperArm: ['leftUpperArm'],
      leftLowerArm: ['leftLowerArm'],
      leftHand: ['leftHand'],
      leftUpperLeg: ['leftUpperLeg'],
      leftLowerLeg: ['leftLowerLeg'],
      leftFoot: ['leftFoot'],
      leftToes: ['leftToes'],
      rightUpperArm: ['rightUpperArm'],
      rightLowerArm: ['rightLowerArm'],
      rightHand: ['rightHand'],
      rightUpperLeg: ['rightUpperLeg'],
      rightLowerLeg: ['rightLowerLeg'],
      rightFoot: ['rightFoot'],
      rightToes: ['rightToes'],
    };
    const names = aliases[humanName] || [humanName];
    for (const entry of Object.values(mapping)) {
      if (names.includes(entry.humanBone)) return entry.bone;
    }
    return null;
  };
  actor.vrmSecondaryAnimation.autoCapsules = buildCapsules({
    scene: rootObj,
    humanoid: {
      getNormalizedBoneNode: getHumanBone,
      getRawBoneNode: getHumanBone,
      getBoneNode: getHumanBone,
    },
  }, {
    percentile: 0.85,
    radiusScale: 1.0,
    minRadius: 0.015,
  });
  actor.vrmSecondaryAnimation.lastUpdateMs = null;
  if (actor.vrmSecondaryAnimation.groups.length > 0) {
    if (skirtRig) {
      const skirtBones = new Set(skirtRig.chains.flatMap((chain) => chain.bones));
      const skirtGroups = actor.vrmSecondaryAnimation.groups.filter((group) =>
        group.entries.some((entry) => skirtBones.has(entry.bone))
      );
      const replaceableBones = new Set([
        mapping.lowerTorso?.bone,
        mapping.midTorso?.bone,
        mapping.upperTorso?.bone,
        mapping.leftUpperLeg?.bone,
        mapping.rightUpperLeg?.bone,
      ].filter(Boolean));
      const skirtCapsules = actor.vrmSecondaryAnimation.autoCapsules.filter((capsule) =>
        ['hips->spine', 'spine->chest', 'leftUpperLeg->leftLowerLeg', 'rightUpperLeg->rightLowerLeg']
          .includes(capsule.name)
      );
      const generatedColliders = skirtCapsules.map((capsule) => {
        const scale = capsule.bone.getWorldScale(new THREE.Vector3());
        const maxScale = Math.max(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
        if (maxScale <= 1e-8) return null;
        return {
          node: capsule.bone,
          type: 'capsule',
          offset: capsule.head.clone(),
          tail: capsule.tail.clone(),
          radius: capsule.radius / maxScale,
          radiusScale: 1,
          source: `generated skirt mesh capsule: ${capsule.name}`,
        };
      }).filter(Boolean);
      if (skirtGroups.length > 0 && generatedColliders.length > 0) {
        for (const group of skirtGroups) {
          group.colliders = group.colliders.filter((collider) =>
            !replaceableBones.has(collider.node)
          );
          group.colliders.push(...generatedColliders);
        }
        for (const collider of generatedColliders) {
          actor.vrmSecondaryAnimation.colliderGroups.push({
            name: collider.source,
            node: collider.node,
            colliders: [collider],
          });
        }
      }
      actor.vrmSecondaryAnimation.generatedSkirtCapsuleCount = generatedColliders.length;
      actor.vrmSecondaryAnimation.groupsWithoutColliders =
        actor.vrmSecondaryAnimation.groups.filter((group) => group.colliders.length === 0);
    }
  }
  const activeColliders = new Set(
    actor.vrmSecondaryAnimation.groups.flatMap((group) => group.colliders)
  );
  for (const colliderGroup of actor.vrmSecondaryAnimation.colliderGroups) {
    colliderGroup.colliders = colliderGroup.colliders.filter((collider) =>
      activeColliders.has(collider)
    );
  }
  actor.vrmSecondaryAnimation.colliderCount =
    actor.vrmSecondaryAnimation.colliderGroups.reduce(
      (count, group) => count + group.colliders.length, 0
    );
  actor.vrmSecondaryAnimation.colliderGroupCount =
    actor.vrmSecondaryAnimation.colliderGroups.filter((group) => group.colliders.length > 0).length;
  actor.vrmSecondaryAnimation.assignedColliderGroupCount = new Set(
    actor.vrmSecondaryAnimation.groups.flatMap((group) =>
      group.colliderGroupRefs.filter((groupIndex) =>
        actor.vrmSecondaryAnimation.colliderGroups[groupIndex]?.colliders.length > 0
      )
    )
  ).size;
  nameVrmSkirtChains(skirtRig);

  const normalizedBoneRest = new Map(
    [...normalizedBoneNodes].map(([humanBone, bone]) => [
      humanBone,
      bone.quaternion.clone(),
    ])
  );
  actor.riggedAssetBoneMap = mapping;
  actor.vrmFootGroundVertices = collectVrmFootGroundVertices(
    skinned,
    boneSet,
    vrmBoneNodes,
    mapping
  );
  actor.vrmGroundLiftLocal = null;
  actor.vrmOfficial = officialVrm || null;
  actor.vrm = {
    humanoid: {
      getNormalizedBoneNode: (humanBone) => officialVrm?.humanoid?.getNormalizedBoneNode?.(humanBone)
        || normalizedBoneNodes.get(humanBone)
        || null,
      resetNormalizedPose: () => {
        if (officialVrm?.humanoid?.resetNormalizedPose) {
          officialVrm.humanoid.resetNormalizedPose();
          rootObj.updateMatrixWorld(true);
          return;
        }
        for (const [humanBone, bone] of normalizedBoneNodes) {
          bone.quaternion.copy(normalizedBoneRest.get(humanBone));
        }
        rootObj.updateMatrixWorld(true);
      },
    },
  };
  actor.riggedAssetRoot = rootObj;
  actor.isVrmAsset = true;
  actor.vrmSkirtRig = skirtRig;
  prepareVrmFingerRig(actor);
  actor.vrmSkeletonHelper = new THREE.SkeletonHelper(rootObj);
  actor.vrmSkeletonHelper.name = 'VRM Skeleton Helper';
  actor.vrmSkeletonHelper.visible = false;
  actor.vrmSkeletonHelper.userData.vrmSkeleton = true;
  for (const mesh of skinned) {
    mesh.frustumCulled = false;
    if (mesh.material && !Array.isArray(mesh.material)) {
      mesh.material = mesh.material.clone();
      mesh.material.side = THREE.DoubleSide;
      mesh.material.needsUpdate = true;
    }
  }

  console.log(`[VRM] Mapped ${Object.keys(mapping).length} skinned humanoid bones`);
  return mapping;
}

export function syncVrmRetarget(actor, deltaTimeSec = null) {
  if (!actor.isVrmAsset) return;
  restoreVrmGroundLift(actor);
  if (actor.vrmPoseReset) {
    actor.riggedAssetRoot?.updateMatrixWorld(true);
    clampVrmFeetToGround(actor);
    if (actor.vrmSkeletonHelper) actor.vrmSkeletonHelper.updateMatrixWorld(true);
    return;
  }
  const mapping = actor.riggedAssetBoneMap;
  if (!mapping || !actor.rig) return;

  const targetPositions = new Map();
  for (const [rigKey, entry] of Object.entries(mapping)) {
    const rigNode = actor.rig[rigKey];
    if (!rigNode || !entry?.bone) continue;
    rigNode.updateWorldMatrix(true, false);
    targetPositions.set(rigKey, rigNode.getWorldPosition(new THREE.Vector3()));
  }
  if (actor.vrmSkirtRig && actor.rig.lowerTorso) {
    const pelvis = actor.rig.lowerTorso;
    pelvis.updateWorldMatrix(true, false);
    const pelvisPosition = pelvis.getWorldPosition(new THREE.Vector3());
    const lateral = new THREE.Vector3(1, 0, 0)
      .applyQuaternion(pelvis.getWorldQuaternion(new THREE.Quaternion()))
      .normalize();
    const maxLateralRatio = Math.sin(THREE.MathUtils.degToRad(
      actor.vrmSkirtRig.weightedVertices === 0 ? 28 : 34
    ));

    for (const side of ['left', 'right']) {
      const hip = targetPositions.get(`${side}UpperLeg`);
      const knee = targetPositions.get(`${side}LowerLeg`);
      if (!hip || !knee) continue;
      const segment = knee.clone().sub(hip);
      const thighLength = segment.length();
      if (thighLength < 1e-6) continue;
      const hipSide = hip.clone().sub(pelvisPosition).dot(lateral);
      const sideSign = Math.abs(hipSide) > 1e-4
        ? Math.sign(hipSide)
        : (side === 'left' ? 1 : -1);
      const lateralDistance = segment.dot(lateral) * sideSign;
      const maxLateralDistance = thighLength * maxLateralRatio;
      if (lateralDistance <= maxLateralDistance) continue;

      const originalKnee = knee.clone();
      const nonLateral = segment.addScaledVector(lateral, -segment.dot(lateral));
      const nonLateralLength = nonLateral.length();
      if (nonLateralLength < 1e-8) {
        nonLateral.set(0, 1, 0).addScaledVector(lateral, -lateral.y);
        if (nonLateral.lengthSq() < 1e-8) {
          nonLateral.set(0, 0, 1).addScaledVector(lateral, -lateral.z);
        }
        nonLateral.normalize();
      } else {
        nonLateral.normalize();
      }
      const skirtAngleLimit = actor.vrmSkirtRig.weightedVertices === 0 ? 28 : 34;
      nonLateral.multiplyScalar(thighLength * Math.cos(THREE.MathUtils.degToRad(skirtAngleLimit)));
      const correctedSegment = nonLateral.addScaledVector(lateral, sideSign * maxLateralDistance);
      knee.copy(hip).add(correctedSegment);
      const correction = knee.clone().sub(originalKnee);
      const ankle = targetPositions.get(`${side}Foot`);
      if (ankle) ankle.addScaledVector(correction, 0.5);
    }
  }

  const rigCurrentWorld = new THREE.Quaternion();
  const rigDeltaWorld = new THREE.Quaternion();
  const desiredWorld = new THREE.Quaternion();
  const desiredLocal = new THREE.Quaternion();
  const parentWorld = new THREE.Quaternion();
  const alignSegment = new THREE.Quaternion();
  const targetStart = new THREE.Vector3();
  const targetEnd = new THREE.Vector3();

  for (const [rigKey, entry] of Object.entries(mapping)) {
    const rigNode = actor.rig[rigKey];
    const targetBone = entry?.humanBone
      ? actor.vrm?.humanoid?.getNormalizedBoneNode(entry.humanBone)
      : null;
    if (!rigNode || !targetBone) continue;

    entry.bone.position.copy(entry.restPosition);
    rigNode.updateWorldMatrix(true, false);
    rigNode.getWorldQuaternion(rigCurrentWorld);
    if (rigKey === 'head') {
      rigCurrentWorld.copy(clampForwardElevation(rigCurrentWorld));
    }
    const childRigNode = entry.childRigKey ? actor.rig[entry.childRigKey] : null;
    let segmentAligned = false;
    if (childRigNode && entry.restSegmentDirection) {
      childRigNode.updateWorldMatrix(true, false);
      targetStart.copy(targetPositions.get(rigKey));
      targetEnd.copy(targetPositions.get(entry.childRigKey));
      targetEnd.sub(targetStart);
      if (targetEnd.lengthSq() > 1e-8) {
        alignSegment.setFromUnitVectors(
          entry.restSegmentDirection,
          targetEnd.normalize()
        );
        desiredWorld.copy(entry.restWorld).premultiply(alignSegment).normalize();
        segmentAligned = true;
      }
    }
    if (!segmentAligned) {
      rigDeltaWorld.copy(rigCurrentWorld)
        .multiply(entry.rigRestWorld.clone().invert())
        .normalize();
      desiredWorld.copy(rigDeltaWorld)
        .multiply(entry.restWorld)
        .normalize();
    }

    if (targetBone.parent) {
      targetBone.parent.updateWorldMatrix(true, false);
      targetBone.parent.getWorldQuaternion(parentWorld);
      desiredLocal.copy(parentWorld)
        .invert()
        .multiply(desiredWorld)
        .normalize();
    } else {
      desiredLocal.copy(desiredWorld);
    }

    const poseRotation = actor.vrmBoneLimitsEnabled === false
      ? desiredLocal
      : clampBone(
          entry.humanBone,
          desiredLocal,
          actor.vrmPoseLimitOverrides?.[entry.humanBone] || null
        );
    targetBone.quaternion.copy(poseRotation);
    targetBone.updateWorldMatrix(true, false);
  }

  actor.riggedAssetRoot?.updateMatrixWorld(true);
  if (actor.vrmOfficial) {
    actor.vrmOfficial.update(Math.min(
      Math.max(Number.isFinite(deltaTimeSec) ? deltaTimeSec : 1 / 60, 0),
      1 / 30
    ));
  } else {
    updateVrmSecondaryAnimation(actor, deltaTimeSec);
  }
  actor.riggedAssetRoot?.updateMatrixWorld(true);
  applyVrmFingerPose(actor, actor.vrmFingerPose);
  actor.riggedAssetRoot?.updateMatrixWorld(true);
  clampVrmFeetToGround(actor);
  if (actor.vrmSkeletonHelper) {
    actor.vrmSkeletonHelper.visible = Boolean(
      actor.vrmSkeletonVisible && actor.rig?.root?.visible
    );
    actor.vrmSkeletonHelper.updateMatrixWorld(true);
  }
}

export function setVrmSkeletonVisible(actor, visible) {
  if (!actor?.vrmSkeletonHelper) return;
  actor.vrmSkeletonVisible = Boolean(visible);
  actor.vrmSkeletonHelper.visible = Boolean(
    actor.vrmSkeletonVisible && actor.rig?.root?.visible
  );
}
