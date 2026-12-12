import * as THREE from '../../vendor/three/build/three.module.js';

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

const VRM_GROUND_CLEARANCE = 0.003;
const VRM_GROUND_SAMPLES_PER_FOOT = 8;

export function collectVrmFootGroundVertices(skinned, boneSet, vrmBoneNodes, mapping) {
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

export function restoreVrmGroundLift(actor) {
  const root = actor.riggedAssetRoot;
  if (!root || !actor.vrmGroundLiftLocal) return;
  root.position.sub(actor.vrmGroundLiftLocal);
  actor.vrmGroundLiftLocal = null;
  root.updateWorldMatrix(true, true);
}

export function clampVrmFeetToGround(actor) {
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

