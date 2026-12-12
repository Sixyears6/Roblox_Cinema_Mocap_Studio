import * as THREE from '../../vendor/three/build/three.module.js';

function resolveNode(root, nodes, index) {
  const name = nodes?.[index]?.name;
  return name ? root.getObjectByName(name) || null : null;
}

function vectorFrom(value) {
  return new THREE.Vector3(
    Number(value?.x) || 0,
    Number(value?.y) || 0,
    Number(value?.z) || 0
  );
}

function legacyColliderGroups(root, nodes, extension) {
  return (extension?.secondaryAnimation?.colliderGroups || []).map((group, index) => {
    const node = resolveNode(root, nodes, group.node);
    return {
      name: `Collider group ${index + 1}`,
      node,
      colliders: (group.colliders || []).map((collider) => ({
        node,
        type: 'sphere',
        offset: vectorFrom(collider.offset),
        radius: Math.max(0, Number(collider.radius) || 0),
        radiusScale: 1,
        source: 'VRM 0.x',
      })),
    };
  });
}

function vrm1ColliderGroups(root, nodes, extension) {
  const colliders = (extension?.colliders || []).map((collider) => {
    const shape = collider.shape || {};
    if (shape.capsule) {
      return {
        node: resolveNode(root, nodes, collider.node),
        type: 'capsule',
        offset: vectorFrom(shape.capsule.offset),
        tail: vectorFrom(shape.capsule.tail),
        radius: Math.max(0, Number(shape.capsule.radius) || 0),
        radiusScale: 1,
        source: 'VRM 1.0',
      };
    }
    if (shape.sphere) {
      return {
        node: resolveNode(root, nodes, collider.node),
        type: 'sphere',
        offset: vectorFrom(shape.sphere.offset),
        radius: Math.max(0, Number(shape.sphere.radius) || 0),
        radiusScale: 1,
        source: 'VRM 1.0',
      };
    }
    return null;
  });
  return (extension?.colliderGroups || []).map((group, index) => ({
    name: group.name || `Collider group ${index + 1}`,
    colliders: (group.colliders || [])
      .map((colliderIndex) => colliders[colliderIndex])
      .filter(Boolean),
  }));
}

function makeSpringGroup(name, settings, colliders, entries) {
  const compactName = String(name || '').toLowerCase();
  const isHair = /hair|bang|bunch|sidehair|tail|髪/.test(compactName);
  const isSkirt = /skirt|dress|cloth|garment|vay|coat/.test(compactName);
  let stiffness = Math.max(0, Number(settings.stiffness ?? settings.stiffiness) || 0);
  let gravityPower = Math.max(0, Number(settings.gravityPower) || 0);
  let dragForce = Math.min(1, Math.max(0, Number(settings.dragForce) || 0));
  if (isHair) {
    stiffness = THREE.MathUtils.clamp(stiffness || 0.28, 0.12, 0.35);
    dragForce = THREE.MathUtils.clamp(dragForce || 0.48, 0.35, 0.58);
    gravityPower = THREE.MathUtils.clamp(gravityPower || 0.16, 0.05, 0.25);
  } else if (isSkirt) {
    stiffness = THREE.MathUtils.clamp(stiffness || 0.22, 0.12, 0.32);
    dragForce = THREE.MathUtils.clamp(dragForce || 0.68, 0.58, 0.82);
    gravityPower = THREE.MathUtils.clamp(gravityPower || 0.32, 0.20, 0.50);
  }
  for (const entry of entries) {
    entry.stiffness = stiffness;
    entry.dragForce = dragForce;
    entry.gravityPower = gravityPower;
  }
  return {
    name,
    kind: isHair ? 'hair' : (isSkirt ? 'skirt' : 'spring'),
    center: settings.center || null,
    stiffness,
    gravityPower,
    gravityDir: vectorFrom(settings.gravityDir || { y: -1 }),
    dragForce,
    hitRadius: Math.max(0, Number(settings.hitRadius) || 0),
    hitRadiusScale: 1,
    colliders,
    entries,
  };
}

function prepareLegacySprings(root, nodes, extension, colliderGroups) {
  const settings = extension?.secondaryAnimation;
  if (!Array.isArray(settings?.boneGroups)) return [];
  return settings.boneGroups.map((group, index) => {
    const colliderGroupRefs = (group.colliderGroups || [])
      .filter((groupIndex) => colliderGroups[groupIndex]);
    const assignedGroups = colliderGroupRefs.map((groupIndex) => colliderGroups[groupIndex]);
    const entries = [];
    for (const boneIndex of group.bones || []) {
      const bone = resolveNode(root, nodes, boneIndex);
      if (!bone?.isBone) continue;
      const visit = (current, depth) => {
        const child = current.children.find((node) =>
          node.isBone && node.position.lengthSq() > 1e-8
        );
        if (child) {
          current.updateWorldMatrix(true, false);
          child.updateWorldMatrix(true, false);
          entries.push({
            bone: current,
            child,
            depth,
            restQuaternion: current.quaternion.clone(),
            tailLocal: child.position.clone(),
            tailLength: child.getWorldPosition(new THREE.Vector3())
              .distanceTo(current.getWorldPosition(new THREE.Vector3())),
            hitRadius: Math.max(0, Number(group.hitRadius) || 0),
            stiffness: Math.max(0, Number(group.stiffiness) || 0),
            gravityPower: Math.max(0, Number(group.gravityPower) || 0),
            gravityDir: vectorFrom(group.gravityDir || { y: -1 }),
            dragForce: Math.min(1, Math.max(0, Number(group.dragForce) || 0)),
            state: { previous: null, current: null },
          });
        }
        for (const childNode of current.children) {
          if (childNode.isBone) visit(childNode, depth + 1);
        }
      };
      visit(bone, 0);
    }
    entries.sort((a, b) => a.depth - b.depth);
    const springGroup = makeSpringGroup(
      group.comment || `Spring group ${index + 1}`,
      { ...group, center: resolveNode(root, nodes, group.center) },
      assignedGroups.flatMap((colliderGroup) => colliderGroup.colliders),
      entries
    );
    springGroup.colliderGroupRefs = colliderGroupRefs;
    return springGroup;
  }).filter((group) => group.entries.length > 0);
}

function prepareVrm1Springs(root, nodes, extension, colliderGroups) {
  if (!Array.isArray(extension?.springs)) return [];
  return extension.springs.map((spring, index) => {
    const colliderGroupRefs = (spring.colliderGroups || [])
      .filter((groupIndex) => colliderGroups[groupIndex]);
    const assignedGroups = colliderGroupRefs.map((groupIndex) => colliderGroups[groupIndex]);
    const joints = (spring.joints || [])
      .map((joint) => ({ joint, bone: resolveNode(root, nodes, joint.node) }))
      .filter((entry) => entry.bone?.isBone);
    const entries = [];
    for (let jointIndex = 0; jointIndex < joints.length - 1; jointIndex++) {
      const { joint, bone } = joints[jointIndex];
      const child = joints[jointIndex + 1].bone;
      bone.updateWorldMatrix(true, false);
      child.updateWorldMatrix(true, false);
      const tailLength = child.getWorldPosition(new THREE.Vector3())
        .distanceTo(bone.getWorldPosition(new THREE.Vector3()));
      if (tailLength <= 1e-8) continue;
      entries.push({
        bone,
        child,
        depth: jointIndex,
        restQuaternion: bone.quaternion.clone(),
        tailLocal: child.position.clone(),
        tailLength,
        hitRadius: Math.max(0, Number(joint.hitRadius) || 0),
        stiffness: Math.max(0, Number(joint.stiffness) || 0),
        gravityPower: Math.max(0, Number(joint.gravityPower) || 0),
        gravityDir: vectorFrom(joint.gravityDir || { y: -1 }),
        dragForce: Math.min(1, Math.max(0, Number(joint.dragForce) || 0)),
        state: { previous: null, current: null },
      });
    }
    const springGroup = makeSpringGroup(
      spring.name || `Spring ${index + 1}`,
      {},
      assignedGroups.flatMap((colliderGroup) => colliderGroup.colliders),
      entries
    );
    springGroup.colliderGroupRefs = colliderGroupRefs;
    return springGroup;
  }).filter((group) => group.entries.length > 0);
}

export function prepareVrmCollisionData(root, nodes, vrmExtension, springBoneExtension) {
  const isVrm1 = Boolean(springBoneExtension);
  const colliderGroups = isVrm1
    ? vrm1ColliderGroups(root, nodes, springBoneExtension)
    : legacyColliderGroups(root, nodes, vrmExtension);
  const groups = isVrm1
    ? prepareVrm1Springs(root, nodes, springBoneExtension, colliderGroups)
    : prepareLegacySprings(root, nodes, vrmExtension, colliderGroups);
  const ownedBones = new Set();
  let duplicateBoneCount = 0;
  for (const group of groups) {
    group.entries = group.entries.filter((entry) => {
      if (ownedBones.has(entry.bone)) {
        duplicateBoneCount++;
        return false;
      }
      ownedBones.add(entry.bone);
      return true;
    });
  }
  const uniqueGroups = groups.filter((group) => group.entries.length > 0);
  const colliderGroupCount = colliderGroups.filter((group) => group.colliders.length > 0).length;
  const assignedColliderGroupCount = new Set(
    uniqueGroups.flatMap((group) => group.colliderGroupRefs)
  ).size;
  return {
    version: isVrm1 ? '1.0' : (vrmExtension?.specVersion || '0.x'),
    groups: uniqueGroups,
    colliderGroups,
    colliderCount: colliderGroups.reduce((count, group) => count + group.colliders.length, 0),
    colliderGroupCount,
    assignedColliderGroupCount,
    duplicateBoneCount,
    groupsWithoutColliders: uniqueGroups.filter((group) => group.colliders.length === 0),
  };
}

function createColliderVisual(collider, color) {
  const visual = new THREE.Group();
  visual.name = `VRM ${collider.type} collider`;
  visual.userData.vrmColliderHelper = true;
  visual.position.copy(collider.offset);
  const material = new THREE.MeshBasicMaterial({
    color,
    wireframe: true,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
  });
  const sphere = (position) => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(collider.radius, 12, 8), material);
    mesh.position.copy(position);
    visual.add(mesh);
  };
  if (collider.type !== 'capsule' || collider.tail.lengthSq() < 1e-8) {
    sphere(new THREE.Vector3());
  } else {
    const tail = collider.tail;
    const length = tail.length();
    const cylinder = new THREE.Mesh(
      new THREE.CylinderGeometry(collider.radius, collider.radius, length, 12, 1, true),
      material
    );
    cylinder.position.copy(tail).multiplyScalar(0.5);
    cylinder.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      tail.clone().normalize()
    );
    visual.add(cylinder);
    sphere(new THREE.Vector3());
    sphere(tail);
  }
  return visual;
}

export function createVrmColliderHelpers(collisionData) {
  const helpers = [];
  for (const colliderGroup of collisionData?.colliderGroups || []) {
    for (const collider of colliderGroup.colliders) {
      if (!collider.node) continue;
      const visual = createColliderVisual(collider, 0x38bdf8);
      visual.visible = false;
      collider.node.add(visual);
      collider.helper = visual;
      helpers.push(visual);
    }
  }
  for (const group of collisionData?.groups || []) {
    for (const entry of group.entries) {
      if (entry.hitRadius <= 0) continue;
      const visual = new THREE.Mesh(
        new THREE.SphereGeometry(entry.hitRadius, 10, 8),
        new THREE.MeshBasicMaterial({
          color: 0xf59e0b,
          wireframe: true,
          transparent: true,
          opacity: 0.6,
          depthWrite: false,
        })
      );
      visual.name = 'VRM spring hit radius';
      visual.userData.vrmColliderHelper = true;
      visual.visible = false;
      entry.bone.add(visual);
      entry.hitRadiusHelper = visual;
      helpers.push(visual);
    }
  }
  return helpers;
}

export function setVrmColliderHelpersVisible(helpers, visible) {
  for (const helper of helpers || []) helper.visible = Boolean(visible);
}

