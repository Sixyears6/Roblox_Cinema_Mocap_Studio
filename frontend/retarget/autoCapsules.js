import * as THREE from '../../vendor/three/build/three.module.js';

const SEGMENTS = [
  ['hips', 'spine'], ['spine', 'chest'], ['chest', 'neck'], ['neck', 'head'],
  ['leftUpperArm', 'leftLowerArm'], ['leftLowerArm', 'leftHand'],
  ['rightUpperArm', 'rightLowerArm'], ['rightLowerArm', 'rightHand'],
  ['leftUpperLeg', 'leftLowerLeg'], ['leftLowerLeg', 'leftFoot'],
  ['rightUpperLeg', 'rightLowerLeg'], ['rightLowerLeg', 'rightFoot'],
  ['leftFoot', 'leftToes'], ['rightFoot', 'rightToes'],
];

const SKIP_MESH = /hair|skirt|cloth|tail|accessor|ribbon/i;

function distToSegment(p, a, b, tmp) {
  const ab = tmp.copy(b).sub(a);
  const lenSq = ab.lengthSq();
  if (lenSq <= 1e-10) return p.distanceTo(a);
  const t = THREE.MathUtils.clamp(p.clone().sub(a).dot(ab) / lenSq, 0, 1);
  return p.distanceTo(a.clone().addScaledVector(ab, t));
}

export function buildCapsules(vrm, {
  percentile = 0.85,
  minWeight = 0.5,
  radiusScale = 1.0,
  minRadius = 0.015,
} = {}) {
  const h = vrm?.humanoid;
  if (!h || !vrm.scene) return [];
  vrm.scene.updateWorldMatrix(true, true);

  const buckets = new Map();
  vrm.scene.traverse((mesh) => {
    if (!mesh.isSkinnedMesh || SKIP_MESH.test(mesh.name || '')) return;
    const pos = mesh.geometry?.attributes?.position;
    const skinIndex = mesh.geometry?.attributes?.skinIndex;
    const skinWeight = mesh.geometry?.attributes?.skinWeight;
    if (!pos || !skinIndex || !skinWeight || !mesh.skeleton) return;

    const vertex = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      let best = 0;
      let bestWeight = 0;
      for (let k = 0; k < Math.min(4, skinWeight.itemSize); k++) {
        const weight = skinWeight.getComponent(i, k);
        if (weight > bestWeight) {
          bestWeight = weight;
          best = k;
        }
      }
      if (bestWeight < minWeight) continue;
      const boneIndex = skinIndex.getComponent(i, best);
      const bone = mesh.skeleton.bones[boneIndex];
      if (!bone) continue;
      vertex.fromBufferAttribute(pos, i);
      if (typeof mesh.applyBoneTransform === 'function') {
        mesh.applyBoneTransform(i, vertex);
      } else if (typeof mesh.boneTransform === 'function') {
        mesh.boneTransform(i, vertex);
      }
      vertex.applyMatrix4(mesh.matrixWorld);
      if (!buckets.has(bone)) buckets.set(bone, []);
      buckets.get(bone).push(vertex.clone());
    }
  });

  const result = [];
  const tmp = new THREE.Vector3();
  for (const [aName, bName] of SEGMENTS) {
    const normalizedA = h.getNormalizedBoneNode?.(aName) ?? h.getBoneNode?.(aName);
    const normalizedB = h.getNormalizedBoneNode?.(bName) ?? h.getBoneNode?.(bName);
    if (!normalizedA || !normalizedB) continue;
    const boneA = h.getRawBoneNode?.(aName) ?? normalizedA;
    const boneB = h.getRawBoneNode?.(bName) ?? normalizedB;

    boneA.updateWorldMatrix(true, false);
    boneB.updateWorldMatrix(true, false);
    const worldA = boneA.getWorldPosition(new THREE.Vector3());
    const worldB = boneB.getWorldPosition(new THREE.Vector3());
    const vertices = buckets.get(boneA) || [];
    if (vertices.length < 8) continue;

    const distances = vertices
      .map((point) => distToSegment(point, worldA, worldB, tmp))
      .sort((x, y) => x - y);
    const index = Math.max(0, Math.min(distances.length - 1, Math.floor(distances.length * percentile)));
    let radius = distances[index] * radiusScale;
    radius = Math.max(radius, minRadius);

    const length = worldA.distanceTo(worldB);
    if (length <= 1e-6) continue;
    const direction = worldB.clone().sub(worldA).normalize();
    const inset = Math.min(radius * 0.5, length * 0.25);
    const head = boneA.worldToLocal(worldA.clone().addScaledVector(direction, inset));
    const tail = boneA.worldToLocal(worldB.clone().addScaledVector(direction, -inset));
    result.push({ name: `${aName}->${bName}`, bone: boneA, head, tail, radius });
  }
  return result;
}

export function debugDrawCapsules(capsules, color = 0xffcc00) {
  const meshes = [];
  for (const capsule of capsules) {
    const length = capsule.head.distanceTo(capsule.tail);
    const geometry = new THREE.CapsuleGeometry(
      capsule.radius,
      Math.max(length - capsule.radius * 2, 1e-4),
      4,
      12
    );
    const mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({
        color,
        wireframe: true,
        depthTest: false,
        transparent: true,
        opacity: 0.6,
      })
    );
    mesh.name = `Auto capsule ${capsule.name}`;
    mesh.userData.vrmColliderHelper = true;
    mesh.position.copy(capsule.head).add(capsule.tail).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      capsule.tail.clone().sub(capsule.head).normalize()
    );
    mesh.renderOrder = 999;
    mesh.visible = false;
    capsule.bone.add(mesh);
    meshes.push(mesh);
  }
  return meshes;
}

const segmentA = new THREE.Vector3();
const segmentB = new THREE.Vector3();
const segmentVector = new THREE.Vector3();
const closest = new THREE.Vector3();
const normal = new THREE.Vector3();

export function pushOutOfCapsules(point, capsules, jointRadius = 0.01) {
  for (const capsule of capsules) {
    capsule.bone.updateWorldMatrix(true, false);
    segmentA.copy(capsule.head).applyMatrix4(capsule.bone.matrixWorld);
    segmentB.copy(capsule.tail).applyMatrix4(capsule.bone.matrixWorld);
    segmentVector.subVectors(segmentB, segmentA);
    const lengthSq = segmentVector.lengthSq();
    const t = lengthSq > 1e-10
      ? THREE.MathUtils.clamp(
          point.clone().sub(segmentA).dot(segmentVector) / lengthSq,
          0,
          1
        )
      : 0;
    closest.copy(segmentA).addScaledVector(segmentVector, t);
    const minimumDistance = capsule.radius + jointRadius;
    const distance = point.distanceTo(closest);
    if (distance < minimumDistance) {
      normal.subVectors(point, closest);
      if (normal.lengthSq() < 1e-12) normal.set(0, 0, 1);
      point.copy(closest).addScaledVector(normal.normalize(), minimumDistance);
    }
  }
  return point;
}
