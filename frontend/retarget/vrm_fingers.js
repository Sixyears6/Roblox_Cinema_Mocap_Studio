import * as THREE from '../../vendor/three/build/three.module.js';

const DIGITS = Object.freeze({
  thumb: { landmarks: [0, 1, 2, 3, 4], bones: ['ThumbMetacarpal', 'ThumbProximal', 'ThumbDistal'] },
  index: { landmarks: [0, 5, 6, 7, 8], bones: ['IndexProximal', 'IndexIntermediate', 'IndexDistal'] },
  middle: { landmarks: [0, 9, 10, 11, 12], bones: ['MiddleProximal', 'MiddleIntermediate', 'MiddleDistal'] },
  ring: { landmarks: [0, 13, 14, 15, 16], bones: ['RingProximal', 'RingIntermediate', 'RingDistal'] },
  little: { landmarks: [0, 17, 18, 19, 20], bones: ['LittleProximal', 'LittleIntermediate', 'LittleDistal'] },
});

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function point3(point) {
  if (!Number.isFinite(point?.x) || !Number.isFinite(point?.y) || !Number.isFinite(point?.z)) return null;
  return new THREE.Vector3(point.x, point.y, point.z);
}

export function fingerFlexionsFromLandmarks(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length < 21) return null;
  const points = landmarks.slice(0, 21).map(point3);
  if (points.some((point) => !point)) return null;

  const palmAcross = points[17].clone().sub(points[5]);
  const palmForward = points[9].clone().sub(points[0]);
  const palmNormal = new THREE.Vector3().crossVectors(palmAcross, palmForward);
  if (palmNormal.lengthSq() < 1e-10) return null;
  palmNormal.normalize();

  const result = {};
  for (const [digit, definition] of Object.entries(DIGITS)) {
    const chain = definition.landmarks.map((index) => points[index]);
    const segments = digit === 'thumb'
      ? chain.slice(1).map((point, index) => point.clone().sub(chain[index]))
      : [
        palmForward.clone(),
        chain[2].clone().sub(chain[1]),
        chain[3].clone().sub(chain[2]),
        chain[4].clone().sub(chain[3]),
      ];
    result[digit] = [];
    for (let joint = 0; joint < 3; joint++) {
      const incoming = segments[joint].clone();
      const outgoing = segments[joint + 1].clone();
      if (incoming.lengthSq() < 1e-10 || outgoing.lengthSq() < 1e-10) {
        result[digit].push(0);
        continue;
      }
      incoming.normalize();
      outgoing.normalize();
      const sine = palmNormal.dot(new THREE.Vector3().crossVectors(incoming, outgoing));
      const cosine = clamp(incoming.dot(outgoing), -1, 1);
      const angle = Math.atan2(sine, cosine);
      result[digit].push(Math.abs(angle) < 0.06 ? 0 : clamp(angle, -1.45, 1.45));
    }
  }
  return result;
}

export function mapHandLandmarksToActors(handResult, solvedMeta = []) {
  const landmarks = handResult?.landmarks;
  const worldLandmarks = handResult?.worldLandmarks;
  if (!Array.isArray(landmarks) || !Array.isArray(worldLandmarks)) return {};

  const candidates = [];
  for (let handIndex = 0; handIndex < Math.min(landmarks.length, worldLandmarks.length); handIndex++) {
    const wrist = landmarks[handIndex]?.[0];
    const fingerPose = fingerFlexionsFromLandmarks(worldLandmarks[handIndex]);
    if (!fingerPose || !Number.isFinite(wrist?.x) || !Number.isFinite(wrist?.y)) continue;

    for (const meta of solvedMeta) {
      if (!Array.isArray(meta?.lm2d)) continue;
      for (const [side, wristIndex] of [['left', 15], ['right', 16]]) {
        const poseWrist = meta.lm2d[wristIndex];
        if (!Number.isFinite(poseWrist?.x) || !Number.isFinite(poseWrist?.y) || (poseWrist.visibility ?? 1) < 0.25) continue;
        const distance = Math.hypot(wrist.x - poseWrist.x, wrist.y - poseWrist.y);
        candidates.push({ handIndex, slot: meta.slot, side, distance, fingerPose });
      }
    }
  }

  candidates.sort((a, b) => a.distance - b.distance);
  const usedHands = new Set();
  const usedTargets = new Set();
  const result = {};
  for (const candidate of candidates) {
    const targetKey = `${candidate.slot}:${candidate.side}`;
    if (candidate.distance > 0.18 || usedHands.has(candidate.handIndex) || usedTargets.has(targetKey)) continue;
    usedHands.add(candidate.handIndex);
    usedTargets.add(targetKey);
    result[candidate.slot] ||= { left: null, right: null };
    result[candidate.slot][candidate.side] = candidate.fingerPose;
  }
  return result;
}

export function prepareVrmFingerRig(actor) {
  const humanoid = actor?.vrm?.humanoid;
  if (typeof humanoid?.getNormalizedBoneNode !== 'function') {
    actor.vrmFingerRig = null;
    return null;
  }
  const getBone = (humanBone) => humanoid.getNormalizedBoneNode(humanBone);

  const sides = {};
  for (const side of ['left', 'right']) {
    const handNode = getBone(`${side}Hand`);
    const indexBase = getBone(`${side}IndexProximal`);
    const middleBase = getBone(`${side}MiddleProximal`);
    const littleBase = getBone(`${side}LittleProximal`);
    if (!handNode) continue;
    handNode.updateWorldMatrix(true, false);

    const palmAcross = indexBase && littleBase
      ? littleBase.getWorldPosition(new THREE.Vector3()).sub(indexBase.getWorldPosition(new THREE.Vector3()))
      : new THREE.Vector3(1, 0, 0);
    const palmForward = middleBase
      ? middleBase.getWorldPosition(new THREE.Vector3()).sub(handNode.getWorldPosition(new THREE.Vector3()))
      : new THREE.Vector3(0, 1, 0);
    const palmNormal = new THREE.Vector3().crossVectors(palmAcross, palmForward);
    if (palmNormal.lengthSq() < 1e-10) palmNormal.set(0, 0, side === 'left' ? 1 : -1);
    palmNormal.normalize();

    const fingers = {};
    for (const [digit, definition] of Object.entries(DIGITS)) {
      const bones = definition.bones.map((suffix, joint) => {
        const bone = getBone(`${side}${suffix}`);
        if (!bone) return null;
        bone.updateWorldMatrix(true, false);
        return {
          bone,
          joint,
          restLocal: bone.quaternion.clone(),
          restWorld: bone.getWorldQuaternion(new THREE.Quaternion()),
        };
      });
      if (bones.some(Boolean)) fingers[digit] = bones;
    }

    if (Object.keys(fingers).length) {
      sides[side] = {
        handNode,
        handRestWorld: handNode.getWorldQuaternion(new THREE.Quaternion()),
        palmNormalRestWorld: palmNormal,
        fingers,
      };
    }
  }
  actor.vrmFingerRig = Object.keys(sides).length ? sides : null;
  return actor.vrmFingerRig;
}

export function applyVrmFingerPose(actor, pose = null) {
  const sides = actor?.vrmFingerRig;
  if (!sides) return;

  for (const [side, sideRig] of Object.entries(sides)) {
    sideRig.handNode.updateWorldMatrix(true, false);
    const handWorld = sideRig.handNode.getWorldQuaternion(new THREE.Quaternion());
    const bodyDelta = handWorld.multiply(sideRig.handRestWorld.clone().invert()).normalize();
    const palmNormal = sideRig.palmNormalRestWorld.clone().applyQuaternion(bodyDelta).normalize();
    const sidePose = pose?.[side];

    for (const [digit, bones] of Object.entries(sideRig.fingers)) {
      const jointAngles = sidePose?.[digit] || [];
      for (const entry of bones) {
        if (!entry) continue;
        const { bone, joint, restLocal, restWorld } = entry;
        const angle = Number.isFinite(jointAngles[joint]) ? jointAngles[joint] : 0;
        if (Math.abs(angle) < 1e-5) {
          bone.quaternion.copy(restLocal);
        } else {
          const flex = new THREE.Quaternion().setFromAxisAngle(palmNormal, angle);
          const desiredWorld = flex.multiply(bodyDelta).multiply(restWorld).normalize();
          bone.parent?.updateWorldMatrix(true, false);
          const parentWorld = bone.parent
            ? bone.parent.getWorldQuaternion(new THREE.Quaternion())
            : new THREE.Quaternion();
          bone.quaternion.copy(parentWorld.invert().multiply(desiredWorld).normalize());
        }
        bone.updateWorldMatrix(true, false);
      }
    }
  }
}
