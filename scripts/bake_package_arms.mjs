import { readFileSync, writeFileSync } from 'node:fs';
import * as THREE from '../vendor/three/build/three.module.js';
import { COMPACT_KEY_MAP } from '../rig_solver.js';
import { humanizeActorArms } from '../arm_humanize.js';

const path = process.argv[2];
const data = JSON.parse(readFileSync(path, 'utf8'));
const armKeys = ['leftUpperArm', 'leftLowerArm', 'leftHand', 'rightUpperArm', 'rightLowerArm', 'rightHand'];

function toActor(raw) {
  const pose = { rootPos: Array.isArray(raw.root) ? [...raw.root] : [0, 0, 0] };
  const quats = {};
  for (const [jointKey, shortKey] of Object.entries(COMPACT_KEY_MAP)) {
    const e = Array.isArray(raw[shortKey]) ? raw[shortKey] : [0, 0, 0];
    pose[jointKey] = [e[0] || 0, e[1] || 0, e[2] || 0];
    quats[jointKey] = new THREE.Quaternion().setFromEuler(new THREE.Euler(pose[jointKey][0], pose[jointKey][1], pose[jointKey][2], 'XYZ'));
  }
  return { id: raw.id ?? 0, pose, quats };
}

function pack(raw, actor) {
  for (const [jointKey, shortKey] of Object.entries(COMPACT_KEY_MAP)) {
    raw[shortKey] = actor.pose[jointKey];
  }
}

const frames = data.keyframes || [];
const actors = frames.map((f) => (f.actors || [])[0]).filter(Boolean);
const unpacked = actors.map(toActor);

let human = 0;
let prev = null;
for (let i = 0; i < unpacked.length; i++) {
  if (frames[i].cut) {
    prev = null;
    continue;
  }
  const rep = humanizeActorArms(unpacked[i], null, prev);
  prev = { left: { hand: unpacked[i].quats.leftHand.clone() }, right: { hand: unpacked[i].quats.rightHand.clone() } };
  if (rep.changed) human += 1;
}

let spikes = 0;
for (let pass = 0; pass < 2; pass++) {
  for (let i = 1; i < unpacked.length - 1; i++) {
    if (frames[i].cut || frames[i + 1].cut) continue;
    for (const k of armKeys) {
      const qP = unpacked[i - 1].quats[k];
      const qC = unpacked[i].quats[k];
      const qN = unpacked[i + 1].quats[k];
      const dP = new THREE.Vector3(0, -1, 0).applyQuaternion(qP);
      const dC = new THREE.Vector3(0, -1, 0).applyQuaternion(qC);
      const dN = new THREE.Vector3(0, -1, 0).applyQuaternion(qN);
      const angPrev = (dP.angleTo(dC) * 180) / Math.PI;
      const angNext = (dC.angleTo(dN) * 180) / Math.PI;
      const angSpan = (dP.angleTo(dN) * 180) / Math.PI;
      if ((angPrev > 52 && angNext > 42 && angSpan < angPrev * 0.88) || (angPrev > 72 && angSpan < 72)) {
        unpacked[i].quats[k].copy(qP).slerp(qN, 0.5);
        const e = new THREE.Euler().setFromQuaternion(unpacked[i].quats[k], 'XYZ');
        unpacked[i].pose[k] = [Number(e.x.toFixed(4)), Number(e.y.toFixed(4)), Number(e.z.toFixed(4))];
        spikes += 1;
      }
    }
  }
}

for (let i = 0; i < actors.length; i++) pack(actors[i], unpacked[i]);
data.arm_humanize = 'videogoiloi12_48-v1';
writeFileSync(path, JSON.stringify(data, null, 2));
console.log(JSON.stringify({ frames: frames.length, humanized: human, spikeJoints: spikes }));
