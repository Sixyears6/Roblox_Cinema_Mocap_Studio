import { readFileSync, writeFileSync } from 'node:fs';
import * as THREE from '../vendor/three/build/three.module.js';
import { COMPACT_KEY_MAP, sanitizeQuat } from '../rig_solver.js';
import { humanizeActorArms } from '../arm_humanize.js';

const path = process.argv[2] || 'workspace_data/02_latest_scan/last_mocap.json';
const dry = process.argv.includes('--dry');
const data = JSON.parse(readFileSync(path, 'utf8'));
const toQ = (arr) => new THREE.Quaternion().setFromEuler(new THREE.Euler(arr[0], arr[1], arr[2], 'XYZ'));

function unpack(raw, id) {
  const pose = { rootPos: Array.isArray(raw.root) ? [...raw.root] : [0, 0, 0] };
  const quats = {};
  for (const [jointKey, shortKey] of Object.entries(COMPACT_KEY_MAP)) {
    const qRaw = raw.q?.[shortKey];
    if (Array.isArray(qRaw) && qRaw.length === 4) {
      quats[jointKey] = sanitizeQuat(qRaw);
      const e = new THREE.Euler().setFromQuaternion(quats[jointKey], 'XYZ');
      pose[jointKey] = [e.x, e.y, e.z];
    } else if (Array.isArray(raw[shortKey]) && raw[shortKey].length >= 3) {
      pose[jointKey] = [...raw[shortKey]];
      quats[jointKey] = toQ(raw[shortKey]);
    } else {
      pose[jointKey] = [0, 0, 0];
      quats[jointKey] = new THREE.Quaternion();
    }
  }
  return { id, pose, quats };
}

function pack(raw, actor) {
  if (!raw.q) raw.q = {};
  for (const [jointKey, shortKey] of Object.entries(COMPACT_KEY_MAP)) {
    const q = actor.quats[jointKey];
    raw.q[shortKey] = [Number(q.x.toFixed(5)), Number(q.y.toFixed(5)), Number(q.z.toFixed(5)), Number(q.w.toFixed(5))];
    raw[shortKey] = actor.pose[jointKey];
  }
}

let changed = 0;
const reasons = {};
let frames = 0;
for (const frame of data.frames || []) {
  frames += 1;
  const actors = Array.isArray(frame.actors) && frame.actors.length ? frame.actors : [frame];
  const prev = {};
  for (const raw of actors) {
    const id = raw.id ?? 0;
    const actor = unpack(raw, id);
    const rep = humanizeActorArms(actor, raw, prev[id] || null);
    prev[id] = { left: { hand: actor.quats.leftHand.clone() }, right: { hand: actor.quats.rightHand.clone() }, last: rep };
    reasons[rep.left] = (reasons[rep.left] || 0) + 1;
    reasons[rep.right] = (reasons[rep.right] || 0) + 1;
    if (!rep.changed) continue;
    changed += 1;
    pack(raw, actor);
    if (id === 0 && raw !== frame) pack(frame, actor);
  }
}

if (!dry) {
  data.arm_humanize = 'human-arm-v1';
  writeFileSync(path, JSON.stringify(data));
}
console.log(JSON.stringify({ path, frames, actorPassesChanged: changed, reasons, dry }));
