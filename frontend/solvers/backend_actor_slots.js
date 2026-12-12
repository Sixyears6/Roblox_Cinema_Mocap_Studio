import { isValidActorDetection, detectCrossingAmbiguity } from './frame_contract.js';

const SMPL_SIGNATURE_KEYS = new Set([
  'pelvis', 'left_hip', 'right_hip', 'spine1', 'spine2', 'spine3',
  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
]);

export function isSmplRawFrame(rawFrame) {
  if (!rawFrame || typeof rawFrame !== 'object') return false;
  if (rawFrame.source === 'smpl' || rawFrame.source_mode === 'cinema_smpl') return true;
  if (Array.isArray(rawFrame.actors) && rawFrame.actors.length > 0) {
    return rawFrame.actors.some((a) => {
      if (!a || typeof a !== 'object') return false;
      if (a.source === 'r15_legacy' || a.source === 'keypoints3d') return false;
      if (a.source === 'smpl' || a.body_pose || a.rotvecs || a.smplPose) return true;
      if (a.joint_rotations && typeof a.joint_rotations === 'object') {
        return Object.keys(a.joint_rotations).some((k) => SMPL_SIGNATURE_KEYS.has(k));
      }
      return false;
    });
  }
  return false;
}


export function assignSlotsFromBackendIds(dets, actorTracks, maxAllowed, isCut = false) {
  const maxSlots = Array.isArray(actorTracks) ? actorTracks.length : 4;
  const slotOf = new Array(maxSlots).fill(null);
  if (isCut && Array.isArray(actorTracks)) {
    for (const t of actorTracks) {
      t.used = false;
      t.misses = 99;
      t.backendActorId = null;
    }
  }
  const usedSlots = new Set();
  const pending = [];


  for (const d of dets) {
    if (!isValidActorDetection(d)) continue;
    const aid = Number.isInteger(d?.actor_id) ? d.actor_id : null;
    if (aid === null) {
      pending.push(d);
      continue;
    }
    const existing = Array.isArray(actorTracks)
      ? actorTracks.find((t) => t.slot < maxAllowed && t.backendActorId === aid && !usedSlots.has(t.slot))
      : null;
    if (existing) {
      usedSlots.add(existing.slot);
      slotOf[existing.slot] = d;
    } else {
      pending.push(d);
    }
  }


  for (const d of pending) {
    const aid = Number.isInteger(d?.actor_id) ? d.actor_id : null;
    let chosen = -1;
    if (aid !== null && aid >= 0 && aid < maxAllowed && !usedSlots.has(aid) && (!actorTracks?.[aid] || actorTracks[aid].backendActorId === null || actorTracks[aid].backendActorId === undefined || actorTracks[aid].misses > 18)) {
      chosen = aid;
    } else {
      for (let s = 0; s < maxAllowed; s++) {
        if (!usedSlots.has(s) && (!actorTracks?.[s] || actorTracks[s].backendActorId === null || actorTracks[s].backendActorId === undefined || !actorTracks[s].used)) {
          chosen = s;
          break;
        }
      }
      if (chosen < 0) {

        let bestMisses = -1;
        for (let s = 0; s < maxAllowed; s++) {
          if (!usedSlots.has(s)) {
            const m = actorTracks?.[s]?.misses ?? 0;
            if (m > bestMisses) {
              bestMisses = m;
              chosen = s;
            }
          }
        }
      }
    }
    if (chosen >= 0) {
      usedSlots.add(chosen);
      slotOf[chosen] = d;
      if (actorTracks?.[chosen]) {
        actorTracks[chosen].backendActorId = aid;
      }
    }
  }


  if (Array.isArray(actorTracks)) {
    for (const t of actorTracks) {
      const hit = slotOf[t.slot];
      if (hit) {
        t.misses = 0;
        t.used = true;
        if (Number.isInteger(hit.actor_id)) t.backendActorId = hit.actor_id;
      } else if (t.used || t.backendActorId !== null) {
        t.misses = (t.misses || 0) + 1;
        if (t.misses > 18) {
          t.used = false;
          t.backendActorId = null;
        }
      }
    }
  }
  return detectCrossingAmbiguity(slotOf, actorTracks, isCut);
}

