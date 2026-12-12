/**
 * Multi-Engine Offline Auto Fusion Solver (RTMW3D-X + Local MediaPipe + Optional SMPL).
 * 2-Pass 4GB-VRAM-safe flow, 19-joint R15 Quaternion canonicalization (`rig_config.json`),
 * 4-group segment scoring, `idAmbiguous` MediaPipe lockout, and Hard-Cut SLERP termination.
 */

import * as THREE from '../../vendor/three/build/three.module.js';
import { ensureQuatHemisphere } from './motion_filters.js';
import { computeFloorClampY } from './shot_root.js';
import { isLandmarkInFrame } from './blocky_arm_solver.js';
import { detectCrossingAmbiguity } from './frame_contract.js';
import { segmentFramesIntoShots } from './shot_framing.js';
import { RIG_CONFIG, JOINT_KEYS, COMPACT_KEY_MAP, ID_QUAT, sanitizeQuat, computeScapulaFollow } from './rig_solver.js';
import { attachRigHierarchy19, isSmplRawFrame, assignSlotsFromBackendIds, solveFrameActorsV2 } from './studio_bridge.js';

export const FUSION_ENGINE_ORDER = Object.freeze(['rtmw3d', 'smpl', 'mediapipe']);
export const LOCKED_IDENTITY_JOINTS = Object.freeze([
  'leftHand', 'rightHand', 'leftFoot', 'rightFoot', 'leftClavicle', 'rightClavicle',
]);
const LOCKED_SET = new Set(LOCKED_IDENTITY_JOINTS);

export const FUSION_GROUPS = Object.freeze({
  torso: {
    joints: ['lowerTorso', 'midTorso', 'upperTorso', 'neck', 'head'],
    activeJoints: ['lowerTorso', 'midTorso', 'upperTorso', 'neck', 'head'],
    landmarks: [0, 11, 12, 23, 24],
    floorWeight: 0.9,
  },
  leftArm: {
    joints: ['leftClavicle', 'leftUpperArm', 'leftLowerArm', 'leftHand'],
    activeJoints: ['leftUpperArm', 'leftLowerArm'],
    landmarks: [11, 13, 15],
    floorWeight: 0.0,
  },
  rightArm: {
    joints: ['rightClavicle', 'rightUpperArm', 'rightLowerArm', 'rightHand'],
    activeJoints: ['rightUpperArm', 'rightLowerArm'],
    landmarks: [12, 14, 16],
    floorWeight: 0.0,
  },
  legs: {
    joints: ['leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
    activeJoints: ['leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'],
    landmarks: [23, 24, 25, 26, 27, 28],
    floorWeight: 2.2,
  },
});

export const JERK_THRESHOLD_DEG = 35.0;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const safeNum = (v, fb = 0) => (Number.isFinite(v) ? v : fb);
const radToDeg = (r) => (r * 180) / Math.PI;

function toThreeQuat(q) {
  if (!q) return new THREE.Quaternion(0, 0, 0, 1);
  if (q.isQuaternion) return sanitizeQuat(q.clone());
  if (Array.isArray(q) && q.length >= 4) {
    return sanitizeQuat(new THREE.Quaternion(safeNum(q[0]), safeNum(q[1]), safeNum(q[2]), safeNum(q[3], 1)));
  }
  if (typeof q === 'object' && 'w' in q) {
    return sanitizeQuat(new THREE.Quaternion(safeNum(q.x), safeNum(q.y), safeNum(q.z), safeNum(q.w, 1)));
  }
  return new THREE.Quaternion(0, 0, 0, 1);
}

function quatAngleDeg(qA, qB) {
  if (!qA || !qB) return 0;
  const dot = clamp(Math.abs(qA.x * qB.x + qA.y * qB.y + qA.z * qB.z + qA.w * qB.w), 0, 1);
  return radToDeg(2 * Math.acos(dot));
}

function quatToEulerArr(q) {
  const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
  return [Number(safeNum(e.x, 0).toFixed(4)), Number(safeNum(e.y, 0).toFixed(4)), Number(safeNum(e.z, 0).toFixed(4))];
}

function measureMinFootY(quats, baseRootY, offsetY) {
  const bl = RIG_CONFIG?.boneLengths || {};
  const hipY = safeNum(baseRootY, bl.baseRootY || 1.0) + safeNum(offsetY, 0) + (bl.hipOffset ? bl.hipOffset[1] : -0.12);
  const ul = bl.UPPER_LEG_LEN || 0.42;
  const ll = bl.LOWER_LEG_LEN || 0.32;
  const rotDown = (q, len) => -len * (1 - 2 * ((q?.x || 0) ** 2 + (q?.z || 0) ** 2));
  const qLT = quats.lowerTorso || ID_QUAT;
  const qLU = qLT.clone().multiply(quats.leftUpperLeg || ID_QUAT);
  const qLL = qLU.clone().multiply(quats.leftLowerLeg || ID_QUAT);
  const qRU = qLT.clone().multiply(quats.rightUpperLeg || ID_QUAT);
  const qRL = qRU.clone().multiply(quats.rightLowerLeg || ID_QUAT);
  return Math.min(hipY + rotDown(qLU, ul) + rotDown(qLL, ll), hipY + rotDown(qRU, ul) + rotDown(qRL, ll));
}

function extractGroupLandmarksObs(lm2d, engineName, fallbackConf = null) {
  const obs = {};
  for (const [gName, gSpec] of Object.entries(FUSION_GROUPS)) {
    if (Array.isArray(lm2d) && lm2d.length >= 29) {
      let cSum = 0;
      let inCount = 0;
      for (const idx of gSpec.landmarks) {
        const pt = lm2d[idx];
        const c = clamp(safeNum(pt?.confidence ?? pt?.visibility, 0), 0, 1);
        cSum += c;
        if (pt && isLandmarkInFrame(pt, 0.01) && c >= 0.25) inCount++;
      }
      const n = Math.max(1, gSpec.landmarks.length);
      obs[gName] = { conf: cSum / n, inFrameRatio: inCount / n };
    } else {
      const baseC = Number.isFinite(fallbackConf) ? clamp(fallbackConf, 0, 1) : (engineName === 'smpl' ? 0.88 : 0.72);
      obs[gName] = { conf: baseC, inFrameRatio: engineName === 'smpl' ? 1.0 : 0.85 };
    }
  }
  return obs;
}

function canonicalizeSolvedActor(rawActor, engineName, opts = {}) {
  const baseRootY = safeNum(RIG_CONFIG?.boneLengths?.baseRootY, 1.0);
  const quats = {};
  const srcQuats = rawActor?.quats || {};
  const srcPose = rawActor?.pose || {};
  const preserveHands = safeNum(opts.extremityRollBlend, 0) > 0;

  for (const jk of JOINT_KEYS) {
    if (LOCKED_SET.has(jk) && !(preserveHands && (jk === 'leftHand' || jk === 'rightHand'))) {
      quats[jk] = new THREE.Quaternion(0, 0, 0, 1);
    } else if (srcQuats[jk]) {
      quats[jk] = toThreeQuat(srcQuats[jk]);
    } else if (Array.isArray(srcPose[jk]) && srcPose[jk].length >= 3) {
      const eu = new THREE.Euler(safeNum(srcPose[jk][0]), safeNum(srcPose[jk][1]), safeNum(srcPose[jk][2]), 'XYZ');
      quats[jk] = sanitizeQuat(new THREE.Quaternion().setFromEuler(eu));
    } else {
      quats[jk] = new THREE.Quaternion(0, 0, 0, 1);
    }
  }

  const rawRoot = Array.isArray(rawActor?.rootPos) ? rawActor.rootPos : (Array.isArray(srcPose.rootPos) ? srcPose.rootPos : [0, 0, 0]);
  const rawY = safeNum(rawActor?.rawRootY ?? rawRoot[1], 0);
  const floorSink = Math.max(0, 0.04 - measureMinFootY(quats, baseRootY, rawY), safeNum(rawActor?.floorSink, 0));
  const clampedY = computeFloorClampY(quats, RIG_CONFIG, baseRootY, rawY, false);
  const rootPos = [Number(safeNum(rawRoot[0], 0).toFixed(4)), Number(safeNum(clampedY, 0).toFixed(4)), Number(safeNum(rawRoot[2], 0).toFixed(4))];
  const pose = { rootPos: [...rootPos] };
  for (const jk of JOINT_KEYS) pose[jk] = quatToEulerArr(quats[jk]);

  return {
    id: Number.isInteger(rawActor?.id) ? rawActor.id : 0,
    source: engineName,
    poseSource: engineName,
    quats,
    pose,
    rootPos,
    rawRootY: rawY,
    floorSink,
    clavLocL: Array.isArray(rawActor?.clavLocL) ? [...rawActor.clavLocL] : [0, 0, 0],
    clavLocR: Array.isArray(rawActor?.clavLocR) ? [...rawActor.clavLocR] : [0, 0, 0],
    footLock: rawActor?.footLock || null,
    groupConfidence: rawActor?.groupConfidence || null,
    lm2d: rawActor?.lm2d || null,
    bbox: rawActor?.bbox || null,
    idAmbiguous: Boolean(rawActor?.idAmbiguous),
    groupObs: rawActor?.groupObs || extractGroupLandmarksObs(rawActor?.lm2d, engineName, rawActor?.conf),
  };
}

function isPreSolvedCanonicalFrame(fr) {
  return Boolean(fr && Array.isArray(fr.actors) && fr.actors.length > 0 && !isSmplRawFrame(fr) && (fr.actors[0].quats || fr.actors[0].pose));
}

function createHeadlessActorBank(maxSlots = 4) {
  const bank = [];
  const tracks = [];
  for (let s = 0; s < maxSlots; s++) {
    const a = { id: s, active: false, baseRootY: safeNum(RIG_CONFIG?.boneLengths?.baseRootY, 1.0) };
    attachRigHierarchy19(a, THREE);
    bank.push(a);
    tracks.push({ slot: s, used: false, misses: 0, backendActorId: null, idAmbiguous: false });
  }
  return { bank, tracks };
}

export function normalizeEngineSequenceToR15(frames = [], engineName = 'rtmw3d', opts = {}) {
  if (!Array.isArray(frames) || frames.length === 0) return [];
  const maxAllowed = Math.min(4, Math.max(1, Number(opts.maxActors) || 4));
  const { bank, tracks } = createHeadlessActorBank(4);
  const out = [];
  let prevT = -999;

  for (let i = 0; i < frames.length; i++) {
    const rf = frames[i];
    if (!rf) continue;
    const tVal = safeNum(rf.t ?? rf.timestamp, i / Math.max(1, safeNum(opts.fps, 12)));
    const isCut = Boolean(rf.cut || i === 0 || (tVal - prevT) > 0.45);

    if (isPreSolvedCanonicalFrame(rf)) {
      const actors = rf.actors.slice(0, maxAllowed).map((a) => canonicalizeSolvedActor(a, engineName, opts));
      const detSlots = Array(maxAllowed).fill(null);
      for (const a of actors) {
        if (a.id >= 0 && a.id < maxAllowed) detSlots[a.id] = { actor_id: a.id, bbox: a.bbox, lm2d: a.lm2d, wlm: [{ visibility: 1 }] };
      }
      detectCrossingAmbiguity(detSlots, null, isCut);
      let frameAmbig = Boolean(rf.idAmbiguous);
      for (const a of actors) {
        if (detSlots[a.id]?.idAmbiguous) a.idAmbiguous = true;
        if (a.idAmbiguous) frameAmbig = true;
      }
      prevT = tVal;
      out.push({
        t: Number(tVal.toFixed(4)), cut: isCut, shotId: Number.isInteger(rf.shotId) ? rf.shotId : undefined,
        shotType: rf.shotType, idAmbiguous: frameAmbig, actors, solvedMeta: rf.solvedMeta || null, cam: rf.cam || null,
      });
      continue;
    }

    const isSmpl = isSmplRawFrame(rf);
    const hasKp = Array.isArray(rf.worldLandmarks) && rf.worldLandmarks.length > 0;
    if (!isSmpl && !hasKp) continue;

    let slotOf = null;
    if (!isSmpl) {
      const nUse = Math.min(rf.worldLandmarks.length, maxAllowed);
      const backendIds = Array.isArray(rf.actor_ids) && rf.actor_ids.length >= nUse ? rf.actor_ids : null;
      const dets = Array.from({ length: nUse }, (_, d) => ({
        idx: d, actor_id: backendIds ? backendIds[d] : d, bbox: (rf.bboxes || [])[d] || null,
        wlm: rf.worldLandmarks[d], lm2d: (rf.landmarks || [])[d] || null,
        footLock: (rf.footLock || [])[d] || null, rigSignals: (rf.rigSignals || [])[d] || null,
      }));
      slotOf = assignSlotsFromBackendIds(dets, tracks, maxAllowed, isCut);
    }

    const solved = solveFrameActorsV2(bank, rf, {
      maxAllowed, slotOf, actorTracks: tracks, alpha: isCut ? 1.0 : safeNum(opts.alpha, 0.8),
      snapInstant: isCut, isCut, zScale: safeNum(opts.zScale, 0.92), footLockIk: opts.footLockIk !== false,
      extremityRollBlend: opts.extremityRollBlend,
      oneEuro: opts.oneEuro, tOverride: tVal, fps: safeNum(opts.fps, 12),
    });
    if (!solved || !solved.actorSnapshots?.length) continue;

    const metaBySlot = new Map((solved.solvedMeta || []).map((m) => [m.slot, m]));
    let frameAmbig = Boolean(rf.idAmbiguous);
    const actors = solved.actorSnapshots.map((snap) => {
      const m = metaBySlot.get(snap.id);
      const ambig = Boolean(rf.idAmbiguous || m?.idAmbiguous || slotOf?.[snap.id]?.idAmbiguous);
      if (ambig) frameAmbig = true;
      return canonicalizeSolvedActor({
        ...snap, conf: m?.conf, bbox: m?.contract?.bbox || slotOf?.[snap.id]?.bbox || null,
        groupConfidence: bank[snap.id]?.groupConfidence || m?.contract?.groupConfidence || null, idAmbiguous: ambig,
      }, engineName, opts);
    });

    prevT = tVal;
    out.push({
      t: Number(tVal.toFixed(4)), cut: isCut, shotId: Number.isInteger(rf.shotId) ? rf.shotId : undefined,
      shotType: rf.shotType, idAmbiguous: frameAmbig, actors, solvedMeta: solved.solvedMeta,
    });
  }
  return out;
}

function alignSequenceToTimeline(targetSeq, candidateSeq, maxGapSec = 0.14) {
  if (!Array.isArray(candidateSeq) || candidateSeq.length === 0) return targetSeq.map(() => null);
  if (candidateSeq.length === targetSeq.length && targetSeq.every((tf, i) => Math.abs(tf.t - candidateSeq[i].t) <= 0.045)) {
    return candidateSeq;
  }
  return targetSeq.map((tf) => {
    let best = null;
    let bestD = Infinity;
    for (let j = 0; j < candidateSeq.length; j++) {
      const d = Math.abs(candidateSeq[j].t - tf.t);
      if (d < bestD) { bestD = d; best = candidateSeq[j]; }
    }
    return bestD <= maxGapSec ? best : null;
  });
}

function buildShotAwareSegments(frames, windowSize = 6) {
  const segments = [];
  const win = Math.max(2, Math.round(windowSize));
  let i = 0;
  while (i < frames.length) {
    const shotId = frames[i].shotId ?? 0;
    let shotEnd = i + 1;
    while (shotEnd < frames.length && !frames[shotEnd].cut && (frames[shotEnd].shotId ?? 0) === shotId) shotEnd++;
    for (let s = i; s < shotEnd; s += win) {
      segments.push({ start: s, end: Math.min(shotEnd, s + win), shotId, isShotStart: s === i });
    }
    i = shotEnd;
  }
  return segments;
}

export function scoreEngineGroupOnSegment(alignedEngineSeq, actorId, segStart, segEnd, groupName, engineName) {
  const gSpec = FUSION_GROUPS[groupName];
  if (!gSpec) return -Infinity;
  let presentCount = 0, confSum = 0, inFrameSum = 0, jerkPenaltySum = 0, floorPenaltySum = 0;
  let prevActor = null;

  for (let i = segStart; i < segEnd; i++) {
    const fr = alignedEngineSeq[i];
    const actor = fr?.actors?.find((a) => a.id === actorId) || null;
    if (!actor) { prevActor = null; continue; }
    presentCount++;
    const obs = actor.groupObs?.[groupName] || { conf: 0.7, inFrameRatio: 0.8 };
    confSum += clamp(safeNum(obs.conf, 0.7), 0, 1);
    inFrameSum += clamp(safeNum(obs.inFrameRatio, 0.8), 0, 1);
    if (gSpec.floorWeight > 0 && actor.floorSink > 0.005) floorPenaltySum += actor.floorSink * 3.5 * gSpec.floorWeight;

    if (prevActor && !fr.cut && i > segStart) {
      let maxStepDeg = 0;
      for (const jk of gSpec.activeJoints) maxStepDeg = Math.max(maxStepDeg, quatAngleDeg(prevActor.quats[jk], actor.quats[jk]));
      if (maxStepDeg > JERK_THRESHOLD_DEG) jerkPenaltySum += ((maxStepDeg - JERK_THRESHOLD_DEG) / JERK_THRESHOLD_DEG) * 0.65;
    }
    prevActor = actor;
  }

  const coverage = presentCount / Math.max(1, segEnd - segStart);
  if (presentCount === 0 || coverage < 0.34) return -Infinity;
  const prior = engineName === 'smpl' ? 0.04 : (engineName === 'rtmw3d' ? 0.03 : 0.0);
  return coverage * (0.48 * (confSum / presentCount) + 0.28 * (inFrameSum / presentCount) + prior) -
    (jerkPenaltySum / presentCount) - (floorPenaltySum / presentCount);
}

export function fuseMultiEngineSequences(inputs = {}, opts = {}) {
  const normMap = {};
  for (const [eng, key] of [['rtmw3d', 'rtmw3dFrames'], ['mediapipe', 'mediapipeFrames'], ['smpl', 'smplFrames']]) {
    const raw = inputs[key] || inputs[eng] || [];
    if (Array.isArray(raw) && raw.length > 0) {
      const seq = normalizeEngineSequenceToR15(raw, eng, opts);
      if (seq.length > 0) normMap[eng] = seq;
    }
  }

  const activeEngines = FUSION_ENGINE_ORDER.filter((e) => Array.isArray(normMap[e]) && normMap[e].length > 0);
  if (activeEngines.length === 0) {
    return { ok: true, activeEngines: [], frames: [], diagnostics: { segments: 0, hardCutResets: 0, mpLockedSegments: 0 } };
  }

  const baseEngine = normMap.rtmw3d ? 'rtmw3d' : activeEngines[0];
  const baseSeq = normMap[baseEngine].map((f) => ({ ...f }));
  if (!baseSeq.every((f) => Number.isInteger(f.shotId))) segmentFramesIntoShots(baseSeq);

  const aligned = {};
  for (const eng of activeEngines) {
    aligned[eng] = eng === baseEngine ? baseSeq : alignSequenceToTimeline(baseSeq, normMap[eng], safeNum(opts.maxSyncGapSec, 0.16));
  }

  const slerpFrames = clamp(Math.round(safeNum(opts.slerpFrames, 4)), 4, 5);
  const segments = buildShotAwareSegments(baseSeq, safeNum(opts.windowSize, 6));
  const actorIdsSet = new Set();
  for (const eng of activeEngines) {
    for (const fr of aligned[eng]) for (const a of (fr?.actors || [])) actorIdsSet.add(a.id);
  }
  const actorIds = Array.from(actorIdsSet).sort((a, b) => a - b);
  const framePlan = baseSeq.map(() => ({}));
  let mpLockedSegments = 0;

  for (const aid of actorIds) {
    let lastShotId = null;
    const prevSegWinner = {};
    for (const seg of segments) {
      const isNewShot = seg.isShotStart || seg.shotId !== lastShotId;
      if (isNewShot) {
        for (const g of Object.keys(FUSION_GROUPS)) delete prevSegWinner[g];
        lastShotId = seg.shotId;
      }

      let lockMediaPipe = false;
      for (let i = seg.start; i < seg.end && !lockMediaPipe; i++) {
        for (const eng of activeEngines) {
          const fr = aligned[eng][i];
          if (fr && (fr.idAmbiguous || (fr.actors?.length || 0) > 1 || fr.actors?.some((a) => a.idAmbiguous))) {
            lockMediaPipe = true;
            break;
          }
        }
      }
      if (lockMediaPipe && activeEngines.includes('mediapipe')) mpLockedSegments++;

      let candidateEngines = lockMediaPipe ? activeEngines.filter((e) => e !== 'mediapipe') : [...activeEngines];
      if (candidateEngines.length === 0) candidateEngines = [...activeEngines];

      for (const gName of Object.keys(FUSION_GROUPS)) {
        let bestEng = null, bestScore = -Infinity;
        for (const eng of candidateEngines) {
          let sc = scoreEngineGroupOnSegment(aligned[eng], aid, seg.start, seg.end, gName, eng);
          if (Number.isFinite(sc) && prevSegWinner[gName] === eng && !isNewShot) sc += 0.025;
          if (sc > bestScore) { bestScore = sc; bestEng = eng; }
        }
        if (!bestEng) bestEng = prevSegWinner[gName] || candidateEngines[0];
        const prevWin = isNewShot ? null : (prevSegWinner[gName] || null);
        const switchedInSameShot = Boolean(prevWin && prevWin !== bestEng && !isNewShot);

        for (let i = seg.start; i < seg.end; i++) {
          if (!framePlan[i][aid]) framePlan[i][aid] = {};
          const offsetInSeg = i - seg.start;
          const isFrameCut = Boolean(baseSeq[i].cut || (i > 0 && baseSeq[i].shotId !== baseSeq[i - 1].shotId));
          const doSlerp = switchedInSameShot && !isFrameCut && offsetInSeg < slerpFrames;
          framePlan[i][aid][gName] = {
            winner: bestEng, fromEngine: doSlerp ? prevWin : null,
            slerpAlpha: doSlerp ? (offsetInSeg + 1) / (slerpFrames + 1) : 1.0, mpLocked: lockMediaPipe,
          };
        }
        prevSegWinner[gName] = bestEng;
      }
    }
  }

  const baseRootY = safeNum(RIG_CONFIG?.boneLengths?.baseRootY, 1.0);
  const dummyRig = createHeadlessActorBank(1).bank[0].rig;
  let hardCutResets = 0;
  let prevShot = null;

  const fusedFrames = baseSeq.map((bf, i) => {
    const isHardCut = Boolean(bf.cut || i === 0 || (prevShot !== null && bf.shotId !== prevShot));
    if (isHardCut && i > 0) hardCutResets++;
    prevShot = bf.shotId;

    const fusedActors = [];
    for (const aid of actorIds) {
      const plan = framePlan[i]?.[aid];
      if (!plan) continue;
      const getActorFrom = (eng) => aligned[eng]?.[i]?.actors?.find((a) => a.id === aid) || null;
      const torsoWin = plan.torso?.winner || baseEngine;
      const primaryActor = getActorFrom(torsoWin) || activeEngines.map(getActorFrom).find(Boolean);
      if (!primaryActor) continue;

      const quats = {};
      const groupEngines = {};
      let slerpActiveOnFrame = false;

      for (const [gName, gSpec] of Object.entries(FUSION_GROUPS)) {
        const gPlan = plan[gName] || { winner: torsoWin, fromEngine: null, slerpAlpha: 1.0 };
        const winActor = getActorFrom(gPlan.winner) || primaryActor;
        const fromActor = (!isHardCut && gPlan.fromEngine) ? getActorFrom(gPlan.fromEngine) : null;
        const useSlerp = Boolean(!isHardCut && fromActor && gPlan.slerpAlpha < 1.0);
        if (useSlerp) slerpActiveOnFrame = true;
        groupEngines[gName] = winActor.source || gPlan.winner;

        for (const jk of gSpec.joints) {
          const preserveHands = safeNum(opts.extremityRollBlend, 0) > 0;
          if (LOCKED_SET.has(jk) && !(preserveHands && (jk === 'leftHand' || jk === 'rightHand'))) {
            quats[jk] = new THREE.Quaternion(0, 0, 0, 1);
            continue;
          }
          const qTarget = toThreeQuat(winActor.quats[jk]);
          if (useSlerp && fromActor.quats[jk]) {
            const qStart = toThreeQuat(fromActor.quats[jk]);
            quats[jk] = sanitizeQuat(qStart.clone().slerp(ensureQuatHemisphere(qStart, qTarget), gPlan.slerpAlpha));
          } else {
            quats[jk] = qTarget;
          }
        }
      }

      const legsActor = getActorFrom(plan.legs?.winner) || primaryActor;
      let rx = primaryActor.rootPos[0], ry = 0.5 * (primaryActor.rootPos[1] + legsActor.rootPos[1]), rz = primaryActor.rootPos[2];
      const torsoFrom = (!isHardCut && plan.torso?.fromEngine) ? getActorFrom(plan.torso.fromEngine) : null;
      if (!isHardCut && torsoFrom && (plan.torso?.slerpAlpha ?? 1) < 1.0) {
        const a = plan.torso.slerpAlpha;
        rx = torsoFrom.rootPos[0] + (rx - torsoFrom.rootPos[0]) * a;
        ry = torsoFrom.rootPos[1] + (ry - torsoFrom.rootPos[1]) * a;
        rz = torsoFrom.rootPos[2] + (rz - torsoFrom.rootPos[2]) * a;
      }
      ry = computeFloorClampY(quats, RIG_CONFIG, baseRootY, ry, false);
      const rootPos = [Number(rx.toFixed(4)), Number(ry.toFixed(4)), Number(rz.toFixed(4))];
      const pose = { rootPos };
      for (const jk of JOINT_KEYS) {
        pose[jk] = quatToEulerArr(quats[jk]);
        if (dummyRig[jk]) dummyRig[jk].quaternion.copy(quats[jk]);
      }
      const clav = computeScapulaFollow(dummyRig);

      fusedActors.push({
        id: aid, source: 'auto_fusion', poseSource: groupEngines.torso, groupEngines,
        slerpTransition: isHardCut ? false : slerpActiveOnFrame, mpLocked: Boolean(plan.torso?.mpLocked),
        pose, quats, clavLocL: clav.clavLocL, clavLocR: clav.clavLocR,
        footLock: legsActor.footLock || primaryActor.footLock || null,
        groupConfidence: primaryActor.groupConfidence || null, lm2d: primaryActor.lm2d || null,
        idAmbiguous: Boolean(bf.idAmbiguous || primaryActor.idAmbiguous),
      });
    }

    return {
      t: bf.t, cut: isHardCut, shotId: bf.shotId ?? 0, shotType: bf.shotType || 'FULL',
      source: 'auto_fusion', idAmbiguous: Boolean(bf.idAmbiguous || fusedActors.some((a) => a.idAmbiguous)),
      pose: fusedActors[0]?.pose ? JSON.parse(JSON.stringify(fusedActors[0].pose)) : { rootPos: [0, 0, 0] },
      actors: fusedActors, solvedMeta: bf.solvedMeta || null, cam: bf.cam || null,
    };
  });

  return {
    ok: true, activeEngines, compactKeyCount: Object.keys(COMPACT_KEY_MAP).length, frames: fusedFrames,
    diagnostics: { segments: segments.length, hardCutResets, mpLockedSegments, slerpFrames },
  };
}

export async function runTwoPassAutoFusion(config = {}) {
  const { runPass1Rtmw3d, runPass2MediaPipe, smplFrames = null, fusionOpts = {} } = config;
  let rtmFrames = [];
  let pass1Meta = null;
  if (typeof runPass1Rtmw3d === 'function') {
    const p1 = await runPass1Rtmw3d();
    rtmFrames = Array.isArray(p1) ? p1 : (p1?.frames || []);
    pass1Meta = p1 && !Array.isArray(p1) ? p1 : null;
  }
  const timestamps = rtmFrames.map((f) => safeNum(f?.t ?? f?.timestamp, 0));
  let mpFrames = [];
  if (typeof runPass2MediaPipe === 'function' && timestamps.length > 0) {
    try {
      const p2 = await runPass2MediaPipe(timestamps);
      if (Array.isArray(p2)) mpFrames = p2;
    } catch { mpFrames = []; }
  }
  const validSmpl = Array.isArray(smplFrames) && smplFrames.length > 0 ? smplFrames : [];
  const fused = fuseMultiEngineSequences({ rtmw3dFrames: rtmFrames, mediapipeFrames: mpFrames, smplFrames: validSmpl }, fusionOpts);
  return { ...fused, pass1Meta, sourceCounts: { rtmw3d: rtmFrames.length, mediapipe: mpFrames.length, smpl: validSmpl.length } };
}
