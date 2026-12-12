import * as THREE from '../../vendor/three/build/three.module.js';
import {
  QuaternionOneEuroFilter,
  QuaternionAngularVelocityGate,
  OneEuroFilter3D,
  ensureQuatHemisphere,
} from './motion_filters.js';
import { classifyFrameFraming } from './shot_framing.js';
import { computeFloorClampY } from './shot_root.js';
import { isValidActorDetection, detectCrossingAmbiguity, normalizeActorFrameContract } from './frame_contract.js';
import {
  RIG_CONFIG,
  COMPACT_KEY_MAP,
  SHORT_TO_JOINT_MAP,
  JOINT_KEYS,
  sanitizeQuat,
  clampSwingTwist,
  computeScapulaFollow,
  retargetSmplToR15,
  normalizeSmplRootPos,
  solveSingleActorPose,
  generateBlenderPythonScriptFromPayload,
  generateRobloxLuaScriptFromPayload,
} from './rig_solver.js';

let _kalidoSolver = null;
let _openRigSolver = null;
import('./openrig_ik_solver.js').then((m) => { _openRigSolver = m.solveSingleActorOpenRigIK || null; }).catch(() => {});
import('./kalidokit_r15.js')
  .then((m) => { _kalidoSolver = m.solveSingleActorKalidokit || null; })
  .catch((err) => { console.warn('[Kalidokit] bỏ qua:', err); });

export { QuaternionOneEuroFilter, OneEuroFilter3D, JOINT_KEYS, COMPACT_KEY_MAP, SHORT_TO_JOINT_MAP };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const safeNum = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);

function quatToEulerArr(q, ThreeNs = THREE) {
  const nq = sanitizeQuat(q);
  const e = new ThreeNs.Euler().setFromQuaternion(nq, 'XYZ');
  return [
    Number(safeNum(e.x, 0).toFixed(4)),
    Number(safeNum(e.y, 0).toFixed(4)),
    Number(safeNum(e.z, 0).toFixed(4)),
  ];
}

function roundArr(arr, digits = 4, fallback = [0, 0, 0]) {
  const src = Array.isArray(arr) ? arr : fallback;
  return src.map((n, idx) => Number(safeNum(n, fallback[idx] ?? 0).toFixed(digits)));
}


export function getOneEuroParams(sensitivity01 = 0.5) {
  const raw = Number(sensitivity01);
  const s = clamp(Number.isFinite(raw) ? raw : 0.5, 0, 1);
  const minCutoff = Number((0.5 + 1.4 * s + 1.2 * s * s).toFixed(3));
  const beta = Number((0.1 + 1.1 * s + 0.8 * s * s).toFixed(3));
  return {
    sensitivity: Number(s.toFixed(2)),
    minCutoff,
    beta,
    dCutoff: 1.0,
  };
}

function ensureOneEuroBank(actor, params, reset = false) {
  const minCutoff = safeNum(params?.minCutoff, 1.5);
  const beta = safeNum(params?.beta, 0.85);
  const dCutoff = safeNum(params?.dCutoff, 1.0);

  if (!actor._oneEuroBank || reset) {
    const quats = {};
    const angularVelocity = {};
    for (const k of JOINT_KEYS) {
      quats[k] = new QuaternionOneEuroFilter(minCutoff, beta, dCutoff);
      angularVelocity[k] = new QuaternionAngularVelocityGate();
    }
    actor._oneEuroBank = {
      quats,
      angularVelocity,
      root: new OneEuroFilter3D(Math.max(0.6, minCutoff * 1.15), beta * 0.65, dCutoff),
    };
    return actor._oneEuroBank;
  }

  if (!actor._oneEuroBank.angularVelocity) actor._oneEuroBank.angularVelocity = {};
  for (const k of JOINT_KEYS) {
    const f = actor._oneEuroBank.quats[k];
    if (f) {
      f.minCutoff = minCutoff;
      f.beta = beta;
      f.dCutoff = dCutoff;
    } else {
      actor._oneEuroBank.quats[k] = new QuaternionOneEuroFilter(minCutoff, beta, dCutoff);
    }
    if (!actor._oneEuroBank.angularVelocity?.[k]) {
      actor._oneEuroBank.angularVelocity[k] = new QuaternionAngularVelocityGate();
    }
  }
  if (actor._oneEuroBank.root) {
    actor._oneEuroBank.root.minCutoff = Math.max(0.6, minCutoff * 1.15);
    actor._oneEuroBank.root.beta = beta * 0.65;
    actor._oneEuroBank.root.dCutoff = dCutoff;
  }
  return actor._oneEuroBank;
}

export function resetActorOneEuro(actor) {
  if (!actor?._oneEuroBank) return;
  for (const k of JOINT_KEYS) {
    actor._oneEuroBank.quats?.[k]?.reset();
    actor._oneEuroBank.angularVelocity?.[k]?.reset();
  }
  actor._oneEuroBank.root?.reset();
}

function clampJointQuaternion(q, jointKey, applyLimits = true) {
  if (!applyLimits) return sanitizeQuat(q);
  const limit = RIG_CONFIG.anatomicalLimits?.[jointKey];
  if (!limit) return sanitizeQuat(q);
  return clampSwingTwist(
    sanitizeQuat(q),
    limit.axis,
    limit.maxSwingRad,
    limit.minTwistRad,
    limit.maxTwistRad
  );
}


export function attachRigHierarchy19(actor, ThreeNs = THREE) {
  if (!actor) return actor;
  const T = ThreeNs;
  const rig = (actor.rig = actor.rig || {});

  if (!rig.root) {
    rig.root = new T.Group();
    rig.root.position.set(0, safeNum(actor.baseRootY, RIG_CONFIG.boneLengths.baseRootY), 0);
  }
  if (!rig.lowerTorso) {
    rig.lowerTorso = new T.Group();
    rig.root.add(rig.lowerTorso);
  }
  if (!rig.upperTorso) {
    rig.upperTorso = new T.Group();
    rig.upperTorso.position.set(0, 0.13, 0);
    rig.lowerTorso.add(rig.upperTorso);
  }


  if (!rig.midTorso) {
    rig.midTorso = new T.Group();
    const utPos = rig.upperTorso.position.clone();
    rig.midTorso.position.copy(utPos);
    rig.lowerTorso.add(rig.midTorso);
    rig.upperTorso.position.set(0, 0, 0);
    rig.midTorso.add(rig.upperTorso);
  }


  if (!rig.head) {
    rig.head = new T.Group();
    rig.head.position.set(0, 0.63, 0);
    rig.upperTorso.add(rig.head);
  }
  if (!rig.neck) {
    rig.neck = new T.Group();
    const hPos = rig.head.position.clone();
    rig.neck.position.copy(hPos);
    rig.upperTorso.add(rig.neck);
    rig.head.position.set(0, 0, 0);
    rig.neck.add(rig.head);
  }


  const savedUpperQ = rig.upperTorso.quaternion.clone();
  const savedLowerQ = rig.lowerTorso ? rig.lowerTorso.quaternion.clone() : null;
  rig.upperTorso.quaternion.set(0, 0, 0, 1);
  if (rig.lowerTorso) rig.lowerTorso.quaternion.set(0, 0, 0, 1);
  rig.upperTorso.updateMatrixWorld(true);

  const insertClavicle = (clavKey, uaKey, sign) => {
    if (!rig[uaKey]) {
      rig[uaKey] = new T.Group();
      rig[uaKey].position.set(sign * 0.42, 0.46, 0);
      rig.upperTorso.add(rig[uaKey]);
    }
    if (!rig[clavKey]) {
      rig[clavKey] = new T.Group();
      const uaPos = rig[uaKey].position.clone();
      const clavX = sign * 0.18;
      rig[clavKey].position.set(clavX, uaPos.y, uaPos.z);
      rig.upperTorso.add(rig[clavKey]);
      rig[uaKey].position.set(uaPos.x - clavX, 0, 0);
      rig[clavKey].add(rig[uaKey]);
    }
    rig[uaKey].userData = rig[uaKey].userData || {};
    if (!Array.isArray(rig[uaKey].userData.restPos)) {
      rig[uaKey].userData.restPos = [rig[uaKey].position.x, rig[uaKey].position.y, rig[uaKey].position.z];
    }
  };
  insertClavicle('leftClavicle', 'leftUpperArm', 1);
  insertClavicle('rightClavicle', 'rightUpperArm', -1);

  rig.upperTorso.quaternion.copy(savedUpperQ);
  if (rig.lowerTorso && savedLowerQ) rig.lowerTorso.quaternion.copy(savedLowerQ);
  rig.upperTorso.updateMatrixWorld(true);


  const ensureDistal = (parentKey, childKey, yOffset) => {
    const parent = rig[parentKey];
    if (!parent) return;
    if (!rig[childKey]) {
      const joint = new T.Group();
      joint.position.set(0, yOffset, 0);
      parent.add(joint);
      rig[childKey] = joint;


      const toMove = [];
      for (const ch of parent.children) {
        if (ch.isMesh && ch.position.y < yOffset + 0.02) {
          toMove.push(ch);
        }
      }
      for (const m of toMove) {
        m.position.y -= yOffset;
        joint.add(m);
      }
    }
  };
  ensureDistal('leftLowerArm', 'leftHand', -0.32);
  ensureDistal('rightLowerArm', 'rightHand', -0.32);
  ensureDistal('leftLowerLeg', 'leftFoot', -0.32);
  ensureDistal('rightLowerLeg', 'rightFoot', -0.32);

  actor.quats = actor.quats || {};
  actor.pose = actor.pose || { rootPos: [0, 0, 0] };
  if (!Array.isArray(actor.pose.rootPos)) actor.pose.rootPos = [0, 0, 0];
  for (const k of JOINT_KEYS) {
    if (!actor.quats[k]) actor.quats[k] = new T.Quaternion();
    if (!Array.isArray(actor.pose[k])) actor.pose[k] = [0, 0, 0];
    if (!rig[k]) rig[k] = new T.Group();
  }
  actor.clavLocL = Array.isArray(actor.clavLocL) ? actor.clavLocL : [0, 0, 0];
  actor.clavLocR = Array.isArray(actor.clavLocR) ? actor.clavLocR : [0, 0, 0];
  return actor;
}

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

function extractFootContactLock(footContact, footLockIk) {
  if (!footLockIk || !Array.isArray(footContact) || footContact.length < 4) return null;
  const lh = clamp(safeNum(footContact[0], 0), 0, 1);
  const lt = clamp(safeNum(footContact[1], 0), 0, 1);
  const rh = clamp(safeNum(footContact[2], 0), 0, 1);
  const rt = clamp(safeNum(footContact[3], 0), 0, 1);
  const lScore = Math.max(lh, lt);
  const rScore = Math.max(rh, rt);
  return {
    contactL: lScore > 0.5,
    contactR: rScore > 0.5,
    blend: Math.max(lScore, rScore),
    foot_contact: [lh, lt, rh, rt],
  };
}


export function solveFrameActorsV2(actors, rawFrame, opts = {}) {
  const maxSlots = Array.isArray(actors) ? actors.length : 0;
  if (maxSlots === 0 || !rawFrame) return null;

  const maxAllowed = Math.min(maxSlots, Math.max(1, Number(opts.maxAllowed) || maxSlots));
  const isCut = Boolean(opts.isCut || rawFrame.cut);
  const snapInstant = Boolean(opts.snapInstant);
  const footLockIk = opts.footLockIk !== false;
  const oneEuroParams = opts.oneEuro || getOneEuroParams(opts.oneEuroSensitivity ?? 0.5);
  const tSec = safeNum(opts.tOverride ?? rawFrame.t ?? rawFrame.timestamp, 0);
  const fps = Math.max(1, safeNum(opts.fps ?? rawFrame.fps, 24));
  const dt = opts.dt !== undefined ? safeNum(opts.dt, 1 / fps) : null;


  if (isSmplRawFrame(rawFrame)) {
    const smplActors = (rawFrame.actors || []).slice(0, maxAllowed);
    if (smplActors.length === 0) return null;

    const usedSlots = new Set();
    const solvedMeta = [];
    const actorSnapshots = [];

    for (let i = 0; i < smplActors.length; i++) {
      const src = smplActors[i];
      if (!src) continue;
      let slot = Number.isInteger(src.id) ? src.id : (Number.isInteger(src.actor_id) ? src.actor_id : i);
      if (slot < 0 || slot >= maxAllowed || usedSlots.has(slot)) {
        slot = -1;
        for (let s = 0; s < maxAllowed; s++) {
          if (!usedSlots.has(s)) { slot = s; break; }
        }
      }
      if (slot < 0) continue;
      usedSlots.add(slot);

      const actor = attachRigHierarchy19(actors[slot], THREE);
      const bank = ensureOneEuroBank(actor, oneEuroParams, isCut);
      const smplInput = src.smplPose || {
        quats: src.joint_rotations || src.quats || undefined,
        body_pose: src.body_pose,
        rotvecs: src.rotvecs,
        global_orient: src.global_orient,
        rootPos: src.root_translation || src.transl || src.rootPos || [0, 0, 0],
        conf: src.conf ?? 0.98,
      };

      const extremityRollBlend = clamp(
        safeNum(opts.extremityRollBlend, actor.isVrmAsset ? 1 : 0),
        0,
        1
      );
      const retargeted = retargetSmplToR15(smplInput, {
        applyLimits: opts.applyLimits !== false,
        extremityRollBlend,
      });
      const quatsCopy = {};
      const useFilter = !snapInstant && opts.applyOneEuro !== false;

      for (const k of JOINT_KEYS) {
        const qPrev = actor.quats[k];
        let qNext = sanitizeQuat(retargeted.quats[k]);
        if (qPrev && !isCut) qNext = ensureQuatHemisphere(qPrev, qNext);
        qNext = bank.angularVelocity[k].filter(qNext, tSec, dt);
        qNext = clampJointQuaternion(qNext, k, opts.applyLimits !== false);
        if (useFilter) {
          qNext = sanitizeQuat(bank.quats[k].filter(qNext, tSec, dt));
        } else {
          bank.quats[k].reset();
          bank.quats[k].filter(qNext, tSec, dt);
        }
        actor.quats[k].copy(qNext);
        actor.pose[k] = quatToEulerArr(qNext, THREE);
        if (actor.rig?.[k]) actor.rig[k].quaternion.copy(qNext);
        quatsCopy[k] = qNext.clone();
      }

      const rawRoot = normalizeSmplRootPos(actor, retargeted.rootPos || [0, 0, 0], isCut);
      const filteredRoot = useFilter
        ? bank.root.filter(rawRoot, tSec, dt)
        : (bank.root.reset(), bank.root.filter(rawRoot, tSec, dt));
      const baseRootY = safeNum(actor.baseRootY, RIG_CONFIG.boneLengths.baseRootY);
      const groundedRoot = [
        filteredRoot[0],
        computeFloorClampY(actor.quats, RIG_CONFIG, baseRootY, filteredRoot[1], false),
        filteredRoot[2],
      ];
      actor.pose.rootPos = roundArr(groundedRoot, 4, [0, 0, 0]);

      const { clavLocL, clavLocR } = computeScapulaFollow(actor.rig);
      actor.clavLocL = clavLocL;
      actor.clavLocR = clavLocR;

      if (actor.rig?.root) {
        const baseRootY = safeNum(actor.baseRootY, RIG_CONFIG.boneLengths.baseRootY);
        actor.rig.root.position.set(
          actor.pose.rootPos[0],
          baseRootY + actor.pose.rootPos[1],
          actor.pose.rootPos[2]
        );
        actor.rig.root.visible = true;
      }
      actor.active = true;
      actor.poseSource = 'smpl';

      const footLock = extractFootContactLock(src.foot_contact, footLockIk);
      const conf = safeNum(src.conf, 0.98);
      solvedMeta.push({
        slot,
        source: 'smpl',
        conf,
        hRatio: 0.72,
        minX: 0.30,
        minY: 0.12,
        maxX: 0.70,
        maxY: 0.88,
        hasShoulders: true,
        hasHips: true,
        hasFeet: true,
        shWidth2d: 0.22,
        torsoH2d: 0.28,
        footLock,
        lm2d: null,
        quatsCopy,
        clavLocL,
        clavLocR,
      });

      actorSnapshots.push({
        id: slot,
        source: 'smpl',
        poseSource: 'smpl',
        pose: JSON.parse(JSON.stringify(actor.pose)),
        quats: quatsCopy,
        clavLocL: [...clavLocL],
        clavLocR: [...clavLocR],
        footLock,
        foot_contact: Array.isArray(src.foot_contact) ? [...src.foot_contact] : undefined,
        lm2d: null,
      });
    }

    for (let s = 0; s < maxSlots; s++) {
      if (!usedSlots.has(s)) {
        if (actors[s]?.rig?.root) actors[s].rig.root.visible = false;
        if (actors[s]) actors[s].active = false;
      }
    }

    if (solvedMeta.length === 0) return null;
    const avgConf = solvedMeta.reduce((acc, m) => acc + safeNum(m.conf, 0.98), 0) / solvedMeta.length;
    return { source: 'smpl', solvedMeta, actorSnapshots, avgConf };
  }


  const wlmList = rawFrame.worldLandmarks || [];
  const lmList = rawFrame.landmarks || [];
  if (wlmList.length === 0) return null;

  const alpha = snapInstant ? 1.0 : clamp(safeNum(opts.alpha, 0.8), 0.05, 1.0);
  const zScale = safeNum(opts.zScale, 0.92);
  const slotOf = Array.isArray(opts.slotOf) ? opts.slotOf : null;
  const actorTracks = Array.isArray(opts.actorTracks) ? opts.actorTracks : null;
  const useOneEuro = !snapInstant && opts.applyOneEuro !== false && oneEuroParams.sensitivity < 0.99;

  const solvedMeta = [];
  for (let s = 0; s < maxSlots; s++) {
    const det = slotOf
      ? slotOf[s]
      : (s < Math.min(wlmList.length, maxAllowed)
        ? {
            wlm: wlmList[s],
            lm2d: lmList[s] || null,
            footLock: (rawFrame.footLock || [])[s] || null,
            rigSignals: (rawFrame.rigSignals || [])[s] || null,
          }
        : null);

    if (det && det.wlm) {
      const actor = attachRigHierarchy19(actors[s], THREE);
      const effFootLock = isCut ? null : (footLockIk ? (det.footLock || null) : null);
      const allowKalidokitLimbs = Boolean(opts.allowKalidokitLimbs || globalThis.USE_KALIDOKIT_LIMBS);
      const useKalido = Boolean(
        allowKalidokitLimbs &&
        (globalThis.USE_KALIDOKIT ||
          (typeof document !== 'undefined' && document.getElementById('chkKalidokit')?.checked))
      );
      const extremityRollBlend = clamp(
        safeNum(opts.extremityRollBlend, actor.isVrmAsset ? 1 : 0),
        0,
        1
      );
      const poseOpts = {
        alpha: useOneEuro ? 1.0 : alpha,
        snapInstant: useOneEuro ? true : snapInstant,
        isCut,
        zScale,
        footLock: effFootLock,
        extremityRollBlend,
        rigSignals: det.rigSignals || null,
        shotType: opts.upperBodyOnly ? 'UPPER_BODY' : (rawFrame.shotType || classifyFrameFraming(det.lm2d)),
        limbOverrides: rawFrame.limbOverrides || opts.limbOverrides || null,
        upperBodyOnly: Boolean(opts.upperBodyOnly),
        trackInFrameArms: Boolean(opts.trackInFrameArms),
        wristRollBlend: Number.isFinite(opts.wristRollBlend) ? clamp(opts.wristRollBlend, 0, 1) : undefined,
        otherActors: solvedMeta.map((o) => ({ rootPos: actors[o.slot]?.pose?.rootPos, Q: actors[o.slot]?.quats, rigConfig: RIG_CONFIG })),
      };
      const useOpenRig = Boolean(opts.useOpenRigIk || globalThis.USE_OPENRIG_IK || (typeof document !== 'undefined' && document.getElementById('chkOpenRigIk')?.checked));
      const m = (!opts.upperBodyOnly && _kalidoSolver && useKalido && _kalidoSolver(actor, det.wlm, det.lm2d, poseOpts))
        || (!opts.upperBodyOnly && _openRigSolver && useOpenRig && _openRigSolver(actor, det.wlm, det.lm2d, poseOpts))
        || solveSingleActorPose(actor, det.wlm, det.lm2d, poseOpts);

      const bank = ensureOneEuroBank(actor, oneEuroParams, isCut);
      for (const k of JOINT_KEYS) {
        const gated = bank.angularVelocity[k].filter(actor.quats[k], tSec, dt);
        const limited = clampJointQuaternion(gated, k, opts.applyLimits !== false);
        const qOut = sanitizeQuat(useOneEuro
          ? bank.quats[k].filter(limited, tSec, dt)
          : limited);
        actor.quats[k].copy(qOut);
        actor.pose[k] = quatToEulerArr(qOut, THREE);
        if (actor.rig?.[k]) actor.rig[k].quaternion.copy(qOut);
        m.quatsCopy[k] = qOut.clone();
      }
      if (useOneEuro) {
        const rFilt = bank.root.filter(actor.pose.rootPos, tSec, dt);
        actor.pose.rootPos = roundArr(rFilt, 4, [0, 0, 0]);
        if (actor.rig?.root) {
          const baseRootY = safeNum(actor.baseRootY, RIG_CONFIG.boneLengths.baseRootY);
          actor.rig.root.position.set(
            actor.pose.rootPos[0],
            baseRootY + actor.pose.rootPos[1],
            actor.pose.rootPos[2]
          );
        }
        const clav = computeScapulaFollow(actor.rig);
        actor.clavLocL = clav.clavLocL;
        actor.clavLocR = clav.clavLocR;
        m.clavLocL = clav.clavLocL;
        m.clavLocR = clav.clavLocR;
      }
      if (isCut && !useOneEuro) resetActorOneEuro(actor);

      m.footLock = effFootLock;
      m.source = 'keypoints3d';
      const contract = normalizeActorFrameContract(rawFrame, s, actor, det, poseOpts);
      solvedMeta.push({ slot: s, ...m, contract, idAmbiguous: contract.idAmbiguous });
    } else if (actorTracks?.[s]?.used && actorTracks[s].misses > 0 && actorTracks[s].misses <= 5 && actors[s]?.active) {
      if (actors[s].rig?.root) actors[s].rig.root.visible = true;
    } else if (actors[s]) {
      if (actors[s].rig?.root) actors[s].rig.root.visible = false;
      actors[s].active = false;
    }
  }

  if (solvedMeta.length === 0) return null;
  const avgConf = solvedMeta.reduce((acc, m) => acc + safeNum(m.conf, 0.5), 0) / solvedMeta.length;
  const actorSnapshots = solvedMeta.map((m) => ({
    id: m.slot,
    source: 'keypoints3d',
    poseSource: 'keypoints3d',
    pose: JSON.parse(JSON.stringify(actors[m.slot].pose)),
    quats: m.quatsCopy,
    clavLocL: [...(m.clavLocL || actors[m.slot].clavLocL || [0, 0, 0])],
    clavLocR: [...(m.clavLocR || actors[m.slot].clavLocR || [0, 0, 0])],
    footLock: m.footLock || null,
    lm2d: m.lm2d || null,
  }));

  return { source: 'keypoints3d', solvedMeta, actorSnapshots, avgConf };
}


export async function importSmplFile(file, filterOpts = {}) {
  if (!file) return { ok: false, error: 'Chưa chọn file SMPL.' };
  const oe = filterOpts.oneEuro || getOneEuroParams(filterOpts.oneEuroSensitivity ?? 0.5);
  const qs = new URLSearchParams({
    filename: file.name || 'motion.npz',
    one_euro_min_cutoff: String(safeNum(filterOpts.one_euro_min_cutoff ?? oe.minCutoff, 1.5)),
    one_euro_beta: String(safeNum(filterOpts.one_euro_beta ?? oe.beta, 0.85)),
    foot_lock_ik: String(filterOpts.foot_lock_ik !== false),
  });
  if (filterOpts.fps) qs.set('fps', String(filterOpts.fps));

  const res = await fetch(`/api/import_smpl?${qs}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: file,
  });
  const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok && data.ok !== false) {
    return { ok: false, error: data.error || `HTTP ${res.status}` };
  }
  return data;
}


export function buildMocapV2Payload(capturedFrames = [], opts = {}) {
  const step = opts.snappy ? 2 : 1;
  const packActor = (aSnap, fallbackPose) => {
    const p = aSnap?.pose || fallbackPose || {};
    const qSrc = aSnap?.quats || {};
    const out = {
      id: aSnap?.id ?? 0,
      root: roundArr(p.rootPos, 4, [0, 0, 0]),
      clavLocL: roundArr(aSnap?.clavLocL, 4, [0, 0, 0]),
      clavLocR: roundArr(aSnap?.clavLocR, 4, [0, 0, 0]),
      q: {},
    };
    if (aSnap?.source || aSnap?.poseSource) out.source = aSnap.source || aSnap.poseSource;
    if (Array.isArray(aSnap?.foot_contact)) out.foot_contact = aSnap.foot_contact;

    for (const jKey of JOINT_KEYS) {
      const short = COMPACT_KEY_MAP[jKey];
      const eulerArr = Array.isArray(p[jKey]) ? p[jKey] : [0, 0, 0];
      out[short] = roundArr(eulerArr, 4, [0, 0, 0]);
      let q = qSrc[jKey];
      if (!q) {
        q = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(safeNum(eulerArr[0]), safeNum(eulerArr[1]), safeNum(eulerArr[2]), 'XYZ')
        );
      }
      const nq = sanitizeQuat(q);
      out.q[short] = [
        Number(nq.x.toFixed(5)),
        Number(nq.y.toFixed(5)),
        Number(nq.z.toFixed(5)),
        Number(nq.w.toFixed(5)),
      ];
    }
    return out;
  };

  return {
    schema_version: 'mocap_v2',
    scene: opts.scene || 'scene_01',
    solver: 'multi-actor-quaternion-v5',
    engine: opts.engine || undefined, // engine thực sự đã chạy (kể cả khi người dùng chọn chạy RTMW3D thay MediaPipe)
    maxActors: Math.max(1, Number(opts.maxActors) || 1),
    isShorts: Boolean(opts.isShorts),
    frames: capturedFrames
      .filter((_, idx) => idx % step === 0)
      .map((f, idx) => {
        const rawActors = Array.isArray(f.actors) && f.actors.length
          ? f.actors
          : [{ id: 0, pose: f.pose }];
        const packedActors = rawActors.map((a) => packActor(a, f.pose));
        const primary = packedActors[0];
        return {
          frame: idx * step + 1,
          t: Number(safeNum(f.t, 0).toFixed(4)),
          cut: f.cut ? true : undefined,
          root: primary.root,
          lt: primary.lt,
          mt: primary.mt,
          ut: primary.ut,
          nk: primary.nk,
          hd: primary.hd,
          lc: primary.lc,
          lua: primary.lua,
          lla: primary.lla,
          lh: primary.lh,
          rc: primary.rc,
          rua: primary.rua,
          rla: primary.rla,
          rh: primary.rh,
          lul: primary.lul,
          lll: primary.lll,
          lf: primary.lf,
          rul: primary.rul,
          rll: primary.rll,
          rf: primary.rf,
          q: primary.q,
          actors: packedActors,
          cam: f.cam,
        };
      }),
  };
}


export function unpackMocapPayload(data, ThreeNs = THREE) {
  if (!data || !Array.isArray(data.frames) || data.frames.length === 0) {
    return { scene: 'scene_01', maxActors: 1, capturedFrames: [], rtmPlaybackSeq: [] };
  }
  const T = ThreeNs;

  const unpackActor = (a) => {
    const pose = { rootPos: roundArr(a?.root || a?.rootPos, 4, [0, 0, 0]) };
    const quats = {};
    const qDict = a?.q && typeof a.q === 'object' ? a.q : null;

    for (const jKey of JOINT_KEYS) {
      const short = COMPACT_KEY_MAP[jKey];
      let q = null;
      if (qDict && Array.isArray(qDict[short]) && qDict[short].length === 4) {
        q = sanitizeQuat(qDict[short]);
        pose[jKey] = Array.isArray(a?.[short])
          ? roundArr(a[short], 4, [0, 0, 0])
          : quatToEulerArr(q, T);
      } else if (Array.isArray(a?.[short]) && a[short].length >= 3) {
        const arr = roundArr(a[short], 4, [0, 0, 0]);
        pose[jKey] = arr;
        q = sanitizeQuat(new T.Quaternion().setFromEuler(new T.Euler(arr[0], arr[1], arr[2], 'XYZ')));
      } else {
        pose[jKey] = [0, 0, 0];
        q = new T.Quaternion();
      }
      quats[jKey] = q;
    }

    return {
      id: a?.id ?? 0,
      source: a?.source || 'keypoints3d',
      poseSource: a?.source || 'keypoints3d',
      pose,
      quats,
      clavLocL: roundArr(a?.clavLocL, 4, [0, 0, 0]),
      clavLocR: roundArr(a?.clavLocR, 4, [0, 0, 0]),
      footLock: extractFootContactLock(a?.foot_contact, true),
    };
  };

  const capturedFrames = [];
  const rtmPlaybackSeq = [];
  for (const fr of data.frames) {
    const rawActors = Array.isArray(fr.actors) && fr.actors.length ? fr.actors : [{ id: 0, ...fr }];
    const actorSnaps = rawActors.map(unpackActor);
    const tVal = safeNum(fr.t, 0);
    const cutVal = Boolean(fr.cut);
    capturedFrames.push({
      t: tVal,
      cut: cutVal,
      pose: JSON.parse(JSON.stringify(actorSnaps[0].pose)),
      actors: actorSnaps,
      cam: fr.cam,
    });
    rtmPlaybackSeq.push({
      t: tVal,
      cut: cutVal,
      actors: actorSnaps,
      cam: fr.cam,
    });
  }

  return {
    scene: data.scene || 'scene_01',
    maxActors: Math.max(1, Number(data.maxActors) || 1),
    capturedFrames,
    rtmPlaybackSeq,
  };
}

export function exportBlenderScript(payload, config = {}) {
  return generateBlenderPythonScriptFromPayload(payload, config);
}

export function exportRobloxLua(payload, sceneName = 'scene_01') {
  return generateRobloxLuaScriptFromPayload(payload, sceneName);
}

export function formatSmplHealthStatus(smplCap) {
  if (!smplCap || typeof smplCap !== 'object') {
    return { text: 'SMPL Import (.npz/.json) sẵn sàng', title: 'Nhập trực tiếp file SMPL (.npz/.json)' };
  }
  if (smplCap.available && smplCap.cuda) {
    return {
      text: `SMPL CUDA sẵn sàng (${smplCap.engine || 'GVHMR/WHAM'})`,
      title: smplCap.message || 'Cinema SMPL CUDA sẵn sàng',
    };
  }
  return {
    text: 'SMPL Import (.npz/.json) sẵn sàng · chưa có CUDA SMPL',
    title: smplCap.message || 'Có thể nhập file SMPL (.npz/.json); quét video tự dùng Local RTMW3D.',
  };
}
