import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import * as THREE from '../vendor/three/build/three.module.js';
import rigConfig from '../rig_config.json' with { type: 'json' };
import {
  JOINT_KEYS,
  UP_VEC,
  DOWN_VEC,
  createSkeletonHierarchy,
  swingTwistDecompose,
  solveSingleActorPose,
  solveSingleActorFromSmpl,
} from '../frontend/solvers/rig_solver.js';
import { solveSingleActorKalidokit, kalidoEulerToR15Quat } from '../frontend/solvers/kalidokit_r15.js';
import { humanizeActorArms } from '../frontend/solvers/arm_humanize.js';
import { QuaternionOneEuroFilter } from '../frontend/solvers/motion_filters.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(__dirname, '..');
const RAD2DEG = 180 / Math.PI;
const LIMB_JOINTS = [
  'leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm',
  'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg',
];

function loadKalidokit() {
  const src = fs.readFileSync(path.join(REPO, 'vendor/kalidokit/kalidokit.umd.js'), 'utf8');
  const sb = { window: {}, self: {}, globalThis: {} };
  sb.window = sb; sb.self = sb; sb.globalThis = sb;
  vm.runInNewContext(src, sb);
  return sb.Kalidokit;
}

export function getTwistDeg(q, jointKey) {
  const ax = rigConfig.anatomicalLimits[jointKey]?.axis || [0, -1, 0];
  return swingTwistDecompose(q, ax).twistAngle * RAD2DEG;
}

export function angleDiffDeg(a, b) {
  let d = b - a;
  while (d > 180) d -= 360;
  while (d < -180) d += 360;
  return d;
}

export function makeBaseLandmarks(overrides = {}, zScale = 0.92, visMap = {}) {
  const pts = {
    0: [0, 0.72, 0.08], 2: [0.03, 0.75, 0.06], 5: [-0.03, 0.75, 0.06],
    7: [0.07, 0.74, 0.0], 8: [-0.07, 0.74, 0.0],
    11: [0.20, 0.50, 0.0], 12: [-0.20, 0.50, 0.0],
    13: [0.20, 0.22, 0.0], 14: [-0.20, 0.22, 0.0],
    15: [0.20, -0.06, 0.0], 16: [-0.20, -0.06, 0.0],
    23: [0.12, 0.0, 0.0], 24: [-0.12, 0.0, 0.0],
    25: [0.12, -0.40, 0.0], 26: [-0.12, -0.40, 0.0],
    27: [0.12, -0.82, 0.0], 28: [-0.12, -0.82, 0.0],
    29: [0.12, -0.86, -0.04], 30: [-0.12, -0.86, -0.04],
    31: [0.12, -0.86, 0.12], 32: [-0.12, -0.86, 0.12],
    ...overrides,
  };
  const wlm = Array.from({ length: 33 }, (_, i) => {
    const p = pts[i] || [0, 0, 0];
    const v = visMap[i] ?? (pts[i] ? 0.98 : 0.0);
    return { x: p[0], y: -p[1], z: -p[2] / zScale, visibility: v };
  });
  const lm2d = Array.from({ length: 33 }, (_, i) => {
    const p = pts[i] || [0, 0, 0];
    const v = visMap[i] ?? (pts[i] ? 0.98 : 0.0);
    return { x: 0.5 + p[0] * 0.4, y: 0.5 - p[1] * 0.4, visibility: v };
  });
  return { wlm, lm2d, pts };
}

export function buildClip120Frames() {
  const frames = [];
  for (let f = 0; f < 120; f++) {
    const ov = {};
    if (f < 40) {
      const rad = ((f / 39) * 185 * Math.PI) / 180;
      const lSh = [0.20, 0.50, 0.0];
      const uLen = 0.28, lLen = 0.28;
      const uDir = [0.02 * Math.sin(rad), -Math.cos(rad), Math.sin(rad)];
      const el = [lSh[0] + uDir[0] * uLen, lSh[1] + uDir[1] * uLen, lSh[2] + uDir[2] * uLen];
      const bend = (35 * Math.PI) / 180;
      const fDir = [-0.15, -Math.cos(rad + bend), Math.sin(rad + bend)];
      const fn = Math.hypot(...fDir);
      ov[13] = el;
      ov[15] = [el[0] + (fDir[0] / fn) * lLen, el[1] + (fDir[1] / fn) * lLen, el[2] + (fDir[2] / fn) * lLen];
    } else if (f < 80) {
      const t = (f - 40) / 39;
      const az = -0.2 + t * 1.65;
      const lSh = [0.20, 0.50, 0.0];
      const uLen = 0.28, lLen = 0.28;
      const el = [lSh[0] + Math.cos(az) * uLen * 0.85, lSh[1] - 0.14, lSh[2] + Math.sin(az) * uLen * 0.85];
      ov[13] = el;
      ov[15] = [
        el[0] - Math.sin(az) * lLen * 0.9 - 0.10 * t,
        el[1] + 0.08 * Math.sin(t * Math.PI),
        el[2] + Math.cos(az) * lLen * 0.45 + 0.08,
      ];
    } else {
      const t = (f - 80) / 39;
      const rad = (t * 185 * Math.PI) / 180;
      const rSh = [-0.20, 0.50, 0.0];
      const uLen = 0.28, lLen = 0.28;
      const uDir = [-Math.sin(rad), -Math.cos(rad), 0.03];
      const el = [rSh[0] + uDir[0] * uLen, rSh[1] + uDir[1] * uLen, rSh[2] + uDir[2] * uLen];
      const fDir = [-Math.sin(rad) * 0.5 + 0.25, -Math.cos(rad) * 0.5, 0.82];
      const fn = Math.hypot(...fDir);
      ov[14] = el;
      ov[16] = [el[0] + (fDir[0] / fn) * lLen, el[1] + (fDir[1] / fn) * lLen, el[2] + (fDir[2] / fn) * lLen];
      const closeX = 0.12 - 0.08 * Math.sin(t * Math.PI);
      ov[25] = [closeX, -0.38, 0.12 * Math.sin(t * Math.PI)];
      ov[27] = [closeX, -0.78, -0.08 * Math.sin(t * Math.PI)];
      ov[26] = [-closeX, -0.38, 0.05];
      ov[28] = [-closeX, -0.78, -0.03];
    }
    frames.push(makeBaseLandmarks(ov));
  }
  return frames;
}

export function buildStaticPoses() {
  return {
    Rest_A_Pose: makeBaseLandmarks({}),
    T_Pose_Horiz: makeBaseLandmarks({ 13: [0.48, 0.50, 0], 15: [0.76, 0.50, 0], 14: [-0.48, 0.50, 0], 16: [-0.76, 0.50, 0] }),
    Arms_Forward_90: makeBaseLandmarks({ 13: [0.20, 0.50, 0.28], 15: [0.20, 0.50, 0.56], 14: [-0.20, 0.50, 0.28], 16: [-0.20, 0.50, 0.56] }),
    Arms_Overhead_180: makeBaseLandmarks({ 13: [0.20, 0.78, 0], 15: [0.20, 1.06, 0], 14: [-0.20, 0.78, 0], 16: [-0.20, 1.06, 0] }),
    Elbow_Bend_Forward_90: makeBaseLandmarks({ 13: [0.20, 0.22, 0], 15: [0.20, 0.22, 0.28], 14: [-0.20, 0.22, 0], 16: [-0.20, 0.22, 0.28] }),
    Elbow_Bend_Inward_CrossChest: makeBaseLandmarks({ 13: [0.24, 0.24, 0.05], 15: [-0.04, 0.26, 0.14], 14: [-0.24, 0.24, 0.05], 16: [0.04, 0.26, 0.14] }),
    T_Pose_Elbow_Up_90: makeBaseLandmarks({ 13: [0.48, 0.50, 0], 15: [0.48, 0.78, 0], 14: [-0.48, 0.50, 0], 16: [-0.48, 0.78, 0] }),
    Knee_Bend_90: makeBaseLandmarks({ 25: [0.12, -0.40, 0.15], 27: [0.12, -0.45, -0.25], 26: [-0.12, -0.40, 0.15], 28: [-0.12, -0.45, -0.25] }),
  };
}

export function makeSmplStatic(poseName) {
  const id = [0, 0, 0, 1];
  const aa = (ax, ay, az, deg) => {
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(ax, ay, az).normalize(), (deg * Math.PI) / 180);
    return [q.x, q.y, q.z, q.w];
  };
  const j = {
    pelvis: id, spine1: id, spine2: id, spine3: id, neck: id, head: id,
    left_collar: id, right_collar: id, left_shoulder: id, right_shoulder: id,
    left_elbow: id, right_elbow: id, left_wrist: id, right_wrist: id,
    left_hip: id, right_hip: id, left_knee: id, right_knee: id, left_ankle: id, right_ankle: id,
  };
  if (poseName === 'Rest_A_Pose') { j.left_shoulder = aa(0, 0, 1, -90); j.right_shoulder = aa(0, 0, 1, 90); }
  else if (poseName === 'Arms_Forward_90') { j.left_shoulder = aa(0, 1, 0, -90); j.right_shoulder = aa(0, 1, 0, 90); }
  else if (poseName === 'Arms_Overhead_180') { j.left_shoulder = aa(0, 0, 1, 90); j.right_shoulder = aa(0, 0, 1, -90); }
  else if (poseName === 'Elbow_Bend_Forward_90') {
    j.left_shoulder = aa(0, 0, 1, -90); j.left_elbow = aa(0, 1, 0, -90);
    j.right_shoulder = aa(0, 0, 1, 90); j.right_elbow = aa(0, 1, 0, 90);
  } else if (poseName === 'T_Pose_Elbow_Up_90') { j.left_elbow = aa(0, 0, 1, 90); j.right_elbow = aa(0, 0, 1, -90); }
  else if (poseName === 'Knee_Bend_90') { j.left_knee = aa(1, 0, 0, 90); j.right_knee = aa(1, 0, 0, 90); }
  return { joints: j, rootPos: [0, 0, 0] };
}

function freshActor() {
  return { id: 0, rig: createSkeletonHierarchy(THREE, 0), baseRootY: rigConfig.boneLengths.baseRootY, quats: {}, pose: { rootPos: [0, 0, 0] } };
}

export function runClipMetrics(frames, cfg = {}) {
  const actor = freshActor();
  const oe = {};
  for (const k of JOINT_KEYS) oe[k] = new QuaternionOneEuroFilter(1.2, 0.8, 1.0);
  const perFrame = [];
  const diagFrames = {};
  for (let f = 0; f < frames.length; f++) {
    const { wlm, lm2d } = frames[f];
    const res = solveSingleActorPose(actor, wlm, lm2d, {
      alpha: cfg.alpha ?? 0.65,
      snapInstant: Boolean(cfg.snapInstant),
      isCut: f === 0,
    });
    const quatsOut = {};
    for (const k of JOINT_KEYS) {
      let q = res.quatsCopy[k].clone();
      if (cfg.oneEuro) q = oe[k].filter(q, f / 30, 1 / 30);
      quatsOut[k] = q;
    }
    if (cfg.armHumanize) {
      const tmp = { ...actor, quats: quatsOut };
      humanizeActorArms(tmp, null, null, {});
    }
    const tw = {};
    for (const j of LIMB_JOINTS) tw[j] = getTwistDeg(quatsOut[j], j);
    perFrame.push(tw);
    if (f === 45 || f === 118 || f === 119) {
      const qTorsoW = quatsOut.lowerTorso.clone().multiply(quatsOut.midTorso).multiply(quatsOut.upperTorso).normalize();
      const side = f === 45 ? 'left' : 'right';
      const qUA = quatsOut[`${side}UpperArm`];
      const qLA = quatsOut[`${side}LowerArm`];
      const vL = DOWN_VEC.clone().applyQuaternion(qLA).normalize();
      const rawBend = Math.atan2(Math.hypot(vL.x, vL.z), Math.min(1, Math.max(-1, -vL.y))) * RAD2DEG;
      const phi = Math.atan2(vL.x, vL.z) * RAD2DEG;
      diagFrames[f] = {
        side,
        qTorsoW: qTorsoW.toArray().map((x) => Number(x.toFixed(3))),
        vU_local: DOWN_VEC.clone().applyQuaternion(qUA).toArray().map((x) => Number(x.toFixed(3))),
        vL_inUpper: vL.toArray().map((x) => Number(x.toFixed(3))),
        poleRef: (actor.lastPoles?.[f === 45 ? 'armL' : 'armR']?.toArray() || []).map((x) => Number(x.toFixed(3))),
        rawBendDeg: Number(rawBend.toFixed(2)),
        phiDeg: Number(phi.toFixed(2)),
        uaTwistDeg: Number(tw[`${side}UpperArm`].toFixed(2)),
        laTwistDeg: Number(tw[`${side}LowerArm`].toFixed(2)),
        limbAmbiguous: actor.limbAmbiguous?.[f === 45 ? 'leftArm' : 'rightArm'] ?? false,
        limbSide: actor.limbSideState?.[f === 45 ? 'leftArm' : 'rightArm'] ?? 'none',
      };
    }
  }
  const summary = {};
  for (const j of LIMB_JOINTS) {
    let maxAbs = 0, maxAbsF = 0, maxD = 0, maxDF = 0;
    for (let f = 0; f < perFrame.length; f++) {
      const a = Math.abs(perFrame[f][j]);
      if (a > maxAbs) { maxAbs = a; maxAbsF = f; }
      if (f > 0) {
        const d = Math.abs(angleDiffDeg(perFrame[f - 1][j], perFrame[f][j]));
        if (d > maxD) { maxD = d; maxDF = f; }
      }
    }
    summary[j] = {
      maxAbs: Number(maxAbs.toFixed(2)), maxAbsF,
      maxD: Number(maxD.toFixed(2)), maxDF,
    };
  }
  return { summary, diagFrames };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const frames = buildClip120Frames();
  const configs = [
    ['Default (alpha=0.65 + OE + Hum)', { alpha: 0.65, oneEuro: true, armHumanize: true }],
    ['Alpha=1.0 (snapInstant + OE + Hum)', { alpha: 1.0, snapInstant: true, oneEuro: true, armHumanize: true }],
    ['Alpha=1.0 (no OE, no Hum)', { alpha: 1.0, snapInstant: true, oneEuro: false, armHumanize: false }],
    ['Default (no arm_humanize)', { alpha: 0.65, oneEuro: true, armHumanize: false }],
    ['Default (no OneEuro)', { alpha: 0.65, oneEuro: false, armHumanize: true }],
  ];
  console.log('=== CLIP 120 FRAME TWIST BENCHMARK ===');
  for (const [name, cfg] of configs) {
    const r = runClipMetrics(frames, cfg);
    console.log(`\n[${name}]`);
    for (const j of LIMB_JOINTS) {
      const s = r.summary[j];
      console.log(`  ${j.padEnd(14)}: max|tw|=${String(s.maxAbs).padStart(6)}° (f${String(s.maxAbsF).padStart(3)}) | max|Δtw|=${String(s.maxD).padStart(6)}°/f (f${String(s.maxDF).padStart(3)})`);
    }
    console.log('  Frame diag (f45, f118, f119):', JSON.stringify(r.diagFrames));
  }

  console.log('\n=== STATIC POSES (RTMW3D/MP vs SMPL vs KALIDOKIT) ===');
  const Kalidokit = loadKalidokit();
  const statics = buildStaticPoses();
  for (const [pName, pData] of Object.entries(statics)) {
    const a1 = freshActor();
    solveSingleActorPose(a1, pData.wlm, pData.lm2d, { snapInstant: true, isCut: true });
    const a2 = freshActor();
    solveSingleActorFromSmpl(a2, makeSmplStatic(pName), { snapInstant: true, isCut: true });
    const a3 = freshActor();
    solveSingleActorKalidokit(a3, pData.wlm, pData.lm2d, { snapInstant: true, isCut: true, kalidokit: Kalidokit });
    const dirL_k = DOWN_VEC.clone().applyQuaternion(a3.quats.leftUpperArm).toArray().map((x) => Number(x.toFixed(2)));
    console.log(
      `${pName.padEnd(28)} | MP(LUA=${getTwistDeg(a1.quats.leftUpperArm, 'leftUpperArm').toFixed(1)}°, RUA=${getTwistDeg(a1.quats.rightUpperArm, 'rightUpperArm').toFixed(1)}°, LLA=${getTwistDeg(a1.quats.leftLowerArm, 'leftLowerArm').toFixed(1)}°) | ` +
      `SMPL(LUA=${getTwistDeg(a2.quats.leftUpperArm, 'leftUpperArm').toFixed(1)}°) | ` +
      `Kalido(LUA=${getTwistDeg(a3.quats.leftUpperArm, 'leftUpperArm').toFixed(1)}°, dirL=${JSON.stringify(dirL_k)})`
    );
  }
}
