import ast
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import server
from backend.vision import actor_tracker, bbox_filter, reid_matcher, shot_cut_detector


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase7And8QA(unittest.TestCase):
    def test_master_sprint_no_external_api_no_vision_qa_and_rsi_disabled(self):
        """Verify vision_qa.py & rsi_gate.py are removed, zero external LLM/CDN URLs remain, and RSI auto-learn is off."""
        self.assertFalse(
            (REPO_ROOT / "backend" / "vision" / "vision_qa.py").exists(),
            "backend/vision/vision_qa.py must be deleted",
        )
        self.assertFalse(
            (REPO_ROOT / "backend" / "motion" / "rsi_gate.py").exists(),
            "backend/motion/rsi_gate.py must be deleted",
        )

        forbidden_patterns = [
            re.compile(r"vision_qa"),
            re.compile(r"generativelanguage\.googleapis\.com", re.IGNORECASE),
            re.compile(r"api\.openai\.com", re.IGNORECASE),
            re.compile(r"api\.anthropic\.com", re.IGNORECASE),
            re.compile(r"cdn\.jsdelivr\.net", re.IGNORECASE),
            re.compile(r"storage\.googleapis\.com", re.IGNORECASE),
            re.compile(r"/api/gemini_vision_learn"),
            re.compile(r"GEMINI_API_KEY"),
        ]

        offenders = []
        for sub in ("backend", "frontend"):
            base = REPO_ROOT / sub
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in {"__pycache__", "vendor", "node_modules"}]
                for fname in filenames:
                    p = Path(dirpath) / fname
                    if p.suffix.lower() not in {".py", ".js", ".mjs", ".html"}:
                        continue
                    txt = p.read_text(encoding="utf-8")
                    rel = p.relative_to(REPO_ROOT).as_posix()
                    for pat in forbidden_patterns:
                        if pat.search(txt):
                            offenders.append(f"{rel} matched forbidden external/AI-QA pattern: {pat.pattern}")

        self.assertEqual(offenders, [], "Forbidden external API/CDN references found:\n" + "\n".join(offenders))

        # Verify module line-count guardrails for new/refactored vision & fusion modules
        line_caps = {
            "backend/server.py": 1694,
            "frontend/app.js": 3785,
            "frontend/solvers/rig_solver.js": 1455,
            "frontend/solvers/studio_bridge.js": 809,
            "frontend/solvers/multi_engine_fusion.js": 600,
            "backend/vision/bbox_filter.py": 299,
            "backend/vision/reid_matcher.py": 399,
            "backend/vision/shot_cut_detector.py": 299,
        }
        for rel, cap in line_caps.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Expected module {rel} to exist")
            n_lines = len(p.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(n_lines, cap, f"{rel} has {n_lines} lines > limit {cap}")

        # Verify server.analyze_media_bytes never writes rsi_memory.json even if use_rsi=True is passed
        kp2d = np.zeros((1, 133, 2), dtype=np.float32)
        kp3d = np.zeros((1, 133, 3), dtype=np.float32)
        scores = np.full((1, 133), 0.90, dtype=np.float32)
        for idx, (x, y) in {0: (320, 90), 5: (350, 140), 6: (290, 140), 11: (340, 240), 12: (300, 240), 13: (342, 310), 14: (298, 310)}.items():
            kp2d[0, idx] = [x, y]
        img = np.full((360, 640, 3), 50, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        with tempfile.TemporaryDirectory() as td:
            mem_file = Path(td) / "rsi_memory.json"
            orig_rtm = server.get_rtmw3d_models
            orig_mem = server.RSI_MEMORY_FILE
            try:
                server.get_rtmw3d_models = lambda: (
                    lambda _im: [[250.0, 60.0, 390.0, 340.0, 0.92]],
                    lambda _im, bboxes=None: (kp3d, scores, None, kp2d),
                )
                server.RSI_MEMORY_FILE = mem_file
                res = server.analyze_media_bytes("f.png", buf.tobytes(), max_actors=1, use_rsi=True, use_depth=False)
                self.assertTrue(res["ok"])
                self.assertIsNone(res["rsi"], "RSI auto-diagnosis must remain disabled (None)")
                self.assertFalse(mem_file.exists(), "RSI memory file must never be auto-written")
            finally:
                server.get_rtmw3d_models = orig_rtm
                server.RSI_MEMORY_FILE = orig_mem

    def test_multi_engine_fusion_offline_fallback_hard_cut_slerp_and_ambiguous_mp_lock(self):
        """Verify 3-Engine Auto Fusion offline fallback, 4-group scoring, Hard-Cut SLERP abort, and idAmbiguous MediaPipe lock."""
        node_script = """
import * as THREE from './vendor/three/build/three.module.js';
import {
  LOCKED_IDENTITY_JOINTS,
  fuseMultiEngineSequences,
  runTwoPassAutoFusion,
} from './frontend/solvers/multi_engine_fusion.js';
import { initOfflineMediaPipe } from './frontend/mediapipe_offline.js';
import { swapActorIdsInShot, toggleLimbOverrideInShot } from './frontend/confidence_overlay.js';

function qAxisDeg(ax, ay, az, deg) {
  const v = new THREE.Vector3(ax, ay, az).normalize();
  const q = new THREE.Quaternion().setFromAxisAngle(v, (deg * Math.PI) / 180);
  return [q.x, q.y, q.z, q.w];
}

function quatAngleDeg(a, b) {
  const qa = a.isQuaternion ? a : new THREE.Quaternion(...a);
  const qb = b.isQuaternion ? b : new THREE.Quaternion(...b);
  const dot = Math.min(1, Math.max(0, Math.abs(qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w)));
  return (2 * Math.acos(dot) * 180) / Math.PI;
}

function mkActor(id, armDeg, conf, extra = {}) {
  return {
    id,
    quats: {
      lowerTorso: [0, 0, 0, 1],
      midTorso: [0, 0, 0, 1],
      upperTorso: [0, 0, 0, 1],
      neck: [0, 0, 0, 1],
      head: [0, 0, 0, 1],
      leftUpperArm: qAxisDeg(1, 0, 0, armDeg),
      leftLowerArm: qAxisDeg(1, 0, 0, armDeg * 0.5),
      rightUpperArm: qAxisDeg(1, 0, 0, -15),
      rightLowerArm: [0, 0, 0, 1],
      leftUpperLeg: [0, 0, 0, 1],
      leftLowerLeg: [0, 0, 0, 1],
      rightUpperLeg: [0, 0, 0, 1],
      rightLowerLeg: [0, 0, 0, 1],
      // Deliberately pass non-identity distal/clavicle to verify canonicalizer locks them to (0,0,0,1)
      leftHand: qAxisDeg(0, 1, 0, 40),
      rightHand: qAxisDeg(0, 1, 0, -40),
      leftFoot: qAxisDeg(1, 0, 0, 25),
      rightFoot: qAxisDeg(1, 0, 0, 25),
      leftClavicle: qAxisDeg(0, 0, 1, 20),
      rightClavicle: qAxisDeg(0, 0, 1, -20),
    },
    rootPos: [0, extra.rawRootY ?? 0, 0],
    rawRootY: extra.rawRootY ?? 0,
    idAmbiguous: Boolean(extra.idAmbiguous),
    groupObs: {
      torso: { conf, inFrameRatio: 1.0 },
      leftArm: { conf: extra.leftArmConf ?? conf, inFrameRatio: extra.leftArmInFrame ?? 1.0 },
      rightArm: { conf, inFrameRatio: 1.0 },
      legs: { conf, inFrameRatio: 1.0 },
    },
  };
}

// 1) Offline MediaPipe fallback when no local /vendor/mediapipe files exist
const mpProbe = await initOfflineMediaPipe(2, { mediapipe_local: { available: false } });

// 2) 2-Pass Auto Fusion fallback when Pass 2 throws / unavailable and no SMPL -> clean 1-engine output
const p1Only = await runTwoPassAutoFusion({
  runPass1Rtmw3d: async () => [
    { t: 0.0, cut: true, shotId: 0, actors: [mkActor(0, -30, 0.90)] },
    { t: 0.08, cut: false, shotId: 0, actors: [mkActor(0, -32, 0.90)] },
  ],
  runPass2MediaPipe: async () => { throw new Error('offline_wasm_missing'); },
  smplFrames: null,
});

// 3) 3-Engine Fusion: Shot 0 has 2 segments (frames 0..3 and frames 4..7), then HARD CUT at frame 8 (Shot 1: frames 8..11)
// - Segment 0 (f0..3): RTMW3D wins leftArm (conf 0.95, angle -20 deg); MediaPipe has >35 deg/frame jerk spikes; SMPL conf 0.60
// - Segment 1 (f4..7, SAME shotId=0): SMPL wins leftArm (conf 0.96, angle -80 deg) -> MUST SLERP smoothly across 4 frames!
// - Segment 2 (f8..11, HARD CUT cut=true, shotId=1, idAmbiguous=true):
//   MediaPipe claims conf=0.99 at +75 deg, RTMW3D has conf=0.82 at +20 deg, SMPL absent/low.
//   Because cut=true AND idAmbiguous=true:
//   (a) SLERP MUST break immediately at frame 8 (exact +20 deg, zero blend from pre-cut -80 deg)!
//   (b) MediaPipe MUST be locked out despite conf=0.99!
const rtmSeq = [];
const mpSeq = [];
const smplSeq = [];

for (let i = 0; i < 12; i++) {
  const t = Number((i * 0.08).toFixed(3));
  const isCut = i === 0 || i === 8;
  const shotId = i < 8 ? 0 : 1;
  const ambig = i >= 8;

  if (i < 4) {
    rtmSeq.push({ t, cut: isCut, shotId, idAmbiguous: false, actors: [mkActor(0, -20, 0.92, { leftArmConf: 0.96, rawRootY: -0.45 })] });
    // MediaPipe has 60 deg/frame jerk (>35 deg/frame penalty!)
    mpSeq.push({ t, cut: isCut, shotId, idAmbiguous: false, actors: [mkActor(0, (i % 2 === 0) ? -10 : -75, 0.94)] });
    smplSeq.push({ t, cut: isCut, shotId, idAmbiguous: false, actors: [mkActor(0, -80, 0.55, { leftArmConf: 0.50 })] });
  } else if (i < 8) {
    rtmSeq.push({ t, cut: false, shotId: 0, idAmbiguous: false, actors: [mkActor(0, -20, 0.55, { leftArmConf: 0.45 })] });
    mpSeq.push({ t, cut: false, shotId: 0, idAmbiguous: false, actors: [mkActor(0, -20, 0.52, { leftArmConf: 0.48 })] });
    smplSeq.push({ t, cut: false, shotId: 0, idAmbiguous: false, actors: [mkActor(0, -80, 0.95, { leftArmConf: 0.97 })] });
  } else {
    rtmSeq.push({ t, cut: isCut, shotId: 1, idAmbiguous: ambig, actors: [mkActor(0, 25, 0.84, { leftArmConf: 0.85, idAmbiguous: true })] });
    mpSeq.push({ t, cut: isCut, shotId: 1, idAmbiguous: ambig, actors: [mkActor(0, 85, 0.99, { leftArmConf: 0.99, idAmbiguous: true })] });
    smplSeq.push({ t, cut: isCut, shotId: 1, idAmbiguous: ambig, actors: [mkActor(0, 25, 0.40, { leftArmConf: 0.35, idAmbiguous: true })] });
  }
}

const fused3 = fuseMultiEngineSequences(
  { rtmw3dFrames: rtmSeq, mediapipeFrames: mpSeq, smplFrames: smplSeq },
  { windowSize: 4, slerpFrames: 4 }
);

const qTargetSeg0 = qAxisDeg(1, 0, 0, -20);
const qTargetSeg1 = qAxisDeg(1, 0, 0, -80);
const qTargetCut8 = qAxisDeg(1, 0, 0, 25);

const f3 = fused3.frames[3].actors[0];
const f4 = fused3.frames[4].actors[0]; // First frame of in-shot engine switch (RTMW3D -> SMPL): must be SLERPed intermediate!
const f8 = fused3.frames[8].actors[0]; // Hard Cut + idAmbiguous: must snap instantly to RTMW3D (+25 deg) and lock MediaPipe!

let maxLockedDev = 0;
let minClampedRootY = Infinity;
for (const fr of fused3.frames) {
  const a = fr.actors[0];
  minClampedRootY = Math.min(minClampedRootY, a.pose.rootPos[1]);
  for (const lk of LOCKED_IDENTITY_JOINTS) {
    const q = a.quats[lk];
    maxLockedDev = Math.max(maxLockedDev, Math.hypot(q.x, q.y, q.z, q.w - 1));
  }
}

// 4) Human manual override helpers: swapActorIdsInShot stops at hard cut
const editableSeq = [
  { t: 0.0, cut: true, shotId: 0, actors: [{ id: 0, pose: { tag: 'A' } }, { id: 1, pose: { tag: 'B' } }] },
  { t: 0.1, cut: false, shotId: 0, actors: [{ id: 0, pose: { tag: 'A2' } }, { id: 1, pose: { tag: 'B2' } }] },
  { t: 0.2, cut: true, shotId: 1, actors: [{ id: 0, pose: { tag: 'A_shot1' } }, { id: 1, pose: { tag: 'B_shot1' } }] },
];
const swapRes = swapActorIdsInShot(editableSeq, [], 0, 0, 1);
const limbRes = toggleLimbOverrideInShot(editableSeq, 0, 'rightLowerArm');

console.log(JSON.stringify({
  mpOfflineAvailable: mpProbe.available,
  p1FallbackEngines: p1Only.activeEngines,
  p1FallbackLen: p1Only.frames.length,
  active3Engines: fused3.activeEngines,
  compactKeyCount: fused3.compactKeyCount,
  seg0Winner: f3.groupEngines.leftArm,
  seg1Winner: f4.groupEngines.leftArm,
  f4SlerpActive: f4.slerpTransition,
  f4DistFromPrev: quatAngleDeg(f4.quats.leftUpperArm, qTargetSeg0),
  f4DistFromNext: quatAngleDeg(f4.quats.leftUpperArm, qTargetSeg1),
  cut8SlerpActive: f8.slerpTransition,
  cut8MpLocked: f8.mpLocked,
  cut8LeftArmWinner: f8.groupEngines.leftArm,
  cut8ErrFromRtmDeg: quatAngleDeg(f8.quats.leftUpperArm, qTargetCut8),
  maxLockedDev,
  minClampedRootY,
  swappedFrames: swapRes.swappedFrames,
  shot0Actor0AfterSwap: editableSeq[1].actors[0].pose.tag,
  shot1Actor0Untouched: editableSeq[2].actors[0].pose.tag,
  limbOverrideKey: limbRes.limbKey,
}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout.strip())
        self.assertFalse(out["mpOfflineAvailable"])
        self.assertEqual(out["p1FallbackEngines"], ["rtmw3d"])
        self.assertEqual(out["p1FallbackLen"], 2)
        self.assertEqual(set(out["active3Engines"]), {"rtmw3d", "mediapipe", "smpl"})
        self.assertEqual(out["compactKeyCount"], 19)

        # Jerk penalty rejected MediaPipe in Segment 0 -> RTMW3D won; Segment 1 -> SMPL won with in-shot SLERP
        self.assertEqual(out["seg0Winner"], "rtmw3d")
        self.assertEqual(out["seg1Winner"], "smpl")
        self.assertTrue(out["f4SlerpActive"], "In-shot engine switch must activate 4-5 frame SLERP")
        self.assertGreater(out["f4DistFromPrev"], 5.0)
        self.assertGreater(out["f4DistFromNext"], 5.0)

        # Hard cut at Frame 8 + idAmbiguous=true -> SLERP aborted immediately & MediaPipe locked out
        self.assertFalse(out["cut8SlerpActive"], "SLERP MUST immediately abort on Hard Cut")
        self.assertTrue(out["cut8MpLocked"], "MediaPipe MUST be locked when idAmbiguous=true")
        self.assertNotEqual(out["cut8LeftArmWinner"], "mediapipe")
        self.assertEqual(out["cut8LeftArmWinner"], "rtmw3d")
        self.assertLess(out["cut8ErrFromRtmDeg"], 1e-3, "Hard cut frame must snap 100% to post-cut winner without pre-cut bleed")

        # 6 distal/clavicle joints strictly identity & floor clamp rescued negative rawRootY (-0.45)
        self.assertLess(out["maxLockedDev"], 1e-6)
        self.assertGreater(out["minClampedRootY"], -0.15)

        # Manual human overrides stay bounded within current shot
        self.assertEqual(out["swappedFrames"], 2)
        self.assertEqual(out["shot0Actor0AfterSwap"], "B2")
        self.assertEqual(out["shot1Actor0Untouched"], "A_shot1")
        self.assertEqual(out["limbOverrideKey"], "rightArm")

    def test_depth_lazy_load_reid_crossing_and_bbox_filter_modules(self):
        """Verify get_depth_engine() lazy-loads on #chkDepth, bbox_filter keeps distant/leg shots, and Re-ID holds IDs."""
        # 1) BBox filter module directly keeps distant actor & leg-only keypoints
        kept = bbox_filter.filter_valid_bboxes([[600.0, 340.0, 668.0, 398.0, 0.88]], 1280, 720, max_actors=2)
        self.assertEqual(len(kept), 1)
        leg_scores = np.array([0.01] * 11 + [0.92, 0.91, 0.89, 0.90, 0.88, 0.87], dtype=np.float32)
        ok_legs, _ = bbox_filter.is_valid_person_keypoints(leg_scores)
        self.assertTrue(ok_legs)

        # 2) ShotCutDetector ignores transient flash
        scd = shot_cut_detector.ShotCutDetector()
        base = np.full((180, 320, 3), (40, 80, 50), dtype=np.uint8)
        cv2.rectangle(base, (120, 40), (200, 165), (30, 40, 210), -1)
        self.assertTrue(scd.update(base).is_cut)
        flash = np.full((180, 320, 3), 252, dtype=np.uint8)
        self.assertFalse(scd.update(flash).is_cut)
        self.assertFalse(scd.update(base).is_cut)

        # 3) Re-ID keeps distinct shirt colors across crossing trajectories
        tracker = actor_tracker.MultiActorTracker(max_actors=2)
        w, h = 640, 360
        blue_shirt, black_pants = (230, 60, 20), (25, 25, 25)
        orange_shirt, white_pants = (15, 145, 245), (225, 225, 225)

        def paint(img, box, top_c, bot_c):
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            ym = (y1 + y2) // 2
            img[y1:ym, x1:x2] = top_c
            img[ym:y2, x1:x2] = bot_c

        xs_blue = [140, 220, 300, 230, 160]
        xs_orng = [500, 420, None, 410, 490]
        blue_id = orng_id = None
        last_tr = []
        for fi, (xb, xo) in enumerate(zip(xs_blue, xs_orng)):
            frame = np.full((h, w, 3), 95, dtype=np.uint8)
            b_box = [xb - 35.0, 80.0, xb + 35.0, 280.0, 0.92]
            paint(frame, b_box, blue_shirt, black_pants)
            dets = [b_box]
            if xo is not None:
                o_box = [xo - 35.0, 80.0, xo + 35.0, 280.0, 0.92]
                paint(frame, o_box, orange_shirt, white_pants)
                dets = [o_box, b_box]
            last_tr = tracker.update(dets, w, h, bgr_img=frame)
            if fi == 0:
                by_x = sorted(last_tr, key=lambda t: t.bbox[0])
                blue_id, orng_id = by_x[0].actor_id, by_x[1].actor_id
        centers = {t.actor_id: 0.5 * (t.bbox[0] + t.bbox[2]) for t in last_tr}
        self.assertLess(abs(centers[blue_id] - 160.0), 20.0)
        self.assertLess(abs(centers[orng_id] - 490.0), 20.0)
        self.assertIsNotNone(reid_matcher.extract_appearance_feature(frame, [125, 80, 195, 280]))

    def test_phase7_validation_dataset_contract(self):
        ds_path = REPO_ROOT / "tests" / "validation_dataset_v1.json"
        self.assertTrue(ds_path.exists(), "validation_dataset_v1.json must exist")
        data = json.loads(ds_path.read_text(encoding="utf-8"))
        self.assertEqual(data["rig_target"], "MrXen0_R15RIG_v1.2")
        self.assertEqual(
            data["locked_distal_joints"],
            ["leftHand", "rightHand", "leftFoot", "rightFoot"],
        )
        self.assertEqual(len(data["clips"]), 1)
        frames = data["clips"][0]["labeled_frames"]
        self.assertEqual(len(frames), 5)
        labels = [f["pose_label"] for f in frames]
        self.assertIn("overhead_front", labels)
        self.assertIn("crossed_x_arms", labels)
        self.assertIn("deep_kneel_grounded", labels)

    def test_phase8_openrig_ik_export_blender_and_roblox_valid(self):
        node_script = """
import { solveSingleActorOpenRigIK } from './frontend/solvers/openrig_ik_solver.js';
import { COMPACT_KEY_MAP } from './frontend/solvers/rig_solver.js';
import {
  generateRobloxLuaScriptFromPayload,
  generateBlenderPythonScriptFromPayload,
} from './frontend/exporters/exporters.js';

function makeBasePose() {
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.99 }));
  const set = (i, x, y, z) => { lms[i] = { x, y, z, visibility: 0.99 }; };
  set(0, 0.50, 0.18, 0.00);
  set(11, 0.58, 0.30, 0.00); set(12, 0.42, 0.30, 0.00);
  set(13, 0.62, 0.44, 0.02); set(14, 0.38, 0.44, 0.02);
  set(15, 0.63, 0.58, 0.05); set(16, 0.37, 0.58, 0.05);
  set(23, 0.55, 0.56, 0.00); set(24, 0.45, 0.56, 0.00);
  set(25, 0.55, 0.74, 0.02); set(26, 0.45, 0.74, 0.02);
  set(27, 0.55, 0.92, 0.00); set(28, 0.45, 0.92, 0.00);
  return lms;
}

const f0 = makeBasePose();
f0[13] = { x: 0.59, y: 0.16, z: 0.01, visibility: 0.99 };
f0[15] = { x: 0.58, y: 0.04, z: 0.02, visibility: 0.99 };

const f1 = makeBasePose();
f1[13] = { x: 0.60, y: 0.43, z: -0.08, visibility: 0.99 };
f1[15] = { x: 0.44, y: 0.37, z: -0.14, visibility: 0.99 };
f1[14] = { x: 0.40, y: 0.43, z: -0.08, visibility: 0.99 };
f1[16] = { x: 0.56, y: 0.37, z: -0.14, visibility: 0.99 };

const f2 = makeBasePose();
f2[0].y = 0.40; f2[11].y = 0.52; f2[12].y = 0.52;
f2[23].y = 0.76; f2[24].y = 0.76;
f2[25] = { x: 0.55, y: 0.90, z: -0.12, visibility: 0.99 };
f2[26] = { x: 0.45, y: 0.90, z: -0.12, visibility: 0.99 };
f2[27] = { x: 0.55, y: 0.92, z: 0.12, visibility: 0.99 };
f2[28] = { x: 0.45, y: 0.92, z: 0.12, visibility: 0.99 };

const actorState = {};
let maxNormDev = 0;
let maxDistalDev = 0;
let minRootY = Infinity;
const distal = ['leftHand', 'rightHand', 'leftFoot', 'rightFoot'];

const frames = [f0, f1, f2].map((lms, idx) => {
  const res = solveSingleActorOpenRigIK(actorState, lms, lms, { dt: 1 / 30 });
  const qMap = res.quatsCopy;
  const rp = actorState.rootPos ? [actorState.rootPos.x, actorState.rootPos.y, actorState.rootPos.z] : [0, 1, 0];
  minRootY = Math.min(minRootY, rp[1]);
  const actorRec = { id: 0, rp, rq: [0, 0, 0, 1] };
  for (const [k, q] of Object.entries(qMap)) {
    const arr = Array.isArray(q) ? q : [q.x, q.y, q.z, q.w];
    const n = Math.hypot(arr[0], arr[1], arr[2], arr[3]);
    maxNormDev = Math.max(maxNormDev, Math.abs(n - 1));
    if (distal.includes(k)) {
      const d = Math.hypot(arr[0], arr[1], arr[2], arr[3] - 1);
      maxDistalDev = Math.max(maxDistalDev, d);
    }
    const shortKey = COMPACT_KEY_MAP[k];
    if (shortKey) actorRec[shortKey] = arr;
  }
  return { frame: idx + 1, t: idx / 30, actors: [actorRec] };
});

const payload = { scene: 'phase8_qa', maxActors: 1, fps: 30, frames };
const lua = generateRobloxLuaScriptFromPayload(payload, 'phase8_qa');
const py = generateBlenderPythonScriptFromPayload(payload, {});

console.log(JSON.stringify({
  maxNormDev,
  maxDistalDev,
  minRootY,
  luaLen: lua.length,
  luaHasNaN: /\\bNaN\\b|Infinity/.test(lua),
  luaHasKfs: lua.includes('KeyframeSequence') && lua.includes('CFrame.new'),
  pyLen: py.length,
  pyHasNaN: /\\bNaN\\b|Infinity/.test(py),
  pyCode: py,
}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout.strip())
        self.assertLess(out["maxNormDev"], 1e-5)
        self.assertLess(out["maxDistalDev"], 1e-6)
        self.assertGreaterEqual(out["minRootY"], 0.0)
        self.assertTrue(out["luaHasKfs"])
        self.assertFalse(out["luaHasNaN"])
        self.assertFalse(out["pyHasNaN"])
        self.assertGreater(out["luaLen"], 500)
        self.assertGreater(out["pyLen"], 500)
        ast.parse(out["pyCode"])


if __name__ == "__main__":
    unittest.main()
