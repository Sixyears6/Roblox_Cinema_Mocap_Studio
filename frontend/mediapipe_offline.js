/**
 * 100% Offline Local MediaPipe Pose Loader & Sequential Video Pass Runner.
 * Never calls external CDNs (jsdelivr / googleapis). Loads local WASM & .task files
 * from /vendor/mediapipe/ when installed, or falls back gracefully to Local RTMW3D.
 */

const LOCAL_MP_CANDIDATES = {
  modulePaths: [
    '/vendor/mediapipe/vision_bundle.mjs',
    '/vendor/mediapipe/tasks-vision.mjs',
  ],
  wasmDir: '/vendor/mediapipe/wasm',
  modelPaths: [
    '/vendor/mediapipe/pose_landmarker_heavy.task',
    '/vendor/mediapipe/pose_landmarker_full.task',
    '/vendor/mediapipe/pose_landmarker_lite.task',
  ],
};

let cachedHealthMp = null;

export async function probeLocalMediaPipeAssets(healthDoc = null) {
  if (globalThis.__LOCAL_MEDIAPIPE_OVERRIDE) {
    return globalThis.__LOCAL_MEDIAPIPE_OVERRIDE;
  }
  if (healthDoc && typeof healthDoc === 'object' && healthDoc.mediapipe_local) {
    cachedHealthMp = healthDoc.mediapipe_local;
    return cachedHealthMp;
  }
  if (cachedHealthMp) return cachedHealthMp;
  if (typeof fetch !== 'function') {
    return { available: false, reason: 'no_fetch_env' };
  }
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data?.mediapipe_local) {
      cachedHealthMp = data.mediapipe_local;
      return cachedHealthMp;
    }
  } catch {
    // Offline server unreachable in unit test context
  }
  return { available: false, reason: 'local_assets_missing' };
}

export async function initOfflineMediaPipe(maxPoses = 4, healthDoc = null) {
  if (globalThis.__LOCAL_MEDIAPIPE_OVERRIDE?.createLandmarker) {
    const lm = await globalThis.__LOCAL_MEDIAPIPE_OVERRIDE.createLandmarker(maxPoses);
    return { available: Boolean(lm), landmarker: lm || null, delegate: 'MOCK_LOCAL' };
  }

  const probe = await probeLocalMediaPipeAssets(healthDoc);
  if (!probe?.available) {
    return {
      available: false,
      landmarker: null,
      delegate: null,
      reason: probe?.reason || 'local_mediapipe_not_installed',
    };
  }

  const modulePath = probe.module_url || LOCAL_MP_CANDIDATES.modulePaths[0];
  const wasmDir = probe.wasm_url || LOCAL_MP_CANDIDATES.wasmDir;
  const modelPath = probe.model_url || LOCAL_MP_CANDIDATES.modelPaths[0];

  try {
    const visionMod = globalThis.MediaPipeTasksVision || (await import(modulePath));
    const { FilesetResolver, PoseLandmarker } = visionMod || {};
    if (!FilesetResolver || !PoseLandmarker) {
      return { available: false, landmarker: null, delegate: null, reason: 'invalid_local_bundle' };
    }
    const fileset = await FilesetResolver.forVisionTasks(wasmDir);
    try {
      const landmarker = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelPath, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses: maxPoses,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
      return { available: true, landmarker, delegate: 'GPU' };
    } catch {
      const landmarker = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: maxPoses,
      });
      return { available: true, landmarker, delegate: 'CPU' };
    }
  } catch {
    return { available: false, landmarker: null, delegate: null, reason: 'local_load_failed' };
  }
}

function seekVideoTo(videoEl, tSec, timeoutMs = 260) {
  return new Promise((resolve) => {
    if (!videoEl || !Number.isFinite(videoEl.duration)) {
      resolve(false);
      return;
    }
    const target = Math.max(0, Math.min(videoEl.duration, Number(tSec) || 0));
    if (Math.abs((videoEl.currentTime || 0) - target) <= 0.008) {
      resolve(true);
      return;
    }
    let finished = false;
    const done = (ok) => {
      if (finished) return;
      finished = true;
      videoEl.removeEventListener('seeked', onSeeked);
      resolve(ok);
    };
    const onSeeked = () => done(true);
    videoEl.addEventListener('seeked', onSeeked, { once: true });
    try {
      videoEl.currentTime = target;
    } catch {
      done(false);
      return;
    }
    setTimeout(() => done(true), timeoutMs);
  });
}

/**
 * Pass 2 of Auto Fusion: runs local MediaPipe sequentially AFTER Pass 1 (RTMW3D DirectML)
 * has released GPU lock, never running concurrently with ONNX DirectML on 4GB VRAM.
 * Returns [] cleanly if local MediaPipe is unavailable or media is not a video.
 */
export async function runOfflineMediaPipeVideoPass(videoEl, poseLandmarker, timestamps = [], opts = {}) {
  if (!poseLandmarker || typeof poseLandmarker.detectForVideo !== 'function') return [];
  if (!videoEl || videoEl.readyState < 2 || !Array.isArray(timestamps) || timestamps.length === 0) return [];

  const wasPaused = videoEl.paused;
  const origTime = videoEl.currentTime || 0;
  if (!wasPaused) {
    try { videoEl.pause(); } catch {}
  }

  const outFrames = [];
  let synthTsMs = 1000;
  try {
    for (let i = 0; i < timestamps.length; i++) {
      const tSec = Number(timestamps[i]) || 0;
      const ok = await seekVideoTo(videoEl, tSec);
      if (!ok) continue;
      synthTsMs += Math.max(16, Math.round(1000 / Math.max(4, Number(opts.fps) || 12)));
      let det = null;
      try {
        det = poseLandmarker.detectForVideo(videoEl, synthTsMs);
      } catch {
        continue;
      }
      const wlm = det?.worldLandmarks || [];
      const lm = det?.landmarks || [];
      outFrames.push({
        t: tSec,
        source: 'mediapipe',
        worldLandmarks: wlm,
        landmarks: lm,
      });
      if (typeof opts.onProgress === 'function') {
        opts.onProgress(i + 1, timestamps.length);
      }
    }
  } finally {
    try { videoEl.currentTime = origTime; } catch {}
  }
  return outFrames;
}
