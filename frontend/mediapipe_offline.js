/**
 * 100% Offline Local MediaPipe Pose Loader & Sequential Video Pass Runner.
 * Never calls external CDNs (jsdelivr / googleapis). Loads local WASM & .task files from /vendor/mediapipe/.
 *
 * Khởi tạo đi qua từng bước và báo đúng bước hỏng (không tự đổi sang engine khác):
 *   probe (server thấy file) -> assets (trình duyệt tải được, đúng MIME) -> module import -> WASM
 *   -> landmarker GPU -> landmarker CPU (chỉ khi GPU lỗi) -> ready | error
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
// FilesetResolver tự chọn bản SIMD hoặc không SIMD tùy trình duyệt, nên cần cả hai.
const WASM_FILES = [
  'vision_wasm_internal.js', 'vision_wasm_internal.wasm',
  'vision_wasm_nosimd_internal.js', 'vision_wasm_nosimd_internal.wasm',
];

let cachedHealthMp = null;

const errText = (err) => String(err?.message || err || 'unknown error').slice(0, 300);

/**
 * Hỏi server xem các file MediaPipe có trong vendor/ không. Chỉ là "file tồn tại", chưa phải "khởi tạo được".
 * opts.force: bỏ cache (dùng khi bấm Thử khởi tạo lại).
 */
export async function probeLocalMediaPipeAssets(healthDoc = null, opts = {}) {
  if (globalThis.__LOCAL_MEDIAPIPE_OVERRIDE) {
    return globalThis.__LOCAL_MEDIAPIPE_OVERRIDE;
  }
  if (healthDoc && typeof healthDoc === 'object' && healthDoc.mediapipe_local) {
    cachedHealthMp = healthDoc.mediapipe_local;
    return cachedHealthMp;
  }
  if (cachedHealthMp && !opts.force) return cachedHealthMp;
  const fetchFn = opts.fetch || globalThis.fetch;
  if (typeof fetchFn !== 'function') {
    return { available: false, reason: 'no_fetch_env' };
  }
  try {
    const res = await fetchFn('/api/health');
    const data = await res.json();
    if (data?.mediapipe_local) {
      cachedHealthMp = data.mediapipe_local;
      return cachedHealthMp;
    }
    return { available: false, reason: 'local_assets_missing' };
  } catch (err) {
    return { available: false, reason: 'health_unreachable', detail: errText(err) };
  }
}

const JS_MIME = /^(text|application)\/(javascript|ecmascript|x-javascript)/i;

/**
 * Kiểm tra từ phía trình duyệt rằng module, WASM và model tải được (HEAD), và module/WASM có MIME đúng.
 * Server thấy file chưa chắc trình duyệt tải được (404 do đường dẫn, MIME sai, cache...).
 */
export async function checkBrowserAssets(urls, fetchFn = globalThis.fetch) {
  if (typeof fetchFn !== 'function') return { ok: true, skipped: true, missing: [], badMime: [], warnings: [] };
  const missing = [];
  const badMime = [];
  const warnings = [];
  for (const { url, kind } of urls) {
    let res;
    try {
      res = await fetchFn(url, { method: 'HEAD', cache: 'no-store' });
    } catch (err) {
      missing.push({ url, kind, status: 0, detail: errText(err) });
      continue;
    }
    if (!res || !res.ok) {
      missing.push({ url, kind, status: res?.status ?? 0 });
      continue;
    }
    const ctype = String(res.headers?.get?.('content-type') || '');
    if (kind === 'module' && !JS_MIME.test(ctype)) badMime.push({ url, kind, contentType: ctype, expected: 'text/javascript' });
    // WASM sai MIME vẫn chạy được (Emscripten tải ArrayBuffer rồi biên dịch, chậm hơn): chỉ cảnh báo.
    if (kind === 'wasm' && url.endsWith('.wasm') && !/application\/wasm/i.test(ctype)) {
      warnings.push({ url, kind, contentType: ctype, expected: 'application/wasm' });
    }
  }
  return { ok: missing.length === 0 && badMime.length === 0, missing, badMime, warnings };
}

function failure(stage, reason, detail, extra = {}) {
  return { available: false, landmarker: null, delegate: null, stage, reason, detail: detail || '', ...extra };
}

/**
 * Khởi tạo PoseLandmarker local. Không bao giờ throw: trả { available, landmarker, delegate, stage, reason, detail }.
 * reason: local_assets_missing | health_unreachable | asset_unreachable | asset_bad_mime | module_import_failed |
 *         invalid_local_bundle | wasm_load_failed | landmarker_init_failed (GPU và CPU đều lỗi).
 * Khi GPU lỗi mà CPU tạo được thì delegate = 'CPU' và gpuError ghi lý do GPU.
 * deps (cho test): { fetch, importModule, skipAssetCheck }.
 */
export async function initOfflineMediaPipe(maxPoses = 4, healthDoc = null, deps = {}) {
  if (globalThis.__LOCAL_MEDIAPIPE_OVERRIDE?.createLandmarker) {
    const lm = await globalThis.__LOCAL_MEDIAPIPE_OVERRIDE.createLandmarker(maxPoses);
    return { available: Boolean(lm), landmarker: lm || null, delegate: 'MOCK_LOCAL' };
  }

  const probe = await probeLocalMediaPipeAssets(healthDoc, { force: Boolean(deps.forceProbe), fetch: deps.fetch });
  if (!probe?.available) {
    return failure('probe', probe?.reason || 'local_assets_missing', probe?.detail);
  }

  const modulePath = probe.module_url || LOCAL_MP_CANDIDATES.modulePaths[0];
  const wasmDir = probe.wasm_url || LOCAL_MP_CANDIDATES.wasmDir;
  const modelPath = probe.model_url || LOCAL_MP_CANDIDATES.modelPaths[0];
  const handModelPath = probe.hand_model_url || null;

  let assetWarnings = [];
  let handModelAvailable = false;
  if (!deps.skipAssetCheck) {
    const assets = await checkBrowserAssets([
      { url: modulePath, kind: 'module' },
      ...WASM_FILES.map((f) => ({ url: `${wasmDir}/${f}`, kind: 'wasm' })),
      { url: modelPath, kind: 'model' },
    ], deps.fetch || globalThis.fetch);
    if (assets.missing.length) {
      const list = assets.missing.map((m) => `${m.url} (${m.status || m.detail || 'lỗi mạng'})`).join(', ');
      return failure('assets', 'asset_unreachable', `Trình duyệt không tải được: ${list}`, { assets });
    }
    if (assets.badMime.length) {
      const list = assets.badMime.map((m) => `${m.url} là "${m.contentType || 'không có'}", cần ${m.expected}`).join(', ');
      return failure('assets', 'asset_bad_mime', list, { assets });
    }
    assetWarnings = assets.warnings;
    if (handModelPath) {
      const handAssets = await checkBrowserAssets([{ url: handModelPath, kind: 'model' }], deps.fetch || globalThis.fetch);
      handModelAvailable = handAssets.ok;
      if (!handAssets.ok) {
        assetWarnings.push({ kind: 'hand_model', detail: `Không tải được model bàn tay: ${handAssets.missing.map((item) => item.url).join(', ')}` });
      }
    }
  } else {
    handModelAvailable = Boolean(handModelPath);
  }

  let visionMod;
  try {
    const importModule = deps.importModule || ((p) => import(p));
    visionMod = globalThis.MediaPipeTasksVision || (await importModule(modulePath));
  } catch (err) {
    return failure('module', 'module_import_failed', `${modulePath}: ${errText(err)}`);
  }
  const { FilesetResolver, PoseLandmarker } = visionMod || {};
  if (!FilesetResolver || !PoseLandmarker) {
    return failure('module', 'invalid_local_bundle', `${modulePath} không có FilesetResolver / PoseLandmarker`);
  }

  let fileset;
  try {
    fileset = await FilesetResolver.forVisionTasks(wasmDir);
  } catch (err) {
    return failure('wasm', 'wasm_load_failed', `${wasmDir}: ${errText(err)}`);
  }

  const baseOpts = {
    runningMode: 'VIDEO',
    numPoses: maxPoses,
    minPoseDetectionConfidence: 0.45,
    minPosePresenceConfidence: 0.45,
    minTrackingConfidence: 0.45,
  };
  let gpuError = '';
  let landmarker;
  let delegate;
  try {
    landmarker = await PoseLandmarker.createFromOptions(fileset, {
      ...baseOpts,
      baseOptions: { modelAssetPath: modelPath, delegate: 'GPU' },
    });
    delegate = 'GPU';
  } catch (err) {
    gpuError = errText(err);
    try {
      landmarker = await PoseLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: { modelAssetPath: modelPath, delegate: 'CPU' },
      });
      delegate = 'CPU';
    } catch (cpuErr) {
      return failure('landmarker', 'landmarker_init_failed', `GPU: ${gpuError} | CPU: ${errText(cpuErr)}`, { gpuError });
    }
  }

  let handLandmarker = null;
  let handWarning = '';
  if (handModelPath && handModelAvailable && visionMod.HandLandmarker) {
    const handOptions = {
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    };
    try {
      handLandmarker = await visionMod.HandLandmarker.createFromOptions(fileset, {
        ...handOptions,
        baseOptions: { modelAssetPath: handModelPath, delegate },
      });
    } catch (preferredErr) {
      if (delegate === 'GPU') {
        try {
          handLandmarker = await visionMod.HandLandmarker.createFromOptions(fileset, {
            ...handOptions,
            baseOptions: { modelAssetPath: handModelPath, delegate: 'CPU' },
          });
        } catch (cpuErr) {
          handWarning = `Không khởi tạo được Hand Landmarker: GPU ${errText(preferredErr)}; CPU ${errText(cpuErr)}`;
        }
      } else {
        handWarning = `Không khởi tạo được Hand Landmarker: ${errText(preferredErr)}`;
      }
    }
  } else if (handModelPath && !handModelAvailable) {
    handWarning = 'Thiếu model bàn tay local; ngón tay sẽ không được retarget.';
  } else if (handModelPath && !visionMod.HandLandmarker) {
    handWarning = 'Bundle MediaPipe thiếu HandLandmarker.';
  }
  return {
    available: true, landmarker, handLandmarker, handWarning, delegate, stage: 'ready', gpuError, assetWarnings,
  };
}

/**
 * Tua video tới tSec. Chỉ trả true khi trình duyệt báo 'seeked' hoặc currentTime đã tới đích;
 * hết thời gian chờ mà chưa tới thì trả false (trước đây trả true nên có thể lấy nhầm frame).
 */
export function seekVideoTo(videoEl, tSec, timeoutMs = 260) {
  return new Promise((resolve) => {
    if (!videoEl || !Number.isFinite(videoEl.duration)) {
      resolve(false);
      return;
    }
    const target = Math.max(0, Math.min(videoEl.duration, Number(tSec) || 0));
    const arrived = () => Math.abs((videoEl.currentTime || 0) - target) <= 0.02;
    if (Math.abs((videoEl.currentTime || 0) - target) <= 0.008) {
      resolve(true);
      return;
    }
    let finished = false;
    let timer = null;
    const done = (ok) => {
      if (finished) return;
      finished = true;
      if (timer) clearTimeout(timer);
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
    timer = setTimeout(() => done(arrived()), timeoutMs);
  });
}

/**
 * Pass 2 of Auto Fusion: runs local MediaPipe sequentially AFTER Pass 1 (RTMW3D DirectML)
 * has released GPU lock, never running concurrently with ONNX DirectML on 4GB VRAM.
 * Trả mảng frame; mảng có thêm thuộc tính .stats = { requested, ok, seekFailed, detectFailed, firstError }.
 * opts.onProgress(done, total, stats) được gọi sau MỖI frame, kể cả frame lỗi.
 * Sau khi chạy: trả video về đúng thời điểm cũ và đúng trạng thái phát/dừng.
 */
export async function runOfflineMediaPipeVideoPass(videoEl, poseLandmarker, timestamps = [], opts = {}) {
  const stats = { requested: Array.isArray(timestamps) ? timestamps.length : 0, ok: 0, seekFailed: 0, detectFailed: 0, firstError: '' };
  const empty = Object.assign([], { stats });
  if (!poseLandmarker || typeof poseLandmarker.detectForVideo !== 'function') {
    stats.firstError = 'landmarker_not_ready';
    return empty;
  }
  if (!videoEl || videoEl.readyState < 2 || !Array.isArray(timestamps) || timestamps.length === 0) {
    stats.firstError = !videoEl || videoEl.readyState < 2 ? 'video_not_ready' : 'no_timestamps';
    return empty;
  }

  const wasPaused = videoEl.paused;
  const origTime = videoEl.currentTime || 0;
  if (!wasPaused) videoEl.pause();

  const outFrames = Object.assign([], { stats });
  let synthTsMs = 1000;
  const report = (i) => {
    if (typeof opts.onProgress === 'function') opts.onProgress(i + 1, timestamps.length, stats);
  };
  try {
    for (let i = 0; i < timestamps.length; i++) {
      const tSec = Number(timestamps[i]) || 0;
      const ok = await seekVideoTo(videoEl, tSec, opts.seekTimeoutMs);
      if (!ok) {
        stats.seekFailed += 1;
        if (!stats.firstError) stats.firstError = `seek t=${tSec.toFixed(3)}s không hoàn tất`;
        report(i);
        continue;
      }
      synthTsMs += Math.max(16, Math.round(1000 / Math.max(4, Number(opts.fps) || 12)));
      let det = null;
      try {
        det = poseLandmarker.detectForVideo(videoEl, synthTsMs);
      } catch (err) {
        stats.detectFailed += 1;
        if (!stats.firstError) stats.firstError = `detect t=${tSec.toFixed(3)}s: ${errText(err)}`;
        report(i);
        continue;
      }
      stats.ok += 1;
      outFrames.push({
        t: tSec,
        source: 'mediapipe',
        worldLandmarks: det?.worldLandmarks || [],
        landmarks: det?.landmarks || [],
      });
      report(i);
    }
  } finally {
    await seekVideoTo(videoEl, origTime, opts.seekTimeoutMs);
    if (!wasPaused) {
      const p = videoEl.play?.();
      if (p && typeof p.catch === 'function') {
        p.catch((err) => console.warn('[MediaPipe] Không phát lại được video sau pass:', errText(err)));
      }
    }
  }
  return outFrames;
}
