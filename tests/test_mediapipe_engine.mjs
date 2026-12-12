// Phần E (hotfix): MediaPipe Local không được âm thầm đổi engine; khởi tạo báo đúng bước hỏng.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  initOfflineMediaPipe, checkBrowserAssets, seekVideoTo, runOfflineMediaPipeVideoPass,
} from '../frontend/mediapipe_offline.js';
import {
  decideCaptureRoute, createMediaPipeController, describeMediaPipeStatus, engineRunLabel,
} from '../frontend/engine_select.js';
import {
  applyVrmFingerPose, fingerFlexionsFromLandmarks, mapHandLandmarksToActors, prepareVrmFingerRig,
} from '../frontend/retarget/vrm_fingers.js';
import * as THREE from '../vendor/three/build/three.module.js';

const HEALTH_OK = {
  mediapipe_local: {
    available: true,
    module_url: '/vendor/mediapipe/vision_bundle.mjs',
    wasm_url: '/vendor/mediapipe/wasm',
    model_url: '/vendor/mediapipe/pose_landmarker_heavy.task',
  },
};
const HEALTH_MISSING = { mediapipe_local: { available: false, reason: 'local_assets_missing' } };
const HEALTH_WITH_HAND = {
  mediapipe_local: {
    ...HEALTH_OK.mediapipe_local,
    hand_model_url: '/vendor/mediapipe/hand_landmarker.task',
  },
};

// fetch giả cho HEAD: mặc định mọi file 200 với MIME đúng; override theo đuôi URL.
function fakeFetch(overrides = {}) {
  const calls = [];
  const fn = async (url, init = {}) => {
    calls.push({ url, method: init.method || 'GET' });
    const hit = Object.entries(overrides).find(([suffix]) => url.endsWith(suffix));
    const spec = hit ? hit[1] : {};
    if (spec.throws) throw new Error(spec.throws);
    const status = spec.status ?? 200;
    const ctype = spec.ctype ?? (url.endsWith('.mjs') || url.endsWith('.js') ? 'text/javascript'
      : url.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream');
    return { ok: status >= 200 && status < 300, status, headers: { get: (k) => (k.toLowerCase() === 'content-type' ? ctype : null) } };
  };
  fn.calls = calls;
  return fn;
}

// Module MediaPipe giả: tùy chọn hỏng ở từng bước.
function fakeVision({ wasmThrows = null, gpuThrows = null, cpuThrows = null, handThrows = null } = {}) {
  const created = [];
  return {
    created,
    mod: {
      FilesetResolver: { forVisionTasks: async (dir) => { if (wasmThrows) throw new Error(wasmThrows); return { dir }; } },
      PoseLandmarker: {
        createFromOptions: async (_fs, opts) => {
          const dlg = opts.baseOptions.delegate;
          if (dlg === 'GPU' && gpuThrows) throw new Error(gpuThrows);
          if (dlg === 'CPU' && cpuThrows) throw new Error(cpuThrows);
          const lm = { delegate: dlg, closed: false, close() { this.closed = true; }, detectForVideo: () => ({ worldLandmarks: [[]], landmarks: [[]] }) };
          created.push(lm);
          return lm;
        },
      },
      HandLandmarker: {
        createFromOptions: async (_fs, opts) => {
          if (handThrows) throw new Error(handThrows);
          const lm = { delegate: opts.baseOptions.delegate, closed: false, close() { this.closed = true; }, detectForVideo: () => ({ landmarks: [], worldLandmarks: [] }) };
          created.push(lm);
          return lm;
        },
      },
    },
  };
}

test('E2: capture route never falls into the server/RTMW3D path when MediaPipe is selected', () => {
  for (const mediaKind of ['video', 'gif', 'image']) {
    for (const state of ['idle', 'loading', 'ready', 'error']) {
      const r = decideCaptureRoute({ engine: 'mediapipe', mediaKind, mpState: { state, delegate: 'GPU', reason: 'local_assets_missing' } });
      assert.notEqual(r.route, 'server', `mediapipe/${mediaKind}/${state} must not route to server`);
    }
  }
  assert.deepEqual(decideCaptureRoute({ engine: 'mediapipe', mediaKind: 'video', mpState: { state: 'ready', delegate: 'CPU' } }),
    { route: 'mediapipe', delegate: 'CPU' });
  const loading = decideCaptureRoute({ engine: 'mediapipe', mediaKind: 'video', mpState: { state: 'loading' } });
  assert.equal(loading.route, 'blocked');
  assert.equal(loading.canFallback, false, 'while loading, no fallback offer: wait for init');
  const missing = decideCaptureRoute({ engine: 'mediapipe', mediaKind: 'video', mpState: { state: 'error', reason: 'local_assets_missing' } });
  assert.equal(missing.route, 'blocked');
  assert.equal(missing.canFallback, true);
  assert.match(missing.reason, /Thiếu file MediaPipe/);
  const gif = decideCaptureRoute({ engine: 'mediapipe', mediaKind: 'gif', mpState: { state: 'ready' } });
  assert.equal(gif.route, 'blocked');
  assert.match(gif.reason, /chỉ quét video/);
  for (const engine of ['rtmw3d', 'auto_fusion', 'cinema_smpl']) {
    assert.deepEqual(decideCaptureRoute({ engine, mediaKind: 'video', mpState: { state: 'error' } }), { route: 'server', engine });
  }
});

test('E2: app.js no longer rewrites the engine dropdown to rtmw3d', () => {
  const src = readFileSync(new URL('../frontend/app.js', import.meta.url), 'utf8');
  assert.equal(/selEngine\.value\s*=\s*['"]rtmw3d['"]/.test(src), false, 'found an automatic switch to rtmw3d in app.js');
  assert.equal(/tự chuyển êm sang Local RTMW3D/.test(src), false, 'silent fallback message still present');
});

test('E2: assets missing on server -> reason local_assets_missing, module never imported', async () => {
  let imported = false;
  const res = await initOfflineMediaPipe(2, HEALTH_MISSING, { importModule: async () => { imported = true; return {}; } });
  assert.equal(res.available, false);
  assert.equal(res.reason, 'local_assets_missing');
  assert.equal(res.stage, 'probe');
  assert.equal(imported, false);
  assert.match(describeMediaPipeStatus({ state: 'error', ...res }).text, /setup_mediapipe_offline\.py/);
});

test('E3: model 404 / WASM 404 seen by the browser -> asset_unreachable naming the file, before import', async () => {
  for (const [suffix, label] of [['.task', 'model'], ['vision_wasm_internal.wasm', 'wasm']]) {
    let imported = false;
    const res = await initOfflineMediaPipe(2, HEALTH_OK, {
      fetch: fakeFetch({ [suffix]: { status: 404 } }),
      importModule: async () => { imported = true; return fakeVision().mod; },
    });
    assert.equal(res.reason, 'asset_unreachable', label);
    assert.ok(res.detail.includes(suffix) && res.detail.includes('404'), `${label}: ${res.detail}`);
    assert.equal(imported, false, `${label}: must stop before import`);
  }
});

test('E3: module served as text/plain (Windows registry) -> asset_bad_mime; WASM wrong MIME only warns', async () => {
  const bad = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: fakeFetch({ '.mjs': { ctype: 'text/plain' } }), importModule: async () => fakeVision().mod });
  assert.equal(bad.reason, 'asset_bad_mime');
  assert.match(bad.detail, /text\/plain/);
  const ok = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: fakeFetch({ '.wasm': { ctype: 'application/octet-stream' } }), importModule: async () => fakeVision().mod });
  assert.equal(ok.available, true);
  assert.ok(ok.assetWarnings.length >= 1, 'WASM MIME mismatch must be reported as a warning');
});

test('E2: module import / invalid bundle / WASM load failures report their own reason', async () => {
  const f = fakeFetch();
  const imp = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => { throw new Error('Failed to fetch dynamically imported module'); } });
  assert.equal(imp.reason, 'module_import_failed');
  assert.match(imp.detail, /dynamically imported/);
  const inv = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => ({}) });
  assert.equal(inv.reason, 'invalid_local_bundle');
  const wasm = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => fakeVision({ wasmThrows: 'wasm 404' }).mod });
  assert.equal(wasm.reason, 'wasm_load_failed');
  assert.match(wasm.detail, /wasm 404/);
});

test('E2: GPU delegate fails but CPU succeeds -> ready on CPU, GPU error kept; both fail -> both reasons', async () => {
  const f = fakeFetch();
  const cpu = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => fakeVision({ gpuThrows: 'WebGL2 not supported' }).mod });
  assert.equal(cpu.available, true);
  assert.equal(cpu.delegate, 'CPU');
  assert.match(cpu.gpuError, /WebGL2/);
  const msg = describeMediaPipeStatus({ state: 'ready', delegate: 'CPU', gpuError: cpu.gpuError });
  assert.equal(msg.tone, 'warn');
  assert.match(msg.text, /CPU/);
  const both = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => fakeVision({ gpuThrows: 'gpu boom', cpuThrows: 'cpu boom' }).mod });
  assert.equal(both.available, false);
  assert.equal(both.reason, 'landmarker_init_failed');
  assert.match(both.detail, /gpu boom/);
  assert.match(both.detail, /cpu boom/);
  const gpu = await initOfflineMediaPipe(2, HEALTH_OK, { fetch: f, importModule: async () => fakeVision().mod });
  assert.equal(gpu.delegate, 'GPU');
});

test('Hand Landmarker is optional and its initialization failure does not disable pose tracking', async () => {
  const missing = await initOfflineMediaPipe(2, HEALTH_WITH_HAND, {
    fetch: fakeFetch({ 'hand_landmarker.task': { status: 404 } }),
    importModule: async () => fakeVision().mod,
  });
  assert.equal(missing.available, true);
  assert.equal(missing.handLandmarker, null);
  assert.match(missing.handWarning, /Thiếu model bàn tay/);
  assert.match(describeMediaPipeStatus({ state: 'ready', ...missing }).text, /Thiếu model bàn tay/);

  const ready = await initOfflineMediaPipe(2, HEALTH_WITH_HAND, {
    fetch: fakeFetch(),
    importModule: async () => fakeVision().mod,
  });
  assert.equal(ready.available, true);
  assert.equal(ready.handLandmarker.delegate, 'GPU');

  const initFailed = await initOfflineMediaPipe(2, HEALTH_WITH_HAND, {
    fetch: fakeFetch(),
    importModule: async () => fakeVision({ handThrows: 'hand GPU unavailable' }).mod,
  });
  assert.equal(initFailed.available, true);
  assert.ok(initFailed.landmarker);
  assert.equal(initFailed.handLandmarker, null);
  assert.match(initFailed.handWarning, /hand GPU unavailable/);
});

test('E2: controller shows loading -> ready, dedupes concurrent init, keeps landmarker null until ready', async () => {
  const states = [];
  let calls = 0;
  let release;
  const gate = new Promise((r) => { release = r; });
  const lm = { close() {} };
  const ctl = createMediaPipeController({
    initFn: async () => { calls += 1; await gate; return { available: true, landmarker: lm, delegate: 'GPU' }; },
    onChange: (s) => states.push(s.state),
  });
  const p1 = ctl.init(2);
  const p2 = ctl.init(2);
  assert.equal(ctl.state.state, 'loading');
  assert.equal(ctl.landmarker, null, 'no landmarker while loading');
  release();
  await Promise.all([p1, p2]);
  assert.equal(calls, 1, 'concurrent init for the same maxPoses must run once');
  assert.deepEqual(states, ['loading', 'ready']);
  assert.equal(ctl.landmarker, lm);
});

test('controller exposes and closes its optional hand detector', async () => {
  const pose = { closed: false, close() { this.closed = true; } };
  const hands = { closed: false, close() { this.closed = true; } };
  const ctl = createMediaPipeController({
    initFn: async () => ({ available: true, landmarker: pose, handLandmarker: hands, delegate: 'GPU' }),
  });
  await ctl.init(2);
  assert.equal(ctl.handLandmarker, hands);
  assert.match(describeMediaPipeStatus(ctl.state).text, /nhận dạng bàn tay/);
  await ctl.init(4);
  assert.equal(pose.closed, true);
  assert.equal(hands.closed, true);
});

test('E2: changing maxPoses mid-init: stale result is closed and cannot overwrite the newer state', async () => {
  const gates = {};
  const made = {};
  const ctl = createMediaPipeController({
    initFn: (n) => new Promise((resolve) => {
      gates[n] = () => {
        made[n] = { n, closed: false, close() { this.closed = true; } };
        made[`hand-${n}`] = { n, closed: false, close() { this.closed = true; } };
        resolve({ available: true, landmarker: made[n], handLandmarker: made[`hand-${n}`], delegate: 'GPU' });
      };
    }),
    logger: { warn() {} },
  });
  const first = ctl.init(2);
  const second = ctl.init(4);
  gates[4]();
  await second;
  gates[2]();
  await first;
  assert.equal(ctl.state.maxPoses, 4);
  assert.equal(ctl.landmarker, made[4]);
  assert.equal(made[2].closed, true, 'late landmarker from the old init must be closed');
  assert.equal(made['hand-2'].closed, true, 'late hand landmarker from the old init must be closed');
});

test('E2: init error -> error state with reason; retry forces a new probe', async () => {
  const seen = [];
  const ctl = createMediaPipeController({
    initFn: async (_n, _h, deps) => { seen.push(Boolean(deps.forceProbe)); return seen.length === 1 ? { available: false, reason: 'asset_unreachable', detail: 'x 404' } : { available: true, landmarker: { close() {} }, delegate: 'CPU' }; },
    logger: { warn() {} },
  });
  await ctl.init(2);
  assert.equal(ctl.state.state, 'error');
  assert.equal(ctl.state.reason, 'asset_unreachable');
  assert.match(describeMediaPipeStatus(ctl.state).text, /x 404/);
  await ctl.retry();
  assert.deepEqual(seen, [false, true]);
  assert.equal(ctl.state.state, 'ready');
  assert.equal(ctl.state.delegate, 'CPU');
});

test('E2: engine label records the engine that actually ran, including user fallback', () => {
  assert.equal(engineRunLabel({ engine: 'mediapipe', delegate: 'CPU' }), 'MediaPipe Local (CPU)');
  assert.match(engineRunLabel({ engine: 'rtmw3d', fallbackFrom: 'mediapipe' }), /Local RTMW3D — chạy thay MediaPipe Local theo yêu cầu người dùng/);
});

test('E3: browser asset check reports network errors and missing files', async () => {
  const r = await checkBrowserAssets([{ url: '/a.mjs', kind: 'module' }, { url: '/b.task', kind: 'model' }],
    fakeFetch({ '.task': { throws: 'net::ERR_FAILED' } }));
  assert.equal(r.ok, false);
  assert.equal(r.missing[0].url, '/b.task');
  assert.match(r.missing[0].detail, /ERR_FAILED/);
});

function handPoints({ curled = false } = {}) {
  const points = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  const coordinates = {
    0: [0, 0, 0], 1: [-0.5, -0.5, 0], 2: [-0.9, -0.8, 0], 3: [-1.1, -1.1, 0], 4: [-1.3, -1.4, 0],
    5: [-1, 1, 0], 6: [-1, 2, 0], 7: curled ? [-0.2, 2.2, 0] : [-1, 3, 0], 8: curled ? [0.5, 2.4, 0] : [-1, 4, 0],
    9: [0, 1.1, 0], 10: [0, 2.1, 0], 11: [0, 3.1, 0], 12: [0, 4.1, 0],
    13: [1, 1, 0], 14: [1, 2, 0], 15: [1, 3, 0], 16: [1, 4, 0],
    17: [2, 0.9, 0], 18: [2, 1.9, 0], 19: [2, 2.9, 0], 20: [2, 3.9, 0],
  };
  for (const [index, [x, y, z]] of Object.entries(coordinates)) points[Number(index)] = { x, y, z };
  return points;
}

test('finger flexion tracks curled joints and associates hands to the nearest pose wrist', () => {
  const open = fingerFlexionsFromLandmarks(handPoints());
  const curled = fingerFlexionsFromLandmarks(handPoints({ curled: true }));
  assert.ok(open && curled);
  assert.ok(Math.abs(curled.index[1]) > Math.abs(open.index[1]) + 0.5);

  const poseLandmarks = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
  poseLandmarks[15] = { x: 0.3, y: 0.5, visibility: 1 };
  poseLandmarks[16] = { x: 0.7, y: 0.5, visibility: 1 };
  const mapped = mapHandLandmarksToActors({
    landmarks: [[{ x: 0.31, y: 0.51 }]],
    worldLandmarks: [handPoints({ curled: true })],
  }, [{ slot: 2, lm2d: poseLandmarks }]);
  assert.ok(mapped[2].left);
  assert.equal(mapped[2].right, null);
});

test('VRM finger rig applies flexion locally and restores rest pose for an open finger', () => {
  const root = new THREE.Group();
  const hand = new THREE.Bone();
  root.add(hand);
  const index = new THREE.Bone();
  index.position.set(-0.1, 0.1, 0);
  hand.add(index);
  const indexMid = new THREE.Bone();
  indexMid.position.y = 0.1;
  index.add(indexMid);
  const indexTip = new THREE.Bone();
  indexTip.position.y = 0.1;
  indexMid.add(indexTip);
  const middle = new THREE.Bone();
  middle.position.set(0, 0.12, 0);
  hand.add(middle);
  const little = new THREE.Bone();
  little.position.set(0.1, 0.1, 0);
  hand.add(little);
  const nodes = {
    leftHand: hand,
    leftIndexProximal: index,
    leftIndexIntermediate: indexMid,
    leftIndexDistal: indexTip,
    leftMiddleProximal: middle,
    leftLittleProximal: little,
  };
  const actor = { vrm: { humanoid: { getNormalizedBoneNode: (name) => nodes[name] || null } } };
  root.updateMatrixWorld(true);
  prepareVrmFingerRig(actor);
  const rest = index.quaternion.clone();
  actor.vrmFingerPose = { left: { index: [0.6, 0, 0] } };
  applyVrmFingerPose(actor, actor.vrmFingerPose);
  assert.ok(index.quaternion.angleTo(rest) > 0.5);
  applyVrmFingerPose(actor, { left: { index: [0, 0, 0] } });
  assert.ok(index.quaternion.angleTo(rest) < 1e-5);
});

// Video giả: tùy chọn không bao giờ phát 'seeked' / không tới được thời điểm đích.
function fakeVideo({ fireSeeked = true, reachTarget = true, playing = false } = {}) {
  const listeners = new Map();
  const v = {
    duration: 10, readyState: 4, paused: !playing, _t: 1.5, playCalls: 0,
    get currentTime() { return this._t; },
    set currentTime(t) {
      if (reachTarget) this._t = t;
      if (fireSeeked) setTimeout(() => (listeners.get('seeked') || []).forEach((fn) => fn()), 1);
    },
    addEventListener(type, fn) { listeners.set(type, [...(listeners.get(type) || []), fn]); },
    removeEventListener(type, fn) { listeners.set(type, (listeners.get(type) || []).filter((f) => f !== fn)); },
    pause() { this.paused = true; },
    play() { this.paused = false; this.playCalls += 1; return Promise.resolve(); },
  };
  return v;
}

test('E3: seek timeout without reaching the target returns false (was true -> wrong frame)', async () => {
  assert.equal(await seekVideoTo(fakeVideo({ fireSeeked: false, reachTarget: false }), 4.0, 20), false);
  assert.equal(await seekVideoTo(fakeVideo({ fireSeeked: false, reachTarget: true }), 4.0, 20), true, 'arrived without event is fine');
  assert.equal(await seekVideoTo(fakeVideo(), 4.0, 50), true);
});

test('E3: video pass reports per-frame errors, restores time and play state', async () => {
  const v = fakeVideo({ playing: true });
  let n = 0;
  const lm = { detectForVideo: () => { n += 1; if (n === 2) throw new Error('detect boom'); return { worldLandmarks: [[]], landmarks: [[]] }; } };
  const progress = [];
  const frames = await runOfflineMediaPipeVideoPass(v, lm, [0.1, 0.2, 0.3], { fps: 12, onProgress: (d, t, st) => progress.push([d, t, st.detectFailed]) });
  assert.equal(frames.length, 2);
  assert.equal(frames.stats.ok, 2);
  assert.equal(frames.stats.detectFailed, 1);
  assert.match(frames.stats.firstError, /detect boom/);
  assert.deepEqual(progress.map((p) => p[0]), [1, 2, 3], 'progress for every frame, including the failed one');
  assert.equal(v.currentTime, 1.5, 'time restored');
  assert.equal(v.playCalls, 1, 'playing video resumes after the pass');

  const notReady = await runOfflineMediaPipeVideoPass(v, null, [0.1]);
  assert.equal(notReady.length, 0);
  assert.equal(notReady.stats.firstError, 'landmarker_not_ready');
});

test('E2: exported mocap payload records the engine that actually ran', async () => {
  const { buildMocapV2Payload } = await import('../frontend/solvers/studio_bridge.js');
  const engine = { engine: 'rtmw3d', fallbackFrom: 'mediapipe', label: engineRunLabel({ engine: 'rtmw3d', fallbackFrom: 'mediapipe' }) };
  const payload = JSON.parse(JSON.stringify(buildMocapV2Payload([{ t: 0, pose: { rootPos: [0, 0, 0] } }], { scene: 's', engine })));
  assert.equal(payload.engine.engine, 'rtmw3d');
  assert.equal(payload.engine.fallbackFrom, 'mediapipe');
  assert.match(payload.engine.label, /chạy thay MediaPipe Local/);
  const noEngine = JSON.parse(JSON.stringify(buildMocapV2Payload([{ t: 0, pose: { rootPos: [0, 0, 0] } }], { scene: 's' })));
  assert.equal('engine' in noEngine, false, 'no engine field when nothing ran');
});
