import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { humanizeActorArms } from './arm_humanize.js';
import { JOINT_KEYS, computeScapulaFollow } from './rig_solver.js';
import {
  getOneEuroParams,
  attachRigHierarchy19,
  isSmplRawFrame,
  assignSlotsFromBackendIds,
  solveFrameActorsV2,
  importSmplFile,
  buildMocapV2Payload,
  unpackMocapPayload,
  exportBlenderScript,
  exportRobloxLua,
  formatSmplHealthStatus,
} from './studio_bridge.js';
// MediaPipe (pose trên trình duyệt) tải lúc cần: mất mạng thì chỉ phần này lỗi,
// còn studio (Three.js đã đóng gói sẵn trong vendor/) và quét GPU trên server vẫn chạy.
let mediaPipeVisionPromise = null;
function loadMediaPipeVision() {
  if (!mediaPipeVisionPromise) {
    mediaPipeVisionPromise = import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm')
      .catch((err) => { mediaPipeVisionPromise = null; throw err; });
  }
  return mediaPipeVisionPromise;
}

// ============================================================
// DOM REFERENCES
// ============================================================
const el = {
  aiDot: document.getElementById('aiDot'),
  aiStatusText: document.getElementById('aiStatusText'),
  btnThemeToggle: document.getElementById('btnThemeToggle'),
  videoMetaBadge: document.getElementById('videoMetaBadge'),
  formatBadge: document.getElementById('formatBadge'),
  gpuBadge: document.getElementById('gpuBadge'),
  refVideo: document.getElementById('refVideo'),
  refImage: document.getElementById('refImage'),
  overlayCanvas: document.getElementById('overlayCanvas'),
  dropzone: document.getElementById('dropzone'),
  fileInput: document.getElementById('fileInput'),
  threeContainer: document.getElementById('threeContainer'),
  shortsGuide: document.getElementById('shortsGuide'),
  btnSelectVideo: document.getElementById('btnSelectVideo'),
  selEngine: document.getElementById('selEngine'),
  btnImportSmpl: document.getElementById('btnImportSmpl'),
  smplFileInput: document.getElementById('smplFileInput'),
  smplStatusHint: document.getElementById('smplStatusHint'),
  selVideoStyle: document.getElementById('selVideoStyle'),
  selScanFps: document.getElementById('selScanFps'),
  scanFpsHint: document.getElementById('scanFpsHint'),
  trimStart: document.getElementById('trimStart'),
  trimEnd: document.getElementById('trimEnd'),
  btnMarkStart: document.getElementById('btnMarkStart'),
  btnMarkEnd: document.getElementById('btnMarkEnd'),
  btnLoadAsset: document.getElementById('btnLoadAsset'),
  assetInput: document.getElementById('assetInput'),
  chkShowBones: document.getElementById('chkShowBones'),
  btnPlayPause: document.getElementById('btnPlayPause'),
  btnCapture: document.getElementById('btnCapture'),
  btnOpenBlender: document.getElementById('btnOpenBlender'),
  btnExportBlender: document.getElementById('btnExportBlender'),
  btnExportRoblox: document.getElementById('btnExportRoblox'),
  btnReloadSceneSet: document.getElementById('btnReloadSceneSet'),
  btnSaveDiag: document.getElementById('btnSaveDiag'),
  selMaxActors: document.getElementById('selMaxActors'),
  chkDepth: document.getElementById('chkDepth'),
  chkRsi: document.getElementById('chkRsi'),
  chkFootLockIk: document.getElementById('chkFootLockIk'),
  rsiStrip: document.getElementById('rsiStrip'),
  chkAutoCam: document.getElementById('chkAutoCam'),
  chkAutoMood: document.getElementById('chkAutoMood'),
  chkSnappy: document.getElementById('chkSnappy'),
  chkShorts: document.getElementById('chkShorts'),
  smoothRange: document.getElementById('smoothRange'),
  smoothVal: document.getElementById('smoothVal'),
  oneEuroRange: document.getElementById('oneEuroRange'),
  oneEuroVal: document.getElementById('oneEuroVal'),
  progressFill: document.getElementById('progressFill'),
  logLine: document.getElementById('logLine'),
  mShotType: document.getElementById('mShotType'),
  mFocal: document.getElementById('mFocal'),
  mConfidence: document.getElementById('mConfidence'),
  mFrames: document.getElementById('mFrames'),
  mTorso: document.getElementById('mTorso'),
  mArms: document.getElementById('mArms'),
  mCam: document.getElementById('mCam'),
  // Post-Processing Keyframe Studio
  btnAuditFrames: document.getElementById('btnAuditFrames'),
  btnExportPostPkg: document.getElementById('btnExportPostPkg'),
  btnGeminiVisionLearn: document.getElementById('btnGeminiVisionLearn'),
  geminiApiKey: document.getElementById('geminiApiKey'),
  geminiPromptOut: document.getElementById('geminiPromptOut'),
  btnCopyGeminiPrompt: document.getElementById('btnCopyGeminiPrompt'),
  ppPkgName: document.getElementById('ppPkgName'),
  ppFixSelect: document.getElementById('ppFixSelect'),
  btnApplyAiFixes: document.getElementById('btnApplyAiFixes'),
  ppActorSel: document.getElementById('ppActorSel'),
  ppStartT: document.getElementById('ppStartT'),
  ppEndT: document.getElementById('ppEndT'),
  btnPpUseNow: document.getElementById('btnPpUseNow'),
  ppCurInfo: document.getElementById('ppCurInfo'),
  btnPpLeftFront: document.getElementById('btnPpLeftFront'),
  btnPpLeftBack: document.getElementById('btnPpLeftBack'),
  btnPpRightFront: document.getElementById('btnPpRightFront'),
  btnPpRightBack: document.getElementById('btnPpRightBack'),
  btnPpSmoothRange: document.getElementById('btnPpSmoothRange'),
  btnPpDropArms: document.getElementById('btnPpDropArms'),
  btnPpStraightLegs: document.getElementById('btnPpStraightLegs'),
  btnPpUndo: document.getElementById('btnPpUndo'),
  ppFlagList: document.getElementById('ppFlagList'),
  // Interactive Keyframe Timeline & Live Joint Editor
  btnKfPrev: document.getElementById('btnKfPrev'),
  btnKfNext: document.getElementById('btnKfNext'),
  kfScrubber: document.getElementById('kfScrubber'),
  kfTimeLabel: document.getElementById('kfTimeLabel'),
  kfJointSel: document.getElementById('kfJointSel'),
  kfSlideX: document.getElementById('kfSlideX'),
  kfSlideY: document.getElementById('kfSlideY'),
  kfSlideZ: document.getElementById('kfSlideZ'),
  kfValX: document.getElementById('kfValX'),
  kfValY: document.getElementById('kfValY'),
  kfValZ: document.getElementById('kfValZ'),
  btnKfBlendRange: document.getElementById('btnKfBlendRange'),
  btnKfCopyPose: document.getElementById('btnKfCopyPose'),
  btnKfPastePose: document.getElementById('btnKfPastePose'),
  btnKfNaturalAll: document.getElementById('btnKfNaturalAll'),
  btnKfResetJoint: document.getElementById('btnKfResetJoint'),
  chkGizmo3d: document.getElementById('chkGizmo3d'),
  kfTimelineCanvas: document.getElementById('kfTimelineCanvas'),
  btnKfFirst: document.getElementById('btnKfFirst'),
  btnKfPrevKey: document.getElementById('btnKfPrevKey'),
  btnKfPlayToggle: document.getElementById('btnKfPlayToggle'),
  btnKfNextKey: document.getElementById('btnKfNextKey'),
  btnKfLast: document.getElementById('btnKfLast'),
  btnKfMarkKey: document.getElementById('btnKfMarkKey'),
  btnToolSelect: document.getElementById('btnToolSelect'),
  btnToolMove: document.getElementById('btnToolMove'),
  btnToolRotate: document.getElementById('btnToolRotate'),
  btnToolReset: document.getElementById('btnToolReset'),
  btnToolUndo: document.getElementById('btnToolUndo'),
  batchLearnInput: document.getElementById('batchLearnInput'),
  btnBatchLearn: document.getElementById('btnBatchLearn'),
  btnStopBatchLearn: document.getElementById('btnStopBatchLearn'),
  batchLearnBar: document.getElementById('batchLearnBar'),
  batchLearnStatus: document.getElementById('batchLearnStatus'),
};

const ctx = el.overlayCanvas.getContext('2d');
const MAX_SLOTS = 4;
const ACTOR_COLORS = ['#34D399', '#F59E0B', '#60A5FA', '#F472B6'];
const ACTOR_SHIRT_HEX = [0xC82B22, 0x1B4332, 0x2563EB, 0x9A5B13];

// ============================================================
// GLOBAL STATE
// ============================================================
let poseLandmarker = null;
let isCapturing = false;
let capturedFrames = [];
let lastVideoTime = -1;
let currentVideoName = 'scene_01';
let currentMediaFile = null;
let currentMediaKind = 'video'; // 'video' | 'gif' | 'image'
let rtmPlaybackSeq = [];
let isPlayingRtm = false;
let isScanningRtm = false;
let rtmPlayStartMs = 0;
let loadedRobloxAsset = null;
let loadedSceneSet = null;
let diagSnapshots = [];
let diagSampleFrames = [];
let diagAnomalies = [];
let lastDiagSnapTime = -10;
let lastRawResult = null;
let lastMoodSampleTime = -10;
let maxDetectedActors = 1;
let serverEngineLabel = 'RTMW3D-X v7.0 RSI · GPU DirectML';
let lastVideoScrubT = -1;
let activeZScale = 0.92;
let lastRsiReport = null;

const moodSampleCanvas = document.createElement('canvas');
moodSampleCanvas.width = 32;
moodSampleCanvas.height = 18;
const moodCtx = moodSampleCanvas.getContext('2d', { willReadFrequently: true });

const smoothedCam = {
  panX: 0,
  tiltY: 1.45,
  lookY: 1.15,
  distZ: 4.5,
  targetX: 0,
  targetZ: 0,
  focal: 50,
  shotType: 'MEDIUM SHOT',
};

const moodColors = {
  sky: new THREE.Color(0xF5F2EB),
  floor: new THREE.Color(0xEDE8DF),
  keyLight: new THREE.Color(0xFFF7EB),
};

// ============================================================
// THREE.JS LIVE 3D MULTI-ACTOR & 3D SCENE STAGE
// ============================================================
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xF5F2EB);

const camera = new THREE.PerspectiveCamera(35, 16 / 9, 0.1, 100);
camera.position.set(1.35, 2.05, 4.35);

// Xin card mạnh. Trên Windows, Chrome/Edge thường bỏ qua yêu cầu này và dùng card Windows gán cho trình duyệt,
// nên bên dưới còn kiểm tra card thật và cảnh báo nếu là card tích hợp.
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
el.threeContainer.appendChild(renderer.domElement);
function describeRenderGpu(gl) {
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const raw = String(gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');
  // "ANGLE (Intel, Intel(R) UHD Graphics (0x00009BC4) Direct3D11 vs_5_0 ps_5_0, D3D11)" -> "Intel(R) UHD Graphics"
  let name = raw;
  const angle = raw.match(/^ANGLE \((.*)\)$/);
  if (angle) {
    const parts = angle[1].split(', ');
    name = parts.length >= 2 ? parts[1] : parts[0];
  }
  name = name.replace(/\s*\(0x[0-9a-f]+\).*$/i, '').replace(/\s+(Direct3D|OpenGL|Vulkan|Metal).*$/i, '').trim() || 'không rõ';
  const software = /swiftshader|llvmpipe|basic render|software/i.test(raw);
  const intelIntegrated = /intel/i.test(raw) && !/\barc\b/i.test(raw);
  const amdIntegrated = /radeon\(tm\) graphics|radeon graphics|vega \d+ graphics/i.test(raw);
  return { raw, name, software, integrated: !software && (intelIntegrated || amdIntegrated) };
}
const RENDER_GPU = (() => {
  try { return describeRenderGpu(renderer.getContext()); } catch { return null; }
})();
if (RENDER_GPU && el.gpuBadge) {
  const fixHint = 'Vào Windows Settings → System → Display → Graphics, thêm Chrome/Edge, chọn High performance, rồi tắt hẳn và mở lại trình duyệt.';
  el.gpuBadge.textContent = `GPU 3D: ${RENDER_GPU.name}`;
  el.gpuBadge.title = `Card đang vẽ khung 3D: ${RENDER_GPU.raw}`;
  if (RENDER_GPU.software) {
    el.gpuBadge.textContent += ' · phần mềm';
    el.gpuBadge.classList.add('warn');
    el.gpuBadge.title += '\nTrình duyệt đang vẽ 3D bằng CPU (rất chậm). Bật "Use graphics acceleration" trong cài đặt trình duyệt.';
  } else if (RENDER_GPU.integrated) {
    el.gpuBadge.textContent += ' · tích hợp';
    el.gpuBadge.classList.add('warn');
    el.gpuBadge.title += `\nKhung 3D đang chạy card tích hợp nên chậm. ${fixHint}\n(Quét AI chạy trên server, không bị ảnh hưởng.)`;
  } else {
    el.gpuBadge.classList.add('active');
  }
  console.info('[GPU] Khung 3D dang ve bang:', RENDER_GPU.raw);
}

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.15, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.update();

const keyLight = new THREE.DirectionalLight(0xFFF7EB, 2.1);
keyLight.position.set(4, 7, 5);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xDCEBFF, 0.9);
fillLight.position.set(-5, 3.5, 3);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xFFFFFF, 1.65);
rimLight.position.set(-2.5, 4.5, -4.5);
scene.add(rimLight);
scene.add(new THREE.AmbientLight(0xF5F2EB, 0.5));

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0xEDE8DF, roughness: 0.88 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

let grid = new THREE.GridHelper(20, 20, 0x3D3A34, 0x2A2824);
grid.position.y = 0.004;
scene.add(grid);

let isDarkTheme = true;
function applyStudioTheme(dark) {
  isDarkTheme = Boolean(dark);
  document.body.classList.toggle('dark', isDarkTheme);
  if (el.btnThemeToggle) {
    el.btnThemeToggle.textContent = isDarkTheme ? 'Tối' : 'Sáng';
  }
  if (!loadedSceneSet) {
    // Nền xám trung tính như viewport Blender.
    scene.background = new THREE.Color(isDarkTheme ? 0x393939 : 0xD8D8D8);
    floor.material.color = new THREE.Color(isDarkTheme ? 0x333333 : 0xCFCFCF);
  }
  scene.remove(grid);
  grid = new THREE.GridHelper(
    20,
    20,
    isDarkTheme ? 0x5A5A5A : 0xA8A8A8,
    isDarkTheme ? 0x464646 : 0xBEBEBE
  );
  grid.position.y = 0.004;
  scene.add(grid);
  try { localStorage.setItem('mocap_theme', isDarkTheme ? 'dark' : 'light'); } catch {}
}

const savedTheme = (() => { try { return localStorage.getItem('mocap_theme'); } catch { return null; } })();
applyStudioTheme(savedTheme !== 'light');
if (el.btnThemeToggle) {
  el.btnThemeToggle.addEventListener('click', () => applyStudioTheme(!isDarkTheme));
}

// Container for AI-imagined 3D Environment Props (scene_set.json)
const sceneSetGroup = new THREE.Group();
scene.add(sceneSetGroup);

// ============================================================
// ROBLOX R15 RIG FACTORY (SUPPORTS UP TO 4 SIMULTANEOUS ACTORS)
// ============================================================
const boneOverlayMeshes = [];

function makeRobloxLimb(w, h, d, color, offsetY = 0, radius = 0.045) {
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.48, metalness: 0.02 });
  const mesh = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 4, radius), mat);
  mesh.position.y = offsetY;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function makeRobloxHeadMesh() {
  const pts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.18, 0.0),
    new THREE.Vector2(0.24, 0.03),
    new THREE.Vector2(0.265, 0.09),
    new THREE.Vector2(0.265, 0.43),
    new THREE.Vector2(0.24, 0.49),
    new THREE.Vector2(0.18, 0.52),
    new THREE.Vector2(0.0, 0.52),
  ];
  const geo = new THREE.LatheGeometry(pts, 32);
  const fc = document.createElement('canvas');
  fc.width = 512;
  fc.height = 256;
  const fctx = fc.getContext('2d');
  fctx.fillStyle = '#EAEAEA';
  fctx.fillRect(0, 0, fc.width, fc.height);
  const cx = 256;
  fctx.fillStyle = '#151515';
  fctx.beginPath(); fctx.ellipse(cx - 19, 112, 5.5, 12, 0, 0, Math.PI * 2); fctx.fill();
  fctx.beginPath(); fctx.ellipse(cx + 19, 112, 5.5, 12, 0, 0, Math.PI * 2); fctx.fill();
  fctx.strokeStyle = '#151515'; fctx.lineWidth = 5; fctx.lineCap = 'round';
  fctx.beginPath(); fctx.moveTo(cx - 20, 158); fctx.quadraticCurveTo(cx, 168, cx + 20, 158); fctx.stroke();

  const tex = new THREE.CanvasTexture(fc);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map: tex, roughness: 0.44 }));
  mesh.rotation.y = Math.PI;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function addBoneVisual(parent, length, dirY = -1, color = 0x94A3B8) {
  const g = new THREE.Group();
  const h = Math.abs(length);
  const r = Math.max(0.03, h * 0.13);
  const cone1 = new THREE.ConeGeometry(r, h * 0.22, 4);
  const cone2 = new THREE.ConeGeometry(r, h * 0.78, 4);
  const bMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.52, depthTest: false });
  const wMat = new THREE.MeshBasicMaterial({ color: 0x181816, wireframe: true, transparent: true, opacity: 0.72, depthTest: false });
  const m1 = new THREE.Mesh(cone1, bMat), m1w = new THREE.Mesh(cone1, wMat);
  const m2 = new THREE.Mesh(cone2, bMat), m2w = new THREE.Mesh(cone2, wMat);
  if (dirY > 0) {
    m1.rotation.x = Math.PI; m1.position.y = h * 0.11; m2.position.y = h * 0.22 + h * 0.39;
  } else {
    m1.position.y = -h * 0.11; m2.rotation.x = Math.PI; m2.position.y = -(h * 0.22 + h * 0.39);
  }
  m1w.position.copy(m1.position); m1w.rotation.copy(m1.rotation);
  m2w.position.copy(m2.position); m2w.rotation.copy(m2.rotation);
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 8), new THREE.MeshBasicMaterial({ color: 0xFDFCF9, depthTest: false }));
  for (const obj of [m1, m1w, m2, m2w, ball]) { obj.renderOrder = 10; g.add(obj); }
  parent.add(g);
  boneOverlayMeshes.push(g);
}

function createR15Actor(slotIndex) {
  const placeholderMeshes = [];
  const root = new THREE.Group();
  root.position.set(0, 1.00, 0);
  root.visible = slotIndex === 0;
  scene.add(root);

  const COL_SKIN = 0xEAEAEA;
  const COL_SHIRT = ACTOR_SHIRT_HEX[slotIndex % ACTOR_SHIRT_HEX.length];
  const COL_PANTS = 0x588CC4;

  const lowerTorso = new THREE.Group();
  const mLT = makeRobloxLimb(0.80, 0.24, 0.42, COL_SHIRT, 0.0, 0.04);
  lowerTorso.add(mLT); placeholderMeshes.push(mLT); root.add(lowerTorso);

  const upperTorso = new THREE.Group();
  upperTorso.position.set(0, 0.13, 0);
  const mUT = makeRobloxLimb(0.82, 0.62, 0.43, COL_SHIRT, 0.31, 0.048);
  upperTorso.add(mUT); placeholderMeshes.push(mUT); addBoneVisual(upperTorso, 0.56, 1, 0xCBD5E1);
  lowerTorso.add(upperTorso);

  const head = new THREE.Group();
  head.position.set(0, 0.63, 0);
  const mHead = makeRobloxHeadMesh();
  head.add(mHead); placeholderMeshes.push(mHead); addBoneVisual(head, 0.44, 1, 0xCBD5E1);
  upperTorso.add(head);

  // Character LEFT = +X, Character RIGHT = -X (when facing +Z camera)
  const leftUpperArm = new THREE.Group();
  leftUpperArm.position.set(0.42, 0.46, 0);
  const mLUA = makeRobloxLimb(0.40, 0.42, 0.41, COL_SKIN, -0.20, 0.045);
  leftUpperArm.add(mLUA); placeholderMeshes.push(mLUA); addBoneVisual(leftUpperArm, 0.40, -1, 0x60A5FA);
  upperTorso.add(leftUpperArm);

  const leftLowerArm = new THREE.Group();
  leftLowerArm.position.set(0, -0.41, 0);
  const mLLA = makeRobloxLimb(0.40, 0.32, 0.41, COL_SKIN, -0.16, 0.04);
  const mLH = makeRobloxLimb(0.39, 0.14, 0.40, COL_SKIN, -0.39, 0.038);
  leftLowerArm.add(mLLA, mLH); placeholderMeshes.push(mLLA, mLH); addBoneVisual(leftLowerArm, 0.42, -1, 0x60A5FA);
  leftUpperArm.add(leftLowerArm);

  const rightUpperArm = new THREE.Group();
  rightUpperArm.position.set(-0.42, 0.46, 0);
  const mRUA = makeRobloxLimb(0.40, 0.42, 0.41, COL_SKIN, -0.20, 0.045);
  rightUpperArm.add(mRUA); placeholderMeshes.push(mRUA); addBoneVisual(rightUpperArm, 0.40, -1, 0xCBD5E1);
  upperTorso.add(rightUpperArm);

  const rightLowerArm = new THREE.Group();
  rightLowerArm.position.set(0, -0.41, 0);
  const mRLA = makeRobloxLimb(0.40, 0.32, 0.41, COL_SKIN, -0.16, 0.04);
  const mRH = makeRobloxLimb(0.39, 0.14, 0.40, COL_SKIN, -0.39, 0.038);
  rightLowerArm.add(mRLA, mRH); placeholderMeshes.push(mRLA, mRH); addBoneVisual(rightLowerArm, 0.42, -1, 0xCBD5E1);
  rightUpperArm.add(rightLowerArm);

  const leftUpperLeg = new THREE.Group();
  leftUpperLeg.position.set(0.205, -0.12, 0);
  const mLUL = makeRobloxLimb(0.40, 0.42, 0.41, COL_PANTS, -0.21, 0.042);
  leftUpperLeg.add(mLUL); placeholderMeshes.push(mLUL); addBoneVisual(leftUpperLeg, 0.42, -1, 0xCBD5E1);
  lowerTorso.add(leftUpperLeg);

  const leftLowerLeg = new THREE.Group();
  leftLowerLeg.position.set(0, -0.42, 0);
  const mLLL = makeRobloxLimb(0.40, 0.32, 0.41, COL_PANTS, -0.16, 0.04);
  const mLF = makeRobloxLimb(0.40, 0.14, 0.41, COL_PANTS, -0.39, 0.038);
  leftLowerLeg.add(mLLL, mLF); placeholderMeshes.push(mLLL, mLF); addBoneVisual(leftLowerLeg, 0.42, -1, 0xCBD5E1);
  leftUpperLeg.add(leftLowerLeg);

  const rightUpperLeg = new THREE.Group();
  rightUpperLeg.position.set(-0.205, -0.12, 0);
  const mRUL = makeRobloxLimb(0.40, 0.42, 0.41, COL_PANTS, -0.21, 0.042);
  rightUpperLeg.add(mRUL); placeholderMeshes.push(mRUL); addBoneVisual(rightUpperLeg, 0.42, -1, 0xCBD5E1);
  lowerTorso.add(rightUpperLeg);

  const rightLowerLeg = new THREE.Group();
  rightLowerLeg.position.set(0, -0.42, 0);
  const mRLL = makeRobloxLimb(0.40, 0.32, 0.41, COL_PANTS, -0.16, 0.04);
  const mRF = makeRobloxLimb(0.40, 0.14, 0.41, COL_PANTS, -0.39, 0.038);
  rightLowerLeg.add(mRLL, mRF); placeholderMeshes.push(mRLL, mRF); addBoneVisual(rightLowerLeg, 0.42, -1, 0xCBD5E1);
  rightUpperLeg.add(rightLowerLeg);

  return attachRigHierarchy19({
    id: slotIndex,
    baseRootY: 1.00,
    lastHip2dX: 0.5,
    active: slotIndex === 0,
    customNodes: [],
    rig: {
      root, lowerTorso, upperTorso, head,
      leftUpperArm, leftLowerArm, rightUpperArm, rightLowerArm,
      leftUpperLeg, leftLowerLeg, rightUpperLeg, rightLowerLeg,
      placeholderMeshes,
    },
    quats: {
      lowerTorso: new THREE.Quaternion(),
      upperTorso: new THREE.Quaternion(),
      head: new THREE.Quaternion(),
      leftUpperArm: new THREE.Quaternion(),
      leftLowerArm: new THREE.Quaternion(),
      rightUpperArm: new THREE.Quaternion(),
      rightLowerArm: new THREE.Quaternion(),
      leftUpperLeg: new THREE.Quaternion(),
      leftLowerLeg: new THREE.Quaternion(),
      rightUpperLeg: new THREE.Quaternion(),
      rightLowerLeg: new THREE.Quaternion(),
    },
    pose: {
      rootPos: [0, 0, 0],
      lowerTorso: [0, 0, 0], upperTorso: [0, 0, 0], head: [0, 0, 0],
      leftUpperArm: [0, 0, 0], leftLowerArm: [0, 0, 0],
      rightUpperArm: [0, 0, 0], rightLowerArm: [0, 0, 0],
      leftUpperLeg: [0, 0, 0], leftLowerLeg: [0, 0, 0],
      rightUpperLeg: [0, 0, 0], rightLowerLeg: [0, 0, 0],
    },
  }, THREE);
}

const actors = Array.from({ length: MAX_SLOTS }, (_, i) => createR15Actor(i));

el.chkShowBones.addEventListener('change', () => {
  const vis = el.chkShowBones.checked;
  for (const bg of boneOverlayMeshes) bg.visible = vis;
});

function resizeThree() {
  const rect = el.threeContainer.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
new ResizeObserver(resizeThree).observe(el.threeContainer);
window.addEventListener('resize', resizeThree);
resizeThree();

// ============================================================
// MEDIAPIPE MULTI-PERSON POSE LANDMARKER HEAVY (UP TO 4 ACTORS)
// ============================================================
let visionFileset = null;
async function initPoseAI(maxPoses = 4) {
  try {
    el.aiDot.classList.remove('ready', 'error');
    el.aiStatusText.textContent = `Đang khởi tạo Multi-Pose (${maxPoses} người · GPU RTX)...`;
    const { FilesetResolver, PoseLandmarker } = await loadMediaPipeVision();
    if (!visionFileset) {
      visionFileset = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );
    }
    const modelUrl =
      'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task';
    if (poseLandmarker) {
      try { poseLandmarker.close(); } catch {}
    }
    try {
      poseLandmarker = await PoseLandmarker.createFromOptions(visionFileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses: maxPoses,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
      el.aiStatusText.textContent = `Multi-Pose 3D (${maxPoses} người) Sẵn Sàng (GPU RTX)`;
    } catch {
      poseLandmarker = await PoseLandmarker.createFromOptions(visionFileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: maxPoses,
      });
      el.aiStatusText.textContent = `Multi-Pose 3D (${maxPoses} người) Sẵn Sàng (CPU)`;
    }
    el.aiDot.classList.add('ready');
  } catch (err) {
    console.error(err);
    el.aiDot.classList.add('error');
    el.aiStatusText.textContent = 'Lỗi tải AI (kiểm tra kết nối mạng)';
  }
}
initPoseAI(parseInt(el.selMaxActors.value, 10) || 4);
el.selMaxActors.addEventListener('change', () => {
  initPoseAI(parseInt(el.selMaxActors.value, 10) || 4);
});

async function pollServerGpuHealth() {
  try {
    const res = await fetch('/api/health');
    const h = await res.json();
    if (h.ok) {
      if (h.rtmw3d === 'ready') {
        serverEngineLabel = `RTMW3D-X v7.0 RSI · ${h.device || 'GPU'}`;
        if (typeof h.rsi_best_z === 'number') activeZScale = Math.max(0.85, h.rsi_best_z);
        el.aiDot.classList.remove('error');
        el.aiDot.classList.add('ready');
        const stageVi = { LOCK: 'Khóa Z', CALIBRATE: 'Đang đo sâu', FLEX: 'Linh hoạt' };
        const depthBit = h.depth_stage ? ` · Sâu ${stageVi[h.depth_stage] || h.depth_stage} (${h.depth_clips || 0} clip)` : '';
        const shortStatus = h.depth_stage ? `GPU · ${stageVi[h.depth_stage] || 'sâu'}` : 'GPU sẵn sàng';
        el.aiStatusText.textContent = shortStatus;
        el.aiStatusText.title = `Sẵn sàng · ${h.device || 'GPU'}${h.depth_v2 ? ' + chiều sâu' : ''} · ${h.rsi_runs || 0} lần học${depthBit}`;
      } else if (h.rtmw3d === 'loading') {
        el.aiStatusText.textContent = 'Đang nạp RTMW3D-X lên GPU RTX 3050 (chờ 5s)...';
        setTimeout(pollServerGpuHealth, 1500);
      }
      if (el.smplStatusHint) {
        const smplUi = formatSmplHealthStatus(h.smpl);
        el.smplStatusHint.textContent = smplUi.text;
        el.smplStatusHint.title = smplUi.title;
      }
    }
  } catch {}
}
pollServerGpuHealth();

// ============================================================
// 3D MATH HELPERS & SCENE MOOD SAMPLER (SOLVER DELEGATED TO studio_bridge.js / rig_solver.js)
// ============================================================
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;
const rad2deg = (r) => Math.round((r * 180) / Math.PI);
const safeNum = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);
const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const ID_QUAT = new THREE.Quaternion();

function quatDownWithFace(dirLocal, frontHint) {
  const down = dirLocal.clone().normalize();
  if (DOWN_VEC.dot(down) < -0.96) {
    down.y = 0.96;
    if (Math.hypot(down.x, down.z) < 0.08) down.z = 0.28;
    down.normalize();
  }
  const up = down.clone().negate();
  let front = (frontHint || new THREE.Vector3(0, 0, 1)).clone();
  front.addScaledVector(up, -front.dot(up));
  if (front.lengthSq() < 1e-6) {
    const alt = Math.abs(up.z) < 0.85 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
    front.copy(alt).addScaledVector(up, -alt.dot(up));
  }
  front.normalize();
  const xAxis = new THREE.Vector3().crossVectors(up, front).normalize();
  const zAxis = new THREE.Vector3().crossVectors(xAxis, up).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, up, zAxis));
}

// Auto-sample dominant environment lighting colors from video frame
function sampleSceneMoodFromVideo(nowSec) {
  if (!el.chkAutoMood.checked || loadedSceneSet || nowSec - lastMoodSampleTime < 0.5) return;
  lastMoodSampleTime = nowSec;
  try {
    moodCtx.drawImage(el.refVideo, 0, 0, 32, 18);
    const data = moodCtx.getImageData(0, 0, 32, 18).data;
    const avgBand = (yStart, yEnd) => {
      let r = 0, g = 0, b = 0, n = 0;
      for (let y = yStart; y < yEnd; y++) {
        for (let x = 0; x < 32; x++) {
          const i = (y * 32 + x) * 4;
          r += data[i]; g += data[i + 1]; b += data[i + 2]; n++;
        }
      }
      return new THREE.Color(r / (n * 255), g / (n * 255), b / (n * 255));
    };
    const topCol = avgBand(0, 5);
    const botCol = avgBand(13, 18);
    // Keep colors soft & pleasant (blend movie color with active dark/light studio base)
    moodColors.sky.setHex(isDarkTheme ? 0x1A1917 : 0xF5F2EB).lerp(topCol, isDarkTheme ? 0.25 : 0.42);
    moodColors.floor.setHex(isDarkTheme ? 0x22201D : 0xEDE8DF).lerp(botCol, isDarkTheme ? 0.22 : 0.38);
    moodColors.keyLight.setHex(0xFFF7EB).lerp(topCol, 0.28);
    scene.background.lerp(moodColors.sky, 0.25);
    floor.material.color.lerp(moodColors.floor, 0.25);
    keyLight.color.lerp(moodColors.keyLight, 0.25);
  } catch {}
}

const actorTracks = Array.from({ length: MAX_SLOTS }, (_, slot) => ({
  slot, x: 0.5, y: 0.55, h: 0.4, misses: 99, used: false,
}));
function detAnchor(lm2d) {
  const vis = (i) => lm2d?.[i]?.visibility ?? 0;
  const hasH = vis(23) > 0.3 && vis(24) > 0.3;
  const hasS = vis(11) > 0.3 && vis(12) > 0.3;
  const x = hasH ? (lm2d[23].x + lm2d[24].x) * 0.5 : hasS ? (lm2d[11].x + lm2d[12].x) * 0.5 : 0.5;
  const y = hasH ? (lm2d[23].y + lm2d[24].y) * 0.5 : hasS ? (lm2d[11].y + lm2d[12].y) * 0.5 : 0.55;
  let minY = 1, maxY = 0, n = 0;
  for (const pt of lm2d || []) {
    if ((pt?.visibility ?? 0) > 0.3) {
      minY = Math.min(minY, pt.y);
      maxY = Math.max(maxY, pt.y);
      n++;
    }
  }
  return { x, y, h: n ? Math.max(0.05, maxY - minY) : 0.3 };
}
function assignActorSlots(dets, isCut, maxAllowed) {
  if (isCut) actorTracks.forEach((t) => { t.used = false; t.misses = 99; });
  const feats = dets.map((d) => ({ ...d, ...detAnchor(d.lm2d) }));
  const usedDet = new Set();
  const usedSlot = new Set();
  const slotOf = new Array(MAX_SLOTS).fill(null);
  const pairs = [];
  for (const t of actorTracks) {
    if (!t.used || t.misses >= 5 || t.slot >= maxAllowed) continue;
    feats.forEach((f, i) => {
      const scale = Math.max(0.08, t.h);
      const dx = (f.x - t.x) / scale;
      const dy = (f.y - t.y) / scale;
      const dh = (f.h - t.h) / scale;
      pairs.push({ slot: t.slot, i, cost: dx * dx + dy * dy + 0.85 * dh * dh });
    });
  }
  pairs.sort((a, b) => a.cost - b.cost);
  for (const pair of pairs) {
    if (pair.cost > 0.62 || usedSlot.has(pair.slot) || usedDet.has(pair.i)) continue;
    usedSlot.add(pair.slot);
    usedDet.add(pair.i);
    slotOf[pair.slot] = feats[pair.i];
  }
  const free = [];
  for (let s = 0; s < maxAllowed; s++) if (!usedSlot.has(s)) free.push(s);
  feats.filter((_, i) => !usedDet.has(i)).sort((a, b) => a.x - b.x).forEach((f, k) => {
    if (k < free.length) slotOf[free[k]] = f;
  });
  for (const t of actorTracks) {
    const hit = slotOf[t.slot];
    if (hit) {
      t.x = hit.x;
      t.y = hit.y;
      t.h = hit.h;
      t.misses = 0;
      t.used = true;
    } else if (t.used) {
      t.misses += 1;
      if (t.misses > 5) t.used = false;
    }
  }
  return slotOf;
}
function processMultiPoseResult(result, opts = {}) {
  const isSmpl = isSmplRawFrame(result);
  const count = isSmpl
    ? (result.actors ? result.actors.length : 0)
    : (result.worldLandmarks ? result.worldLandmarks.length : 0);
  if (count === 0) return null;

  const smoothVal = parseFloat(el.smoothRange.value);
  const snapInstant = Boolean(opts.snapInstant || smoothVal <= 0.01);
  const alpha = snapInstant ? 1.0 : clamp(1 - smoothVal, 0.22, 1.0);
  const maxAllowed = Math.min(MAX_SLOTS, parseInt(el.selMaxActors.value, 10) || 4);
  const nUse = Math.min(count, maxAllowed);
  if (nUse > maxDetectedActors) maxDetectedActors = nUse;

  let slotOf = null;
  if (!isSmpl) {
    const backendIds = Array.isArray(result.actor_ids) && result.actor_ids.length >= nUse ? result.actor_ids : null;
    const dets = [];
    for (let i = 0; i < nUse; i++) {
      dets.push({
        idx: i,
        actor_id: backendIds ? backendIds[i] : undefined,
        wlm: result.worldLandmarks[i],
        lm2d: result.landmarks[i],
        footLock: (result.footLock || [])[i] || null,
        rigSignals: (result.rigSignals || [])[i] || null,
      });
    }
    slotOf = backendIds
      ? assignSlotsFromBackendIds(dets, actorTracks, maxAllowed, Boolean(opts.isCut))
      : assignActorSlots(dets, Boolean(opts.isCut), maxAllowed);
  }

  const oneEuro = getOneEuroParams(el.oneEuroRange?.value ?? 0.5);
  const footLockIk = el.chkFootLockIk ? el.chkFootLockIk.checked : true;
  const solved = solveFrameActorsV2(actors, result, {
    maxAllowed,
    slotOf,
    actorTracks,
    alpha,
    snapInstant,
    isCut: Boolean(opts.isCut),
    zScale: activeZScale,
    footLockIk,
    oneEuro,
    tOverride: opts.tOverride,
    fps: opts.fps,
  });
  if (!solved || !solved.solvedMeta.length) return null;

  const { solvedMeta, actorSnapshots, avgConf } = solved;

  // Enforce clean R15 arm-span clearance (2.15m X) + 3D stage depth separation (Z) for monocular keypoints
  if (!isSmpl && solvedMeta.length > 1) {
    const minSep = 2.15;
    const ordered = [...solvedMeta].sort((a, b) => actors[a.slot].pose.rootPos[0] - actors[b.slot].pose.rootPos[0]);
    for (let i = 1; i < ordered.length; i++) {
      const prevM = ordered[i - 1];
      const curM = ordered[i];
      const prevA = actors[prevM.slot];
      const curA = actors[curM.slot];
      const dx = curA.pose.rootPos[0] - prevA.pose.rootPos[0];
      if (dx < minSep) {
        const push = (minSep - dx) * 0.5;
        prevA.pose.rootPos[0] -= push;
        curA.pose.rootPos[0] += push;
        prevA.rig.root.position.x = prevA.pose.rootPos[0];
        curA.rig.root.position.x = curA.pose.rootPos[0];
      }
      const hDiff = prevM.hRatio - curM.hRatio;
      const dzCur = prevA.pose.rootPos[2] - curA.pose.rootPos[2];
      const sizeRatio = Math.max(prevM.hRatio, curM.hRatio) / Math.max(0.08, Math.min(prevM.hRatio, curM.hRatio));
      if (sizeRatio > 1.18 || Math.abs(dzCur) < 0.28) {
        const targetGap = sizeRatio > 1.18 ? clamp((sizeRatio - 1) * 2.6, 0.45, 1.8) : clamp(Math.abs(hDiff) * 2.2, 0.30, 0.75);
        const sign = hDiff >= 0 ? 1 : -1;
        const midZ = 0.5 * (prevA.pose.rootPos[2] + curA.pose.rootPos[2]);
        prevA.pose.rootPos[2] = midZ + sign * targetGap * 0.5;
        curA.pose.rootPos[2] = midZ - sign * targetGap * 0.5;
        prevA.rig.root.position.z = prevA.pose.rootPos[2];
        curA.rig.root.position.z = curA.pose.rootPos[2];
      }
    }
    for (const snap of actorSnapshots) {
      snap.pose.rootPos = [...actors[snap.id].pose.rootPos];
    }
  }

  // Group Framing for Auto-Camera across ALL visible actors in 3D space
  let gMinX = 1, gMaxX = 0, gMinY = 1, gMaxY = 0;
  let sumX = 0, sumZ = 0;
  for (const m of solvedMeta) {
    if (m.minX < gMinX) gMinX = m.minX; if (m.maxX > gMaxX) gMaxX = m.maxX;
    if (m.minY < gMinY) gMinY = m.minY; if (m.maxY > gMaxY) gMaxY = m.maxY;
    sumX += actors[m.slot].pose.rootPos[0];
    sumZ += actors[m.slot].pose.rootPos[2];
  }
  const avgX = sumX / solvedMeta.length;
  const avgZ = sumZ / solvedMeta.length;
  const hRatio = clamp(gMaxY - gMinY, 0.15, 1.0);
  const anyShoulders = solvedMeta.some((m) => m.hasShoulders);
  const anyHips = solvedMeta.some((m) => m.hasHips);
  const anyFeet = solvedMeta.some((m) => m.hasFeet);
  const maxShW = Math.max(...solvedMeta.map((m) => m.shWidth2d || 0), 0.18);
  const maxTorsoH = Math.max(...solvedMeta.map((m) => m.torsoH2d || 0), 0.20);

  let targetShot = 'MEDIUM SHOT';
  let targetDist = 3.8;
  let targetFocal = 50;
  let targetTiltY = 1.36;
  let targetLookY = 1.22;

  if (solvedMeta.length > 1) {
    targetShot = `GROUP (${solvedMeta.length}P)`;
    targetDist = 4.9 + (solvedMeta.length - 1) * 0.85;
    targetFocal = 35;
    targetTiltY = 1.24;
    targetLookY = 1.08;
  } else if (!anyShoulders && !anyHips) {
    targetShot = 'EXTREME CLOSE-UP';
    targetDist = 1.75;
    targetFocal = 85;
    targetTiltY = 1.66;
    targetLookY = 1.62;
  } else if (anyShoulders && !anyHips) {
    targetShot = 'MEDIUM CLOSE-UP';
    targetDist = clamp(0.95 / maxShW, 2.15, 3.10);
    targetFocal = 65;
    targetTiltY = 1.54;
    targetLookY = 1.46;
  } else if (anyHips && !anyFeet) {
    targetShot = 'MEDIUM SHOT';
    targetDist = clamp(1.25 / maxTorsoH, 3.15, 4.20);
    targetFocal = 50;
    targetTiltY = 1.36;
    targetLookY = 1.22;
  } else {
    targetShot = isSmpl ? 'SMPL FULL SHOT' : (hRatio < 0.58 ? 'WIDE SHOT' : 'FULL SHOT');
    targetDist = clamp(3.35 / Math.max(0.35, hRatio), 4.50, 6.60);
    targetFocal = 38;
    targetTiltY = 1.18;
    targetLookY = 1.02;
  }

  const camAlpha = snapInstant ? 1.0 : Math.min(alpha * 0.65, 0.35);
  smoothedCam.shotType = targetShot;
  smoothedCam.distZ = lerp(smoothedCam.distZ, targetDist + Math.max(0, avgZ), camAlpha);
  smoothedCam.focal = lerp(smoothedCam.focal, targetFocal, camAlpha);
  smoothedCam.targetX = lerp(smoothedCam.targetX, avgX, camAlpha);
  smoothedCam.targetZ = lerp(smoothedCam.targetZ, avgZ, camAlpha);
  smoothedCam.panX = lerp(smoothedCam.panX, avgX * 0.85, camAlpha);
  smoothedCam.tiltY = lerp(smoothedCam.tiltY, targetTiltY, camAlpha);
  smoothedCam.lookY = lerp(smoothedCam.lookY ?? 1.15, targetLookY, camAlpha);

  if (el.chkAutoCam.checked) {
    camera.position.set(smoothedCam.panX, smoothedCam.tiltY, smoothedCam.distZ);
    camera.lookAt(smoothedCam.targetX, smoothedCam.lookY, smoothedCam.targetZ);
    camera.fov = clamp(2 * Math.atan(24 / (2 * smoothedCam.focal)) * (180 / Math.PI) * 1.15, 22, 62);
    camera.updateProjectionMatrix();
  }

  // Telemetry & Multi-Skeleton Overlay
  const a0 = actors[solvedMeta[0].slot] || actors[0];
  el.mShotType.textContent = smoothedCam.shotType;
  el.mFocal.textContent = `${Math.round(smoothedCam.focal)}mm`;
  el.mConfidence.textContent = `${solvedMeta.length} người · Z:${a0.pose.rootPos[2].toFixed(1)}m`;
  el.mTorso.textContent = `${rad2deg(a0.pose.lowerTorso[0])}°/${rad2deg(a0.pose.lowerTorso[1])}°`;
  el.mArms.textContent = `${rad2deg(a0.pose.leftUpperArm[0])}° / ${rad2deg(a0.pose.rightUpperArm[0])}°`;
  el.mCam.textContent = `${smoothedCam.panX.toFixed(1)} / ${Math.round(smoothedCam.focal)}mm`;

  drawMultiOverlay(solvedMeta);
  if (!opts.skipMood) sampleSceneMoodFromVideo(opts.tOverride ?? el.refVideo.currentTime ?? 0);

  const tNow = opts.tOverride !== undefined ? Number(opts.tOverride.toFixed(3)) : Number((el.refVideo.currentTime || 0).toFixed(3));
  const frameOut = {
    t: tNow,
    cut: Boolean(opts.isCut),
    source: solved.source,
    conf: Number(avgConf.toFixed(3)),
    pose: actorSnapshots[0].pose,
    actors: actorSnapshots,
    solvedMeta,
    cam: {
      panX: Number(smoothedCam.panX.toFixed(3)),
      tiltY: Number(smoothedCam.tiltY.toFixed(3)),
      lookY: Number((smoothedCam.lookY ?? 1.15).toFixed(3)),
      distZ: Number(smoothedCam.distZ.toFixed(3)),
      targetX: Number(smoothedCam.targetX.toFixed(3)),
      targetZ: Number(smoothedCam.targetZ.toFixed(3)),
      focal: Math.round(smoothedCam.focal),
      shotType: smoothedCam.shotType,
    },
  };

  lastRawResult = {
    t: frameOut.t,
    conf: frameOut.conf,
    actorCount: actorSnapshots.length,
    actorsDeg: actorSnapshots.map((a) => ({
      id: a.id,
      rootPos: a.pose.rootPos.map((n) => Number(n.toFixed(3))),
      jointsDeg: Object.fromEntries(
        Object.entries(a.pose)
          .filter(([k]) => k !== 'rootPos')
          .map(([k, v]) => [k, v.map((r) => rad2deg(r))])
      ),
    })),
    cam: frameOut.cam,
  };
  return frameOut;
}

const BONE_PAIRS = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [24, 26], [26, 28],
];

function getContainedMediaRect(cw, ch) {
  let mw = 0, mh = 0;
  if (currentMediaKind === 'video' && el.refVideo.videoWidth > 0) {
    mw = el.refVideo.videoWidth; mh = el.refVideo.videoHeight;
  } else if (el.refImage.naturalWidth > 0) {
    mw = el.refImage.naturalWidth; mh = el.refImage.naturalHeight;
  }
  if (!mw || !mh) return { ox: 0, oy: 0, rw: cw, rh: ch };
  const scale = Math.min(cw / mw, ch / mh);
  const rw = mw * scale, rh = mh * scale;
  return { ox: (cw - rw) * 0.5, oy: (ch - rh) * 0.5, rw, rh };
}

function drawMultiOverlay(solvedMeta) {
  const cw = (el.overlayCanvas.width = el.overlayCanvas.clientWidth || 640);
  const ch = (el.overlayCanvas.height = el.overlayCanvas.clientHeight || 360);
  ctx.clearRect(0, 0, cw, ch);
  const { ox, oy, rw, rh } = getContainedMediaRect(cw, ch);

  for (const m of solvedMeta) {
    if (!m.lm2d) continue;
    const col = ACTOR_COLORS[m.slot % ACTOR_COLORS.length];
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(ox + m.minX * rw, oy + m.minY * rh, (m.maxX - m.minX) * rw, (m.maxY - m.minY) * rh);
    ctx.setLineDash([]);

    ctx.fillStyle = col;
    ctx.fillRect(ox + m.minX * rw, Math.max(0, oy + m.minY * rh - 16), 34, 15);
    ctx.fillStyle = '#181816';
    ctx.font = 'bold 10px monospace';
    ctx.fillText(`A${m.slot + 1}`, ox + m.minX * rw + 6, Math.max(11, oy + m.minY * rh - 5));

    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    for (const [a, b] of BONE_PAIRS) {
      const pa = m.lm2d[a], pb = m.lm2d[b];
      if ((pa.visibility ?? 1) > 0.34 && (pb.visibility ?? 1) > 0.34) {
        ctx.beginPath();
        ctx.moveTo(ox + pa.x * rw, oy + pa.y * rh);
        ctx.lineTo(ox + pb.x * rw, oy + pb.y * rh);
        ctx.stroke();
      }
    }
    ctx.fillStyle = '#FDFCF9';
    for (const idx of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      const p = m.lm2d[idx];
      if ((p.visibility ?? 1) > 0.34) {
        ctx.beginPath(); ctx.arc(ox + p.x * rw, oy + p.y * rh, 3.0, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
}

// ============================================================
// AI-IMAGINED 3D SCENE ENVIRONMENT BUILDER (scene_set.json)
// ============================================================
function renderSceneSet(setData) {
  while (sceneSetGroup.children.length) {
    sceneSetGroup.remove(sceneSetGroup.children[0]);
  }
  loadedSceneSet = setData || null;
  if (!setData) return;

  if (setData.world) {
    if (setData.world.skyColor) scene.background = new THREE.Color(setData.world.skyColor);
    if (setData.world.floorColor) floor.material.color = new THREE.Color(setData.world.floorColor);
    if (setData.world.keyLightColor) keyLight.color = new THREE.Color(setData.world.keyLightColor);
    if (setData.world.fogColor && setData.world.fogDensity) {
      scene.fog = new THREE.FogExp2(setData.world.fogColor, setData.world.fogDensity);
    } else {
      scene.fog = null;
    }
  }

  for (const prop of setData.props || []) {
    const pos = prop.pos || [0, 0.5, -2];
    const sz = prop.size || [1, 1, 1];
    if (prop.type === 'point_light') {
      const pl = new THREE.PointLight(prop.color || '#FFF3D6', prop.energy || 2.5, prop.distance || 10);
      pl.position.set(pos[0], pos[1], pos[2]);
      sceneSetGroup.add(pl);
      continue;
    }
    let geo;
    if (prop.type === 'cylinder') geo = new THREE.CylinderGeometry(sz[0] * 0.5, sz[0] * 0.5, sz[1], 24);
    else if (prop.type === 'sphere') geo = new THREE.SphereGeometry(sz[0] * 0.5, 20, 20);
    else geo = new RoundedBoxGeometry(sz[0], sz[1], sz[2], 3, Math.min(0.06, Math.min(...sz) * 0.12));

    const mat = new THREE.MeshStandardMaterial({
      color: prop.color || '#D6D1C4',
      roughness: prop.roughness ?? 0.65,
      metalness: prop.metalness ?? 0.05,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    if (prop.rotY) mesh.rotation.y = (prop.rotY * Math.PI) / 180;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    sceneSetGroup.add(mesh);
  }
}

async function loadSceneSetFromServer(notify = false) {
  try {
    const res = await fetch('/api/scene_set');
    const out = await res.json();
    if (out.ok && out.scene_set) {
      renderSceneSet(out.scene_set);
      if (notify) {
        el.logLine.textContent = `Đã nạp Bối Cảnh 3D "${out.scene_set.name || 'AI Scene'}" (${(out.scene_set.props || []).length} vật thể 3D)!`;
      }
    } else if (notify) {
      el.logLine.textContent = 'Chưa có scene_set.json. Hãy quét video rồi nhắn AI "dựng bối cảnh 3D từ log"!';
    }
  } catch (err) {
    console.warn('Scene set load err:', err);
  }
}
loadSceneSetFromServer(false);
el.btnReloadSceneSet.addEventListener('click', () => loadSceneSetFromServer(true));

// ============================================================
// DIAGNOSTIC SNAPSHOTTER & ROBLOX BRIDGE SYNC
// ============================================================
function loadImgPromise(src) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

const snapshotSideCam = new THREE.PerspectiveCamera(36, 16 / 9, 0.1, 100);
async function captureSideBySideSnapshot(tSec, previewUrl = null, solvedMeta = null, includeSideView = false) {
  const c = document.createElement('canvas');
  c.width = includeSideView ? 1440 : 960;
  c.height = includeSideView ? 540 : 270;
  const g = c.getContext('2d');
  g.fillStyle = '#181816';
  g.fillRect(0, 0, c.width, c.height);
  try {
    let mediaEl = null;
    let mw = 480, mh = 270;
    if (previewUrl) {
      mediaEl = await loadImgPromise(previewUrl);
      if (mediaEl) { mw = mediaEl.naturalWidth || 480; mh = mediaEl.naturalHeight || 270; }
    } else if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {
      if (Math.abs(el.refVideo.currentTime - tSec) > 0.03 && Number.isFinite(el.refVideo.duration)) {
        await new Promise((resolve) => {
          let done = false;
          const finish = () => { if (!done) { done = true; el.refVideo.removeEventListener('seeked', finish); resolve(); } };
          el.refVideo.addEventListener('seeked', finish, { once: true });
          el.refVideo.currentTime = Math.min(el.refVideo.duration, Math.max(0, tSec));
          setTimeout(finish, 180);
        });
      }
      mediaEl = el.refVideo;
      mw = el.refVideo.videoWidth || 480; mh = el.refVideo.videoHeight || 270;
    } else if (el.refImage.naturalWidth > 0) {
      mediaEl = el.refImage;
      mw = el.refImage.naturalWidth; mh = el.refImage.naturalHeight;
    }
    if (mediaEl) {
      const sc = Math.min(480 / mw, 270 / mh);
      const dw = mw * sc, dh = mh * sc;
      const dx = (480 - dw) * 0.5, dy = (270 - dh) * 0.5;
      g.drawImage(mediaEl, dx, dy, dw, dh);
      if (solvedMeta) {
        for (const m of solvedMeta) {
          if (!m.lm2d) continue;
          const col = ACTOR_COLORS[m.slot % ACTOR_COLORS.length];
          g.strokeStyle = col; g.lineWidth = 1.6;
          for (const [a, b] of BONE_PAIRS) {
            const pa = m.lm2d[a], pb = m.lm2d[b];
            if ((pa.visibility ?? 0) > 0.34 && (pb.visibility ?? 0) > 0.34) {
              g.beginPath(); g.moveTo(dx + pa.x * dw, dy + pa.y * dh); g.lineTo(dx + pb.x * dw, dy + pb.y * dh); g.stroke();
            }
          }
        }
      } else {
        g.drawImage(el.overlayCanvas, 0, 0, 480, 270);
      }
    }
    scene.updateMatrixWorld(true);
    renderer.render(scene, camera);
    g.drawImage(renderer.domElement, 480, 0, 480, 270);
    if (includeSideView) {
      let cx = 0, cy = 0, cz = 0, cnt = 0;
      const xs = [], zs = [];
      for (let s = 0; s < MAX_SLOTS; s++) {
        if (!actors[s].active) continue;
        const p = actors[s].rig.root.position;
        cx += p.x; cy += p.y; cz += p.z; cnt++;
        xs.push(p.x); zs.push(p.z);
      }
      if (cnt > 0) { cx /= cnt; cy /= cnt; cz /= cnt; }
      const spanX = xs.length > 1 ? (Math.max(...xs) - Math.min(...xs)) : 0;
      const spanZ = zs.length > 1 ? (Math.max(...zs) - Math.min(...zs)) : 0;
      const spanMax = Math.max(spanX, spanZ);
      const distSide = Math.max(4.8, 4.2 + spanZ * 1.9);
      const distTop = Math.max(5.2, 4.4 + spanMax * 1.6);
      const distLow = Math.max(4.4, 3.8 + spanX * 1.5);
      const renderView = (pos, look, dx, dy, label) => {
        snapshotSideCam.position.set(pos[0], pos[1], pos[2]);
        snapshotSideCam.lookAt(look[0], look[1], look[2]);
        snapshotSideCam.updateProjectionMatrix();
        renderer.render(scene, snapshotSideCam);
        g.drawImage(renderer.domElement, dx, dy, 480, 270);
        g.fillStyle = 'rgba(24,24,22,0.84)';
        g.fillRect(dx + 8, dy + 8, Math.max(128, label.length * 7.8 + 14), 22);
        g.fillStyle = '#FDFCF9';
        g.font = '12px monospace';
        g.fillText(label, dx + 14, dy + 23);
      };
      // Hàng trên: [Video 2D] [3D Chính diện] [3D Bên phải +X]
      renderView([cx + distSide, cy + 1.35, cz], [cx, cy + 1.05, cz], 960, 0, '3D Ben phai (+X)');
      // Hàng dưới: [3D Bên trái -X] [3D Từ trên +Y] [3D Góc thấp/dưới]
      renderView([cx - distSide, cy + 1.35, cz], [cx, cy + 1.05, cz], 0, 270, '3D Ben trai (-X)');
      renderView([cx, cy + distTop, cz + 0.12], [cx, cy + 1.0, cz], 480, 270, '3D Tu tren (+Y)');
      renderView([cx, cy + 0.22, cz + distLow], [cx, cy + 1.35, cz], 960, 270, '3D Goc thap (duoi)');
      renderer.render(scene, camera);
      g.fillStyle = 'rgba(24,24,22,0.84)';
      g.fillRect(488, 8, 128, 22);
      g.fillStyle = '#FDFCF9';
      g.font = '12px monospace';
      g.fillText('3D Chinh dien', 494, 23);
    }
    g.fillStyle = 'rgba(24,24,22,0.82)';
    g.fillRect(8, 8, 360, 24);
    g.fillStyle = '#FDFCF9';
    g.font = '12px monospace';
    g.fillText(`t=${tSec.toFixed(2)}s | ${el.selEngine.value.toUpperCase()} | ${smoothedCam.shotType}`, 14, 24);
  } catch {}
  return { t: Number(tSec.toFixed(2)), image_b64: c.toDataURL('image/png') };
}

async function uploadDiagnosticLog(manual = false) {
  if (manual && diagSnapshots.length === 0 && lastRawResult) {
    diagSnapshots.push(await captureSideBySideSnapshot(el.refVideo.currentTime || 0));
    diagSampleFrames.push(lastRawResult);
  }
  try {
    const res = await fetch('/api/save_diagnostic_log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scene: currentVideoName,
        engine: el.selEngine.value === 'rtmw3d' ? serverEngineLabel : 'MediaPipe Live GPU',
        video_size: [el.refVideo.videoWidth || el.refImage.naturalWidth || 0, el.refVideo.videoHeight || el.refImage.naturalHeight || 0],
        total_frames: capturedFrames.length,
        max_actors: maxDetectedActors,
        settings: {
          smooth: parseFloat(el.smoothRange.value),
          scanFps: parseInt(el.selScanFps.value, 10) || 20,
          trimStart: parseFloat(el.trimStart.value) || 0,
          trimEnd: parseFloat(el.trimEnd.value) || 0,
          autoCam: el.chkAutoCam.checked,
          autoMood: el.chkAutoMood.checked,
          snappy: el.chkSnappy.checked,
          shorts: el.chkShorts.checked,
        },
        anomalies: diagAnomalies.slice(0, 30),
        rsi_report: lastRsiReport,
        sample_frames: diagSampleFrames.slice(0, 20),
        snapshots: diagSnapshots.slice(0, 5),
      }),
    });
    const out = await res.json();
    if (out.ok) {
      el.logLine.textContent = `Đã lưu Log (${out.snapshots} ảnh so sánh + JSON) vào workspace_data/! Nhắn AI "đọc log sửa chuẩn & dựng bối cảnh 3D".`;
    }
  } catch {}
}

function buildCompactPayload() {
  return buildMocapV2Payload(capturedFrames, {
    scene: currentVideoName,
    maxActors: maxDetectedActors,
    isShorts: el.chkShorts.checked,
    snappy: el.chkSnappy.checked,
  });
}

async function syncToRobloxBridge() {
  try {
    await fetch('/api/save_mocap', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildCompactPayload()),
    });
  } catch {}
}

// ============================================================
// MAIN RENDER & 60 FPS FRAME-LOCKED SLERP PLAYBACK LOOP
// ============================================================
const tmpQ = new THREE.Quaternion();

function renderInterpolatedRtmFrame(tSec) {
  const n = rtmPlaybackSeq.length;
  if (n === 0) return;
  let i0 = 0;
  for (let i = 0; i < n; i++) {
    if (rtmPlaybackSeq[i].t <= tSec) i0 = i;
    else break;
  }
  const f0 = rtmPlaybackSeq[i0];
  const f1 = i0 + 1 < n ? rtmPlaybackSeq[i0 + 1] : null;

  if (f0.preview && currentMediaKind !== 'video' && el.refImage.src !== f0.preview) {
    el.refImage.src = f0.preview;
  }

  const gap = f1 ? (f1.t - f0.t) : 99;
  // 12 fps samples are ~0.08s apart. Blending those gaps made a low-frame video look fluid.
  const canBlend = Boolean(f1 && !f1.cut && gap > 0.001 && gap <= 0.05 && tSec >= f0.t);
  const u = canBlend ? clamp((tSec - f0.t) / gap, 0, 1) : 0;

  // Apply exact interpolated Quaternions & 3D positions to all active actors (zero double-smoothing lag!)
  const aMap0 = new Map((f0.actors || []).map((a) => [a.id, a]));
  const aMap1 = canBlend ? new Map((f1.actors || []).map((a) => [a.id, a])) : new Map();

  for (let s = 0; s < MAX_SLOTS; s++) {
    const a0 = aMap0.get(s);
    if (!a0) {
      actors[s].rig.root.visible = false;
      actors[s].active = false;
      continue;
    }
    const a1 = aMap1.get(s);
    const rig = actors[s].rig;
    for (const k of JOINT_KEYS) {
      if (!rig[k]) continue;
      if (a1 && a0.quats?.[k] && a1.quats?.[k]) {
        tmpQ.copy(a0.quats[k]).slerp(a1.quats[k], u);
      } else if (a0.quats?.[k]) {
        tmpQ.copy(a0.quats[k]);
      } else {
        tmpQ.identity();
      }
      rig[k].quaternion.copy(tmpQ);
    }
    computeScapulaFollow(rig);
    const p0 = a0.pose.rootPos || [0, 0, 0];
    const p1 = a1?.pose?.rootPos || p0;
    const footLockOn = el.chkFootLockIk ? el.chkFootLockIk.checked : true;
    const planted = (a) => Boolean(footLockOn && a?.footLock && (a.footLock.contactL || a.footLock.contactR) && (a.footLock.blend ?? 1) > 0.45);
    const holdFeet = Boolean(a1 && planted(a0) && planted(a1));
    const slide = holdFeet ? u * 0.12 : u;
    rig.root.position.set(
      lerp(p0[0], p1[0], slide),
      actors[s].baseRootY + (holdFeet ? Math.min(p0[1], p1[1]) : lerp(p0[1], p1[1], u)),
      lerp(p0[2], p1[2], slide)
    );
    rig.root.visible = true;
    actors[s].active = true;
  }

  if (el.chkAutoCam.checked && f0.cam) {
    const c0 = f0.cam, c1 = canBlend && f1.cam ? f1.cam : c0;
    const px = lerp(c0.panX, c1.panX, u);
    const ty = lerp(c0.tiltY, c1.tiltY, u);
    const ly = lerp(c0.lookY ?? (ty - 0.15), c1.lookY ?? (ty - 0.15), u);
    const dz = lerp(c0.distZ, c1.distZ, u);
    const tx = lerp(c0.targetX ?? 0, c1.targetX ?? 0, u);
    const tz = lerp(c0.targetZ ?? 0, c1.targetZ ?? 0, u);
    const foc = lerp(c0.focal, c1.focal, u);
    camera.position.set(px, ty, dz);
    camera.lookAt(tx, ly, tz);
    camera.fov = clamp(2 * Math.atan(24 / (2 * foc)) * (180 / Math.PI) * 1.15, 22, 62);
    camera.updateProjectionMatrix();
    el.mShotType.textContent = c0.shotType;
    el.mFocal.textContent = `${Math.round(foc)}mm`;
    el.mCam.textContent = `${px.toFixed(1)} / ${Math.round(foc)}mm`;
  }

  if (f0.solvedMeta) drawMultiOverlay(f0.solvedMeta);
  if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {
    sampleSceneMoodFromVideo(tSec);
  }
  if (capturedFrames.length > 0 && typeof syncKfEditorFromFrame === 'function') {
    let syncIdx = i0;
    if (!capturedFrames[syncIdx] || Math.abs((Number(capturedFrames[syncIdx].t) || 0) - (Number(f0.t) || 0)) > 1e-4) {
      let bestD = Infinity;
      for (let i = 0; i < capturedFrames.length; i++) {
        const d = Math.abs((Number(capturedFrames[i].t) || 0) - tSec);
        if (d < bestD) { bestD = d; syncIdx = i; }
      }
    }
    syncKfEditorFromFrame(syncIdx, tSec);
  }
  if (typeof markSceneDirty === 'function') markSceneDirty();
}

function animateLoop() {
  requestAnimationFrame(animateLoop);
  if (!isScanningRtm && rtmPlaybackSeq.length > 0 && (el.selEngine.value === 'rtmw3d' || el.selEngine.value === 'cinema_smpl')) {
    if (rtmPlaybackSeq.length === 1) {
      if (isPlayingRtm) {
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
        isPlayingRtm = false;
      }
    } else if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {
      // Frame-locked 1:1 to exact video timeline (works during play AND manual scrubbing!)
      const vt = el.refVideo.currentTime;
      if (!el.refVideo.paused || Math.abs(vt - lastVideoScrubT) > 0.004) {
        lastVideoScrubT = vt;
        renderInterpolatedRtmFrame(vt);
      }
    } else if (isPlayingRtm) {
      const tStart = rtmPlaybackSeq[0].t;
      const tEnd = rtmPlaybackSeq[rtmPlaybackSeq.length - 1].t;
      const totalDur = Math.max(0.4, (tEnd - tStart) + 0.08);
      const elapsed = tStart + (((performance.now() - rtmPlayStartMs) / 1000) % totalDur);
      renderInterpolatedRtmFrame(elapsed);
    }
  } else if (
    el.selEngine.value === 'mediapipe' &&
    currentMediaKind === 'video' &&
    poseLandmarker &&
    el.refVideo.readyState >= 2 &&
    !el.refVideo.paused &&
    !el.refVideo.ended &&
    el.refVideo.currentTime !== lastVideoTime
  ) {
    lastVideoTime = el.refVideo.currentTime;
    const res = poseLandmarker.detectForVideo(el.refVideo, performance.now());
    const frameData = processMultiPoseResult(res);

    if (isCapturing && frameData) {
      capturedFrames.push(frameData);
      el.mFrames.textContent = String(capturedFrames.length);
      const pct = el.refVideo.duration ? Math.min(100, (el.refVideo.currentTime / el.refVideo.duration) * 100) : 0;
      el.progressFill.style.width = `${pct.toFixed(1)}%`;
      el.logLine.textContent = `Đang quét ${frameData.actors.length} nhân vật (frame ${capturedFrames.length})...`;

      const snapInterval = Math.max(0.6, (el.refVideo.duration || 5) / 5.2);
      if (diagSnapshots.length < 5 && el.refVideo.currentTime - lastDiagSnapTime >= snapInterval) {
        lastDiagSnapTime = el.refVideo.currentTime;
        captureSideBySideSnapshot(el.refVideo.currentTime).then((s) => diagSnapshots.push(s));
        if (lastRawResult) diagSampleFrames.push(lastRawResult);
      }
      if (frameData.conf < 0.65) {
        diagAnomalies.push({ t: frameData.t, type: 'LOW_CONFIDENCE', conf: frameData.conf });
      }
    }
  }
  if (document.hidden) return;
  const isActive = Boolean(isPlayingRtm || isCapturing || (currentMediaKind === 'video' && el.refVideo && !el.refVideo.paused) || sceneDirty);
  const nowMs = performance.now();
  if (!isActive && nowMs - lastRenderMs < 450) return;
  if (!el.chkAutoCam.checked || (!isPlayingRtm && (el.refVideo.paused || el.refVideo.readyState < 2))) {
    controls.update();
  }
  renderer.render(scene, camera);
  sceneDirty = false;
  lastRenderMs = nowMs;
}
let sceneDirty = true;
let lastRenderMs = 0;
function markSceneDirty() { sceneDirty = true; }
controls.addEventListener('change', markSceneDirty);
window.addEventListener('resize', markSceneDirty);
document.addEventListener('visibilitychange', () => { if (!document.hidden) markSceneDirty(); });
el.threeContainer?.addEventListener('pointerdown', markSceneDirty, { passive: true });
el.threeContainer?.addEventListener('wheel', markSceneDirty, { passive: true });
animateLoop();

// ============================================================
// REAL ROBLOX ASSET LOADER (CLONED TO ALL 4 ACTOR SLOTS!)
// ============================================================
function matchRobloxPartToPivot(rig, rawName) {
  const n = (rawName || '').toLowerCase();
  if (n.includes('lowertorso')) return rig.lowerTorso;
  if (n.includes('uppertorso') || n.includes('torso')) return rig.upperTorso;
  if (n.includes('head') || n.includes('hair') || n.includes('hat') || n.includes('face') || n.includes('accessory')) return rig.head;
  if (n.includes('leftupperarm')) return rig.leftUpperArm;
  if (n.includes('lefthand')) return rig.leftHand || rig.leftLowerArm;
  if (n.includes('leftlowerarm')) return rig.leftLowerArm;
  if (n.includes('rightupperarm')) return rig.rightUpperArm;
  if (n.includes('righthand')) return rig.rightHand || rig.rightLowerArm;
  if (n.includes('rightlowerarm')) return rig.rightLowerArm;
  if (n.includes('leftupperleg')) return rig.leftUpperLeg;
  if (n.includes('leftfoot')) return rig.leftFoot || rig.leftLowerLeg;
  if (n.includes('leftlowerleg')) return rig.leftLowerLeg;
  if (n.includes('rightupperleg')) return rig.rightUpperLeg;
  if (n.includes('rightfoot')) return rig.rightFoot || rig.rightLowerLeg;
  if (n.includes('rightlowerleg')) return rig.rightLowerLeg;
  return null;
}

function attachRealRobloxObjectToActor(actor, sourceObj, flipFront = false) {
  for (const n of actor.customNodes) { if (n.parent) n.parent.remove(n); }
  actor.customNodes = [];

  const rootObj = sourceObj.clone(true);
  const rig = actor.rig;
  rig.root.position.set(0, 1.00, 0);
  for (const k of Object.keys(actor.quats)) {
    rig[k].rotation.set(0, 0, 0);
    rig[k].quaternion.identity();
  }
  rig.root.updateMatrixWorld(true);

  if (flipFront) {
    rootObj.rotation.y = Math.PI;
    rootObj.updateMatrixWorld(true);
  }

  const box = new THREE.Box3().setFromObject(rootObj);
  const size = new THREE.Vector3(), center = new THREE.Vector3();
  box.getSize(size); box.getCenter(center);
  const scale = size.y > 0.001 ? 2.10 / size.y : 1.0;
  rootObj.scale.setScalar(scale);
  rootObj.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
  rootObj.updateMatrixWorld(true);

  const meshes = [];
  const exactPartBox = {};
  rootObj.traverse((child) => {
    if (child.isMesh) {
      child.castShadow = true; child.receiveShadow = true;
      if (child.material && !Array.isArray(child.material)) {
        child.material = child.material.clone();
        child.material.roughness = 0.48;
      }
      meshes.push(child);
      const ln = (child.name || '').toLowerCase().replace(/[^a-z]/g, '');
      const b = new THREE.Box3().setFromObject(child);
      if (ln === 'lowertorso') exactPartBox.lowerTorso = b;
      else if (ln === 'uppertorso') exactPartBox.upperTorso = b;
      else if (ln === 'head') exactPartBox.head = b;
      else if (ln === 'leftupperarm') exactPartBox.leftUpperArm = b;
      else if (ln === 'leftlowerarm') exactPartBox.leftLowerArm = b;
      else if (ln === 'lefthand') exactPartBox.leftHand = b;
      else if (ln === 'rightupperarm') exactPartBox.rightUpperArm = b;
      else if (ln === 'rightlowerarm') exactPartBox.rightLowerArm = b;
      else if (ln === 'righthand') exactPartBox.rightHand = b;
      else if (ln === 'leftupperleg') exactPartBox.leftUpperLeg = b;
      else if (ln === 'leftlowerleg') exactPartBox.leftLowerLeg = b;
      else if (ln === 'leftfoot') exactPartBox.leftFoot = b;
      else if (ln === 'rightupperleg') exactPartBox.rightUpperLeg = b;
      else if (ln === 'rightlowerleg') exactPartBox.rightLowerLeg = b;
      else if (ln === 'rightfoot') exactPartBox.rightFoot = b;
    }
  });

  const setPivotWorld = (pivot, worldPos) => {
    if (!pivot.parent) return;
    pivot.parent.updateMatrixWorld(true);
    pivot.position.copy(pivot.parent.worldToLocal(worldPos.clone()));
    pivot.updateMatrixWorld(true);
  };
  const socketPoint = (b, yFrac) => {
    const c = new THREE.Vector3();
    b.getCenter(c);
    c.y = b.min.y + (b.max.y - b.min.y) * yFrac;
    return c;
  };

  if (exactPartBox.lowerTorso) {
    const p = socketPoint(exactPartBox.lowerTorso, 0.5);
    actor.baseRootY = p.y;
    rig.root.position.set(p.x, p.y, p.z);
    rig.root.updateMatrixWorld(true);
  }
  if (exactPartBox.upperTorso) setPivotWorld(rig.upperTorso, socketPoint(exactPartBox.upperTorso, 0.05));
  if (exactPartBox.head) setPivotWorld(rig.head, socketPoint(exactPartBox.head, 0.05));
  if (exactPartBox.leftUpperArm) setPivotWorld(rig.leftUpperArm, socketPoint(exactPartBox.leftUpperArm, 0.88));
  if (exactPartBox.leftLowerArm) setPivotWorld(rig.leftLowerArm, socketPoint(exactPartBox.leftLowerArm, 0.92));
  if (exactPartBox.leftHand && rig.leftHand) setPivotWorld(rig.leftHand, socketPoint(exactPartBox.leftHand, 0.85));
  if (exactPartBox.rightUpperArm) setPivotWorld(rig.rightUpperArm, socketPoint(exactPartBox.rightUpperArm, 0.88));
  if (exactPartBox.rightLowerArm) setPivotWorld(rig.rightLowerArm, socketPoint(exactPartBox.rightLowerArm, 0.92));
  if (exactPartBox.rightHand && rig.rightHand) setPivotWorld(rig.rightHand, socketPoint(exactPartBox.rightHand, 0.85));
  if (exactPartBox.leftUpperLeg) setPivotWorld(rig.leftUpperLeg, socketPoint(exactPartBox.leftUpperLeg, 0.92));
  if (exactPartBox.leftLowerLeg) setPivotWorld(rig.leftLowerLeg, socketPoint(exactPartBox.leftLowerLeg, 0.92));
  if (exactPartBox.leftFoot && rig.leftFoot) setPivotWorld(rig.leftFoot, socketPoint(exactPartBox.leftFoot, 0.85));
  if (exactPartBox.rightUpperLeg) setPivotWorld(rig.rightUpperLeg, socketPoint(exactPartBox.rightUpperLeg, 0.92));
  if (exactPartBox.rightLowerLeg) setPivotWorld(rig.rightLowerLeg, socketPoint(exactPartBox.rightLowerLeg, 0.92));
  if (exactPartBox.rightFoot && rig.rightFoot) setPivotWorld(rig.rightFoot, socketPoint(exactPartBox.rightFoot, 0.85));
  rig.leftUpperArm.userData = { ...(rig.leftUpperArm.userData || {}), restPos: rig.leftUpperArm.position.toArray() };
  rig.rightUpperArm.userData = { ...(rig.rightUpperArm.userData || {}), restPos: rig.rightUpperArm.position.toArray() };
  rig._armRest = {
    leftUpperArm: rig.leftUpperArm.position.clone(),
    rightUpperArm: rig.rightUpperArm.position.clone(),
  };

  let boundCount = 0;
  for (const m of meshes) {
    const targetPivot = matchRobloxPartToPivot(rig, m.name) || matchRobloxPartToPivot(rig, m.parent?.name);
    if (targetPivot) { targetPivot.attach(m); actor.customNodes.push(m); boundCount++; }
  }
  for (const pm of rig.placeholderMeshes) pm.visible = false;
  if (boundCount >= 3) {
    for (const m of meshes) {
      if (!actor.customNodes.includes(m)) { rig.upperTorso.attach(m); actor.customNodes.push(m); }
    }
  } else {
    rig.upperTorso.attach(rootObj); actor.customNodes.push(rootObj);
  }
}

function attachRealAssetToAllActors(sourceObj, flipFront = false) {
  for (const actor of actors) {
    attachRealRobloxObjectToActor(actor, sourceObj, flipFront);
  }
}

const VIDEO_STYLE_LABELS = { REAL_LIFE: 'Người thật', ANIME_2D: 'Anime 2D', CG_3D: '3D CG' };
// Nhớ kiểu video người dùng chọn cho lần mở sau.
if (el.selVideoStyle) {
  try {
    const saved = localStorage.getItem('mocap_video_style');
    if (saved && [...el.selVideoStyle.options].some((o) => o.value === saved)) el.selVideoStyle.value = saved;
  } catch {}
  el.selVideoStyle.addEventListener('change', () => {
    try { localStorage.setItem('mocap_video_style', el.selVideoStyle.value); } catch {}
  });
}
// Gửi nguyên file video lên server (không base64): nhẹ RAM hơn nhiều với video dài.
async function startAnalyzeJob(file, opts) {
  const qs = new URLSearchParams({ filename: file.name });
  for (const [k, v] of Object.entries(opts)) qs.set(k, String(v));
  const res = await fetch(`/api/analyze_start?${qs}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: file,
  });
  return res.json();
}
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => { const s = String(reader.result || ''); resolve(s.includes(',') ? s.split(',')[1] : s); };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function loadDefaultRigAsset() {
  try {
    const res = await fetch('/api/default_asset');
    const out = await res.json();
    if (out.ok && out.asset) {
      loadedRobloxAsset = out.asset;
      el.btnLoadAsset.textContent = `Rig: ${out.asset.primary_name}`;
      if (out.asset.preview_glb_url) {
        new GLTFLoader().load(out.asset.preview_glb_url, (gltf) => {
          attachRealAssetToAllActors(gltf.scene, true);
          el.logLine.textContent = `Sẵn sàng Multi-Actor (1–4 nhân vật) bằng MESH THẬT ${out.asset.primary_name}!`;
        });
      }
    }
  } catch {}
}
loadDefaultRigAsset();

el.btnLoadAsset.addEventListener('click', () => el.assetInput.click());
el.assetInput.addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  el.logLine.textContent = `Đang nạp ${files.length} file Asset Roblox...`;
  try {
    const encoded = [];
    for (const f of files) encoded.push({ name: f.name, data_b64: await fileToBase64(f) });
    const res = await fetch('/api/upload_asset', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ files: encoded }),
    });
    const out = await res.json();
    if (!out.ok) { el.logLine.textContent = `Lỗi nạp Asset: ${out.error}`; return; }
    loadedRobloxAsset = out;
    el.btnLoadAsset.textContent = `Rig: ${out.primary_name}`;
    if (out.primary_ext === '.obj') {
      const objLoader = new OBJLoader();
      if (out.mtl_url) {
        const mtlLoader = new MTLLoader(); mtlLoader.setResourcePath(out.base_url);
        mtlLoader.load(out.mtl_url, (mats) => { mats.preload(); objLoader.setMaterials(mats); objLoader.load(out.primary_url, (o) => attachRealAssetToAllActors(o, false)); });
      } else {
        objLoader.load(out.primary_url, (o) => attachRealAssetToAllActors(o, false));
      }
    } else if (out.primary_ext === '.glb' || out.primary_ext === '.gltf') {
      new GLTFLoader().load(out.primary_url, (g) => attachRealAssetToAllActors(g.scene, false));
    } else if (out.preview_glb_url) {
      new GLTFLoader().load(out.preview_glb_url, (g) => attachRealAssetToAllActors(g.scene, true));
    }
    el.logLine.textContent = `Đã nạp ${out.primary_name} cho tất cả 4 slot nhân vật!`;
  } catch { el.logLine.textContent = 'Lỗi nạp Asset Roblox.'; }
});

// ============================================================
// UNIVERSAL MEDIA CONTROLS (VIDEO + ANIMATED GIF + STATIC ANIME IMAGE)
// ============================================================
function loadVideoFile(file) {
  if (!file) return;
  currentMediaFile = file;
  currentVideoName = file.name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_');
  const ext = file.name.split('.').pop().toLowerCase();
  const url = URL.createObjectURL(file);

  isPlayingRtm = false;
  rtmPlaybackSeq = [];
  capturedFrames = [];
  lastAuditFlags = [];
  if (typeof userMarkedKeys !== 'undefined') userMarkedKeys.clear();
  kfCurrentIdx = 0;
  timelinePlayheadSec = null;
  lastVideoScrubT = -1;
  maxDetectedActors = 1;
  if (el.ppFlagList) el.ppFlagList.innerHTML = '';
  if (typeof enablePostProcessControls === 'function') enablePostProcessControls(false);
  if (typeof refreshScanFpsHint === 'function') refreshScanFpsHint();
  if (typeof drawKfTimeline === 'function') drawKfTimeline();
  if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
  el.mFrames.textContent = '0';
  el.progressFill.style.width = '0%';
  el.btnOpenBlender.disabled = true;
  el.btnExportBlender.disabled = true;
  el.btnExportRoblox.disabled = true;
  el.dropzone.style.display = 'none';
  ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);

  if (ext === 'gif' || file.type === 'image/gif') {
    currentMediaKind = 'gif';
    el.selEngine.value = 'rtmw3d';
    el.refVideo.pause();
    el.refVideo.style.display = 'none';
    el.refImage.src = url;
    el.refImage.style.display = 'block';
    el.videoMetaBadge.textContent = `${file.name} (Ảnh động GIF)`;
    el.btnPlayPause.disabled = false;
    el.btnCapture.disabled = false;
    el.btnSaveDiag.disabled = false;
    el.logLine.textContent = 'Đã nạp Ảnh động (.GIF)! Bấm "Quét & Ghi Toàn Bộ Cảnh" để lõi RTMW3D-X (Anime/GIF) tách frame & bắt khớp 3D.';
  } else if (['png', 'jpg', 'jpeg', 'webp', 'bmp'].includes(ext) || file.type.startsWith('image/')) {
    currentMediaKind = 'image';
    el.selEngine.value = 'rtmw3d';
    el.refVideo.pause();
    el.refVideo.style.display = 'none';
    el.refImage.src = url;
    el.refImage.style.display = 'block';
    el.videoMetaBadge.textContent = `${file.name} (Tranh/Ảnh tĩnh)`;
    el.btnPlayPause.disabled = true;
    el.btnCapture.disabled = false;
    el.btnSaveDiag.disabled = false;
    el.logLine.textContent = 'Đã nạp Tranh/Ảnh tham chiếu! Bấm "Quét & Ghi Toàn Bộ Cảnh" để RTMW3D-X dựng dáng R15 ngay (0.7s).';
  } else {
    currentMediaKind = 'video';
    el.refImage.style.display = 'none';
    el.refVideo.src = url;
    el.refVideo.style.display = 'block';
    el.refVideo.onloadedmetadata = () => {
      const dur = Number(el.refVideo.duration.toFixed(1));
      el.videoMetaBadge.textContent = `${file.name} (${dur}s)`;
      el.trimStart.value = '0';
      el.trimEnd.value = String(dur);
      el.btnPlayPause.disabled = false;
      el.btnCapture.disabled = false;
      el.btnSaveDiag.disabled = false;
      refreshScanFpsHint();
      el.logLine.textContent = `Đã nạp video ${dur}s. Chọn mẫu/giây phù hợp rồi bấm Quét.`;
    };
  }
}

el.btnMarkStart.addEventListener('click', () => {
  if (currentMediaKind === 'video' && el.refVideo.readyState >= 1) {
    el.trimStart.value = el.refVideo.currentTime.toFixed(1);
    el.logLine.textContent = `Đã đặt điểm đầu quét tại ${el.trimStart.value}s.`;
  }
});
el.btnMarkEnd.addEventListener('click', () => {
  if (currentMediaKind === 'video' && el.refVideo.readyState >= 1) {
    el.trimEnd.value = el.refVideo.currentTime.toFixed(1);
    el.logLine.textContent = `Đã đặt điểm cuối quét tại ${el.trimEnd.value}s.`;
  }
});

async function runRtmw3dServerScan() {
  if (!currentMediaFile) return;
  capturedFrames = []; diagSnapshots = []; diagSampleFrames = []; diagAnomalies = [];
  rtmPlaybackSeq = []; isPlayingRtm = false; isScanningRtm = true; maxDetectedActors = 1; lastVideoScrubT = -1;
  el.btnCapture.disabled = true;
  el.btnOpenBlender.disabled = true;
  el.btnExportBlender.disabled = true;
  el.btnExportRoblox.disabled = true;
  el.progressFill.style.width = '5%';

  const targetFps = parseInt(el.selScanFps.value, 10) || 12;
  const startSec = Math.max(0, parseFloat(el.trimStart.value) || 0);
  const endSec = Math.max(0, parseFloat(el.trimEnd.value) || 0);
  el.logLine.textContent = 'Đang đọc file lên bộ nhớ. GPU chưa chạy.';

  try {
    el.progressFill.style.width = '12%';
    const oe = getOneEuroParams(el.oneEuroRange?.value ?? 0.5);
    const scanMode = el.selEngine.value === 'cinema_smpl' ? 'cinema_smpl' : 'local_rtmw3d';
    const startOut = await startAnalyzeJob(currentMediaFile, {
      max_actors: parseInt(el.selMaxActors.value, 10) || 4,
      target_fps: targetFps,
      max_frames: 0,
      start_sec: startSec,
      end_sec: endSec,
      fast_track: true,
      use_rsi: el.chkRsi ? el.chkRsi.checked : true,
      use_depth: el.chkDepth ? el.chkDepth.checked : false,
      video_style: el.selVideoStyle?.value || 'auto',
      mode: scanMode,
      one_euro_min_cutoff: oe.minCutoff,
      one_euro_beta: oe.beta,
      foot_lock_ik: el.chkFootLockIk ? el.chkFootLockIk.checked : true,
    });
    if (!startOut.ok || !startOut.job_id) {
      el.logLine.textContent = `Lỗi khởi chạy GPU: ${startOut.error || 'unknown'}`;
      el.btnCapture.disabled = false;
      return;
    }

    // Live poll progress from RTX 3050 GPU thread every 250ms!
    let data = null;
    while (true) {
      await new Promise((r) => setTimeout(r, 250));
      const stRes = await fetch(`/api/analyze_status?job=${encodeURIComponent(startOut.job_id)}`);
      const st = await stRes.json();
      if (!st.ok) throw new Error(st.error || 'Poll failed');
      if (st.status === 'error') throw new Error(st.error || 'GPU scan error');
      const pct = st.total > 0 ? 15 + (st.done / st.total) * 75 : 18;
      el.progressFill.style.width = `${Math.min(92, pct).toFixed(1)}%`;
      const phase = st.phase || 'gpu';
      if (phase === 'gpu_decode' || phase === 'decode') {
        el.logLine.textContent = phase === 'gpu_decode'
          ? `${st.decode || 'GPU'} đang lấy frame ${st.done}/${st.total || '?'} · ${st.speed_fps || 0} mẫu/giây`
          : `CPU đang giải mã ${st.done}/${st.total || '?'} mẫu · ${st.speed_fps || 0} khung nguồn/giây.`;
      } else if (phase === 'depth') {
        el.logLine.textContent = 'GPU đang đo chiều sâu. Bắt khớp đã xong, bước này không hiện trong tốc độ GPU cũ.';
      } else if (phase === 'rsi') {
        el.logLine.textContent = 'Đang kiểm lại khung hụt. Không phải đọc file chậm.';
      } else {
        el.logLine.textContent = `GPU bắt khớp ${st.done}/${st.total || '?'} · ${st.speed_fps || 0} mẫu/giây · thấy người ${st.detected}`;
      }
      if (st.status === 'done') {
        data = st.result;
        break;
      }
    }

    serverEngineLabel = data.engine || serverEngineLabel;
    if (data.smpl_fallback_note && el.smplStatusHint) {
      el.smplStatusHint.textContent = data.smpl_fallback_note;
    }
    lastRsiReport = data.rsi || null;
    if (data.rsi && typeof data.rsi.best_z_scale === 'number') {
      activeZScale = Math.max(0.85, data.rsi.best_z_scale);
    }
    if (data.rsi && el.rsiStrip) {
      const r = data.rsi;
      const chain = (r.passes || []).map((p) => `V${p.pass}: ${p.score}`).join(' → ');
      const sign = r.gain >= 0 ? '+' : '';
      el.rsiStrip.style.display = 'block';
      el.rsiStrip.innerHTML =
        `<strong style="color:var(--accent);">RSI TIẾN HÓA (${r.elapsed_ms}ms)</strong> · ` +
        `${chain} <strong style="color:var(--accent);">(${sign}${r.gain} điểm)</strong> · ` +
        `Sai số góc: <strong>${r.mean_reproj_deg}°</strong> · ` +
        `Cứu mờ: <strong>${r.recovered_frames}f</strong> · ` +
        `Triệt gai: <strong>${r.healed_spikes}</strong> · ` +
        `Z-Scale: <strong>${r.best_z_scale}</strong> · ` +
        `Kiểu video: <strong>${VIDEO_STYLE_LABELS[r.profile_tags?.style] || r.profile_tags?.style || '?'}</strong>` +
        `${r.profile_tags?.style_source === 'user' ? ' (bạn chọn)' : ' (tự nhận)'} · ` +
        `Trí nhớ RSI: <strong>${r.total_learned_runs} lần học</strong>`;
      el.aiStatusText.textContent = `Sẵn Sàng · ${data.device || 'GPU'} · RSI (${r.total_learned_runs} lần học)`;
    }
    el.progressFill.style.width = '94%';
    const frames = data.frames || [];
    const detOnly = frames.filter((rf) => isSmplRawFrame(rf) || (rf.worldLandmarks && rf.worldLandmarks.length > 0));
    const snapIndices = new Set();
    if (detOnly.length > 0) {
      const k = Math.min(5, detOnly.length);
      for (let s = 0; s < k; s++) {
        snapIndices.add(Math.floor((s * (detOnly.length - 1)) / Math.max(1, k - 1)));
      }
    }

    let prevT = -99;
    let detIdx = 0;
    for (let i = 0; i < frames.length; i++) {
      const rf = frames[i];
      const hasSmpl = isSmplRawFrame(rf);
      if (hasSmpl || (rf.worldLandmarks && rf.worldLandmarks.length > 0)) {
        const tVal = Number(rf.t ?? rf.timestamp ?? 0);
        const isCut = Boolean(rf.cut || (tVal - prevT) > 0.32);
        const solved = processMultiPoseResult(
          hasSmpl
            ? rf
            : { worldLandmarks: rf.worldLandmarks, landmarks: rf.landmarks, actor_ids: rf.actor_ids, footLock: rf.footLock, rigSignals: rf.rigSignals },
          { tOverride: tVal, fps: rf.fps || data.fps || targetFps, snapInstant: isCut, isCut, skipMood: true }
        );
        if (solved) {
          prevT = tVal;
          capturedFrames.push(solved);
          rtmPlaybackSeq.push({
            t: tVal,
            cut: isCut,
            preview: rf.preview,
            actors: solved.actors,
            cam: solved.cam,
            solvedMeta: solved.solvedMeta,
          });
          if (snapIndices.has(detIdx) && diagSnapshots.length < 5) {
            diagSnapshots.push(await captureSideBySideSnapshot(tVal, rf.preview, solved.solvedMeta));
            if (lastRawResult) diagSampleFrames.push(lastRawResult);
          }
        }
        detIdx++;
      }
    }

    if (capturedFrames.length > 2 && typeof postScanStabilizeAllActors === 'function') {
      postScanStabilizeAllActors();
    }
    el.mFrames.textContent = String(capturedFrames.length);
    el.progressFill.style.width = '100%';
    el.btnCapture.disabled = false;
    isScanningRtm = false;

    if (data.rsi) {
      activeRsiContext = {
        profile_key: data.rsi.profile_key || 'REAL_LIFE_FULL_SOLO_NORMAL_DANCE',
        profile_tags: data.rsi.profile_tags || { style: 'REAL_LIFE', shot: 'FULL_SOLO', motion: 'NORMAL_DANCE' },
        ab_status: data.rsi.ab_status || 'Mặc định',
        total_scans: data.rsi.total_scans ?? data.rsi.total_learned_runs ?? 0,
        total_user_fixes: data.rsi.total_user_fixes ?? 0,
      };
      renderRsiContextLine();
    }

    if (capturedFrames.length > 0) {
      el.btnOpenBlender.disabled = false;
      el.btnExportBlender.disabled = false;
      el.btnExportRoblox.disabled = false;
      el.btnSaveDiag.disabled = false;
      if (typeof enablePostProcessControls === 'function') enablePostProcessControls(true);
      await syncToRobloxBridge();
      await uploadDiagnosticLog(false);

      isPlayingRtm = true;
      rtmPlayStartMs = performance.now();
      if (currentMediaKind === 'video') {
        el.refVideo.currentTime = startSec;
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
        el.refVideo.play().catch(() => {});
      } else {
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
      }
      const depthLearn = (data.rsi && data.rsi.depth_learn) || data.depth_learn;
      const depthNote = depthLearn ? ` Chiều sâu: ${depthLearn.reason}` : '';
      el.logLine.textContent = `Xong ${data.elapsed_sec}s. GPU bắt khớp ${data.speed_fps} mẫu/giây trong ${data.pose_sec || '?'}s. Thấy người ${data.detected_frames}/${data.total_frames} mẫu.${depthNote}`;
    } else {
      el.logLine.textContent = `GPU quét xong ${data.total_frames} frames (${data.elapsed_sec}s) nhưng đoạn này toàn cận mắt/phong cảnh, không có thân/tay nhân vật! Hãy tua chọn đoạn thấy người rõ.`;
    }
  } catch (err) {
    console.error(err);
    isScanningRtm = false;
    el.logLine.textContent = `Lỗi RTMW3D-X: ${err.message || err}`;
    el.btnCapture.disabled = false;
  }
}

el.dropzone.addEventListener('click', () => el.fileInput.click());
el.btnSelectVideo.addEventListener('click', () => el.fileInput.click());
el.fileInput.addEventListener('change', (e) => loadVideoFile(e.target.files[0]));
el.dropzone.addEventListener('dragover', (e) => { e.preventDefault(); el.dropzone.classList.add('dragover'); });
el.dropzone.addEventListener('dragleave', () => el.dropzone.classList.remove('dragover'));
el.dropzone.addEventListener('drop', (e) => { e.preventDefault(); el.dropzone.classList.remove('dragover'); loadVideoFile(e.dataTransfer.files[0]); });

el.btnPlayPause.addEventListener('click', () => {
  if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {
    const shouldPlay = el.refVideo.paused;
    isPlayingRtm = shouldPlay && rtmPlaybackSeq.length > 1;
    rtmPlayStartMs = performance.now();
    if (shouldPlay) el.refVideo.play().catch(() => {}); else el.refVideo.pause();
    if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
    return;
  }
  if (rtmPlaybackSeq.length > 1) {
    isPlayingRtm = !isPlayingRtm;
    rtmPlayStartMs = performance.now();
    if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
  }
});
el.refVideo.addEventListener('play', () => {
  if (rtmPlaybackSeq.length > 1) isPlayingRtm = true;
  if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
});
el.refVideo.addEventListener('pause', () => {
  isPlayingRtm = false;
  if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
});

async function runSmplFileImport(file) {
  if (!file) return;
  capturedFrames = []; diagSnapshots = []; diagSampleFrames = []; diagAnomalies = [];
  rtmPlaybackSeq = []; isPlayingRtm = false; isScanningRtm = true; maxDetectedActors = 1; lastVideoScrubT = -1;
  currentMediaKind = 'image';
  currentVideoName = file.name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_') || 'smpl_scene';
  if (el.selEngine) el.selEngine.value = 'cinema_smpl';
  el.progressFill.style.width = '18%';
  el.logLine.textContent = `Đang nhập Cinema SMPL "${file.name}"...`;
  try {
    const oe = getOneEuroParams(el.oneEuroRange?.value ?? 0.5);
    const data = await importSmplFile(file, {
      oneEuro: oe,
      foot_lock_ik: el.chkFootLockIk ? el.chkFootLockIk.checked : true,
    });
    if (!data.ok) throw new Error(data.error || 'Import SMPL thất bại');
    serverEngineLabel = data.engine || 'Cinema SMPL Import';
    const frames = data.frames || [];
    let prevT = -99;
    for (let i = 0; i < frames.length; i++) {
      const rf = frames[i];
      const tVal = Number(rf.t ?? rf.timestamp ?? (i / (data.fps || 24)));
      const isCut = Boolean(rf.cut || (i === 0) || (tVal - prevT) > 0.45);
      const solved = processMultiPoseResult(rf, {
        tOverride: tVal,
        fps: rf.fps || data.fps || 24,
        snapInstant: i === 0,
        isCut,
        skipMood: true,
      });
      if (solved) {
        prevT = tVal;
        capturedFrames.push(solved);
        rtmPlaybackSeq.push({ t: tVal, cut: isCut, actors: solved.actors, cam: solved.cam, solvedMeta: solved.solvedMeta });
      }
    }
    el.mFrames.textContent = String(capturedFrames.length);
    el.progressFill.style.width = '100%';
    isScanningRtm = false;
    if (capturedFrames.length > 0) {
      el.videoMetaBadge.textContent = `${file.name} (SMPL ${capturedFrames.length}f)`;
      el.btnPlayPause.disabled = false;
      el.btnOpenBlender.disabled = false;
      el.btnExportBlender.disabled = false;
      el.btnExportRoblox.disabled = false;
      el.btnSaveDiag.disabled = false;
      if (typeof enablePostProcessControls === 'function') enablePostProcessControls(true);
      await syncToRobloxBridge();
      isPlayingRtm = true;
      rtmPlayStartMs = performance.now();
      renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
      el.logLine.textContent = `Đã nhập SMPL "${file.name}" (${capturedFrames.length} khung @ ${data.fps || 24}fps) — đang phát 3D!`;
    } else {
      el.logLine.textContent = `File "${file.name}" không có khung SMPL hợp lệ.`;
    }
  } catch (err) {
    console.error(err);
    isScanningRtm = false;
    el.progressFill.style.width = '0%';
    el.logLine.textContent = `Lỗi nhập SMPL: ${err.message || err}`;
  }
}

el.btnImportSmpl?.addEventListener('click', () => el.smplFileInput?.click());
el.smplFileInput?.addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) runSmplFileImport(f);
  e.target.value = '';
});
el.oneEuroRange?.addEventListener('input', () => {
  if (el.oneEuroVal) el.oneEuroVal.textContent = Number(el.oneEuroRange.value).toFixed(2);
});
el.selEngine?.addEventListener('change', () => {
  if (!el.btnCapture) return;
  el.btnCapture.textContent = el.selEngine.value === 'cinema_smpl' ? 'Quét Cinema SMPL' : 'Quét & Ghi (GPU)';
});

el.btnCapture.addEventListener('click', () => {
  if (el.selEngine.value === 'rtmw3d' || el.selEngine.value === 'cinema_smpl' || currentMediaKind !== 'video') {
    runRtmw3dServerScan();
    return;
  }
  if (!poseLandmarker) { el.logLine.textContent = 'Chờ AI khởi tạo xong!'; return; }
  isPlayingRtm = false; rtmPlaybackSeq = [];
  capturedFrames = []; diagSnapshots = []; diagSampleFrames = []; diagAnomalies = [];
  lastDiagSnapTime = -10; maxDetectedActors = 1;
  isCapturing = true; lastVideoTime = -1;
  el.refVideo.currentTime = 0; el.refVideo.playbackRate = 1.0;
  el.btnCapture.disabled = true; el.btnOpenBlender.disabled = true; el.btnExportBlender.disabled = true; el.btnExportRoblox.disabled = true;
  el.refVideo.play();
});

el.refVideo.addEventListener('ended', async () => {
  if (isCapturing) {
    isCapturing = false; el.btnCapture.disabled = false; el.progressFill.style.width = '100%';
    if (lastRsiReport) {
      activeRsiContext = {
        profile_key: lastRsiReport.profile_key || 'REAL_LIFE_FULL_SOLO_NORMAL_DANCE',
        profile_tags: lastRsiReport.profile_tags || { style: 'REAL_LIFE', shot: 'FULL_SOLO', motion: 'NORMAL_DANCE' },
        ab_status: lastRsiReport.ab_status || 'Mặc định',
        total_scans: lastRsiReport.total_scans ?? lastRsiReport.total_learned_runs ?? 0,
        total_user_fixes: lastRsiReport.total_user_fixes ?? 0,
      };
      renderRsiContextLine();
    }

    if (capturedFrames.length > 0) {
      el.btnOpenBlender.disabled = false; el.btnExportBlender.disabled = false; el.btnExportRoblox.disabled = false; el.btnSaveDiag.disabled = false;
      if (typeof enablePostProcessControls === 'function') enablePostProcessControls(true);
      await syncToRobloxBridge();
      await uploadDiagnosticLog(false);
    }
  }
});

el.smoothRange.addEventListener('input', () => { el.smoothVal.textContent = el.smoothRange.value; });
el.chkShorts.addEventListener('change', () => {
  const isShorts = el.chkShorts.checked;
  el.shortsGuide.style.display = isShorts ? 'block' : 'none';
  el.formatBadge.textContent = isShorts ? '9:16 YouTube Shorts' : '16:9 Phim Dài';
});

function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  URL.revokeObjectURL(a.href);
}

// ============================================================
// BLENDER 5.3 MULTI-ACTOR + AI 3D SCENE SET GENERATOR
// ============================================================
function generateBlenderPythonScript() {
  const payload = buildCompactPayload();
  return exportBlenderScript(payload, {
    useAutoCam: el.chkAutoCam.checked,
    assetPath: loadedRobloxAsset ? loadedRobloxAsset.primary_path : '',
    assetExt: loadedRobloxAsset ? loadedRobloxAsset.primary_ext : '',
    sceneSet: loadedSceneSet || null,
    playFps: Math.max(24, parseInt(el.selScanFps?.value, 10) || 24),
    moodHex: {
      sky: '#' + scene.background.getHexString(),
      floor: '#' + floor.material.color.getHexString(),
      key: '#' + keyLight.color.getHexString(),
    },
  });
}

el.btnSaveDiag.addEventListener('click', () => uploadDiagnosticLog(true));
el.btnExportBlender.addEventListener('click', () => {
  downloadText(`Blender_MultiR15_${currentVideoName}.py`, generateBlenderPythonScript());
  el.logLine.textContent = `Đã tải Blender_MultiR15_${currentVideoName}.py!`;
});
el.btnOpenBlender.addEventListener('click', async () => {
  el.logLine.textContent = 'Đang khởi chạy Blender 5.3 với Multi-Actor + Bối cảnh 3D...';
  try {
    const res = await fetch('/api/open_in_blender', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ script: generateBlenderPythonScript() }),
    });
    const out = await res.json();
    el.logLine.textContent = out.ok
      ? 'Đã mở Blender 5.3 với đầy đủ nhân vật R15 + Bối cảnh 3D! Nhấn Spacebar để xem.'
      : `Không mở được Blender: ${out.error}`;
  } catch { el.logLine.textContent = 'Lỗi kết nối server khi mở Blender.'; }
});

el.btnExportRoblox.addEventListener('click', async () => {
  await syncToRobloxBridge();
  const payload = buildCompactPayload();
  const luaScript = exportRobloxLua(payload, currentVideoName);
  downloadText(`Roblox_R15_${currentVideoName}.lua`, luaScript);
});

// ============================================================
// 03 · POST-PROCESSING KEYFRAME STUDIO (FRONT/BACK FLIP, SMOOTH, AI REVIEW)
// ============================================================
let ppUndoStack = [];
let lastAuditFlags = [];

function enablePostProcessControls(enabled) {
  const btns = [
    el.btnAuditFrames, el.btnExportPostPkg, el.btnGeminiVisionLearn, el.btnApplyAiFixes,
    el.btnPpLeftFront, el.btnPpLeftBack, el.btnPpRightFront, el.btnPpRightBack,
    el.btnPpSmoothRange, el.btnPpDropArms, el.btnPpStraightLegs,
    el.btnKfPrev, el.btnKfNext, el.kfScrubber, el.kfJointSel,
    el.kfSlideX, el.kfSlideY, el.kfSlideZ,
    el.btnKfBlendRange, el.btnKfCopyPose, el.btnKfNaturalAll, el.btnKfResetJoint, el.chkGizmo3d,
    el.btnKfFirst, el.btnKfPrevKey, el.btnKfPlayToggle, el.btnKfNextKey, el.btnKfLast, el.btnKfMarkKey,
  ];
  for (const b of btns) if (b) b.disabled = !enabled;
  if (el.btnKfPastePose) el.btnKfPastePose.disabled = !enabled || !copiedActorPose;
  if (el.btnPpUndo) el.btnPpUndo.disabled = ppUndoStack.length === 0;
  if (enabled && capturedFrames.length > 0) {
    const t0 = capturedFrames[0].t;
    const t1 = capturedFrames[capturedFrames.length - 1].t;
    if (el.ppCurInfo) el.ppCurInfo.textContent = `${capturedFrames.length}f (${t0.toFixed(2)}s – ${t1.toFixed(2)}s)`;
    if (el.kfScrubber) {
      el.kfScrubber.max = String(Math.max(0, capturedFrames.length - 1));
      el.kfScrubber.value = '0';
    }
    syncKfEditorFromFrame(0);
    auditKeyframes();
  }
}

function pushPpUndoSnapshot() {
  const snap = capturedFrames.map((f) => ({
    actors: (f.actors || []).map((a) => ({
      id: a.id,
      pose: JSON.parse(JSON.stringify(a.pose)),
    })),
  }));
  ppUndoStack.push(snap);
  if (ppUndoStack.length > 15) ppUndoStack.shift();
  if (el.btnPpUndo) el.btnPpUndo.disabled = false;
}

function syncActorJointFromQuat(frameObj, actorSnap, key, q) {
  const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
  const arr = [Number(e.x.toFixed(4)), Number(e.y.toFixed(4)), Number(e.z.toFixed(4))];
  actorSnap.pose[key] = arr;
  if (!actorSnap.quats) actorSnap.quats = {};
  if (actorSnap.quats[key]) actorSnap.quats[key].copy(q);
  else actorSnap.quats[key] = q.clone();
  if (actorSnap.id === 0 && frameObj.pose) frameObj.pose[key] = [...arr];
}

function flipArmFrontBack(actorSnap, frameObj, side, forceFront) {
  const upKey = side === 'left' ? 'leftUpperArm' : 'rightUpperArm';
  const loKey = side === 'left' ? 'leftLowerArm' : 'rightLowerArm';
  const qU = actorSnap.quats?.[upKey]?.clone() || new THREE.Quaternion().setFromEuler(new THREE.Euler(...actorSnap.pose[upKey], 'XYZ'));
  const qL = actorSnap.quats?.[loKey]?.clone() || new THREE.Quaternion().setFromEuler(new THREE.Euler(...actorSnap.pose[loKey], 'XYZ'));

  const dirU = DOWN_VEC.clone().applyQuaternion(qU).normalize();
  const needsFlip = forceFront ? (dirU.z < 0.08) : (dirU.z > -0.08);
  if (needsFlip) {
    dirU.z = forceFront ? Math.max(0.26, Math.abs(dirU.z)) : -Math.max(0.26, Math.abs(dirU.z));
    dirU.normalize();
    const newQU = quatDownWithFace(dirU, new THREE.Vector3(0, 0, 1));
    syncActorJointFromQuat(frameObj, actorSnap, upKey, newQU);

    // Keep forearm bending naturally (prevent backward elbow break after Z-flip)
    const dirL = DOWN_VEC.clone().applyQuaternion(qL).normalize();
    if (forceFront && dirL.z < 0) dirL.z = Math.abs(dirL.z);
    if (!forceFront && dirL.z > 0) dirL.z = -Math.abs(dirL.z);
    const newQL = quatDownWithFace(dirL.normalize(), new THREE.Vector3(0, 0, 1));
    syncActorJointFromQuat(frameObj, actorSnap, loKey, newQL);
  }
}

function getTargetFrameIndices() {
  let t0 = parseFloat(el.ppStartT.value);
  let t1 = parseFloat(el.ppEndT.value);
  if (Number.isNaN(t0) || Number.isNaN(t1) || t1 <= 0) {
    const curT = currentMediaKind === 'video' ? (el.refVideo.currentTime || 0) : 0;
    t0 = Math.max(0, curT - 0.15);
    t1 = curT + 0.15;
  }
  if (t1 < t0) [t0, t1] = [t1, t0];
  const out = [];
  for (let i = 0; i < capturedFrames.length; i++) {
    if (capturedFrames[i].t >= t0 - 0.02 && capturedFrames[i].t <= t1 + 0.02) out.push(i);
  }
  if (out.length === 0 && capturedFrames.length > 0) {
    const curT = currentMediaKind === 'video' ? (el.refVideo.currentTime || 0) : 0;
    let best = 0, bestD = 999;
    for (let i = 0; i < capturedFrames.length; i++) {
      const d = Math.abs(capturedFrames[i].t - curT);
      if (d < bestD) { bestD = d; best = i; }
    }
    out.push(best);
  }
  return out;
}

function refreshPlaybackAfterPostProcess(seekT = null) {
  for (let i = 0; i < capturedFrames.length && i < rtmPlaybackSeq.length; i++) {
    rtmPlaybackSeq[i].actors = capturedFrames[i].actors;
  }
  const tShow = seekT ?? (currentMediaKind === 'video' ? (el.refVideo.currentTime || 0) : (capturedFrames[0]?.t || 0));
  renderInterpolatedRtmFrame(tShow);
  syncToRobloxBridge();
}

function postScanStabilizeAllActors() {
  if (capturedFrames.length < 3) return;
  const armKeys = ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm'];
  const limbKeys = [...armKeys, 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'];
  const actorIds = new Set();
  for (const fr of capturedFrames) {
    for (const a of (fr.actors || [])) actorIds.add(a.id);
  }
  for (const aid of actorIds) {
    // Pass 1: Anatomical arm humanization (skipped for SMPL frames)
    let prevArm = null;
    for (const fr of capturedFrames) {
      if (fr.cut) prevArm = null;
      const a = (fr.actors || []).find((x) => x.id === aid);
      if (!a || a.poseSource === 'smpl' || a.source === 'smpl') continue;
      prevArm = humanizeActorArms(a, fr, prevArm);
    }
    // Pass 2: 2-round Quaternion SLERP Despiker (kills 55-120 deg 1-frame snaps)
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 1; i < capturedFrames.length - 1; i++) {
        const fP = capturedFrames[i - 1], fC = capturedFrames[i], fN = capturedFrames[i + 1];
        if (fC.cut || fN.cut) continue;
        const aP = (fP.actors || []).find((x) => x.id === aid);
        const aC = (fC.actors || []).find((x) => x.id === aid);
        const aN = (fN.actors || []).find((x) => x.id === aid);
        if (!aP || !aC || !aN) continue;
        for (const k of limbKeys) {
          const qP = aP.quats?.[k], qC = aC.quats?.[k], qN = aN.quats?.[k];
          if (!qP || !qC || !qN) continue;
          const angP = (qP.angleTo(qC) * 180) / Math.PI;
          const angN = (qC.angleTo(qN) * 180) / Math.PI;
          const angSpan = (qP.angleTo(qN) * 180) / Math.PI;
          if ((angP > 52 && angN > 52 && angSpan < Math.max(angP, angN) * 1.15) || (angP > 72 && angN > 42)) {
            const qMid = qP.clone().slerp(qN, 0.5).normalize();
            const qFixed = qC.clone().slerp(qMid, 0.82).normalize();
            syncActorJointFromQuat(fC, aC, k, qFixed);
          }
        }
      }
    }
    // Pass 3: Gentle 3-tap SLERP polish on arm joints to remove micro-jitter
    const snapCopy = capturedFrames.map((fr) => {
      const a = (fr.actors || []).find((x) => x.id === aid);
      if (!a?.quats) return null;
      const out = {};
      for (const k of armKeys) if (a.quats[k]) out[k] = a.quats[k].clone();
      return out;
    });
    for (let i = 1; i < capturedFrames.length - 1; i++) {
      if (capturedFrames[i].cut || capturedFrames[i + 1].cut) continue;
      const aC = (capturedFrames[i].actors || []).find((x) => x.id === aid);
      const sP = snapCopy[i - 1], sC = snapCopy[i], sN = snapCopy[i + 1];
      if (!aC || !sP || !sC || !sN) continue;
      for (const k of armKeys) {
        if (!sP[k] || !sC[k] || !sN[k]) continue;
        const qAvg = sP[k].clone().slerp(sN[k], 0.5).normalize();
        const qPolished = sC[k].clone().slerp(qAvg, 0.22).normalize();
        syncActorJointFromQuat(capturedFrames[i], aC, k, qPolished);
      }
    }
  }
}
const PP_ACTION_VI = {
  left_front: 'đưa tay trái về phía trước (+Z)',
  left_back: 'đưa tay trái ra sau (−Z)',
  right_front: 'đưa tay phải về phía trước (+Z)',
  right_back: 'đưa tay phải ra sau (−Z)',
  smooth: 'xóa gai / làm mượt',
  drop_arms: 'hạ tay',
  straight_legs: 'đặt chân đứng thẳng',
  natural_motion: 'làm chuyển động tự nhiên',
  human_arms: 'dóng khớp tay tự nhiên',
};
let ppBatchApplying = false;
function ppActionLabel(action) {
  return PP_ACTION_VI[action] || action || 'sửa không rõ';
}
function showPpNotice(kind, text) {
  if (ppBatchApplying) return;
  const box = document.getElementById('ppAiStatus');
  if (box) {
    box.className = kind ? kind : '';
    box.textContent = text;
  }
  if (el.logLine) el.logLine.textContent = String(text || '').split('\n')[0];
}
function ppFixRelPath(name) {
  return name ? `workspace_data/03_postprocess/${name}` : 'workspace_data/03_postprocess/';
}
async function applyPostProcessAction(actionType, actorIdxOverride = null, tStartOverride = null, tEndOverride = null) {
  if (capturedFrames.length === 0) return { ok: false, frames: 0, why: 'Chưa có khung hình mocap.' };
  if (tStartOverride !== null && el.ppStartT) el.ppStartT.value = Number(tStartOverride).toFixed(2);
  if (tEndOverride !== null && el.ppEndT) el.ppEndT.value = Number(tEndOverride).toFixed(2);

  const actorId = actorIdxOverride !== null ? actorIdxOverride : (parseInt(el.ppActorSel.value, 10) || 0);
  const idxs = getTargetFrameIndices();
  if (idxs.length === 0) return { ok: false, frames: 0, why: 'Không có khung nào trong khoảng thời gian này.' };

  pushPpUndoSnapshot();

  if (actionType === 'smooth') {
    const i0 = Math.max(0, idxs[0] - 1);
    const i1 = Math.min(capturedFrames.length - 1, idxs[idxs.length - 1] + 1);
    const aStart = (capturedFrames[i0].actors || []).find((a) => a.id === actorId);
    const aEnd = (capturedFrames[i1].actors || []).find((a) => a.id === actorId);
    if (aStart && aEnd && i1 > i0) {
      const keys = ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm', 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg', 'upperTorso', 'head'];
      for (let i = i0 + 1; i < i1; i++) {
        const aCur = (capturedFrames[i].actors || []).find((a) => a.id === actorId);
        if (!aCur) continue;
        const u = (i - i0) / (i1 - i0);
        for (const k of keys) {
          const q0 = aStart.quats?.[k];
          const q1 = aEnd.quats?.[k];
          if (q0 && q1) {
            const qMix = q0.clone().slerp(q1, u);
            syncActorJointFromQuat(capturedFrames[i], aCur, k, qMix);
          }
        }
      }
    }
  } else if (actionType === 'human_arms') {
    let prevArm = null;
    for (const idx of idxs) {
      const fr = capturedFrames[idx];
      if (!fr) continue;
      if (fr.cut) prevArm = null;
      const a = (fr.actors || []).find((x) => x.id === actorId);
      if (!a) continue;
      const rep = humanizeActorArms(a, fr, prevArm);
      prevArm = rep;
    }
  } else if (actionType === 'natural_motion') {
    const limbKeys = ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm', 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'];
    const allKeys = ['lowerTorso', 'upperTorso', 'head', ...limbKeys];
    const getA = (idx) => (capturedFrames[idx]?.actors || []).find((a) => a.id === actorId);

    // Pass 1: 2-round Despiker — removes impossible 1-frame mocap snaps (>52-72°) while keeping real dance beats
    for (let pass = 0; pass < 2; pass++) {
      for (let n = 1; n < idxs.length - 1; n++) {
        const fPrev = capturedFrames[idxs[n - 1]], fCur = capturedFrames[idxs[n]], fNext = capturedFrames[idxs[n + 1]];
        if (fCur.cut || fNext.cut) continue;
        const aPrev = getA(idxs[n - 1]), aCur = getA(idxs[n]), aNext = getA(idxs[n + 1]);
        if (!aPrev || !aCur || !aNext) continue;
        for (const k of limbKeys) {
          const qP = aPrev.quats?.[k], qC = aCur.quats?.[k], qN = aNext.quats?.[k];
          if (!qP || !qC || !qN) continue;
          const dP = DOWN_VEC.clone().applyQuaternion(qP).normalize();
          const dC = DOWN_VEC.clone().applyQuaternion(qC).normalize();
          const dN = DOWN_VEC.clone().applyQuaternion(qN).normalize();
          const angPrev = (dP.angleTo(dC) * 180) / Math.PI;
          const angNext = (dC.angleTo(dN) * 180) / Math.PI;
          const angSpan = (dP.angleTo(dN) * 180) / Math.PI;
          if ((angPrev > 52 && angNext > 42 && angSpan < angPrev * 0.88) || (angPrev > 72 && angSpan < 72)) {
            syncActorJointFromQuat(fCur, aCur, k, qP.clone().slerp(qN, 0.5));
          }
        }
      }
    }

    // Pass 2: Zero-phase Gaussian SLERP [0.22, 0.56, 0.22] on all joints + hip rootPos stabilization
    const snapQ = idxs.map((fi) => {
      const a = getA(fi);
      const qMap = {};
      if (a) {
        for (const k of allKeys) if (a.quats?.[k]) qMap[k] = a.quats[k].clone();
      }
      return { qMap, rootPos: a?.pose?.rootPos ? [...a.pose.rootPos] : null };
    });
    for (let n = 1; n < idxs.length - 1; n++) {
      const fCur = capturedFrames[idxs[n]], fNext = capturedFrames[idxs[n + 1]];
      if (fCur.cut || fNext.cut) continue;
      const aCur = getA(idxs[n]);
      if (!aCur) continue;
      const sP = snapQ[n - 1], sC = snapQ[n], sN = snapQ[n + 1];
      for (const k of allKeys) {
        const qP = sP.qMap[k], qC = sC.qMap[k], qN = sN.qMap[k];
        if (!qP || !qC || !qN) continue;
        const qEnds = qP.clone().slerp(qN, 0.5);
        syncActorJointFromQuat(fCur, aCur, k, qC.clone().slerp(qEnds, 0.44));
      }
      if (sP.rootPos && sC.rootPos && sN.rootPos && aCur.pose?.rootPos) {
        for (let c = 0; c < 3; c++) {
          aCur.pose.rootPos[c] = Number((0.25 * sP.rootPos[c] + 0.50 * sC.rootPos[c] + 0.25 * sN.rootPos[c]).toFixed(4));
        }
        if (actorId === 0 && fCur.pose?.rootPos) fCur.pose.rootPos = [...aCur.pose.rootPos];
      }
    }

    // Pass 3: Subtle torso/head follow-through pass so upper body glides naturally
    const torsoKeys = ['lowerTorso', 'upperTorso', 'head'];
    const snapT = idxs.map((fi) => {
      const a = getA(fi);
      const m = {};
      if (a) for (const k of torsoKeys) if (a.quats?.[k]) m[k] = a.quats[k].clone();
      return m;
    });
    for (let n = 1; n < idxs.length - 1; n++) {
      const fCur = capturedFrames[idxs[n]], fNext = capturedFrames[idxs[n + 1]];
      if (fCur.cut || fNext.cut) continue;
      const aCur = getA(idxs[n]);
      if (!aCur) continue;
      for (const k of torsoKeys) {
        const qP = snapT[n - 1][k], qC = snapT[n][k], qN = snapT[n + 1][k];
        if (!qP || !qC || !qN) continue;
        syncActorJointFromQuat(fCur, aCur, k, qC.clone().slerp(qP.clone().slerp(qN, 0.5), 0.32));
      }
    }
  } else {
    for (const i of idxs) {
      const fObj = capturedFrames[i];
      const aSnap = (fObj.actors || []).find((a) => a.id === actorId);
      if (!aSnap) continue;
      if (actionType === 'left_front') flipArmFrontBack(aSnap, fObj, 'left', true);
      else if (actionType === 'left_back') flipArmFrontBack(aSnap, fObj, 'left', false);
      else if (actionType === 'right_front') flipArmFrontBack(aSnap, fObj, 'right', true);
      else if (actionType === 'right_back') flipArmFrontBack(aSnap, fObj, 'right', false);
      else if (actionType === 'drop_arms') {
        for (const k of ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm']) {
          syncActorJointFromQuat(fObj, aSnap, k, ID_QUAT.clone());
        }
      } else if (actionType === 'straight_legs') {
        for (const k of ['leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg']) {
          syncActorJointFromQuat(fObj, aSnap, k, ID_QUAT.clone());
        }
      }
    }
  }

  const midT = capturedFrames[idxs[Math.floor(idxs.length / 2)]].t;
  refreshPlaybackAfterPostProcess(midT);
  auditKeyframes();
  const deltaMap = {
    left_front: { arm_z_bias: 0.06 },
    right_front: { arm_z_bias: 0.06 },
    left_back: { arm_z_bias: -0.06 },
    right_back: { arm_z_bias: -0.06 },
    smooth: { smooth_alpha: 0.04 },
    natural_motion: { smooth_alpha: 0.03 },
    straight_legs: { lock_lower_body: true },
  };
  if (deltaMap[actionType]) reportRsiUserFix(deltaMap[actionType]);
  if (!ppBatchApplying) {
    showPpNotice('ok', `Đã sửa ${idxs.length} khung của nhân vật A${actorId + 1}: ${ppActionLabel(actionType)}.\nĐã áp vào mocap và quét lại lỗi.`);
  }
  return { ok: true, frames: idxs.length, actorId, action: actionType };
}

function auditKeyframes(announce = false) {
  lastAuditFlags = [];
  if (!el.ppFlagList) return;
  if (capturedFrames.length === 0) {
    el.ppFlagList.textContent = 'Chưa có khung hình để quét.';
    if (announce) showPpNotice('warn', 'Quét lỗi: chưa làm được.\nChưa có khung hình mocap. Hãy quét video trước, rồi bấm Quét lỗi lại.');
    return;
  }
  for (let i = 0; i < capturedFrames.length; i++) {
    const f = capturedFrames[i];
    const prev = i > 0 ? capturedFrames[i - 1] : null;
    for (const a of (f.actors || [])) {
      for (const [k, label] of [['leftUpperArm', 'Tay trái ra sau'], ['rightUpperArm', 'Tay phải ra sau']]) {
        const q = a.quats?.[k];
        if (q) {
          const d = DOWN_VEC.clone().applyQuaternion(q);
          if (d.z < -0.28 && Math.abs(d.x) < 0.45) {
            lastAuditFlags.push({ t: f.t, actor: a.id, reason: `${label} (-Z)` });
          }
        }
      }
      const meta = (f.solvedMeta || []).find((m) => m.slot === a.id);
      const lm = meta?.lm2d;
      if (lm) {
        const vis = (idx) => lm[idx]?.visibility ?? 0;
        for (const [sh, wr, k, label] of [[11, 15, 'leftUpperArm', 'Tay trái'], [12, 16, 'rightUpperArm', 'Tay phải']]) {
          const q = a.quats?.[k];
          if (!q || vis(sh) < 0.4 || vis(wr) < 0.4) continue;
          const up2d = lm[sh].y - lm[wr].y;
          const up3d = DOWN_VEC.clone().applyQuaternion(q).y;
          if (up2d > 0.06 && up3d < -0.2) {
            lastAuditFlags.push({ t: f.t, actor: a.id, reason: `${label} video giơ, model hạ` });
          } else if (up2d < -0.04 && up3d > 0.35) {
            lastAuditFlags.push({ t: f.t, actor: a.id, reason: `${label} video hạ, model giơ` });
          }
        }
      }
      if (prev && !f.cut) {
        const pa = (prev.actors || []).find((x) => x.id === a.id);
        if (pa) {
          for (const [k, label] of [['leftUpperArm', 'Giật tay trái'], ['rightUpperArm', 'Giật tay phải'], ['leftUpperLeg', 'Giật chân trái'], ['rightUpperLeg', 'Giật chân phải']]) {
            const q0 = pa.quats?.[k], q1 = a.quats?.[k];
            if (q0 && q1) {
              const d0 = DOWN_VEC.clone().applyQuaternion(q0).normalize();
              const d1 = DOWN_VEC.clone().applyQuaternion(q1).normalize();
              const deg = (d0.angleTo(d1) * 180) / Math.PI;
              if (deg > 72) lastAuditFlags.push({ t: f.t, actor: a.id, reason: `${label} (${Math.round(deg)}°)` });
            }
          }
        }
      }
    }
  }
  const compact = [];
  for (const fl of lastAuditFlags) {
    if (!compact.some((c) => c.actor === fl.actor && Math.abs(c.t - fl.t) < 0.35 && c.reason === fl.reason)) {
      compact.push(fl);
    }
  }
  lastAuditFlags = compact.slice(0, 16);
  const scanned = capturedFrames.length;
  if (lastAuditFlags.length === 0) {
    el.ppFlagList.innerHTML = '<span style="color:var(--ok);">Không thấy tay xuyên thân, giật đột ngột, hay tay giơ/hạ ngược video.</span>';
    if (announce) showPpNotice('ok', `Quét lỗi xong.\nĐã kiểm tra ${scanned} khung hình.\nKhông thấy tay xuyên thân, giật đột ngột, hay tay giơ/hạ ngược video.\nLưu ý: quét này không chứng minh cả tư thế đã giống video.`);
    return;
  }
  const kinds = {};
  for (const fl of lastAuditFlags) {
    const key = String(fl.reason).replace(/\s*\([^)]*\)\s*$/, '');
    kinds[key] = (kinds[key] || 0) + 1;
  }
  const kindText = Object.entries(kinds).map(([k, n]) => `${n} ${k.toLowerCase()}`).join(', ');
  if (announce) showPpNotice('warn', `Quét lỗi xong.\nĐã kiểm tra ${scanned} khung hình, thấy ${lastAuditFlags.length} lỗi: ${kindText}.\nBấm từng dòng cam bên dưới để nhảy tới chỗ cần sửa.`);
  el.ppFlagList.innerHTML = `<span style="color:var(--ochre);font-weight:600;">${lastAuditFlags.length} lỗi — bấm một dòng để nhảy tới và sửa:</span>`;
  for (const fl of lastAuditFlags) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.style.cssText = 'padding:2px 8px;font-size:11px;border-color:var(--ochre);color:var(--ochre);background:var(--ochre-bg);';
    btn.textContent = `t=${fl.t.toFixed(2)}s · nhân vật A${fl.actor + 1} · ${fl.reason}`;
    btn.addEventListener('click', () => {
      if (el.ppActorSel) el.ppActorSel.value = String(fl.actor);
      if (el.ppStartT) el.ppStartT.value = Math.max(0, fl.t - 0.15).toFixed(2);
      if (el.ppEndT) el.ppEndT.value = (fl.t + 0.15).toFixed(2);
      if (currentMediaKind === 'video') {
        el.refVideo.pause();
        isPlayingRtm = false;
        el.refVideo.currentTime = fl.t;
        lastVideoScrubT = fl.t;
      }
      renderInterpolatedRtmFrame(fl.t);
      if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
      showPpNotice('info', `Đã nhảy tới ${fl.t.toFixed(2)} giây, nhân vật A${fl.actor + 1}.\nLỗi: ${fl.reason}.\nKhoảng sửa đã đặt ${el.ppStartT?.value || '?'}s – ${el.ppEndT?.value || '?'}s. Chọn nút sửa tay/chân ở trên nếu muốn sửa tay.`);
    });
    el.ppFlagList.appendChild(btn);
  }
}
el.btnPpUseNow?.addEventListener('click', () => {
  const curT = currentMediaKind === 'video' ? (el.refVideo.currentTime || 0) : 0;
  el.ppStartT.value = Math.max(0, curT - 0.20).toFixed(2);
  el.ppEndT.value = (curT + 0.20).toFixed(2);
  el.logLine.textContent = `Đã chọn khoảng hậu kỳ: ${el.ppStartT.value}s – ${el.ppEndT.value}s`;
});

el.btnAuditFrames?.addEventListener('click', () => auditKeyframes(true));
el.btnPpLeftFront?.addEventListener('click', () => applyPostProcessAction('left_front'));
el.btnPpLeftBack?.addEventListener('click', () => applyPostProcessAction('left_back'));
el.btnPpRightFront?.addEventListener('click', () => applyPostProcessAction('right_front'));
el.btnPpRightBack?.addEventListener('click', () => applyPostProcessAction('right_back'));
el.btnPpSmoothRange?.addEventListener('click', () => applyPostProcessAction('smooth'));
el.btnPpDropArms?.addEventListener('click', () => applyPostProcessAction('drop_arms'));
el.btnPpStraightLegs?.addEventListener('click', () => applyPostProcessAction('straight_legs'));

el.btnPpUndo?.addEventListener('click', () => {
  if (ppUndoStack.length === 0) return;
  const prev = ppUndoStack.pop();
  for (let i = 0; i < capturedFrames.length && i < prev.length; i++) {
    for (const pa of prev[i].actors) {
      const targetA = (capturedFrames[i].actors || []).find((a) => a.id === pa.id);
      if (!targetA) continue;
      for (const k of Object.keys(pa.pose)) {
        if (k === 'rootPos') continue;
        const arr = pa.pose[k];
        const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(arr[0], arr[1], arr[2], 'XYZ'));
        syncActorJointFromQuat(capturedFrames[i], targetA, k, q);
      }
    }
  }
  el.btnPpUndo.disabled = ppUndoStack.length === 0;
  refreshPlaybackAfterPostProcess();
  auditKeyframes();
  showPpNotice('ok', 'Đã hoàn tác bước sửa vừa rồi.\nCảnh đã trở về trước bước đó.');
});

el.btnExportPostPkg?.addEventListener('click', async () => {
  if (capturedFrames.length === 0) {
    showPpNotice('warn', 'Gửi gói AI: chưa làm được.\nChưa có khung hình mocap. Hãy quét video trước, rồi bấm Gửi gói AI.');
    return;
  }
  const pkgNameRaw = (el.ppPkgName?.value || '').trim() || `${currentVideoName}_hauky`;
  const btn = el.btnExportPostPkg;
  const oldLabel = btn ? btn.textContent : '';
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Đang gửi…';
  }
  showPpNotice('busy', `Đang gửi gói AI "${pkgNameRaw}".\nĐang chụp ảnh và lưu keyframe. Chưa xong — đợi dòng này đổi thành "Đã gửi".`);
  try {
    const idxs = getTargetFrameIndices();
    const pickTimes = [];
    for (const fl of lastAuditFlags.slice(0, 4)) pickTimes.push({ t: fl.t, reason: `A${fl.actor + 1} ${fl.reason}` });
    if (idxs.length > 0 && pickTimes.length < 5) {
      const mid = capturedFrames[idxs[Math.floor(idxs.length / 2)]];
      pickTimes.push({ t: mid.t, reason: 'Khung hình đang chọn sửa' });
    }
    const snaps = [];
    for (const pt of pickTimes) {
      const seqMatch = rtmPlaybackSeq.reduce((best, cur) => (Math.abs(cur.t - pt.t) < Math.abs(best.t - pt.t) ? cur : best), rtmPlaybackSeq[0]);
      if (seqMatch) {
        renderInterpolatedRtmFrame(seqMatch.t);
        const s = await captureSideBySideSnapshot(seqMatch.t, seqMatch.preview, seqMatch.solvedMeta, true);
        s.reason = pt.reason;
        snaps.push(s);
      }
    }
    const rStart = parseFloat(el.ppStartT.value) || 0;
    const rEnd = parseFloat(el.ppEndT.value) || 0;
    const allCompact = buildCompactPayload().frames;
    let scoped = [];
    if (rEnd > rStart + 0.01) {
      const firstIdx = allCompact.findIndex((fr) => fr.t >= rStart);
      let lastIdx = allCompact.length - 1;
      for (let i = allCompact.length - 1; i >= 0; i--) {
        if (allCompact[i].t <= rEnd) { lastIdx = i; break; }
      }
      const lo = Math.max(0, (firstIdx >= 0 ? firstIdx : 0) - 2);
      const hi = Math.min(allCompact.length - 1, lastIdx + 2);
      scoped = allCompact.slice(lo, hi + 1);
    } else if (lastAuditFlags.length > 0) {
      const keepIdx = new Set();
      for (let i = 0; i < allCompact.length; i++) {
        if (lastAuditFlags.some((fl) => Math.abs(allCompact[i].t - fl.t) <= 0.06)) {
          for (let k = Math.max(0, i - 2); k <= Math.min(allCompact.length - 1, i + 2); k++) keepIdx.add(k);
        }
      }
      scoped = Array.from(keepIdx).sort((a, b) => a - b).map((i) => allCompact[i]);
    } else {
      scoped = allCompact.slice(0, 30);
    }
    if (scoped.length > 48) scoped = scoped.slice(0, 48);
    const prevEulerByActor = {};
    const unwrap3 = (prev, cur) => cur.map((v, idx) => {
      let a = v;
      while (a - prev[idx] > Math.PI) a -= 2 * Math.PI;
      while (a - prev[idx] < -Math.PI) a += 2 * Math.PI;
      return Number(a.toFixed(3));
    });
    const leanKeyframes = scoped.map((fr) => ({
      frame: fr.frame,
      t: fr.t,
      ...(fr.cut ? { cut: true } : {}),
      actors: (fr.actors || []).map((ac) => {
        const pid = ac.id ?? 0;
        const outA = { id: pid, root: ac.root };
        const pMap = (prevEulerByActor[pid] = prevEulerByActor[pid] || {});
        for (const jk of ['lt', 'ut', 'hd', 'lua', 'lla', 'rua', 'rla', 'lul', 'lll', 'rul', 'rll']) {
          if (!ac[jk]) continue;
          outA[jk] = (!fr.cut && pMap[jk]) ? unwrap3(pMap[jk], ac[jk]) : ac[jk];
          pMap[jk] = outA[jk];
        }
        return outA;
      }),
    }));
    const payload = {
      package_name: pkgNameRaw,
      scene: currentVideoName,
      range: { tStart: rStart, tEnd: rEnd },
      flagged_frames: lastAuditFlags,
      keyframes: leanKeyframes,
      snapshots: snaps,
    };
    const res = await fetch('/api/export_postprocess_package', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const out = await res.json().catch(() => ({ ok: false, error: `Server trả mã ${res.status}` }));
    if (out.ok) {
      const savedAs = `workspace_data/03_postprocess/${out.package_name}/package.json`;
      showPpNotice('ok', `Đã gửi gói AI "${out.package_name}".\nĐã lưu ${leanKeyframes.length} khung hình, ${out.snapshots} ảnh, ${out.flagged} cảnh báo.\nNơi lưu: ${savedAs}\nViệc tiếp theo: nhờ AI viết fixes.json trong cùng thư mục, rồi chọn file đó và bấm Nạp sửa AI. Cảnh mocap chưa bị sửa ở bước này.`);
      await refreshAiFixList();
    } else {
      showPpNotice('err', `Gửi gói AI thất bại. Gói chưa được lưu.\nLý do: ${out.error || 'không rõ lỗi'}.`);
    }
  } catch (err) {
    showPpNotice('err', `Gửi gói AI thất bại. Gói chưa được lưu.\nLý do: ${err?.message || err}.`);
  } finally {
    if (btn) {
      btn.textContent = oldLabel || 'Gửi gói AI';
      btn.disabled = capturedFrames.length === 0;
    }
  }
});
function fillFixSelect(files, preferred) {
  if (!el.ppFixSelect) return;
  const prev = preferred || el.ppFixSelect.value;
  el.ppFixSelect.innerHTML = '';
  if (!files.length) {
    el.ppFixSelect.innerHTML = '<option value="">(Chưa có bản sửa)</option>';
    const cap = document.getElementById('ppFixCaption');
    if (cap) cap.textContent = 'Chưa có file. Đặt fixes.json trong workspace_data/03_postprocess/<tên gói>/fixes.json rồi tải lại danh sách.';
    return;
  }
  for (const item of files) {
    const name = typeof item === 'string' ? item : item.name;
    const count = typeof item === 'object' && item ? item.count : null;
    const summary = typeof item === 'object' && item ? (item.summary || '') : '';
    const opt = document.createElement('option');
    opt.value = name;
    const short = String(name).replace(/\/fixes\.json$/, '').replace(/_fixes\.json$/, '');
    opt.textContent = count == null ? name : `${short} · ${count} sửa`;
    opt.title = summary ? `${ppFixRelPath(name)}\n${summary}` : ppFixRelPath(name);
    opt.dataset.summary = summary;
    opt.dataset.count = count == null ? '' : String(count);
    el.ppFixSelect.appendChild(opt);
  }
  if (prev && [...el.ppFixSelect.options].some((o) => o.value === prev)) el.ppFixSelect.value = prev;
  announceSelectedFix(false);
}
function announceSelectedFix(fromUser) {
  const cap = document.getElementById('ppFixCaption');
  const name = el.ppFixSelect?.value || '';
  if (!name) {
    if (cap) cap.textContent = 'Chưa chọn file. Bản sửa nằm trong workspace_data/03_postprocess/<tên gói>/fixes.json';
    return;
  }
  const opt = el.ppFixSelect.selectedOptions?.[0];
  const count = opt?.dataset.count;
  const summary = opt?.dataset.summary || '';
  const rel = ppFixRelPath(name);
  const countText = count === '' || count == null ? 'chưa rõ số mục' : `${count} mục sửa`;
  if (cap) cap.textContent = `Đang chọn: ${rel} — ${countText}. Chưa áp cho đến khi bấm Nạp sửa AI.`;
  if (fromUser) {
    showPpNotice('info', `Đã chọn file "${name}" (${countText}). Chưa áp vào cảnh.\nĐường dẫn: ${rel}${summary ? `\nNội dung file: ${summary}` : ''}\nBấm "Nạp sửa AI" nếu muốn áp các sửa này.`);
  }
}
async function refreshAiFixList() {
  if (!el.ppFixSelect) return;
  try {
    const res = await fetch('/api/postprocess_fixes');
    const out = await res.json();
    let files = Array.isArray(out.files) ? out.files : [];
    const alreadyDetailed = files[0] && typeof files[0] === 'object' && 'count' in files[0];
    if (!alreadyDetailed && files.length) {
      const names = files.map((f) => (typeof f === 'string' ? f : f.name)).filter(Boolean);
      files = await Promise.all(names.map(async (name) => {
        try {
          const r = await fetch(`/api/postprocess_fixes?file=${encodeURIComponent(name)}`);
          const j = await r.json();
          const list = Array.isArray(j.fixes?.fixes) ? j.fixes.fixes : [];
          return { name: j.file || name, count: list.length, summary: j.fixes?.summary || '' };
        } catch {
          return { name, count: null, summary: 'Không đọc được file' };
        }
      }));
    }
    fillFixSelect(files);
  } catch {
    showPpNotice('err', 'Không tải được danh sách bản sửa.\nServer studio có thể đã tắt. Mở lại START_STUDIO.bat rồi tải lại trang.');
  }
}
el.ppFixSelect?.addEventListener('change', () => announceSelectedFix(true));
refreshAiFixList();
if (el.geminiApiKey) {
  try { el.geminiApiKey.value = localStorage.getItem('mocap_gemini_api_key') || ''; } catch {}
  el.geminiApiKey.addEventListener('change', () => {
    try { localStorage.setItem('mocap_gemini_api_key', el.geminiApiKey.value.trim()); } catch {}
  });
}
el.btnCopyGeminiPrompt?.addEventListener('click', async () => {
  const txt = (el.geminiPromptOut?.value || '').trim();
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    const old = el.btnCopyGeminiPrompt.textContent;
    el.btnCopyGeminiPrompt.textContent = 'Đã copy! Dán vào chat Antigravity';
    setTimeout(() => { el.btnCopyGeminiPrompt.textContent = old; }, 2200);
  } catch {
    el.geminiPromptOut?.select();
    document.execCommand('copy');
  }
});
el.btnGeminiVisionLearn?.addEventListener('click', async () => {
  if (capturedFrames.length === 0) {
    showPpNotice('warn', 'Gemini Vision: chưa có dữ liệu mocap. Hãy quét video trước.');
    return;
  }
  const btn = el.btnGeminiVisionLearn;
  const oldLabel = btn ? btn.textContent : '';
  const apiKey = (el.geminiApiKey?.value || '').trim();
  if (apiKey) {
    try { localStorage.setItem('mocap_gemini_api_key', apiKey); } catch {}
  }
  const pkgNameRaw = (el.ppPkgName?.value || '').trim() || `${currentVideoName}_gemini`;
  if (btn) { btn.disabled = true; btn.textContent = 'Gemini đang xem…'; }
  showPpNotice('busy', 'Đang chụp chuỗi chuyển động 3D (2D + Chính diện + Góc ngang) và gửi Gemini Vision xem & học…');
  try {
    const rawIdxs = getTargetFrameIndices();
    const idxs = rawIdxs.length >= 10
      ? rawIdxs
      : Array.from({ length: capturedFrames.length }, (_, i) => i);
    const pickSet = new Set();
    const stride = Math.max(1, Math.floor(idxs.length / 8));
    for (let i = 0; i < idxs.length; i += stride) pickSet.add(idxs[i]);
    if (idxs.length) pickSet.add(idxs[idxs.length - 1]);
    for (const fl of lastAuditFlags.slice(0, 4)) {
      let bestI = 0, bestD = Infinity;
      for (let i = 0; i < capturedFrames.length; i++) {
        const d = Math.abs(capturedFrames[i].t - fl.t);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      pickSet.add(bestI);
    }
    const sortedIdxs = Array.from(pickSet).sort((a, b) => a - b).slice(0, 12);
    const snaps = [];
    for (const fi of sortedIdxs) {
      const fr = capturedFrames[fi];
      if (!fr) continue;
      const seqMatch = rtmPlaybackSeq.reduce((best, cur) => (Math.abs(cur.t - fr.t) < Math.abs(best.t - fr.t) ? cur : best), rtmPlaybackSeq[0]);
      if (seqMatch) {
        renderInterpolatedRtmFrame(seqMatch.t);
        const s = await captureSideBySideSnapshot(seqMatch.t, seqMatch.preview, seqMatch.solvedMeta, true);
        const flagMatch = lastAuditFlags.find((fl) => Math.abs(fl.t - fr.t) < 0.06);
        s.reason = flagMatch ? `A${flagMatch.actor + 1} ${flagMatch.reason}` : 'Chuyển động liên tục';
        snaps.push(s);
      }
    }
    const rStart = parseFloat(el.ppStartT?.value) || 0;
    const rEnd = parseFloat(el.ppEndT?.value) || 0;
    const allCompact = buildCompactPayload().frames;
    const compactSlice = sortedIdxs.map((fi) => allCompact[fi]).filter(Boolean);
    const payload = {
      package_name: pkgNameRaw,
      scene: currentVideoName,
      range: { tStart: rStart, tEnd: rEnd },
      flagged_frames: lastAuditFlags,
      keyframes: compactSlice,
      snapshots: snaps,
      api_key: apiKey,
      profile_key: activeRsiContext?.profile_key || '',
    };
    const res = await fetch('/api/gemini_vision_learn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const out = await res.json().catch(() => ({ ok: false, error: `Server trả mã ${res.status}` }));
    if (!out.ok) {
      showPpNotice('err', `Gemini Vision thất bại.\n${out.error || 'Không rõ lỗi'}`);
      return;
    }
    await refreshAiFixList();
    if (el.ppFixSelect && out.fix_file && [...el.ppFixSelect.options].some((o) => o.value === out.fix_file)) {
      el.ppFixSelect.value = out.fix_file;
      announceSelectedFix(false);
    }
    const promptText = (out.antigravity_prompt || '').trim();
    if (el.geminiPromptOut) el.geminiPromptOut.value = promptText;
    if (el.btnCopyGeminiPrompt) el.btnCopyGeminiPrompt.disabled = !promptText;
    const diagText = typeof out.motion_diagnosis === 'string'
      ? out.motion_diagnosis
      : (out.summary || `${out.diagnosis_count || 0} lỗi đã xác nhận đa góc nhìn`);
    const visionReport =
      `Gemini Vision (${out.model || 'auto'}) đã soi ${snaps.length} khung × 6 góc nhìn & tạo prompt sửa gốc!\n` +
      `Tóm tắt: ${diagText}\n` +
      `File prompt: ${out.prompt_file || '-'}\n` +
      `Bấm "Copy prompt gửi Antigravity" bên trên rồi dán vào chat để sửa tận gốc.`;
    showPpNotice('ok', visionReport);
  } catch (err) {
    showPpNotice('err', `Gemini Vision lỗi: ${err?.message || err}`);
  } finally {
    if (btn) {
      btn.textContent = oldLabel || 'Gemini Vision Soi Lỗi → Tạo Prompt';
      btn.disabled = capturedFrames.length === 0;
    }
  }
});
el.btnApplyAiFixes?.addEventListener('click', async () => {
  const btn = el.btnApplyAiFixes;
  const oldLabel = btn ? btn.textContent : '';
  const chosen = el.ppFixSelect?.value || '';
  if (!chosen) {
    showPpNotice('warn', 'Nạp sửa AI: chưa làm được.\nChưa chọn file. Mở danh sách, chọn một bản sửa, rồi bấm Nạp sửa AI.');
    return;
  }
  if (capturedFrames.length === 0) {
    showPpNotice('warn', `Nạp sửa AI: chưa làm được.\nĐã chọn "${chosen}" nhưng chưa có khung hình mocap để áp. Hãy quét video trước.`);
    return;
  }
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Đang nạp…';
  }
  showPpNotice('busy', `Đang nạp "${chosen}".\nChưa xong — đợi dòng này liệt kê từng mục đã áp.`);
  try {
    const url = `/api/postprocess_fixes?file=${encodeURIComponent(chosen)}`;
    const res = await fetch(url);
    const out = await res.json();
    if (!out.ok || !out.fixes || !Array.isArray(out.fixes.fixes) || out.fixes.fixes.length === 0) {
      showPpNotice('warn', `Nạp sửa AI: không áp được "${chosen}".\nFile không có mục sửa, hoặc server không đọc được.\nĐường dẫn kỳ vọng: ${ppFixRelPath(chosen)}`);
      return;
    }
    const lines = [];
    let applied = 0;
    let missed = 0;
    ppBatchApplying = true;
    try {
      for (const fx of out.fixes.fixes) {
        const result = await applyPostProcessAction(fx.action, fx.actor ?? 0, fx.tStart ?? 0, fx.tEnd ?? 0);
        const who = `A${(fx.actor ?? 0) + 1}`;
        const span = `${Number(fx.tStart ?? 0).toFixed(1)}–${Number(fx.tEnd ?? 0).toFixed(1)}s`;
        const what = ppActionLabel(fx.action);
        const why = fx.reason ? ` Lý do: ${fx.reason}` : '';
        if (result?.ok) {
          applied += 1;
          lines.push(`${applied}. ${who}, ${span}: ${what}. Đã sửa ${result.frames} khung.${why}`);
        } else {
          missed += 1;
          lines.push(`Bỏ qua ${who}, ${span}: ${what}. ${result?.why || 'Không áp được.'}${why}`);
        }
      }
    } finally {
      ppBatchApplying = false;
    }
    auditKeyframes();
    const head = missed
      ? `Đã nạp "${out.file || chosen}": áp ${applied} mục, bỏ qua ${missed} mục.`
      : `Đã nạp "${out.file || chosen}": áp ${applied} mục vào mocap.`;
    showPpNotice(missed ? 'warn' : 'ok', `${head}\n${lines.join('\n')}\nĐã quét lại lỗi sau khi nạp. Cảnh đã đổi — bấm Hoàn tác nếu muốn lùi từng bước.`);
    await refreshAiFixList();
    if (el.ppFixSelect && [...el.ppFixSelect.options].some((o) => o.value === (out.file || chosen))) {
      el.ppFixSelect.value = out.file || chosen;
      announceSelectedFix(false);
    }
  } catch (err) {
    showPpNotice('err', `Nạp sửa AI thất bại. Cảnh có thể chỉ đổi một phần.\nLý do: ${err?.message || err}.`);
  } finally {
    if (btn) {
      btn.textContent = oldLabel || 'Nạp sửa AI';
      btn.disabled = capturedFrames.length === 0;
    }
  }
});

// Auto-restore last scanned mocap from server on page reload (supports both 19-joint mocap_v2 and legacy 11-joint!)
async function restoreLatestMocapFromServer() {
  try {
    const res = await fetch('/api/latest_mocap');
    const out = await res.json();
    if (!out.ok || !out.data || !Array.isArray(out.data.frames) || out.data.frames.length === 0) return;
    if (capturedFrames.length > 0) return;

    const unpacked = unpackMocapPayload(out.data, THREE);
    if (!unpacked.capturedFrames.length) return;
    currentVideoName = unpacked.scene || currentVideoName;
    maxDetectedActors = unpacked.maxActors || 1;
    capturedFrames = unpacked.capturedFrames;
    rtmPlaybackSeq = unpacked.rtmPlaybackSeq;

    if (capturedFrames.length > 2 && typeof postScanStabilizeAllActors === 'function') {
      postScanStabilizeAllActors();
    }
    el.mFrames.textContent = String(capturedFrames.length);
    el.btnPlayPause.disabled = false;
    el.btnOpenBlender.disabled = false;
    el.btnExportBlender.disabled = false;
    el.btnExportRoblox.disabled = false;
    enablePostProcessControls(true);
    isPlayingRtm = true;
    rtmPlayStartMs = performance.now();
    renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
    el.logLine.textContent = `Đã khôi phục cảnh "${currentVideoName}" (${capturedFrames.length} frames, ${maxDetectedActors} người) — đang phát lại 3D!`;
  } catch {}
}
// =========================================================================
// INTERACTIVE KEYFRAME TIMELINE & LIVE JOINT EDITOR
// =========================================================================
let kfCurrentIdx = 0;
let timelinePlayheadSec = null;
let copiedActorPose = null;
let kfSliderDragPushedUndo = false;

function syncTimelinePlayButton() {
  const playing = (currentMediaKind === 'video' && el.refVideo && el.refVideo.readyState >= 2)
    ? !el.refVideo.paused
    : Boolean(isPlayingRtm);
  if (el.btnKfPlayToggle) {
    el.btnKfPlayToggle.textContent = playing ? 'Dừng' : 'Phát';
  }
}

function getSelectedKfActor(idx = kfCurrentIdx) {
  const f = capturedFrames[idx];
  if (!f) return { f: null, a: null };
  const actorId = parseInt(el.ppActorSel?.value || '0', 10) || 0;
  const a = (f.actors || []).find((x) => x.id === actorId) || (f.actors || [])[0] || null;
  return { f, a };
}

function syncKfEditorFromFrame(idx, displayTSec = null) {
  if (capturedFrames.length === 0) return;
  kfCurrentIdx = Math.max(0, Math.min(capturedFrames.length - 1, idx));
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  const headT = Number.isFinite(displayTSec) ? displayTSec : f.t;
  timelinePlayheadSec = headT;
  if (el.kfScrubber) el.kfScrubber.value = String(kfCurrentIdx);
  if (el.kfTimeLabel) {
    const fps = parseInt(el.selScanFps?.value, 10) || 24;
    el.kfTimeLabel.textContent = `${headT.toFixed(2)}s · mẫu ${kfCurrentIdx + 1}/${capturedFrames.length} · ${fps} mẫu/giây`;
  }
  if (typeof drawKfTimeline === 'function') drawKfTimeline();
  if (kfSliderDragPushedUndo) return;

  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  const isPos = jKey === 'rootPos';
  const sliders = [el.kfSlideX, el.kfSlideY, el.kfSlideZ];
  const vals = [el.kfValX, el.kfValY, el.kfValZ];
  const raw = a.pose?.[jKey] || [0, 0, 0];

  for (let c = 0; c < 3; c++) {
    const sl = sliders[c];
    if (!sl) continue;
    if (isPos) {
      sl.min = '-2.5'; sl.max = '2.5'; sl.step = '0.02';
      sl.value = String(Number(raw[c] || 0).toFixed(2));
      if (vals[c]) vals[c].textContent = `${Number(sl.value).toFixed(2)}m`;
    } else {
      sl.min = '-180'; sl.max = '180'; sl.step = '1';
      const deg = Math.round(((raw[c] || 0) * 180) / Math.PI);
      sl.value = String(Math.max(-180, Math.min(180, deg)));
      if (vals[c]) vals[c].textContent = `${sl.value}°`;
    }
  }
}

function jumpToKfFrame(idx) {
  if (capturedFrames.length === 0) return;
  isPlayingRtm = false;
  if (currentMediaKind === 'video' && el.refVideo && !el.refVideo.paused) el.refVideo.pause();
  syncKfEditorFromFrame(idx);
  const f = capturedFrames[kfCurrentIdx];
  if (currentMediaKind === 'video' && el.refVideo && Number.isFinite(el.refVideo.duration)) {
    const clampedT = Math.min(el.refVideo.duration, Math.max(0, f.t));
    el.refVideo.currentTime = clampedT;
    lastVideoScrubT = clampedT;
  }
  renderInterpolatedRtmFrame(f.t);
  syncTimelinePlayButton();
}

function applyKfSlidersLive() {
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  if (!kfSliderDragPushedUndo) {
    pushPpUndoSnapshot();
    kfSliderDragPushedUndo = true;
  }
  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  const vx = parseFloat(el.kfSlideX?.value || '0') || 0;
  const vy = parseFloat(el.kfSlideY?.value || '0') || 0;
  const vz = parseFloat(el.kfSlideZ?.value || '0') || 0;

  if (jKey === 'rootPos') {
    a.pose.rootPos = [Number(vx.toFixed(4)), Number(vy.toFixed(4)), Number(vz.toFixed(4))];
    if (a.id === 0 && f.pose) f.pose.rootPos = [...a.pose.rootPos];
    if (el.kfValX) el.kfValX.textContent = `${vx.toFixed(2)}m`;
    if (el.kfValY) el.kfValY.textContent = `${vy.toFixed(2)}m`;
    if (el.kfValZ) el.kfValZ.textContent = `${vz.toFixed(2)}m`;
  } else {
    const q = new THREE.Quaternion().setFromEuler(
      new THREE.Euler((vx * Math.PI) / 180, (vy * Math.PI) / 180, (vz * Math.PI) / 180, 'XYZ')
    );
    syncActorJointFromQuat(f, a, jKey, q);
    if (el.kfValX) el.kfValX.textContent = `${Math.round(vx)}°`;
    if (el.kfValY) el.kfValY.textContent = `${Math.round(vy)}°`;
    if (el.kfValZ) el.kfValZ.textContent = `${Math.round(vz)}°`;
  }
  refreshPlaybackAfterPostProcess(f.t);
}

el.kfScrubber?.addEventListener('input', () => jumpToKfFrame(parseInt(el.kfScrubber.value, 10) || 0));
el.btnKfPrev?.addEventListener('click', () => jumpToKfFrame(kfCurrentIdx - 1));
el.btnKfNext?.addEventListener('click', () => jumpToKfFrame(kfCurrentIdx + 1));
el.kfJointSel?.addEventListener('change', () => syncKfEditorFromFrame(kfCurrentIdx));
el.ppActorSel?.addEventListener('change', () => syncKfEditorFromFrame(kfCurrentIdx));

for (const sl of [el.kfSlideX, el.kfSlideY, el.kfSlideZ]) {
  sl?.addEventListener('pointerdown', () => { kfSliderDragPushedUndo = false; });
  sl?.addEventListener('input', applyKfSlidersLive);
  sl?.addEventListener('change', () => { kfSliderDragPushedUndo = false; auditKeyframes(); });
}

el.btnKfResetJoint?.addEventListener('click', () => {
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  pushPpUndoSnapshot();
  if (jKey === 'rootPos') {
    a.pose.rootPos = [a.pose.rootPos[0], 0, a.pose.rootPos[2]];
    if (a.id === 0 && f.pose) f.pose.rootPos = [...a.pose.rootPos];
  } else {
    syncActorJointFromQuat(f, a, jKey, ID_QUAT.clone());
  }
  syncKfEditorFromFrame(kfCurrentIdx);
  refreshPlaybackAfterPostProcess(f.t);
  auditKeyframes();
});

el.btnKfBlendRange?.addEventListener('click', () => {
  const { f: fCur, a: aCur } = getSelectedKfActor(kfCurrentIdx);
  if (!fCur || !aCur) return;
  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  const actorId = aCur.id;
  const idxs = getTargetFrameIndices();
  if (idxs.length < 2) {
    el.logLine.textContent = 'Hãy đặt "Khoảng sửa" (tStart – tEnd) hoặc bấm "Lấy Frame Hiện Tại" rồi mới Nội Suy Mượt Đoạn!';
    return;
  }
  pushPpUndoSnapshot();
  const targetQ = jKey !== 'rootPos' ? aCur.quats?.[jKey]?.clone() : null;
  const targetPos = jKey === 'rootPos' ? [...aCur.pose.rootPos] : null;
  const midIdx = kfCurrentIdx;
  const iStart = idxs[0], iEnd = idxs[idxs.length - 1];

  for (const fi of idxs) {
    const fObj = capturedFrames[fi];
    const aObj = (fObj.actors || []).find((x) => x.id === actorId);
    if (!aObj) continue;
    // Smooth tent weight peaking at current frame (1.0) and tapering to 0.0 at edges
    let w = 1.0;
    if (fi < midIdx && midIdx > iStart) w = (fi - iStart) / (midIdx - iStart);
    else if (fi > midIdx && iEnd > midIdx) w = (iEnd - fi) / (iEnd - midIdx);
    w = Math.max(0, Math.min(1, w));
    w = w * w * (3 - 2 * w); // smoothstep ease

    if (jKey === 'rootPos' && targetPos && aObj.pose?.rootPos) {
      for (let c = 0; c < 3; c++) {
        aObj.pose.rootPos[c] = Number((aObj.pose.rootPos[c] * (1 - w) + targetPos[c] * w).toFixed(4));
      }
      if (actorId === 0 && fObj.pose) fObj.pose.rootPos = [...aObj.pose.rootPos];
    } else if (targetQ && aObj.quats?.[jKey]) {
      const qMix = aObj.quats[jKey].clone().slerp(targetQ, w);
      syncActorJointFromQuat(fObj, aObj, jKey, qMix);
    }
  }
  refreshPlaybackAfterPostProcess(fCur.t);
  auditKeyframes();
  el.logLine.textContent = `Đã nội suy mượt khớp "${jKey}" sang ${idxs.length} frame cho A${actorId + 1}!`;
});

el.btnKfCopyPose?.addEventListener('click', () => {
  const { a } = getSelectedKfActor(kfCurrentIdx);
  if (!a) return;
  copiedActorPose = JSON.parse(JSON.stringify(a.pose));
  if (el.btnKfPastePose) el.btnKfPastePose.disabled = false;
  el.logLine.textContent = `Đã chép toàn bộ tư thế A${a.id + 1} tại Frame ${kfCurrentIdx + 1}!`;
});

el.btnKfPastePose?.addEventListener('click', () => {
  if (!copiedActorPose) return;
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  pushPpUndoSnapshot();
  for (const k of Object.keys(copiedActorPose)) {
    if (k === 'rootPos') {
      a.pose.rootPos = [...copiedActorPose.rootPos];
      if (a.id === 0 && f.pose) f.pose.rootPos = [...a.pose.rootPos];
    } else {
      const arr = copiedActorPose[k];
      const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(arr[0], arr[1], arr[2], 'XYZ'));
      syncActorJointFromQuat(f, a, k, q);
    }
  }
  syncKfEditorFromFrame(kfCurrentIdx);
  refreshPlaybackAfterPostProcess(f.t);
  auditKeyframes();
  el.logLine.textContent = `Đã dán tư thế vào A${a.id + 1} tại Frame ${kfCurrentIdx + 1}!`;
});

el.btnKfNaturalAll?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  const actorId = parseInt(el.ppActorSel?.value || '0', 10) || 0;
  const t0 = capturedFrames[0].t;
  const t1 = capturedFrames[capturedFrames.length - 1].t;
  applyPostProcessAction('natural_motion', actorId, t0, t1);
});

// =========================================================================
// BLENDER-STYLE 3D TRANSFORM GIZMO & DIRECT LIMB CLICKING
// =========================================================================
const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.setMode('rotate');
gizmo.setSpace('local');
gizmo.setSize(0.78);
const gizmoHelper = typeof gizmo.getHelper === 'function' ? gizmo.getHelper() : gizmo;
scene.add(gizmoHelper);
gizmo.detach();

const GIZMO_JOINT_KEYS = [...JOINT_KEYS];

function updateGizmoAttachment() {
  if (!el.chkGizmo3d?.checked || capturedFrames.length === 0) {
    gizmo.detach();
    return;
  }
  const actorId = parseInt(el.ppActorSel?.value || '0', 10) || 0;
  const actorRig = actors[actorId]?.rig;
  if (!actorRig) {
    gizmo.detach();
    return;
  }
  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  if (jKey === 'rootPos') {
    gizmo.setMode('translate');
    gizmo.setSpace('world');
    gizmo.attach(actorRig.root);
  } else if (actorRig[jKey]) {
    gizmo.setMode('rotate');
    gizmo.setSpace('local');
    gizmo.attach(actorRig[jKey]);
  }
}

gizmo.addEventListener('dragging-changed', (ev) => {
  controls.enabled = !ev.value;
  if (ev.value) {
    isPlayingRtm = false;
    if (currentMediaKind === 'video' && el.refVideo && !el.refVideo.paused) el.refVideo.pause();
    pushPpUndoSnapshot();
  } else {
    auditKeyframes();
    syncToRobloxBridge();
  }
});

gizmo.addEventListener('objectChange', () => {
  if (!gizmo.dragging || capturedFrames.length === 0) return;
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  const actorObj = actors[a.id];
  if (!actorObj) return;
  const jKey = el.kfJointSel?.value || 'leftUpperArm';
  if (jKey === 'rootPos') {
    const p = actorObj.rig.root.position;
    a.pose.rootPos = [
      Number(p.x.toFixed(4)),
      Number((p.y - actorObj.baseRootY).toFixed(4)),
      Number(p.z.toFixed(4)),
    ];
    if (a.id === 0 && f.pose) f.pose.rootPos = [...a.pose.rootPos];
  } else if (actorObj.rig[jKey]) {
    const q = actorObj.rig[jKey].quaternion.clone();
    syncActorJointFromQuat(f, a, jKey, q);
    computeScapulaFollow(actorObj.rig);
  }
  syncKfEditorFromFrame(kfCurrentIdx);
  if (typeof drawKfTimeline === 'function') drawKfTimeline();
});

el.chkGizmo3d?.addEventListener('change', () => {
  if (el.chkGizmo3d.checked) {
    isPlayingRtm = false;
    if (currentMediaKind === 'video' && el.refVideo && !el.refVideo.paused) el.refVideo.pause();
    updateGizmoAttachment();
    el.logLine.textContent = 'Đã bật Gizmo 3D kiểu Blender: Click trực tiếp vào tay/chân/đầu trên khung 3D rồi kéo vòng xoay (R: Xoay · G: Kéo Hông · Esc: Tắt)!';
  } else {
    gizmo.detach();
    el.logLine.textContent = 'Đã tắt Gizmo 3D.';
  }
});

el.kfJointSel?.addEventListener('change', updateGizmoAttachment);
el.ppActorSel?.addEventListener('change', updateGizmoAttachment);

// Click directly on any limb mesh in the 3D viewport to select & attach Gizmo
const limbRaycaster = new THREE.Raycaster();
const limbPointer = new THREE.Vector2();
let ptrDownXY = null;

renderer.domElement.addEventListener('pointerdown', (ev) => {
  ptrDownXY = { x: ev.clientX, y: ev.clientY };
});

renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!el.chkGizmo3d?.checked || gizmo.dragging || capturedFrames.length === 0 || !ptrDownXY) return;
  const dist = Math.hypot(ev.clientX - ptrDownXY.x, ev.clientY - ptrDownXY.y);
  if (dist > 5) return; // was an orbit drag, not a click

  const rect = renderer.domElement.getBoundingClientRect();
  limbPointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  limbPointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  limbRaycaster.setFromCamera(limbPointer, camera);

  const targets = [];
  for (let i = 0; i < actors.length; i++) {
    if (!actors[i].rig.root.visible) continue;
    targets.push(...actors[i].rig.placeholderMeshes);
  }
  const hits = limbRaycaster.intersectObjects(targets, true);
  if (hits.length === 0) return;

  let node = hits[0].object;
  while (node) {
    for (let i = 0; i < actors.length; i++) {
      for (const jk of GIZMO_JOINT_KEYS) {
        if (actors[i].rig[jk] === node) {
          if (el.ppActorSel) el.ppActorSel.value = String(i);
          if (el.kfJointSel) el.kfJointSel.value = jk;
          syncKfEditorFromFrame(kfCurrentIdx);
          updateGizmoAttachment();
          el.logLine.textContent = `Đã chọn khớp ${jk} của A${i + 1} — kéo vòng xoay RGB trên khung 3D để chỉnh!`;
          return;
        }
      }
    }
    node = node.parent;
  }
});

window.addEventListener('keydown', (ev) => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA' || ev.target.tagName === 'SELECT')) return;
  const k = ev.key.toLowerCase();

  if (ev.code === 'Space') {
    ev.preventDefault();
    el.btnPlayPause?.click();
    return;
  }
  if (ev.ctrlKey && k === 'z') {
    ev.preventDefault();
    el.btnPpUndo?.click();
    return;
  }
  if (ev.ctrlKey && k === 'c' && capturedFrames.length > 0) {
    ev.preventDefault();
    el.btnKfCopyPose?.click();
    return;
  }
  if (ev.ctrlKey && k === 'v' && copiedActorPose) {
    ev.preventDefault();
    el.btnKfPastePose?.click();
    return;
  }
  if (ev.altKey && (k === 'r' || k === 'g') && capturedFrames.length > 0) {
    ev.preventDefault();
    el.btnKfResetJoint?.click();
    return;
  }
  if (ev.key === 'ArrowLeft') {
    ev.preventDefault();
    if (ev.shiftKey) el.btnKfFirst?.click();
    else el.btnKfPrev?.click();
    return;
  }
  if (ev.key === 'ArrowRight') {
    ev.preventDefault();
    if (ev.shiftKey) el.btnKfLast?.click();
    else el.btnKfNext?.click();
    return;
  }
  if (ev.key === 'ArrowUp') {
    ev.preventDefault();
    el.btnKfNextKey?.click();
    return;
  }
  if (ev.key === 'ArrowDown') {
    ev.preventDefault();
    el.btnKfPrevKey?.click();
    return;
  }
  if (k === 'i' && capturedFrames.length > 0) {
    ev.preventDefault();
    el.btnKfMarkKey?.click();
    return;
  }
  if (k === 'r' && capturedFrames.length > 0) {
    ev.preventDefault();
    el.btnToolRotate?.click();
    return;
  }
  if (k === 'g' && capturedFrames.length > 0) {
    ev.preventDefault();
    el.btnToolMove?.click();
    return;
  }
  if (k === 'escape') {
    el.btnToolSelect?.click();
    return;
  }
  if (ev.code === 'Numpad1' || k === '1') {
    camera.position.set(0, 1.55, 4.4);
    controls.target.set(0, 1.05, 0);
    controls.update();
  } else if (ev.code === 'Numpad3' || k === '3') {
    camera.position.set(4.4, 1.55, 0);
    controls.target.set(0, 1.05, 0);
    controls.update();
  } else if (ev.code === 'Numpad7' || k === '7') {
    camera.position.set(0, 5.2, 0.05);
    controls.target.set(0, 1.05, 0);
    controls.update();
  } else if (ev.code === 'Numpad0' || ev.key === 'Home') {
    camera.position.set(0, 1.65, 4.2);
    controls.target.set(0, 1.05, 0);
    controls.update();
  }
});

// Blender Left Floating Toolbar inside 3D Viewport + Canvas Dope Sheet Timeline
const userMarkedKeys = new Set();

function setBlenderToolActive(mode) {
  const map = {
    select: el.btnToolSelect,
    move: el.btnToolMove,
    rotate: el.btnToolRotate,
  };
  for (const [k, btn] of Object.entries(map)) {
    if (!btn) continue;
    const on = k === mode;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    btn.style.background = '';
    btn.style.borderColor = '';
    btn.style.color = '';
  }
}

el.btnToolSelect?.addEventListener('click', () => {
  if (el.chkGizmo3d) el.chkGizmo3d.checked = false;
  gizmo.detach();
  setBlenderToolActive('select');
});

el.btnToolMove?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  if (el.chkGizmo3d) el.chkGizmo3d.checked = true;
  if (el.kfJointSel) el.kfJointSel.value = 'rootPos';
  isPlayingRtm = false;
  syncKfEditorFromFrame(kfCurrentIdx);
  updateGizmoAttachment();
  setBlenderToolActive('move');
});

el.btnToolRotate?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  if (el.chkGizmo3d) el.chkGizmo3d.checked = true;
  if (el.kfJointSel?.value === 'rootPos') el.kfJointSel.value = 'leftUpperArm';
  isPlayingRtm = false;
  syncKfEditorFromFrame(kfCurrentIdx);
  updateGizmoAttachment();
  setBlenderToolActive('rotate');
});

el.btnToolReset?.addEventListener('click', () => el.btnKfResetJoint?.click());
el.btnToolUndo?.addEventListener('click', () => el.btnPpUndo?.click());

// Auto-mark keyframe whenever user drags gizmo or sliders
gizmo.addEventListener('objectChange', () => {
  if (gizmo.dragging && capturedFrames.length > 0) userMarkedKeys.add(kfCurrentIdx);
});
for (const sl of [el.kfSlideX, el.kfSlideY, el.kfSlideZ]) {
  sl?.addEventListener('input', () => {
    if (capturedFrames.length > 0) {
      userMarkedKeys.add(kfCurrentIdx);
      drawKfTimeline();
    }
  });
}

function scanFpsNow() {
  return parseInt(el.selScanFps?.value, 10) || 12;
}

function refreshScanFpsHint() {
  const fps = scanFpsNow();
  if (!el.scanFpsHint) return;
  const s0 = Math.max(0, parseFloat(el.trimStart?.value) || 0);
  const s1 = Math.max(0, parseFloat(el.trimEnd?.value) || 0);
  const dur = s1 > s0 ? (s1 - s0) : (Number.isFinite(el.refVideo?.duration) ? el.refVideo.duration : 0);
  const estStr = dur > 0 ? ` Ước tính: ${dur.toFixed(1)}s × ${fps} = ~${Math.ceil(dur * fps)} mẫu (quét hết đoạn).` : '';
  if (fps <= 8) {
    el.scanFpsHint.textContent = `${fps} mẫu/giây: rất nhanh cho cảnh đi lại/nói chuyện, web & Blender tự nội suy mượt ở 24fps.${estStr}`;
  } else if (fps <= 12) {
    el.scanFpsHint.textContent = `${fps} mẫu/giây (khuyên dùng): quét nhanh gấp đôi 24fps, khớp nhịp anime on-twos.${estStr}`;
  } else if (fps >= 24) {
    el.scanFpsHint.textContent = `${fps} mẫu/giây (nặng): chỉ cần cho đoạn ngắn có động tác cực nhanh.${estStr}`;
  } else {
    el.scanFpsHint.textContent = `${fps} mẫu/giây: cân bằng giữa tốc độ GPU và độ chi tiết.${estStr}`;
  }
  if (!capturedFrames.length && el.kfTimeLabel) el.kfTimeLabel.textContent = `Chưa quét · ${fps} mẫu/giây`;
  drawKfTimeline();
}

function drawKfTimeline() {
  const cv = el.kfTimelineCanvas;
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(240, cv.clientWidth || 600);
  const h = Math.max(64, cv.clientHeight || 92);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#181817';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#222220';
  ctx.fillRect(0, 0, w, 22);
  ctx.strokeStyle = '#333330';
  ctx.beginPath();
  ctx.moveTo(0, 22.5);
  ctx.lineTo(w, 22.5);
  ctx.stroke();

  const fps = scanFpsNow();
  if (!capturedFrames.length) {
    ctx.fillStyle = '#d2d0ca';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Thước này là giây. Mỗi vạch nhỏ sau khi quét là 1 mẫu, không phải 1 khung/giây.', w / 2, Math.round(h * 0.48));
    ctx.fillStyle = '#9a9892';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText(`Mặc định ${fps} mẫu mỗi giây. Anime mượt khi phát 24 khung/giây.`, w / 2, Math.round(h * 0.48) + 18);
    return;
  }

  const t0 = Number(capturedFrames[0].t) || 0;
  const t1 = Number(capturedFrames[capturedFrames.length - 1].t) || t0;
  const span = Math.max(1 / fps, t1 - t0);
  const padX = 18;
  const usableW = Math.max(1, w - padX * 2);
  const tToX = (t) => padX + ((t - t0) / span) * usableW;
  const idxToX = (i) => tToX(Number(capturedFrames[i]?.t) || t0);
  const tick = span > 12 ? 1 : span > 4 ? 0.5 : 0.25;
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  const firstTick = Math.ceil((t0 - 1e-6) / tick) * tick;
  for (let t = firstTick; t <= t1 + 1e-4; t += tick) {
    const x = tToX(t);
    const major = Math.abs(t / 1 - Math.round(t)) < 0.02;
    ctx.strokeStyle = major ? '#3d3c38' : '#2a2a27';
    ctx.beginPath();
    ctx.moveTo(x, major ? 22 : 16);
    ctx.lineTo(x, major ? h : 22);
    ctx.stroke();
    if (major) {
      ctx.fillStyle = '#d8d6d0';
      ctx.fillText(`${Math.round(t)}s`, x, 14);
    }
  }

  const trackY = Math.round(22 + (h - 22) * 0.55);
  ctx.fillStyle = '#6d6b66';
  for (let i = 0; i < capturedFrames.length; i++) {
    ctx.fillRect(idxToX(i), trackY - 8, 1, 16);
  }

  const drawDiamond = (x, y, r, fill, stroke) => {
    ctx.beginPath();
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r, y);
    ctx.lineTo(x, y + r);
    ctx.lineTo(x - r, y);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  };

  for (const fl of lastAuditFlags) {
    const fi = capturedFrames.findIndex((fr) => Math.abs(fr.t - fl.t) < 0.04);
    if (fi >= 0) drawDiamond(idxToX(fi), trackY, 4.5, '#e05252', '#181817');
  }
  for (const fi of userMarkedKeys) {
    if (fi >= 0 && fi < capturedFrames.length) drawDiamond(idxToX(fi), trackY, 5.2, '#f5b041', '#181817');
  }

  const headT = Number.isFinite(timelinePlayheadSec)
    ? Math.max(t0, Math.min(t1, timelinePlayheadSec))
    : (Number(capturedFrames[kfCurrentIdx]?.t) || t0);
  const px = tToX(headT);
  ctx.strokeStyle = '#4772b3';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 18);
  ctx.lineTo(px, h);
  ctx.stroke();
  ctx.lineWidth = 1;
  const label = `${headT.toFixed(2)}s`;
  const bw = Math.max(46, label.length * 7 + 12);
  ctx.fillStyle = '#4772b3';
  ctx.beginPath();
  ctx.roundRect(Math.max(2, Math.min(w - bw - 2, px - bw / 2)), 2, bw, 16, 4);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 10px "JetBrains Mono", monospace';
  ctx.fillText(label, Math.max(2, Math.min(w - bw - 2, px - bw / 2)) + bw / 2, 13.5);
}

let timelineDragging = false;
function scrubTimelineFromClientX(clientX) {
  const cv = el.kfTimelineCanvas;
  if (!cv || capturedFrames.length === 0) return;
  const rect = cv.getBoundingClientRect();
  const padX = 18;
  const usableW = Math.max(1, rect.width - padX * 2);
  const u = Math.max(0, Math.min(1, (clientX - rect.left - padX) / usableW));
  const t0 = Number(capturedFrames[0].t) || 0;
  const t1 = Number(capturedFrames[capturedFrames.length - 1].t) || t0;
  const target = t0 + u * Math.max(0.001, t1 - t0);
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < capturedFrames.length; i++) {
    const d = Math.abs((Number(capturedFrames[i].t) || 0) - target);
    if (d < bestD) { bestD = d; best = i; }
  }
  jumpToKfFrame(best);
}

el.kfTimelineCanvas?.addEventListener('pointerdown', (ev) => {
  timelineDragging = true;
  el.kfTimelineCanvas.setPointerCapture(ev.pointerId);
  scrubTimelineFromClientX(ev.clientX);
});
el.kfTimelineCanvas?.addEventListener('pointermove', (ev) => {
  if (timelineDragging) scrubTimelineFromClientX(ev.clientX);
});
el.kfTimelineCanvas?.addEventListener('pointerup', () => { timelineDragging = false; });
el.kfTimelineCanvas?.addEventListener('pointercancel', () => { timelineDragging = false; });
window.addEventListener('resize', drawKfTimeline);
el.selScanFps?.addEventListener('change', refreshScanFpsHint);
el.trimStart?.addEventListener('input', refreshScanFpsHint);
el.trimEnd?.addEventListener('input', refreshScanFpsHint);
refreshScanFpsHint();

// Transport buttons
el.btnKfFirst?.addEventListener('click', () => jumpToKfFrame(0));
el.btnKfLast?.addEventListener('click', () => jumpToKfFrame(Math.max(0, capturedFrames.length - 1)));
el.btnKfPlayToggle?.addEventListener('click', () => el.btnPlayPause?.click());
el.btnKfMarkKey?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  if (userMarkedKeys.has(kfCurrentIdx)) userMarkedKeys.delete(kfCurrentIdx);
  else userMarkedKeys.add(kfCurrentIdx);
  drawKfTimeline();
});
function getSortedAllKeyIndices() {
  const s = new Set(userMarkedKeys);
  for (const fl of lastAuditFlags) {
    const fi = capturedFrames.findIndex((fr) => Math.abs(fr.t - fl.t) < 0.04);
    if (fi >= 0) s.add(fi);
  }
  return Array.from(s).sort((a, b) => a - b);
}
el.btnKfPrevKey?.addEventListener('click', () => {
  const keys = getSortedAllKeyIndices();
  const prev = [...keys].reverse().find((k) => k < kfCurrentIdx);
  if (prev !== undefined) jumpToKfFrame(prev);
});
el.btnKfNextKey?.addEventListener('click', () => {
  const keys = getSortedAllKeyIndices();
  const next = keys.find((k) => k > kfCurrentIdx);
  if (next !== undefined) jumpToKfFrame(next);
});

let activeRsiContext = {
  profile_key: 'REAL_LIFE_FULL_SOLO_NORMAL_DANCE',
  profile_tags: { style: 'REAL_LIFE', shot: 'FULL_SOLO', motion: 'NORMAL_DANCE' },
  ab_status: 'Mặc định',
  total_scans: 0,
  total_user_fixes: 0,
};

  function renderRsiContextLine() {
  if (!el.rsiStrip) return;
  const t = activeRsiContext.profile_tags || {};
  const tagLine = `${t.style || 'REAL_LIFE'} · ${t.shot || 'FULL_SOLO'} · ${t.motion || 'NORMAL_DANCE'}`;
  const d = activeRsiContext.depth_learn || (lastRsiReport && lastRsiReport.depth_learn) || null;
  const stageVi = { LOCK: 'Khóa Z', CALIBRATE: 'Đang đo sâu', FLEX: 'Linh hoạt' };
  const depthLine = d
    ? `  |  Sâu: ${stageVi[d.stage] || d.stage} ${Math.round((d.confidence || 0) * 100)}% · ${d.clips_accepted || 0} clip`
    : '';
  el.rsiStrip.style.display = 'block';
  el.rsiStrip.textContent = `RSI Hồ sơ: ${tagLine}  |  A/B Check: ${activeRsiContext.ab_status}  |  Quét: ${activeRsiContext.total_scans}  ·  Học sửa: ${activeRsiContext.total_user_fixes}${depthLine}`;
}

async function reportRsiUserFix(delta) {
  try {
    const res = await fetch('/api/rsi_learn_fix', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_key: activeRsiContext.profile_key, delta }),
    });
    const out = await res.json();
    if (out.ok) {
      activeRsiContext.total_scans = out.total_scans ?? activeRsiContext.total_scans;
      activeRsiContext.total_user_fixes = out.total_user_fixes ?? activeRsiContext.total_user_fixes;
      renderRsiContextLine();
    }
  } catch {}
}

document.querySelectorAll('.insp-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    const targetId = btn.dataset.tab;
    // Tab trên thanh trên cùng và dải icon bên bảng thuộc tính cùng sáng theo data-tab.
    document.querySelectorAll('.insp-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === targetId));
    document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === targetId));
  });
});

const btnExportMenu = document.getElementById('btnExportMenu');
const exportMenu = document.getElementById('exportMenu');
btnExportMenu?.addEventListener('click', (ev) => {
  ev.stopPropagation();
  exportMenu?.classList.toggle('open');
});
exportMenu?.addEventListener('click', () => exportMenu.classList.remove('open'));
window.addEventListener('click', () => exportMenu?.classList.remove('open'));

if (typeof ResizeObserver !== 'undefined') {
  const vpObserver = new ResizeObserver(() => {
    const w = el.threeContainer?.clientWidth || 1;
    const h = el.threeContainer?.clientHeight || 1;
    if (w > 10 && h > 10) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, true);
    }
    drawKfTimeline();
  });
  if (el.threeContainer) vpObserver.observe(el.threeContainer);
  if (el.kfTimelineCanvas) vpObserver.observe(el.kfTimelineCanvas);
}

let batchLearnAborted = false;
let batchLearnJobId = '';

async function runSingleLearnClip(file) {
  const sJson = await startAnalyzeJob(file, {
    max_actors: parseInt(el.selMaxActors?.value || '2', 10) || 2,
    target_fps: 8,
    max_frames: 64,
    start_sec: 0,
    end_sec: 0,
    fast_track: true,
    use_rsi: true,
    use_depth: true,
    video_style: el.selVideoStyle?.value || 'auto',
  });
  if (!sJson.ok) throw new Error(sJson.error || 'Analyze start failed');
  const jobId = sJson.job_id;
  batchLearnJobId = jobId;
  while (true) {
    if (batchLearnAborted) {
      try { await fetch(`/api/analyze_cancel?job=${encodeURIComponent(jobId)}`); } catch {}
      throw new Error('Đã dừng học hàng loạt');
    }
    await new Promise((r) => setTimeout(r, 320));
    const stRes = await fetch(`/api/analyze_status?job=${encodeURIComponent(jobId)}`);
    const st = await stRes.json();
    if (!st.ok) throw new Error(st.error || 'Status error');
    if (st.status === 'done') return st.result;
    if (st.status === 'error') throw new Error(st.error || 'GPU scan error');
  }
}

async function runBatchDepthLearning(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith('video/') || /\.(mp4|webm|mov|mkv)$/i.test(f.name));
  if (files.length === 0) return;
  batchLearnAborted = false;
  if (el.btnBatchLearn) el.btnBatchLearn.disabled = true;
  if (el.btnStopBatchLearn) el.btnStopBatchLearn.disabled = false;
  if (el.batchLearnBar) el.batchLearnBar.style.width = '0%';

  for (let i = 0; i < files.length; i++) {
    if (batchLearnAborted) break;
    const f = files[i];
    if (el.batchLearnStatus) {
      el.batchLearnStatus.textContent = `Clip ${i + 1}/${files.length}: Đang học "${f.name}" trên RTX 3050...`;
    }
    try {
      const res = await runSingleLearnClip(f);
      const dl = (res.rsi && res.rsi.depth_learn) || res.depth_learn;
      if (res.rsi) {
        lastRsiReport = res.rsi;
        activeRsiContext = {
          profile_key: res.rsi.profile_key || activeRsiContext.profile_key,
          profile_tags: res.rsi.profile_tags || activeRsiContext.profile_tags,
          ab_status: res.rsi.ab_status || 'Mặc định',
          total_scans: res.rsi.total_scans ?? activeRsiContext.total_scans,
          total_user_fixes: res.rsi.total_user_fixes ?? activeRsiContext.total_user_fixes,
          depth_learn: dl,
        };
        renderRsiContextLine();
      }
      if (el.batchLearnBar) {
        el.batchLearnBar.style.width = `${Math.round(((i + 1) / files.length) * 100)}%`;
      }
      if (el.batchLearnStatus) {
        const msg = dl ? dl.reason : `${res.detected_frames}/${res.total_frames}f`;
        el.batchLearnStatus.textContent = `Xong ${i + 1}/${files.length} ("${f.name}") · ${msg}`;
      }
    } catch (err) {
      if (batchLearnAborted) break;
      if (el.batchLearnStatus) {
        el.batchLearnStatus.textContent = `Bỏ qua clip ${i + 1}/${files.length} ("${f.name}"): ${err.message || err}`;
      }
    }
    await new Promise((r) => setTimeout(r, 4000));
  }

  if (el.btnBatchLearn) el.btnBatchLearn.disabled = false;
  if (el.btnStopBatchLearn) el.btnStopBatchLearn.disabled = true;
  if (batchLearnAborted && el.batchLearnStatus) {
    el.batchLearnStatus.textContent = 'Đã dừng học hàng loạt theo yêu cầu.';
  } else if (el.batchLearnStatus) {
    el.batchLearnStatus.textContent += ' · Hoàn tất khóa học!';
  }
}

el.btnBatchLearn?.addEventListener('click', () => el.batchLearnInput?.click());
el.batchLearnInput?.addEventListener('change', (ev) => {
  if (ev.target.files?.length) runBatchDepthLearning(ev.target.files);
  ev.target.value = '';
});
el.btnStopBatchLearn?.addEventListener('click', () => {
  batchLearnAborted = true;
  if (batchLearnJobId) {
    fetch(`/api/analyze_cancel?job=${encodeURIComponent(batchLearnJobId)}`).catch(() => {});
  }
  if (el.btnStopBatchLearn) el.btnStopBatchLearn.disabled = true;
  if (el.batchLearnStatus) el.batchLearnStatus.textContent = 'Đang cắt GPU... clip hiện tại sẽ dừng, không học clip sau.';
});

restoreLatestMocapFromServer();
