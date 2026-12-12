import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin } from '@pixiv/three-vrm';
import { humanizeActorArms } from './solvers/arm_humanize.js';
import { JOINT_KEYS, computeScapulaFollow } from './solvers/rig_solver.js';
import {
  cloneVrmScene,
  isVrmAsset,
  prepareVrmRetarget,
  resetVrmSecondaryAnimation,
  setVrmSkeletonVisible,
  syncVrmRetarget,
} from './retarget/vrm_retarget.js';
import {
  createVrmColliderHelpers,
  setVrmColliderHelpersVisible,
} from './retarget/vrm_colliders.js';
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
} from './solvers/studio_bridge.js';
import { renderKfTimeline, computeScrubTimeFromClientX } from './timeline_ui.js';
import { syncActorsConfidenceOverlay, toggleLimbOverrideInShot, swapActorIdsInShot } from './confidence_overlay.js';
import { segmentFramesIntoShots } from './solvers/shot_framing.js';
import { initOfflineMediaPipe, runOfflineMediaPipeVideoPass } from './mediapipe_offline.js';
import { createMediaPipeController, decideCaptureRoute, describeMediaPipeStatus, engineRunLabel } from './engine_select.js';
import { mapHandLandmarksToActors } from './retarget/vrm_fingers.js';
import { fuseMultiEngineSequences } from './solvers/multi_engine_fusion.js';
import {
  findNearestFrameIndex,
  saveManualQaState,
  loadManualQaState,
  createManualFlagEntry,
  addManualFlag,
  removeManualFlagById,
  mergeAuditAndManualFlags,
  formatFusionPassStatus,
} from './manual_qa_flags.js';
import { generateBlenderSkirtPhysicsScript } from './exporters/skirt_physics.js';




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
  btnWebcam: document.getElementById('btnWebcam'),
  btnUpperBodyMode: document.getElementById('btnUpperBodyMode'),
  selEngine: document.getElementById('selEngine'),
  mpEngineStatus: document.getElementById('mpEngineStatus'),
  btnMpRetry: document.getElementById('btnMpRetry'),
  btnMpFallback: document.getElementById('btnMpFallback'),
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
  chkVrmBoneLimits: document.getElementById('chkVrmBoneLimits'),
  btnVrmResetPose: document.getElementById('btnVrmResetPose'),
  chkShowColliders: document.getElementById('chkShowColliders'),
  vrmColliderStatus: document.getElementById('vrmColliderStatus'),
  btnPlayPause: document.getElementById('btnPlayPause'),
  btnCapture: document.getElementById('btnCapture'),
  btnOpenBlender: document.getElementById('btnOpenBlender'),
  btnExportBlender: document.getElementById('btnExportBlender'),
  btnExportRoblox: document.getElementById('btnExportRoblox'),
  btnReloadSceneSet: document.getElementById('btnReloadSceneSet'),
  btnSaveDiag: document.getElementById('btnSaveDiag'),
  selMaxActors: document.getElementById('selMaxActors'),
  chkDepth: document.getElementById('chkDepth'),
  chkConfOverlay: document.getElementById('chkConfOverlay'),
  btnToggleLimbSide: document.getElementById('btnToggleLimbSide'),
  btnSwapActors: document.getElementById('btnSwapActors'),
  chkFootLockIk: document.getElementById('chkFootLockIk'),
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

  btnAuditFrames: document.getElementById('btnAuditFrames'),
  btnExportPostPkg: document.getElementById('btnExportPostPkg'),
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
  ppManualKind: document.getElementById('ppManualKind'),
  ppManualNote: document.getElementById('ppManualNote'),
  btnAddManualFlag: document.getElementById('btnAddManualFlag'),
  btnClearManualFlags: document.getElementById('btnClearManualFlags'),
  fusionPassBadge: document.getElementById('fusionPassBadge'),
  chkDressBlendshape: document.getElementById('chkDressBlendshape'),
  chkDressFk: document.getElementById('chkDressFk'),
  chkDressExtreme: document.getElementById('chkDressExtreme'),
  chkDressCage: document.getElementById('chkDressCage'),
  chkDressFinalTest: document.getElementById('chkDressFinalTest'),
  chkDressParams: document.getElementById('chkDressParams'),
  dressColliderX: document.getElementById('dressColliderX'),
  dressColliderY: document.getElementById('dressColliderY'),
  dressColliderZ: document.getElementById('dressColliderZ'),
  dressStiffness: document.getElementById('dressStiffness'),
  dressStiffnessVal: document.getElementById('dressStiffnessVal'),
  dressAcceptanceNote: document.getElementById('dressAcceptanceNote'),
  btnDressFlagFrame: document.getElementById('btnDressFlagFrame'),
  btnDressSaveAcceptance: document.getElementById('btnDressSaveAcceptance'),
  dressAcceptanceStatus: document.getElementById('dressAcceptanceStatus'),
  vrmPosePreset: document.getElementById('vrmPosePreset'),
  btnApplyVrmPose: document.getElementById('btnApplyVrmPose'),
  btnCaptureVrmViews: document.getElementById('btnCaptureVrmViews'),
  vrmLimitHead: document.getElementById('vrmLimitHead'),
  vrmLimitArm: document.getElementById('vrmLimitArm'),
  vrmLimitKnee: document.getElementById('vrmLimitKnee'),
  vrmPoseDefectNote: document.getElementById('vrmPoseDefectNote'),
  vrmTestModel: document.getElementById('vrmTestModel'),
  btnSaveVrmPoseLog: document.getElementById('btnSaveVrmPoseLog'),
  btnExportVrmWeightNotes: document.getElementById('btnExportVrmWeightNotes'),
  vrmPoseTestStatus: document.getElementById('vrmPoseTestStatus'),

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
  selSkirtPhysicsProfile: document.getElementById('selSkirtPhysicsProfile'),
  btnExportSkirtPhysics: document.getElementById('btnExportSkirtPhysics'),
  skirtPhysicsStatus: document.getElementById('skirtPhysicsStatus'),
};

const ctx = el.overlayCanvas.getContext('2d');
const MAX_SLOTS = 4;
const ACTOR_COLORS = ['#34D399', '#F59E0B', '#60A5FA', '#F472B6'];
const ACTOR_SHIRT_HEX = [0xC82B22, 0x1B4332, 0x2563EB, 0x9A5B13];




let poseLandmarker = null; // đồng bộ từ mpController (chỉ khác null khi landmarker đã khởi tạo xong)
let handLandmarker = null;
let lastHandResult = null;
let lastHandDetectionMs = -Infinity;
let lastEngineRun = null; // engine thực sự chạy ở lần quét gần nhất: { engine, delegate?, fallbackFrom?, mpPass? }
let isCapturing = false;
let capturedFrames = [];
let lastVideoTime = -1;
let currentVideoName = 'scene_01';
let currentMediaFile = null;
let currentMediaKind = 'video';
let liveCameraStream = null;
let isLiveCameraActive = false;
let isLiveCameraStarting = false;
let liveCameraStartMs = 0;
let liveLastStoredSec = -Infinity;
let liveCameraPreviousEngine = null;
let liveVideoFrameAvailable = false;
let liveVideoFrameCallbackId = null;
let upperBodyOnlyMode = false;
let rtmPlaybackSeq = [];
let isPlayingRtm = false;
let isScanningRtm = false;
let rtmPlayStartMs = 0;
let vrmPhysicsAccumulator = 0;
let vrmPhysicsLastMs = performance.now();
let loadedRobloxAsset = null;
let loadedSceneSet = null;
let diagSnapshots = [];
let diagSampleFrames = [];
let diagAnomalies = [];
let lastDiagSnapTime = -10;
let lastRawResult = null;
let lastMoodSampleTime = -10;
let maxDetectedActors = 1;
let serverEngineLabel = 'RTMW3D-X · GPU DirectML';
let lastVideoScrubT = -1;
let activeZScale = 0.92;
let lastImportedSmplFrames = null;
const DRESS_ACCEPTANCE_KEY = 'mocap_dress_acceptance_v1';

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




const scene = new THREE.Scene();
scene.background = new THREE.Color(0xF5F2EB);

const camera = new THREE.PerspectiveCamera(35, 16 / 9, 0.1, 100);
camera.position.set(1.35, 2.05, 4.35);



const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
el.threeContainer.appendChild(renderer.domElement);
function describeRenderGpu(gl) {
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const raw = String(gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');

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
if (RENDER_GPU) {
  const pixelRatio = RENDER_GPU.software
    ? 1
    : RENDER_GPU.integrated
      ? Math.min(window.devicePixelRatio || 1, 1.25)
      : Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(pixelRatio);
  renderer.shadowMap.enabled = !RENDER_GPU.software;
}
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
controls.mouseButtons.MIDDLE = THREE.MOUSE.ROTATE;
controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
controls.addEventListener('start', () => {
  el.chkAutoCam.checked = false;
});
controls.update();

const keyLight = new THREE.DirectionalLight(0xFFF7EB, 2.1);
keyLight.position.set(4, 7, 5);
keyLight.castShadow = true;
const shadowMapSize = RENDER_GPU?.integrated ? 512 : 1024;
keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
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


const sceneSetGroup = new THREE.Group();
scene.add(sceneSetGroup);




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
  const placeholderMeshes = []; // Keep hidden; always render real MrXen0_R15RIG_v1.2.glb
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
      placeholderMeshes: (placeholderMeshes.forEach((m) => { m.visible = false; }), placeholderMeshes),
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

const VRM_BONE_LIMITS_KEY = 'mocap_vrm_bone_limits_v1';
try {
  const savedBoneLimits = localStorage.getItem(VRM_BONE_LIMITS_KEY);
  if (savedBoneLimits !== null) el.chkVrmBoneLimits.checked = savedBoneLimits === 'true';
} catch {}
for (const actor of actors) actor.vrmBoneLimitsEnabled = el.chkVrmBoneLimits.checked;
el.chkVrmBoneLimits.addEventListener('change', () => {
  const enabled = el.chkVrmBoneLimits.checked;
  for (const actor of actors) actor.vrmBoneLimitsEnabled = enabled;
  try {
    localStorage.setItem(VRM_BONE_LIMITS_KEY, String(enabled));
  } catch {}
  markSceneDirty();
});

function resetVrmPhysicsToCurrentPose() {
  for (const actor of actors) {
    if (!actor.isVrmAsset) continue;
    resetVrmSecondaryAnimation(actor);
  }
  vrmPhysicsAccumulator = 0;
  vrmPhysicsLastMs = performance.now();
  markSceneDirty();
}

el.btnVrmResetPose.addEventListener('click', () => {
  isPlayingRtm = false;
  if (currentMediaKind === 'video' && el.refVideo && !el.refVideo.paused) {
    el.refVideo.pause();
    lastVideoScrubT = el.refVideo.currentTime;
  }
  const vrmActors = actors.filter((actor) =>
    actor.isVrmAsset &&
    Object.keys(actor.riggedAssetBoneMap || {}).length > 0 &&
    typeof actor.vrm?.humanoid?.resetNormalizedPose === 'function'
  );
  if (vrmActors.length === 0) {
    el.logLine.textContent = 'Chưa có nhân vật VRM để reset về T-Pose.';
    return;
  }
  for (const actor of vrmActors) {
    actor.vrm.humanoid.resetNormalizedPose();
    actor.vrmPoseReset = true;
  }
  markSceneDirty();
  el.logLine.textContent = `Đã reset ${vrmActors.length} nhân vật VRM về pose gốc.`;
});

el.chkShowBones.addEventListener('change', () => {
  const vis = el.chkShowBones.checked;
  for (const bg of boneOverlayMeshes) {
    bg.visible = vis && !(bg.userData?.vrmHidden === true);
  }
  for (const actor of actors) setVrmSkeletonVisible(actor, vis && actor.isVrmAsset);
});
el.chkShowColliders.addEventListener('change', () => {
  for (const actor of actors) {
    setVrmColliderHelpersVisible(actor.vrmColliderHelpers, el.chkShowColliders.checked);
  }
  markSceneDirty();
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




// MediaPipe Local: một lần khởi tạo tại một thời điểm; trạng thái idle/loading/ready/error hiện ở #mpEngineStatus.
const mpController = createMediaPipeController({
  initFn: initOfflineMediaPipe,
  onChange: (st) => {
    poseLandmarker = st.landmarker || null;
    handLandmarker = st.handLandmarker || null;
    lastHandResult = null;
    lastHandDetectionMs = -Infinity;
    renderMediaPipeStatus(st);
    updateFusionPassBadge();
  },
});
function renderMediaPipeStatus(st = mpController.state) {
  const info = describeMediaPipeStatus(st);
  if (el.mpEngineStatus) {
    el.mpEngineStatus.textContent = info.text;
    el.mpEngineStatus.dataset.tone = info.tone;
  }
  if (el.btnMpRetry) el.btnMpRetry.hidden = st.state !== 'error';
  const route = decideCaptureRoute({ engine: el.selEngine?.value, mediaKind: currentMediaKind, mpState: st });
  if (el.btnMpFallback) el.btnMpFallback.hidden = !(route.route === 'blocked' && route.canFallback);
}
function initPoseAI(maxPoses = 4, healthDoc = null) {
  return mpController.init(maxPoses, healthDoc);
}
el.selMaxActors.addEventListener('change', () => {
  initPoseAI(parseInt(el.selMaxActors.value, 10) || 4);
});
el.btnMpRetry?.addEventListener('click', async () => {
  const st = await mpController.retry(parseInt(el.selMaxActors.value, 10) || 4);
  el.logLine.textContent = describeMediaPipeStatus(st).text;
});

async function pollServerGpuHealth() {
  try {
    const res = await fetch('/api/health');
    const h = await res.json();
    if (h.ok) {
      // Chỉ khởi tạo khi chưa từng thử; lỗi thì chờ người dùng bấm "Thử khởi tạo lại", không lặp theo nhịp poll.
      if (mpController.state.state === 'idle') {
        initPoseAI(parseInt(el.selMaxActors.value, 10) || 4, h);
      }
      if (h.rtmw3d === 'ready') {
        serverEngineLabel = `RTMW3D-X · ${h.device || 'GPU'}`;
        el.aiDot.classList.remove('error');
        el.aiDot.classList.add('ready');
        el.aiStatusText.textContent = 'GPU Offline sẵn sàng';
        el.aiStatusText.title = `Sẵn sàng Offline · ${h.device || 'GPU'}${h.depth_v2 ? ' + DepthV2' : ''}`;
      } else if (h.rtmw3d === 'loading') {
        el.aiStatusText.textContent = 'Đang nạp RTMW3D-X lên GPU RTX 3050...';
        setTimeout(pollServerGpuHealth, 1500);
      }
      if (el.smplStatusHint) {
        const smplUi = formatSmplHealthStatus(h.smpl);
        el.smplStatusHint.textContent = smplUi.text;
        el.smplStatusHint.title = smplUi.title;
      }
    }
  } catch (err) {
    console.warn('[health] Không gọi được /api/health:', err);
    el.aiStatusText.textContent = 'Không kết nối được server studio (/api/health)';
    // MediaPipe vẫn thử khởi tạo một lần để báo đúng lý do (health_unreachable) thay vì đứng ở "chưa khởi tạo".
    if (mpController.state.state === 'idle') initPoseAI(parseInt(el.selMaxActors.value, 10) || 4);
  }
}
pollServerGpuHealth();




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
        bbox: (result.bboxes || [])[i] || null,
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
    extremityRollBlend: actors.some((actor) => actor?.isVrmAsset) ? 1 : 0,
    trackInFrameArms: isLiveCameraActive,
    wristRollBlend: isLiveCameraActive ? 1 : undefined,
    footLockIk,
    oneEuro,
    tOverride: opts.tOverride,
    fps: opts.fps,
    upperBodyOnly: isLiveCameraActive && upperBodyOnlyMode,
  });
  if (!solved || !solved.solvedMeta.length) return null;

  const { solvedMeta, actorSnapshots, avgConf } = solved;
  const fingerPoseByActor = opts.handResult ? mapHandLandmarksToActors(opts.handResult, solvedMeta) : {};
  for (const snap of actorSnapshots) {
    snap.fingerPose = fingerPoseByActor[snap.id] || null;
    if (actors[snap.id]) actors[snap.id].vrmFingerPose = snap.fingerPose;
  }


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


  const a0 = actors[solvedMeta[0].slot] || actors[0];
  el.mShotType.textContent = smoothedCam.shotType;
  el.mFocal.textContent = `${Math.round(smoothedCam.focal)}mm`;
  el.mConfidence.textContent = `${solvedMeta.length} người · Z:${a0.pose.rootPos[2].toFixed(1)}m`;
  el.mTorso.textContent = `${rad2deg(a0.pose.lowerTorso[0])}°/${rad2deg(a0.pose.lowerTorso[1])}°`;
  el.mArms.textContent = `${rad2deg(a0.pose.leftUpperArm[0])}° / ${rad2deg(a0.pose.rightUpperArm[0])}°`;
  el.mCam.textContent = `${smoothedCam.panX.toFixed(1)} / ${Math.round(smoothedCam.focal)}mm`;

  drawMultiOverlay(solvedMeta);
  if (!opts.skipMood) sampleSceneMoodFromVideo(opts.tOverride ?? el.refVideo.currentTime ?? 0);

  for (const snap of actorSnapshots) {
    if (actors[snap.id]?.groupConfidence) {
      snap.groupConfidence = JSON.parse(JSON.stringify(actors[snap.id].groupConfidence));
    }
  }
  const hasIdAmbiguous = solvedMeta.some((m) => Boolean(m.idAmbiguous));
  const primaryConf = actors[solvedMeta[0]?.slot]?.groupConfidence || null;
  const tNow = opts.tOverride !== undefined ? Number(opts.tOverride.toFixed(3)) : Number((el.refVideo.currentTime || 0).toFixed(3));
  for (const actor of actors) {
    actor.vrmPoseReset = false;
    syncVrmRetarget(actor);
  }
  const frameOut = {
    t: tNow,
    cut: Boolean(opts.isCut),
    source: solved.source,
    conf: Number(avgConf.toFixed(3)),
    idAmbiguous: hasIdAmbiguous,
    groupConfidence: primaryConf ? JSON.parse(JSON.stringify(primaryConf)) : null,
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

    ctx.fillStyle = m.idAmbiguous ? '#f97316' : col;
    ctx.fillRect(ox + m.minX * rw, Math.max(0, oy + m.minY * rh - 16), m.idAmbiguous ? 56 : 34, 15);
    ctx.fillStyle = '#181816';
    ctx.font = 'bold 10px monospace';
    ctx.fillText(m.idAmbiguous ? `A${m.slot + 1}[ID?]` : `A${m.slot + 1}`, ox + m.minX * rw + 6, Math.max(11, oy + m.minY * rh - 5));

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
    } else if (currentMediaKind === 'video' && currentMediaFile && el.refVideo.readyState >= 2) {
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

      renderView([cx + distSide, cy + 1.35, cz], [cx, cy + 1.05, cz], 960, 0, '3D Ben phai (+X)');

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
        engine: engineRunLabel(lastEngineRun || { engine: el.selEngine.value }),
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
    engine: lastEngineRun ? { ...lastEngineRun, label: engineRunLabel(lastEngineRun) } : null,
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




const tmpQ = new THREE.Quaternion();
let lastKfEditorSyncIdx = -1;

function findFrameAtOrBefore(frames, tSec) {
  let low = 0;
  let high = frames.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (Number(frames[mid]?.t ?? 0) <= tSec) low = mid + 1;
    else high = mid;
  }
  return Math.max(0, low - 1);
}

function blendFingerPoses(pose0, pose1, amount) {
  if (!pose0) return pose1 || null;
  if (!pose1) return pose0;
  const blended = {};
  for (const side of ['left', 'right']) {
    const side0 = pose0[side];
    const side1 = pose1[side];
    if (!side0) {
      blended[side] = side1 || null;
      continue;
    }
    if (!side1) {
      blended[side] = side0;
      continue;
    }
    blended[side] = {};
    for (const digit of Object.keys(side0)) {
      const joints0 = side0[digit] || [];
      const joints1 = side1[digit] || [];
      blended[side][digit] = joints0.map((value, index) => (
        Number.isFinite(value) && Number.isFinite(joints1[index])
          ? lerp(value, joints1[index], amount)
          : value
      ));
    }
  }
  return blended;
}

function renderInterpolatedRtmFrame(tSec) {
  const n = rtmPlaybackSeq.length;
  if (n === 0) return;
  if (capturedFrames.length > 0) {
    kfCurrentIdx = findNearestFrameIndex(capturedFrames, tSec);
    timelinePlayheadSec = tSec;
  }
  const i0 = findFrameAtOrBefore(rtmPlaybackSeq, tSec);
  const f0 = rtmPlaybackSeq[i0];
  const f1 = i0 + 1 < n ? rtmPlaybackSeq[i0 + 1] : null;

  if (f0.preview && currentMediaKind !== 'video' && el.refImage.src !== f0.preview) {
    el.refImage.src = f0.preview;
  }

  const gap = f1 ? (f1.t - f0.t) : 99;

  const canBlend = Boolean(f1 && !f1.cut && gap > 0.001 && tSec >= f0.t);
  const u = canBlend ? clamp((tSec - f0.t) / gap, 0, 1) : 0;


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
    const slide = u;
    rig.root.position.set(
      lerp(p0[0], p1[0], slide),
      actors[s].baseRootY + lerp(p0[1], p1[1], u),
      lerp(p0[2], p1[2], slide)
    );
    rig.root.visible = true;
    actors[s].active = true;
    if (a0.groupConfidence) actors[s].groupConfidence = a0.groupConfidence;
    actors[s].vrmFingerPose = blendFingerPoses(a0.fingerPose, a1?.fingerPose, u);
    actors[s].vrmPoseReset = false;
  }
  if (el.chkConfOverlay?.checked) {
    syncActorsConfidenceOverlay(actors, true);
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
      syncIdx = findNearestFrameIndex(capturedFrames, tSec);
    }
    if (syncIdx !== lastKfEditorSyncIdx) {
      lastKfEditorSyncIdx = syncIdx;
      syncKfEditorFromFrame(syncIdx, tSec);
    }
  }
  if (typeof markSceneDirty === 'function') markSceneDirty();
}

function scheduleLiveVideoFrame(stream) {
  if (typeof el.refVideo.requestVideoFrameCallback !== 'function') return;
  liveVideoFrameCallbackId = el.refVideo.requestVideoFrameCallback(() => {
    liveVideoFrameCallbackId = null;
    if (!isLiveCameraActive || liveCameraStream !== stream) return;
    liveVideoFrameAvailable = true;
    scheduleLiveVideoFrame(stream);
  });
}

function animateLoop() {
  requestAnimationFrame(animateLoop);
  const liveFrameReady = isLiveCameraActive
    ? (typeof el.refVideo.requestVideoFrameCallback === 'function'
      ? liveVideoFrameAvailable
      : el.refVideo.currentTime !== lastVideoTime)
    : el.refVideo.currentTime !== lastVideoTime;
  if (!isScanningRtm && rtmPlaybackSeq.length > 0 && (el.selEngine.value === 'auto_fusion' || el.selEngine.value === 'rtmw3d' || el.selEngine.value === 'cinema_smpl' || !poseLandmarker || !isLiveCameraActive)) {
    if (rtmPlaybackSeq.length === 1) {
      if (isPlayingRtm) {
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
        isPlayingRtm = false;
      }
    } else if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {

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
    liveFrameReady
  ) {
    const frameNowMs = performance.now();
    lastVideoTime = el.refVideo.currentTime;
    if (isLiveCameraActive) {
      liveVideoFrameAvailable = false;
      if (handLandmarker && frameNowMs - lastHandDetectionMs >= 100) {
        lastHandDetectionMs = frameNowMs;
        try {
          lastHandResult = handLandmarker.detectForVideo(el.refVideo, frameNowMs);
        } catch (err) {
          console.warn('[MediaPipe] Hand Landmarker detectForVideo() lỗi:', err);
          try { handLandmarker.close(); } catch (closeErr) {
            console.warn('[MediaPipe] Không đóng được Hand Landmarker sau lỗi:', closeErr);
          }
          handLandmarker = null;
          renderMediaPipeStatus({
            ...mpController.state,
            handLandmarker: null,
            handWarning: `Lỗi nhận dạng bàn tay: ${String(err?.message || err)}`,
          });
        }
      }
    }
    const res = poseLandmarker.detectForVideo(el.refVideo, frameNowMs);
    const liveElapsedSec = Math.max(0, (frameNowMs - liveCameraStartMs) / 1000);
    const isFirstLiveFrame = isLiveCameraActive && capturedFrames.length === 0;
    const frameData = processMultiPoseResult(res, isLiveCameraActive ? {
      tOverride: liveElapsedSec,
      snapInstant: isFirstLiveFrame,
      isCut: isFirstLiveFrame,
      handResult: lastHandResult,
    } : {});

    const shouldStoreLiveFrame = !isLiveCameraActive ||
      liveElapsedSec - liveLastStoredSec >= 1 / Math.max(1, Number(el.selScanFps.value) || 12);
    if (isCapturing && frameData && shouldStoreLiveFrame) {
      capturedFrames.push(frameData);
      if (isLiveCameraActive) {
        liveLastStoredSec = liveElapsedSec;
        rtmPlaybackSeq.push({
          t: frameData.t,
          cut: frameData.cut,
          actors: frameData.actors,
          cam: frameData.cam,
          solvedMeta: frameData.solvedMeta,
        });
      }
      el.mFrames.textContent = String(capturedFrames.length);
      if (isLiveCameraActive) {
        const meta = frameData.solvedMeta?.[0];
        const armPoints = meta?.lm2d ? [11, 12, 13, 14, 15, 16] : [];
        const armsVisible = armPoints.length > 0 && armPoints.every((idx) => (meta.lm2d[idx]?.visibility ?? 0) >= 0.34);
        const framingHint = !upperBodyOnlyMode && !meta?.hasHips
          ? ' · lùi xa để thấy hông/bụng'
          : !upperBodyOnlyMode && !meta?.hasFeet
            ? ' · lùi xa để thấy chân/bàn chân'
            : !armsVisible
              ? ' · giữ vai, khuỷu và cổ tay trong khung'
              : '';
        const modeLabel = upperBodyOnlyMode ? ' · nửa người' : '';
        el.logLine.textContent = `Webcam trực tiếp${modeLabel} · ${frameData.actors.length} người · ${capturedFrames.length} pose · ${liveElapsedSec.toFixed(1)} giây${framingHint}`;
      } else {
        const pct = el.refVideo.duration ? Math.min(100, (el.refVideo.currentTime / el.refVideo.duration) * 100) : 0;
        el.progressFill.style.width = `${pct.toFixed(1)}%`;
        el.logLine.textContent = `Đang quét ${frameData.actors.length} nhân vật (frame ${capturedFrames.length})...`;
      }

      const snapInterval = Math.max(0.6, (el.refVideo.duration || 5) / 5.2);
      if (!isLiveCameraActive && diagSnapshots.length < 5 && el.refVideo.currentTime - lastDiagSnapTime >= snapInterval) {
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
  const rawPhysicsDelta = (nowMs - vrmPhysicsLastMs) / 1000;
  const cappedPhysicsDelta = clamp(Number.isFinite(rawPhysicsDelta) ? rawPhysicsDelta : 0, 0, 0.05);
  vrmPhysicsLastMs = nowMs;
  vrmPhysicsAccumulator += cappedPhysicsDelta;
  const vrmStep = 1 / 60;
  let physicsStepped = false;
  while (vrmPhysicsAccumulator >= vrmStep - 1e-6) {
    for (const actor of actors) {
      if (!actor.isVrmAsset) continue;
      syncVrmRetarget(actor, vrmStep);
    }
    vrmPhysicsAccumulator -= vrmStep;
    physicsStepped = true;
  }
  if (physicsStepped) markSceneDirty();
  if (!isActive && nowMs - lastRenderMs < 450) return;
  if (!el.chkAutoCam.checked || (!isPlayingRtm && (el.refVideo.paused || el.refVideo.readyState < 2))) {
    controls.update();
  }
  for (const actor of actors) syncVrmRetarget(actor, 0);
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




function matchRobloxPartToPivot(rig, rawName) {
  const n = (rawName || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  if (/(?:skirt|dress|cloth|garment|vay|shorts|pants|trousers)/.test(n)) return rig.lowerTorso;
  if (/(?:hair)/.test(n)) return rig.head;
  if (/(?:shirt|jacket|coat|blouse|sleeve|ao)/.test(n)) return rig.upperTorso;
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


function attachRealRobloxObjectToActor(
  actor, sourceObj, flipFront = false, vrmSpec = null, vrmNodes = null,
  vrmExtension = null, springBoneExtension = null, officialVrm = null
) {
  for (const n of actor.customNodes) { if (n.parent) n.parent.remove(n); }
  actor.customNodes = [];
  if (actor.vrmSkeletonHelper) {
    actor.vrmSkeletonHelper.removeFromParent();
    actor.vrmSkeletonHelper.geometry.dispose();
    actor.vrmSkeletonHelper.material.dispose();
    actor.vrmSkeletonHelper = null;
  }
  actor.riggedAssetBoneMap = null;
  actor.riggedAssetRoot = null;
  actor.vrmFootGroundVertices = null;
  actor.vrmGroundLiftLocal = null;
  actor.vrmSecondaryAnimation = null;
  actor.vrmColliderHelpers = [];
  actor.vrmSkirtRig = null;
  actor.vrm = null;
  actor.vrmPoseReset = false;
  actor.isVrmAsset = false;
  actor.vrmSkeletonVisible = false;
  actor.vrmOfficial = null;

  const rootObj = isVrmAsset(vrmSpec, vrmNodes) && !officialVrm
    ? cloneVrmScene(sourceObj)
    : isVrmAsset(vrmSpec, vrmNodes)
      ? sourceObj
      : sourceObj.clone(true);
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
  const skinnedMap = prepareVrmRetarget(
    actor, rootObj, vrmSpec, vrmNodes, vrmExtension, springBoneExtension, officialVrm
  );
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
  if (skinnedMap && Object.keys(skinnedMap).length > 0) {
    for (const pm of rig.placeholderMeshes) pm.visible = false;
    for (const bg of boneOverlayMeshes) {
      bg.userData.vrmHidden = true;
      bg.visible = false;
    }
    rig.root.attach(rootObj);
    actor.customNodes.push(rootObj);
    actor.riggedAssetRoot = rootObj;
    actor.vrmColliderHelpers = createVrmColliderHelpers(actor.vrmSecondaryAnimation);
    setVrmColliderHelpersVisible(
      actor.vrmColliderHelpers,
      Boolean(el.chkShowColliders?.checked)
    );
    scene.add(actor.vrmSkeletonHelper);
    setVrmSkeletonVisible(actor, Boolean(el.chkShowBones?.checked));
    syncVrmRetarget(actor);
    return;
  }
  for (const bg of boneOverlayMeshes) {
    bg.userData.vrmHidden = false;
  }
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

function attachRealAssetToAllActors(
  sourceObj, flipFront = false, vrmSpec = null, vrmNodes = null,
  vrmExtension = null, springBoneExtension = null, officialVrm = null
) {
  for (let index = 0; index < actors.length; index++) {
    const actor = actors[index];
    attachRealRobloxObjectToActor(
      actor, sourceObj, flipFront, vrmSpec, vrmNodes, vrmExtension, springBoneExtension,
      index === 0 ? officialVrm : null
    );
  }
  updateVrmColliderStatus(actors[0]);
}

function getVrmMetadata(gltf) {
  const extensions = gltf.parser?.json?.extensions || {};
  const vrmExtension = extensions.VRM || extensions.VRMC_vrm || null;
  return {
    vrmExtension,
    springBoneExtension: extensions.VRMC_springBone || null,
    vrmSpec: vrmExtension?.humanoid || null,
    vrmNodes: gltf.parser?.json?.nodes || null,
    officialVrm: gltf.userData?.vrm || null,
  };
}

function updateVrmColliderStatus(actor) {
  const simulation = actor?.vrmSecondaryAnimation;
  const isVrm = Boolean(actor?.isVrmAsset);
  el.btnVrmResetPose.disabled = !isVrm ||
    Object.keys(actor?.riggedAssetBoneMap || {}).length === 0 ||
    typeof actor?.vrm?.humanoid?.resetNormalizedPose !== 'function';
  el.chkShowColliders.disabled = !isVrm || !actor?.vrmColliderHelpers?.length;
  if (!isVrm || !simulation) {
    el.vrmColliderStatus.textContent = isVrm ? 'VRM: không có spring bones' : 'VRM: —';
    el.vrmColliderStatus.title = isVrm
      ? 'Model VRM không khai báo chuỗi spring bone/collider.'
      : 'Nạp model VRM để xem cấu hình spring bone và collider.';
    return;
  }
  const generated = simulation.generatedSkirtCapsuleCount || 0;
  const autoGenerated = simulation.autoCapsules?.length || 0;
  el.vrmColliderStatus.textContent =
    `VRM ${simulation.version} · ${simulation.groups.length} chuỗi · ${simulation.assignedColliderGroupCount}/${simulation.colliderGroupCount} nhóm collider · ${generated} capsule váy`;
  el.vrmColliderStatus.title = [
    `Collider VRM: ${simulation.colliderCount}; ${generated} capsule váy được fit từ skin mesh (${autoGenerated} đoạn mesh đủ dữ liệu).`,
    `Xương được nhiều spring group tham chiếu đã loại trùng: ${simulation.duplicateBoneCount || 0}.`,
    ...simulation.groups.map((group) =>
      `${group.name}: ${group.entries.length} đoạn xương, ${group.colliders.length} collider`
    ),
    ...simulation.groupsWithoutColliders.map((group) =>
      `${group.name}: chưa gán collider`
    ),
  ].join('\n');
  if (!actor.vrmColliderHelpers?.length && simulation.colliderCount > 0) {
    console.warn('[VRM] Collider data exists but none of its nodes resolved for visualization.');
  }
}

const VIDEO_STYLE_LABELS = { REAL_LIFE: 'Người thật', ANIME_2D: 'Anime 2D', CG_3D: '3D CG' };

if (el.selVideoStyle) {
  try {
    const saved = localStorage.getItem('mocap_video_style');
    if (saved && [...el.selVideoStyle.options].some((o) => o.value === saved)) el.selVideoStyle.value = saved;
  } catch {}
  el.selVideoStyle.addEventListener('change', () => {
    try { localStorage.setItem('mocap_video_style', el.selVideoStyle.value); } catch {}
  });
}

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

function createVrmAwareGLTFLoader() {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser, {
    autoUpdateHumanBones: true,
  }));
  return loader;
}

async function loadDefaultRigAsset() {
  const glbFallback = '/assets/mrxeno_r15_rig/MrXen0_R15RIG_v1.2.glb';
  let glbUrl = glbFallback;
  let rigLabel = 'MrXen0_R15RIG_v1.2.glb';
  try {
    const res = await fetch('/api/default_asset');
    const out = await res.json();
    if (out.ok && out.asset) {
      loadedRobloxAsset = out.asset;
      rigLabel = out.asset.primary_name || rigLabel;
      if (out.asset.preview_glb_url) glbUrl = out.asset.preview_glb_url;
    }
  } catch (err) {
    if (el.logLine) el.logLine.textContent = `Cảnh báo /api/default_asset (${err?.message || err}), nạp trực tiếp ${rigLabel}...`;
  }
  if (el.btnLoadAsset) el.btnLoadAsset.textContent = `Rig: ${rigLabel}`;
  createVrmAwareGLTFLoader().load(
    glbUrl,
    (gltf) => {
      const { vrmExtension, springBoneExtension, vrmSpec, vrmNodes, officialVrm } = getVrmMetadata(gltf);
      attachRealAssetToAllActors(
        gltf.scene, true, vrmSpec, vrmNodes, vrmExtension, springBoneExtension, officialVrm
      );
      if (el.logLine) el.logLine.textContent = `Sẵn sàng Multi-Actor (1–4 nhân vật) bằng MESH THẬT ${rigLabel}!`;
    },
    undefined,
    (err) => {
      if (el.logLine) el.logLine.textContent = `Lỗi nạp ${glbUrl}: ${err?.message || err}`;
    }
  );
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
    } else if (out.primary_ext === '.glb' || out.primary_ext === '.gltf' || out.primary_ext === '.vrm') {
      createVrmAwareGLTFLoader().load(out.primary_url, (g) => {
        const { vrmExtension, springBoneExtension, vrmSpec, vrmNodes, officialVrm } = getVrmMetadata(g);
        attachRealAssetToAllActors(
          g.scene,
          isVrmAsset(vrmSpec, vrmNodes),
          vrmSpec,
          vrmNodes,
          vrmExtension,
          springBoneExtension,
          officialVrm
        );
      });
    } else if (out.preview_glb_url) {
      createVrmAwareGLTFLoader().load(out.preview_glb_url, (g) => {
        const metadata = getVrmMetadata(g);
        attachRealAssetToAllActors(
          g.scene, true, metadata.vrmSpec, metadata.vrmNodes,
          metadata.vrmExtension, metadata.springBoneExtension, metadata.officialVrm
        );
      });
    }
    el.logLine.textContent = `Đã nạp ${out.primary_name} cho tất cả 4 slot nhân vật!`;
  } catch { el.logLine.textContent = 'Lỗi nạp Asset Roblox.'; }
});




function loadVideoFile(file) {
  if (!file) return;
  if (isLiveCameraActive) stopLiveCamera();
  el.refVideo.srcObject = null;
  currentMediaFile = file;
  const videoSceneName = file.name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_');
  const preserveMatchingMocap = Boolean(
    capturedFrames.length > 0 &&
    rtmPlaybackSeq.length > 0 &&
    videoSceneName === currentVideoName
  );
  currentVideoName = videoSceneName;
  const ext = file.name.split('.').pop().toLowerCase();
  const url = URL.createObjectURL(file);

  isPlayingRtm = false;
  if (!preserveMatchingMocap) {
    rtmPlaybackSeq = [];
    capturedFrames = [];
    lastAuditFlags = [];
    manualQaFlags = [];
    if (typeof userMarkedKeys !== 'undefined') userMarkedKeys.clear();
    kfCurrentIdx = 0;
    timelinePlayheadSec = null;
  }
  lastVideoScrubT = -1;
  maxDetectedActors = 1;
  if (!preserveMatchingMocap) {
    if (el.ppFlagList) el.ppFlagList.innerHTML = '';
    if (typeof enablePostProcessControls === 'function') enablePostProcessControls(false);
  }
  if (typeof refreshScanFpsHint === 'function') refreshScanFpsHint();
  if (typeof drawKfTimeline === 'function') drawKfTimeline();
  if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
  if (!preserveMatchingMocap) {
    el.mFrames.textContent = '0';
    el.progressFill.style.width = '0%';
    el.btnOpenBlender.disabled = true;
    el.btnExportBlender.disabled = true;
    el.btnExportRoblox.disabled = true;
  }
  el.dropzone.style.display = 'none';
  ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);

  if (ext === 'gif' || file.type === 'image/gif') {
    currentMediaKind = 'gif';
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
      if (preserveMatchingMocap) {
        jumpToKfFrame(0);
        el.logLine.textContent = `Đã nạp video gốc ${dur}s và giữ lại ${capturedFrames.length} khung mocap cùng cảnh.`;
      } else {
        el.logLine.textContent = `Đã nạp video ${dur}s. Chọn mẫu/giây phù hợp rồi bấm Quét.`;
      }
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

async function runRtmw3dServerScan(opts = {}) {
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
    const engineChoice = opts.engine || el.selEngine?.value || 'auto_fusion';
    const isAutoFusion = engineChoice === 'auto_fusion';
    const scanMode = engineChoice === 'cinema_smpl' ? 'cinema_smpl' : 'local_rtmw3d';
    const maxActorsCfg = parseInt(el.selMaxActors.value, 10) || 4;
    const footLockOn = el.chkFootLockIk ? el.chkFootLockIk.checked : true;
    const startOut = await startAnalyzeJob(currentMediaFile, {
      max_actors: maxActorsCfg,
      target_fps: targetFps,
      max_frames: 0,
      start_sec: startSec,
      end_sec: endSec,
      fast_track: true,
      use_rsi: false,
      use_depth: el.chkDepth ? el.chkDepth.checked : false,
      video_style: el.selVideoStyle?.value || 'auto',
      mode: scanMode,
      one_euro_min_cutoff: oe.minCutoff,
      one_euro_beta: oe.beta,
      foot_lock_ik: footLockOn,
    });
    if (!startOut.ok || !startOut.job_id) {
      el.logLine.textContent = `Lỗi khởi chạy GPU: ${startOut.error || 'unknown'}`;
      el.btnCapture.disabled = false;
      return;
    }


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
            : { worldLandmarks: rf.worldLandmarks, landmarks: rf.landmarks, actor_ids: rf.actor_ids, bboxes: rf.bboxes, footLock: rf.footLock, rigSignals: rf.rigSignals },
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

    let fusionNote = '';
    if (isAutoFusion && capturedFrames.length > 0) {
      let mpPassFrames = [];
      if (currentMediaKind === 'video' && poseLandmarker && el.refVideo?.readyState >= 2) {
        el.logLine.textContent = 'Auto Fusion Pass 2: Đang quét MediaPipe Offline...';
        mpPassFrames = await runOfflineMediaPipeVideoPass(
          el.refVideo,
          poseLandmarker,
          capturedFrames.map((f) => f.t),
          {
            fps: targetFps,
            onProgress: (done, total, st) => {
              el.logLine.textContent = `Auto Fusion Pass 2 (MediaPipe ${mpController.state.delegate || ''}): ${done}/${total} · lỗi tua ${st.seekFailed} · lỗi detect ${st.detectFailed}`;
            },
          }
        );
        const st = mpPassFrames.stats || {};
        if (lastEngineRun) lastEngineRun.mpPass = { ok: st.ok, requested: st.requested, seekFailed: st.seekFailed, detectFailed: st.detectFailed };
        if (st.seekFailed || st.detectFailed) console.warn('[Auto Fusion] MediaPipe pass có frame lỗi:', st);
      } else if (lastEngineRun) {
        lastEngineRun.mpPass = { skipped: currentMediaKind !== 'video' ? 'không phải video' : describeMediaPipeStatus(mpController.state).text };
      }
      const smplCandidate = Array.isArray(lastImportedSmplFrames) && lastImportedSmplFrames.length > 0
        ? lastImportedSmplFrames
        : [];
      const fusedOut = fuseMultiEngineSequences(
        {
          rtmw3dFrames: capturedFrames,
          mediapipeFrames: mpPassFrames,
          smplFrames: smplCandidate,
        },
        {
          maxActors: maxActorsCfg, fps: targetFps, zScale: activeZScale,
          footLockIk: footLockOn, oneEuro: oe,
          extremityRollBlend: actors.some((actor) => actor?.isVrmAsset) ? 1 : 0,
        }
      );
      if (fusedOut.ok && fusedOut.frames.length === capturedFrames.length) {
        for (let i = 0; i < capturedFrames.length; i++) {
          const ff = fusedOut.frames[i];
          capturedFrames[i].actors = ff.actors;
          capturedFrames[i].pose = ff.pose;
          capturedFrames[i].shotId = ff.shotId;
          capturedFrames[i].idAmbiguous = ff.idAmbiguous;
          capturedFrames[i].source = 'auto_fusion';
          if (rtmPlaybackSeq[i]) rtmPlaybackSeq[i].actors = ff.actors;
        }
        fusionNote = ` · Auto Fusion (${fusedOut.activeEngines.join('+')})`;
      }
    }

    if (capturedFrames.length > 2 && typeof postScanStabilizeAllActors === 'function') {
      postScanStabilizeAllActors();
    }
    restorePersistedManualQa();
    updateFusionPassBadge();
    el.mFrames.textContent = String(capturedFrames.length);
    el.progressFill.style.width = '100%';
    el.btnCapture.disabled = false;
    isScanningRtm = false;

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
      resetVrmPhysicsToCurrentPose();
      if (currentMediaKind === 'video') {
        el.refVideo.currentTime = startSec;
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
        el.refVideo.play().catch(() => {});
      } else {
        renderInterpolatedRtmFrame(rtmPlaybackSeq[0].t);
      }
      el.logLine.textContent = `Xong ${data.elapsed_sec}s · ${engineRunLabel(lastEngineRun || { engine: engineChoice })}. GPU bắt khớp ${data.speed_fps} mẫu/giây trong ${data.pose_sec || '?'}s. Thấy người ${data.detected_frames}/${data.total_frames} mẫu${fusionNote}.`;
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

function stopLiveCamera(restoreEngine = true) {
  if (!isLiveCameraActive && !liveCameraStream) return;
  isLiveCameraActive = false;
  isCapturing = false;
  const stream = liveCameraStream;
  liveCameraStream = null;
  if (liveVideoFrameCallbackId !== null && typeof el.refVideo.cancelVideoFrameCallback === 'function') {
    el.refVideo.cancelVideoFrameCallback(liveVideoFrameCallbackId);
  }
  liveVideoFrameCallbackId = null;
  liveVideoFrameAvailable = false;
  lastHandResult = null;
  lastHandDetectionMs = -Infinity;
  for (const track of stream?.getTracks() || []) track.stop();
  el.refVideo.pause();
  el.refVideo.srcObject = null;
  el.refVideo.removeAttribute('src');
  el.refVideo.load();
  el.refVideo.style.display = 'none';
  el.refImage.style.display = 'none';
  currentMediaKind = 'image';
  liveLastStoredSec = -Infinity;
  el.btnWebcam.textContent = 'Webcam trực tiếp';
  el.btnWebcam.classList.remove('ochre');
  el.btnUpperBodyMode.disabled = false;
  el.btnCapture.disabled = !currentMediaFile;
  el.btnPlayPause.disabled = capturedFrames.length < 2;
  el.btnSelectVideo.disabled = false;
  el.selEngine.disabled = false;
  el.selMaxActors.disabled = false;
  el.progressFill.style.width = capturedFrames.length ? '100%' : '0%';
  if (restoreEngine && liveCameraPreviousEngine) {
    el.selEngine.value = liveCameraPreviousEngine;
    el.selEngine.dispatchEvent(new Event('change'));
  }
  liveCameraPreviousEngine = null;
  if (capturedFrames.length > 0) {
    el.btnOpenBlender.disabled = false;
    el.btnExportBlender.disabled = false;
    el.btnExportRoblox.disabled = false;
    el.btnSaveDiag.disabled = false;
    if (typeof enablePostProcessControls === 'function') enablePostProcessControls(true);
    if (typeof drawKfTimeline === 'function') drawKfTimeline();
    if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
    void syncToRobloxBridge();
    void uploadDiagnosticLog(false);
    el.logLine.textContent = `Đã dừng webcam · ${capturedFrames.length} pose · có thể phát lại hoặc xuất animation.`;
  } else {
    el.logLine.textContent = 'Đã dừng webcam; chưa bắt được pose nào.';
  }
}

async function startLiveCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    el.logLine.textContent = 'Trình duyệt không hỗ trợ webcam hoặc trang chưa chạy trên localhost/HTTPS.';
    return;
  }

  const previousMediaKind = currentMediaKind;
  const previousVideoWasPlaying = !el.refVideo.paused;
  isLiveCameraStarting = true;
  el.btnWebcam.disabled = true;
  el.btnWebcam.textContent = 'Đang mở webcam...';
  el.btnUpperBodyMode.disabled = true;
  el.btnSelectVideo.disabled = true;
  el.selEngine.disabled = true;
  el.selMaxActors.disabled = true;
  const streamPromise = navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: 'user',
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 30, max: 30 },
    },
  });
  const previousEngine = el.selEngine.value;
  liveCameraPreviousEngine = previousEngine;
  if (previousEngine !== 'mediapipe') {
    el.selEngine.value = 'mediapipe';
    el.selEngine.dispatchEvent(new Event('change'));
  }

  try {
    const [stream, mpState] = await Promise.all([
      streamPromise,
      initPoseAI(parseInt(el.selMaxActors.value, 10) || 4),
    ]);
    if (mpState.state !== 'ready') {
      for (const track of stream.getTracks()) track.stop();
      throw new Error(describeMediaPipeStatus(mpState).text);
    }

    liveCameraStream = stream;
    el.refVideo.srcObject = stream;
    el.refVideo.muted = true;
    el.refVideo.playsInline = true;
    await el.refVideo.play();

    currentMediaFile = null;
    currentMediaKind = 'video';
    currentVideoName = `webcam_${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
    isPlayingRtm = false;
    isScanningRtm = false;
    rtmPlaybackSeq = [];
    capturedFrames = [];
    diagSnapshots = [];
    diagSampleFrames = [];
    diagAnomalies = [];
    lastAuditFlags = [];
    manualQaFlags = [];
    if (typeof userMarkedKeys !== 'undefined') userMarkedKeys.clear();
    kfCurrentIdx = 0;
    timelinePlayheadSec = null;
    lastKfEditorSyncIdx = -1;
    if (el.ppFlagList) el.ppFlagList.innerHTML = '';
    lastDiagSnapTime = -10;
    maxDetectedActors = 1;
    lastVideoTime = -1;
    actorTracks.forEach((track) => {
      track.x = 0.5;
      track.y = 0.55;
      track.h = 0.4;
      track.misses = 99;
      track.used = false;
    });

    liveCameraStartMs = performance.now();
    liveLastStoredSec = -Infinity;
      lastHandResult = null;
      lastHandDetectionMs = -Infinity;
    isLiveCameraActive = true;
    liveVideoFrameAvailable = false;
    liveVideoFrameCallbackId = null;
    scheduleLiveVideoFrame(stream);
    isCapturing = true;
    lastEngineRun = { engine: 'mediapipe', delegate: mpState.delegate, liveCamera: true };
    el.dropzone.style.display = 'none';
    el.refVideo.style.display = 'block';
    el.refImage.style.display = 'none';
    el.videoMetaBadge.textContent = 'Webcam trực tiếp';
    el.mFrames.textContent = '0';
    el.progressFill.style.width = '0%';
    el.btnCapture.disabled = true;
    el.btnPlayPause.disabled = true;
    el.btnOpenBlender.disabled = true;
    el.btnExportBlender.disabled = true;
    el.btnExportRoblox.disabled = true;
    el.btnSaveDiag.disabled = true;
    if (typeof enablePostProcessControls === 'function') enablePostProcessControls(false);
    el.btnWebcam.textContent = 'Dừng webcam';
    el.btnWebcam.classList.add('ochre');
    el.btnWebcam.disabled = false;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener('ended', () => {
        if (isLiveCameraActive) stopLiveCamera();
      }, { once: true });
    }
    el.logLine.textContent = upperBodyOnlyMode
      ? 'Webcam đang chạy · chế độ nửa người: đầu, thân trên và tay; chân giữ pose nghỉ.'
      : 'Webcam đang chạy · MediaPipe bắt pose trực tiếp. Bấm “Dừng webcam” để lưu và xuất animation.';
  } catch (err) {
    if (liveCameraStream) {
      for (const track of liveCameraStream.getTracks()) track.stop();
      liveCameraStream = null;
    } else {
      streamPromise.then((stream) => stream.getTracks().forEach((track) => track.stop())).catch(() => {});
    }
    el.refVideo.srcObject = null;
    if (previousMediaKind === 'video' && previousVideoWasPlaying) {
      el.refVideo.play().catch(() => {});
    } else {
      el.refVideo.pause();
    }
    liveCameraPreviousEngine = null;
    if (previousEngine !== el.selEngine.value) {
      el.selEngine.value = previousEngine;
      el.selEngine.dispatchEvent(new Event('change'));
    }
    el.btnSelectVideo.disabled = false;
    el.selEngine.disabled = false;
    el.selMaxActors.disabled = false;
    el.logLine.textContent = `Không mở được webcam: ${err?.message || err}`;
  } finally {
    isLiveCameraStarting = false;
    el.btnWebcam.disabled = false;
    if (!isLiveCameraActive) el.btnUpperBodyMode.disabled = false;
    if (!isLiveCameraActive) el.btnWebcam.textContent = 'Webcam trực tiếp';
  }
}

el.dropzone.addEventListener('click', () => el.fileInput.click());
el.btnSelectVideo.addEventListener('click', () => el.fileInput.click());
el.fileInput.addEventListener('change', (e) => loadVideoFile(e.target.files[0]));
el.btnWebcam.addEventListener('click', () => {
  if (isLiveCameraActive) stopLiveCamera();
  else if (!isLiveCameraStarting) startLiveCamera();
});
el.btnUpperBodyMode.addEventListener('click', () => {
  if (isLiveCameraActive || isLiveCameraStarting) return;
  upperBodyOnlyMode = !upperBodyOnlyMode;
  el.btnUpperBodyMode.setAttribute('aria-pressed', String(upperBodyOnlyMode));
  el.btnUpperBodyMode.classList.toggle('primary', upperBodyOnlyMode);
  el.logLine.textContent = upperBodyOnlyMode
    ? 'Đã bật chế độ nửa người: webcam sẽ bắt đầu, thân trên và tay; chân giữ pose nghỉ.'
    : 'Đã tắt chế độ nửa người: webcam dùng chế độ bắt pose mặc định.';
});
el.dropzone.addEventListener('dragover', (e) => { e.preventDefault(); el.dropzone.classList.add('dragover'); });
el.dropzone.addEventListener('dragleave', () => el.dropzone.classList.remove('dragover'));
el.dropzone.addEventListener('drop', (e) => { e.preventDefault(); el.dropzone.classList.remove('dragover'); loadVideoFile(e.dataTransfer.files[0]); });

el.btnPlayPause.addEventListener('click', () => {
  if (currentMediaKind === 'video' && el.refVideo.readyState >= 2) {
    const shouldPlay = el.refVideo.paused;
    if (shouldPlay) resetVrmPhysicsToCurrentPose();
    isPlayingRtm = shouldPlay && rtmPlaybackSeq.length > 1;
    rtmPlayStartMs = performance.now();
    if (shouldPlay) el.refVideo.play().catch(() => {}); else el.refVideo.pause();
    if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
    return;
  }
  if (rtmPlaybackSeq.length > 1) {
    if (!isPlayingRtm) resetVrmPhysicsToCurrentPose();
    isPlayingRtm = !isPlayingRtm;
    rtmPlayStartMs = performance.now();
    if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
  }
});
el.refVideo.addEventListener('play', () => {
  resetVrmPhysicsToCurrentPose();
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
  // Người dùng chủ động nhập file SMPL: dropdown phản ánh nguồn dữ liệu vừa nạp.
  if (el.selEngine) el.selEngine.value = 'cinema_smpl';
  lastEngineRun = { engine: 'cinema_smpl', delegate: 'nhập file' };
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
    lastImportedSmplFrames = frames;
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
      resetVrmPhysicsToCurrentPose();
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
el.btnMpFallback?.addEventListener('click', () => {
  // Người dùng chủ động chạy RTMW3D thay MediaPipe cho lần này; dropdown vẫn giữ 'mediapipe'.
  lastEngineRun = { engine: 'rtmw3d', delegate: serverEngineLabel, fallbackFrom: el.selEngine.value };
  el.logLine.textContent = `Đang chạy ${engineRunLabel(lastEngineRun)}...`;
  runRtmw3dServerScan({ engine: 'rtmw3d' });
});
el.selEngine?.addEventListener('change', () => {
  if (el.selEngine.value === 'mediapipe' && mpController.state.state === 'idle') {
    initPoseAI(parseInt(el.selMaxActors.value, 10) || 4);
  }
  renderMediaPipeStatus();
  updateFusionPassBadge();
  if (!el.btnCapture) return;
  if (el.selEngine.value === 'cinema_smpl') el.btnCapture.textContent = 'Quét Cinema SMPL';
  else if (el.selEngine.value === 'auto_fusion') el.btnCapture.textContent = 'Quét Auto Fusion (GPU)';
  else el.btnCapture.textContent = 'Quét & Ghi (GPU)';
});

el.btnCapture.addEventListener('click', () => {
  // Giữ nguyên engine người dùng chọn. MediaPipe chưa sẵn sàng thì báo lý do, không tự chạy RTMW3D.
  const route = decideCaptureRoute({ engine: el.selEngine.value, mediaKind: currentMediaKind, mpState: mpController.state });
  if (route.route === 'server') {
    lastEngineRun = { engine: route.engine, delegate: serverEngineLabel };
    runRtmw3dServerScan();
    return;
  }
  if (route.route === 'blocked') {
    el.logLine.textContent = route.reason;
    renderMediaPipeStatus();
    return;
  }
  lastEngineRun = { engine: 'mediapipe', delegate: route.delegate };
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

el.btnExportSkirtPhysics.addEventListener('click', () => {
  const profile = el.selSkirtPhysicsProfile.value;
  const script = generateBlenderSkirtPhysicsScript(profile);
  downloadText(`Blender_Skirt_Physics_${profile}.py`, script);
  el.skirtPhysicsStatus.textContent = `Đã tải script Blender với preset ${el.selSkirtPhysicsProfile.selectedOptions[0].text}. Chạy script trong file rig có mesh và xương váy để áp dụng đầy đủ.`;
});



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




let ppUndoStack = [];
let lastAuditFlags = [];
let manualQaFlags = [];

function enablePostProcessControls(enabled) {
  const btns = [
    el.btnAuditFrames, el.btnExportPostPkg, el.btnApplyAiFixes,
    el.ppManualKind, el.ppManualNote, el.btnAddManualFlag, el.btnClearManualFlags,
    el.btnPpLeftFront, el.btnPpLeftBack, el.btnPpRightFront, el.btnPpRightBack,
    el.btnPpSmoothRange, el.btnPpDropArms, el.btnPpStraightLegs,
    el.btnKfPrev, el.btnKfNext, el.kfScrubber, el.kfJointSel,
    el.kfSlideX, el.kfSlideY, el.kfSlideZ,
    el.btnKfBlendRange, el.btnKfCopyPose, el.btnKfNaturalAll, el.btnKfResetJoint, el.chkGizmo3d,
    el.btnKfFirst, el.btnKfPrevKey, el.btnKfPlayToggle, el.btnKfNextKey, el.btnKfLast, el.btnKfMarkKey,
    el.chkDressBlendshape, el.chkDressFk, el.chkDressExtreme, el.chkDressCage,
    el.chkDressFinalTest, el.chkDressParams, el.dressColliderX, el.dressColliderY, el.dressColliderZ,
    el.dressStiffness, el.dressAcceptanceNote, el.btnDressFlagFrame, el.btnDressSaveAcceptance,
    el.vrmPosePreset, el.btnApplyVrmPose, el.btnCaptureVrmViews, el.vrmLimitHead, el.vrmLimitArm,
    el.vrmLimitKnee, el.vrmPoseDefectNote, el.vrmTestModel, el.btnSaveVrmPoseLog,
    el.btnExportVrmWeightNotes,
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
      quats: Object.fromEntries(JOINT_KEYS.map((k) => {
        const q = a.quats?.[k];
        if (!q) throw new Error(`Cannot snapshot missing quaternion for ${k}`);
        return [k, q.toArray()];
      })),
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
  const qU = actorSnap.quats?.[upKey];
  const qL = actorSnap.quats?.[loKey];
  if (!qU || !qL) throw new Error('Cannot edit arm pose without joint quaternions');

  const dirU = DOWN_VEC.clone().applyQuaternion(qU).normalize();
  const needsFlip = forceFront ? (dirU.z < 0.08) : (dirU.z > -0.08);
  if (needsFlip) {
    dirU.z = forceFront ? Math.max(0.26, Math.abs(dirU.z)) : -Math.max(0.26, Math.abs(dirU.z));
    dirU.normalize();
    const newQU = quatDownWithFace(dirU, new THREE.Vector3(0, 0, 1));
    syncActorJointFromQuat(frameObj, actorSnap, upKey, newQU);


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
  if (el.chkConfOverlay?.checked) syncActorsConfidenceOverlay(actors, true);
  syncToRobloxBridge();
}

function postScanStabilizeAllActors() {
  segmentFramesIntoShots(capturedFrames);
  if (capturedFrames.length < 3) return;
  const armKeys = ['leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm'];
  const limbKeys = [...armKeys, 'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg'];
  const actorIds = new Set();
  for (const fr of capturedFrames) {
    for (const a of (fr.actors || [])) actorIds.add(a.id);
  }
  for (const aid of actorIds) {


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
  lastAuditFlags = compact.slice(0, 120);
  const scanned = capturedFrames.length;
  renderFlagListAndTimeline();
  if (announce) {
    const total = lastAuditFlags.length + manualQaFlags.length;
    if (total === 0) {
      showPpNotice('ok', `Quét lỗi xong (${scanned} khung hình). Không thấy lỗi tự động và chưa có lỗi tự thêm.`);
    } else {
      showPpNotice('warn', `Đã cập nhật ${lastAuditFlags.length} cờ tự động + ${manualQaFlags.length} lỗi tự thêm trên thanh keyframe.`);
    }
  }
}

function renderFlagListAndTimeline() {
  if (!el.ppFlagList) return;
  const merged = mergeAuditAndManualFlags(lastAuditFlags, manualQaFlags, 120);
  if (merged.length === 0) {
    el.ppFlagList.innerHTML = '<span style="color:var(--ok);">Chưa có lỗi nào được đánh dấu. Tua tới frame lỗi rồi bấm "+ Thêm lỗi tại frame này".</span>';
    if (typeof drawKfTimeline === 'function') drawKfTimeline();
    return;
  }
  el.ppFlagList.innerHTML = `<span style="color:var(--ochre);font-weight:600;">${merged.length} cờ lỗi (${manualQaFlags.length} tự thêm · ${lastAuditFlags.length} tự động) — bấm để nhảy tới:</span>`;
  for (const fl of merged) {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;gap:4px;align-items:center;margin-top:3px;';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.style.cssText = fl.manual
      ? 'flex:1;text-align:left;padding:2px 8px;font-size:11px;border-color:#ff5c8a;color:#ff9ebb;background:rgba(255,92,138,0.12);'
      : 'flex:1;text-align:left;padding:2px 8px;font-size:11px;border-color:var(--ochre);color:var(--ochre);background:var(--ochre-bg);';
    const tag = fl.manual ? '[Tự thêm]' : '[Tự động]';
    btn.textContent = `${tag} t=${Number(fl.t).toFixed(2)}s · A${(fl.actor || 0) + 1} · ${fl.reason}`;
    btn.addEventListener('click', () => {
      if (el.ppActorSel) el.ppActorSel.value = String(fl.actor || 0);
      if (el.ppStartT) el.ppStartT.value = Math.max(0, fl.t - 0.15).toFixed(2);
      if (el.ppEndT) el.ppEndT.value = (fl.t + 0.15).toFixed(2);
      if (currentMediaKind === 'video') {
        el.refVideo.pause();
        isPlayingRtm = false;
        el.refVideo.currentTime = fl.t;
        lastVideoScrubT = fl.t;
      }
      kfCurrentIdx = Number.isInteger(fl.frameIdx) ? fl.frameIdx : findNearestFrameIndex(capturedFrames, fl.t);
      renderInterpolatedRtmFrame(fl.t);
      if (typeof drawKfTimeline === 'function') drawKfTimeline();
      if (typeof syncTimelinePlayButton === 'function') syncTimelinePlayButton();
      showPpNotice('info', `Đã nhảy tới ${Number(fl.t).toFixed(2)}s (frame #${kfCurrentIdx}) · ${fl.reason}`);
    });
    row.appendChild(btn);
    if (fl.manual && fl.id) {
      const del = document.createElement('button');
      del.type = 'button';
      del.textContent = '✕';
      del.title = 'Xóa lỗi tự thêm này';
      del.style.cssText = 'padding:2px 6px;font-size:11px;border-color:#ff5c8a;color:#ff9ebb;';
      del.addEventListener('click', () => {
        manualQaFlags = removeManualFlagById(manualQaFlags, fl.id);
        saveManualQaState(currentVideoName, manualQaFlags, userMarkedKeys);
        renderFlagListAndTimeline();
      });
      row.appendChild(del);
    }
    el.ppFlagList.appendChild(row);
  }
  if (typeof drawKfTimeline === 'function') drawKfTimeline();
}

function restorePersistedManualQa() {
  const loaded = loadManualQaState(currentVideoName);
  manualQaFlags = loaded.manualFlags;
  for (const idx of loaded.markedIndices) {
    if (idx >= 0 && idx < capturedFrames.length) userMarkedKeys.add(idx);
  }
  renderFlagListAndTimeline();
}

function updateFusionPassBadge() {
  if (!el.fusionPassBadge) return;
  const st = mpController.state;
  const mpOk = st.state === 'ready';
  const mpReason = st.reason || (mpOk ? 'ok' : 'local_assets_missing');
  const mpNote = st.state === 'loading' ? 'đang khởi tạo...'
    : st.state === 'idle' ? 'chưa khởi tạo'
      : (st.state === 'error' && st.reason !== 'local_assets_missing') ? `lỗi khởi tạo (${st.reason})` : '';
  const smplCount = Array.isArray(lastImportedSmplFrames) ? lastImportedSmplFrames.length : 0;
  el.fusionPassBadge.textContent = formatFusionPassStatus({
    engineChoice: el.selEngine?.value || 'auto_fusion',
    mpAvailable: mpOk,
    mpReason,
    mpNote,
    smplFramesCount: smplCount,
  });
}

el.btnAddManualFlag?.addEventListener('click', () => {
  if (capturedFrames.length === 0) {
    showPpNotice('warn', 'Chưa có khung hình mocap. Hãy quét video trước rồi mới thêm lỗi.');
    return;
  }
  const curT = Number.isFinite(timelinePlayheadSec)
    ? timelinePlayheadSec
    : (currentMediaKind === 'video' ? (el.refVideo.currentTime || 0) : Number(capturedFrames[kfCurrentIdx]?.t || 0));
  const idx = findNearestFrameIndex(capturedFrames, curT);
  kfCurrentIdx = idx;
  const exactT = Number(capturedFrames[idx]?.t ?? curT);
  const actor = parseInt(el.ppActorSel?.value || '0', 10) || 0;
  const entry = createManualFlagEntry({
    frameIdx: idx,
    t: exactT,
    actor,
    kind: el.ppManualKind?.value || 'Lỗi thủ công',
    note: el.ppManualNote?.value || '',
  });
  manualQaFlags = addManualFlag(manualQaFlags, entry);
  userMarkedKeys.add(idx);
  const saved = saveManualQaState(currentVideoName, manualQaFlags, userMarkedKeys);
  if (el.ppManualNote) el.ppManualNote.value = '';
  renderFlagListAndTimeline();
  showPpNotice(saved.ok ? 'ok' : 'warn', saved.ok
    ? `Đã lưu lỗi "${entry.reason}" tại ${exactT.toFixed(2)}s (frame #${idx}) lên thanh keyframe.`
    : `Đã ghim lỗi tại ${exactT.toFixed(2)}s nhưng không lưu được bộ nhớ trình duyệt (${saved.reason}).`);
});

el.btnClearManualFlags?.addEventListener('click', () => {
  manualQaFlags = [];
  saveManualQaState(currentVideoName, manualQaFlags, userMarkedKeys);
  renderFlagListAndTimeline();
  showPpNotice('ok', 'Đã xóa toàn bộ lỗi tự thêm của clip hiện tại.');
});

function collectDressAcceptanceRecord() {
  const checked = (el) => Boolean(el?.checked);
  const collider = {
    x: Number(el.dressColliderX?.value) || 0,
    y: Number(el.dressColliderY?.value) || 0,
    z: Number(el.dressColliderZ?.value) || 0,
  };
  const stiffness = Number(el.dressStiffness?.value) || 0;
  const items = {
    E1_shape_key_or_blendshape: checked(el.chkDressBlendshape),
    E2_dress_bone_chain_fk: checked(el.chkDressFk),
    E3_animator_extreme_report: checked(el.chkDressExtreme),
    E4_layered_clothing_cage: checked(el.chkDressCage),
    E5_final_test_vs_A2: checked(el.chkDressFinalTest),
    E6_final_physics_params: checked(el.chkDressParams),
  };
  return {
    type: 'dress_acceptance',
    version: 1,
    scene: currentVideoName,
    reference_video: 'A2',
    frame_count: capturedFrames.length,
    checked_items: items,
    collider_size: collider,
    stiffness,
    note: el.dressAcceptanceNote?.value?.trim() || '',
    manual_flags: manualQaFlags.map((flag) => ({ ...flag })),
    updated_at: new Date().toISOString(),
  };
}

function loadDressAcceptanceRecord() {
  try {
    const raw = localStorage.getItem(DRESS_ACCEPTANCE_KEY);
    if (!raw) return;
    const record = JSON.parse(raw);
    const items = record.checked_items || {};
    if (el.chkDressBlendshape) el.chkDressBlendshape.checked = Boolean(items.E1_shape_key_or_blendshape);
    if (el.chkDressFk) el.chkDressFk.checked = Boolean(items.E2_dress_bone_chain_fk);
    if (el.chkDressExtreme) el.chkDressExtreme.checked = Boolean(items.E3_animator_extreme_report);
    if (el.chkDressCage) el.chkDressCage.checked = Boolean(items.E4_layered_clothing_cage);
    if (el.chkDressFinalTest) el.chkDressFinalTest.checked = Boolean(items.E5_final_test_vs_A2);
    if (el.chkDressParams) el.chkDressParams.checked = Boolean(items.E6_final_physics_params);
    if (record.collider_size) {
      if (el.dressColliderX) el.dressColliderX.value = String(record.collider_size.x ?? 1.2);
      if (el.dressColliderY) el.dressColliderY.value = String(record.collider_size.y ?? 0.18);
      if (el.dressColliderZ) el.dressColliderZ.value = String(record.collider_size.z ?? 0.65);
    }
    if (el.dressStiffness) el.dressStiffness.value = String(record.stiffness ?? 0.65);
    if (el.dressAcceptanceNote) el.dressAcceptanceNote.value = record.note || '';
    if (el.dressStiffnessVal) el.dressStiffnessVal.textContent = Number(record.stiffness ?? 0.65).toFixed(2);
    if (el.dressAcceptanceStatus) {
      el.dressAcceptanceStatus.textContent = `Bản ghi đã lưu: ${record.scene || 'clip'} · collider (${record.collider_size?.x ?? 0}, ${record.collider_size?.y ?? 0}, ${record.collider_size?.z ?? 0}) · stiffness ${Number(record.stiffness ?? 0).toFixed(2)}.`;
    }
  } catch {}
}

el.dressStiffness?.addEventListener('input', () => {
  if (el.dressStiffnessVal) el.dressStiffnessVal.textContent = Number(el.dressStiffness.value).toFixed(2);
});

el.btnDressFlagFrame?.addEventListener('click', () => {
  if (capturedFrames.length === 0) {
    showPpNotice('warn', 'Ghim frame váy: chưa làm được.\nChưa có khung hình mocap. Hãy quét video trước.');
    return;
  }
  const exactT = currentMediaKind === 'video'
    ? Number(el.refVideo?.currentTime || timelinePlayheadSec || 0)
    : Number(timelinePlayheadSec || 0);
  const idx = findNearestFrameIndex(capturedFrames, exactT);
  const actor = Number(el.ppActorSel?.value || 0);
  const entry = createManualFlagEntry({
    frameIdx: idx,
    t: Number(capturedFrames[idx]?.t ?? exactT),
    actor,
    kind: 'Váy xuyên / Cage váy',
    note: el.dressAcceptanceNote?.value?.trim() || '',
  });
  manualQaFlags = addManualFlag(manualQaFlags, entry);
  saveManualQaState(currentVideoName, manualQaFlags, userMarkedKeys);
  renderFlagListAndTimeline();
  showPpNotice('ok', `Đã ghim frame váy lỗi tại ${entry.t.toFixed(2)}s (A${actor + 1}).`);
});

el.btnDressSaveAcceptance?.addEventListener('click', async () => {
  const record = collectDressAcceptanceRecord();
  const saveKey = `${currentVideoName}_dress_acceptance`;
  record.package_name = saveKey;
  let browserSaved = false;
  try {
    localStorage.setItem(DRESS_ACCEPTANCE_KEY, JSON.stringify(record));
    browserSaved = true;
  } catch {}

  const downloadName = `${saveKey}.json`;
  downloadText(downloadName, JSON.stringify(record, null, 2));
  let serverSaved = false;
  try {
    const res = await fetch('/api/save_dress_acceptance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    });
    const out = await res.json();
    serverSaved = Boolean(out.ok);
    if (!serverSaved) throw new Error(out.error || 'Server từ chối lưu bản ghi');
  } catch (err) {
    if (el.dressAcceptanceStatus) {
      el.dressAcceptanceStatus.textContent = `Đã tải ${downloadName}${browserSaved ? ' và lưu bản ghi trình duyệt' : ''}, nhưng server chưa lưu: ${err?.message || err}`;
    }
  }

  if (serverSaved && el.dressAcceptanceStatus) {
    el.dressAcceptanceStatus.textContent = `Đã lưu nghiệm thu E1-E6: collider (${record.collider_size.x}, ${record.collider_size.y}, ${record.collider_size.z}), stiffness ${record.stiffness.toFixed(2)}.`;
  }
});

loadDressAcceptanceRecord();

const VRM_POSE_TEST_KEY = 'mocap_vrm_pose_test_v1';

function clampPoseNumber(input, fallback, min, max) {
  const n = Number(input?.value);
  return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
}

function applyVrmPoseLimitOverrides() {
  const headLimit = clampPoseNumber(el.vrmLimitHead, 35, 5, 55);
  const armLimit = clampPoseNumber(el.vrmLimitArm, 100, 5, 110);
  const kneeLimit = clampPoseNumber(el.vrmLimitKnee, 140, 5, 140);
  const halfHead = axis => Object.freeze([-axis, axis]);
  const overrides = {
    neck: { x: halfHead(headLimit), y: halfHead(55), z: halfHead(headLimit) },
    head: { x: halfHead(headLimit), y: halfHead(headLimit), z: halfHead(headLimit) },
  };
  for (const bone of ['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand']) {
    overrides[bone] = {
      x: halfHead(bone.includes('LowerArm') ? armLimit : armLimit),
      y: halfHead(45),
      z: halfHead(armLimit),
    };
  }
  for (const bone of ['leftLowerLeg', 'rightLowerLeg']) {
    overrides[bone] = { x: halfHead(kneeLimit), y: halfHead(20), z: halfHead(20) };
  }
  for (const actor of actors) actor.vrmPoseLimitOverrides = overrides;
  markSceneDirty();
}

for (const input of [el.vrmLimitHead, el.vrmLimitArm, el.vrmLimitKnee]) {
  input?.addEventListener('change', applyVrmPoseLimitOverrides);
}
applyVrmPoseLimitOverrides();

function quatFromEuler(xDeg, yDeg = 0, zDeg = 0) {
  return new THREE.Quaternion().setFromEuler(
    new THREE.Euler(
      THREE.MathUtils.degToRad(xDeg),
      THREE.MathUtils.degToRad(yDeg),
      THREE.MathUtils.degToRad(zDeg),
      'XYZ'
    )
  ).normalize();
}

function applyVrmPosePreset(presetName) {
  if (capturedFrames.length === 0) {
    showPpNotice('warn', 'Bộ pose VRM: chưa có khung mocap.\nHãy quét hoặc nhập mocap trước.');
    return false;
  }
  pushPpUndoSnapshot();
  const idx = kfCurrentIdx >= 0 ? kfCurrentIdx : findNearestFrameIndex(capturedFrames, timelinePlayheadSec);
  const frame = capturedFrames[Math.max(0, Math.min(capturedFrames.length - 1, idx))];
  const actorId = Number(el.ppActorSel?.value || 0);
  const liveActor = actors[actorId];
  const frameActor = (frame?.actors || []).find((a) => a.id === actorId);
  if (!liveActor || !frameActor) {
    showPpNotice('warn', 'Bộ pose VRM: không tìm thấy nhân vật đã chọn.');
    return false;
  }

  const jointRotations = {
    lowerTorso: quatFromEuler(0),
    midTorso: quatFromEuler(0),
    upperTorso: quatFromEuler(0),
    neck: quatFromEuler(-12),
    head: quatFromEuler(-3),
    leftUpperArm: quatFromEuler(-8, 0, 8),
    leftLowerArm: quatFromEuler(-12, 0, 0),
    rightUpperArm: quatFromEuler(-8, 0, -8),
    rightLowerArm: quatFromEuler(-12, 0, 0),
    leftUpperLeg: quatFromEuler(0),
    leftLowerLeg: quatFromEuler(0),
    rightUpperLeg: quatFromEuler(0),
    rightLowerLeg: quatFromEuler(0),
  };

  if (presetName === 'lean') {
    jointRotations.upperTorso = quatFromEuler(-10, 0, 8);
    jointRotations.neck = quatFromEuler(-8, 0, -4);
  } else if (presetName === 'weight') {
    jointRotations.lowerTorso = quatFromEuler(0, 0, -6);
    jointRotations.leftUpperLeg = quatFromEuler(-12);
    jointRotations.rightUpperLeg = quatFromEuler(8);
  } else if (presetName === 'elbow') {
    jointRotations.leftLowerArm = quatFromEuler(-28);
    jointRotations.rightLowerArm = quatFromEuler(-28);
    jointRotations.leftUpperArm = quatFromEuler(-8, 0, 10);
    jointRotations.rightUpperArm = quatFromEuler(-8, 0, -10);
  } else if (presetName === 'head') {
    jointRotations.neck = quatFromEuler(-15, 0, 8);
    jointRotations.head = quatFromEuler(-10, 18, 0);
  } else {
    jointRotations.neck = quatFromEuler(-10);
  }

  for (const [key, q] of Object.entries(jointRotations)) {
    if (liveActor.quats?.[key]) liveActor.quats[key].copy(q);
    if (frameActor.quats?.[key]) syncActorJointFromQuat(frame, frameActor, key, q);
  }
  liveActor.vrmPoseReset = false;
  syncVrmRetarget(liveActor);
  refreshPlaybackAfterPostProcess(frame.t);
  syncKfEditorFromFrame(idx);
  auditKeyframes();
  markSceneDirty();
  const labels = { stand: 'Đứng thẳng', lean: 'Nghiêng người', weight: 'Dồn trọng lượng', elbow: 'Gập khuỷu nhẹ', head: 'Nghiêng đầu' };
  if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đang thử pose: ${labels[presetName] || presetName} tại frame ${idx + 1}.`;
  return true;
}

el.btnApplyVrmPose?.addEventListener('click', () => {
  applyVrmPosePreset(el.vrmPosePreset?.value || 'stand');
});

function downloadDataUrl(filename, dataUrl) {
  const a = document.createElement('a');
  a.href = dataUrl;
  a.download = filename;
  a.click();
}

el.btnCaptureVrmViews?.addEventListener('click', async () => {
  if (!actors.some((a) => a.isVrmAsset)) {
    showPpNotice('warn', 'Chụp pose VRM: chưa nạp model VRM.');
    return;
  }
  const preset = el.vrmPosePreset?.value || 'stand';
  const oldAutoCam = el.chkAutoCam?.checked;
  if (el.chkAutoCam) el.chkAutoCam.checked = false;
  const views = [
    ['front', new THREE.Vector3(0, 1.55, 4.4)],
    ['side', new THREE.Vector3(4.4, 1.55, 0)],
    ['back', new THREE.Vector3(0, 1.55, -4.4)],
  ];
  for (const [name, position] of views) {
    camera.position.copy(position);
    controls.target.set(0, 1.05, 0);
    controls.update();
    for (const actor of actors) syncVrmRetarget(actor);
    renderer.render(scene, camera);
    await new Promise((resolve) => requestAnimationFrame(resolve));
    downloadDataUrl(`${currentVideoName}_${preset}_${name}.png`, renderer.domElement.toDataURL('image/png'));
  }
  if (el.chkAutoCam) el.chkAutoCam.checked = Boolean(oldAutoCam);
  if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đã chụp 3 góc: trước/ngang/sau cho pose "${preset}".`;
});

function collectVrmPoseTestRecord() {
  const record = {
    type: 'vrm_pose_test',
    version: 1,
    scene: currentVideoName,
    preset: el.vrmPosePreset?.value || 'stand',
    frame_count: capturedFrames.length,
    limits_deg: {
      head: clampPoseNumber(el.vrmLimitHead, 35, 5, 55),
      arm: clampPoseNumber(el.vrmLimitArm, 100, 5, 110),
      knee: clampPoseNumber(el.vrmLimitKnee, 140, 5, 140),
    },
    defect_note: el.vrmPoseDefectNote?.value?.trim() || '',
    secondary_vrm_model: el.vrmTestModel?.value?.trim() || '',
    weight_blender_note: el.vrmPoseDefectNote?.value?.trim()
      ? 'Chuyển weight từ cơ thể sang áo, làm mượt ở vùng khuỷu và kiểm tra lại normalized pose.'
      : 'Chưa ghi lỗi méo; tiếp tục kiểm tra weight ở khuỷu nếu cần.',
    bone_limits_shared_test_pass: Boolean(el.vrmTestModel?.value?.trim()),
    updated_at: new Date().toISOString(),
  };
  return record;
}

el.btnSaveVrmPoseLog?.addEventListener('click', async () => {
  const record = collectVrmPoseTestRecord();
  record.package_name = `${currentVideoName}_vrm_pose_test`;
  try {
    localStorage.setItem(VRM_POSE_TEST_KEY, JSON.stringify(record));
  } catch {}
  downloadText(`${record.package_name}.json`, JSON.stringify(record, null, 2));
  try {
    const res = await fetch('/api/save_vrm_pose_test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    });
    const out = await res.json();
    if (el.vrmPoseTestStatus) {
      el.vrmPoseTestStatus.textContent = out.ok
        ? `Đã lưu nhật ký pose 3.1-3.6: ${out.path}`
        : `Đã tải JSON; server chưa lưu: ${out.error || 'lỗi không rõ'}`;
    }
  } catch (err) {
    if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đã tải JSON; server chưa lưu: ${err?.message || err}`;
  }
});

el.btnExportVrmWeightNotes?.addEventListener('click', () => {
  const record = collectVrmPoseTestRecord();
  const note = [
    '# VRM weight repair note (Blender)',
    `Scene: ${record.scene}`,
    `Pose: ${record.preset}`,
    `Defect: ${record.defect_note || 'Chưa ghi'}`,
    'Action:',
    '1. Chuyển weight từ cơ thể sang phần áo ở vùng méo.',
    '2. Làm mượt weight dọc khuỷu/vai và kiểm tra normalized pose.',
    '3. Không copy strict weight; giữ blend ảnh hưởng tự nhiên.',
    `Limit head/arm/knee: ${record.limits_deg.head}/${record.limits_deg.arm}/${record.limits_deg.knee} deg`,
  ].join('\n');
  downloadText(`${currentVideoName}_vrm_weight_notes.txt`, note);
});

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
      for (const k of JOINT_KEYS) {
        const qValues = pa.quats?.[k];
        if (!Array.isArray(qValues) || qValues.length !== 4 || !qValues.every(Number.isFinite)) {
          throw new Error(`Cannot undo pose without a valid quaternion for ${k}`);
        }
        syncActorJointFromQuat(capturedFrames[i], targetA, k, new THREE.Quaternion(...qValues).normalize());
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
      flagged_frames: mergeAuditAndManualFlags(lastAuditFlags, manualQaFlags, 120),
      manual_flags: manualQaFlags,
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
  lastKfEditorSyncIdx = kfCurrentIdx;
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
  resetVrmPhysicsToCurrentPose();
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

    let w = 1.0;
    if (fi < midIdx && midIdx > iStart) w = (fi - iStart) / (midIdx - iStart);
    else if (fi > midIdx && iEnd > midIdx) w = (iEnd - fi) / (iEnd - midIdx);
    w = Math.max(0, Math.min(1, w));
    w = w * w * (3 - 2 * w);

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
  copiedActorPose = {
    rootPos: [...a.pose.rootPos],
    quats: Object.fromEntries(JOINT_KEYS.map((k) => {
      const q = a.quats?.[k];
      if (!q) throw new Error(`Cannot copy missing quaternion for ${k}`);
      return [k, q.toArray()];
    })),
  };
  if (el.btnKfPastePose) el.btnKfPastePose.disabled = false;
  el.logLine.textContent = `Đã chép toàn bộ tư thế A${a.id + 1} tại Frame ${kfCurrentIdx + 1}!`;
});

el.btnKfPastePose?.addEventListener('click', () => {
  if (!copiedActorPose) return;
  const { f, a } = getSelectedKfActor(kfCurrentIdx);
  if (!f || !a) return;
  pushPpUndoSnapshot();
  a.pose.rootPos = [...copiedActorPose.rootPos];
  if (a.id === 0 && f.pose) f.pose.rootPos = [...a.pose.rootPos];
  for (const k of JOINT_KEYS) {
    const qValues = copiedActorPose.quats?.[k];
    if (!Array.isArray(qValues) || qValues.length !== 4 || !qValues.every(Number.isFinite)) {
      throw new Error(`Cannot paste pose without a valid quaternion for ${k}`);
    }
    syncActorJointFromQuat(f, a, k, new THREE.Quaternion(...qValues).normalize());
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


const limbRaycaster = new THREE.Raycaster();
const limbPointer = new THREE.Vector2();
let ptrDownXY = null;

renderer.domElement.addEventListener('pointerdown', (ev) => {
  ptrDownXY = { x: ev.clientX, y: ev.clientY };
});

renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!el.chkGizmo3d?.checked || gizmo.dragging || capturedFrames.length === 0 || !ptrDownXY) return;
  const dist = Math.hypot(ev.clientX - ptrDownXY.x, ev.clientY - ptrDownXY.y);
  if (dist > 5) return;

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
  renderKfTimeline({
    kfCanvas: el.kfTimelineCanvas,
    capturedFrames,
    fps: scanFpsNow(),
    lastAuditFlags,
    manualQaFlags,
    userMarkedKeys,
    timelinePlayheadSec,
    kfCurrentIdx,
  });
}

let timelineDragging = false;
function scrubTimelineFromClientX(clientX) {
  const res = computeScrubTimeFromClientX(clientX, {
    kfCanvas: el.kfTimelineCanvas,
    capturedFrames,
  });
  if (res) jumpToKfFrame(res.frameIdx);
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
el.chkConfOverlay?.addEventListener('change', () => syncActorsConfidenceOverlay(actors, el.chkConfOverlay.checked));
el.btnToggleLimbSide?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  pushPpUndoSnapshot();
  const res = toggleLimbOverrideInShot(capturedFrames, kfCurrentIdx, el.kfJointSel?.value);
  if (res) {
    const actorId = parseInt(el.ppActorSel?.value || '0', 10) || 0;
    const side = res.limbKey === 'rightArm' ? 'right' : 'left';
    const forceFront = res.nextSide === 'front';
    for (const fi of (res.indices || [])) {
      const fObj = capturedFrames[fi];
      const aSnap = (fObj?.actors || []).find((x) => x.id === actorId) || fObj?.actors?.[0];
      if (aSnap) flipArmFrontBack(aSnap, fObj, side, forceFront);
    }
    userMarkedKeys.add(kfCurrentIdx);
    refreshPlaybackAfterPostProcess(capturedFrames[kfCurrentIdx]?.t);
    drawKfTimeline();
    el.logLine.textContent = `Đã ghi đè ${res.limbKey} → ${res.nextSide.toUpperCase()} cho ${res.indices.length} frame trong Shot ${res.shotId}.`;
  }
});
el.btnSwapActors?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  pushPpUndoSnapshot();
  const res = swapActorIdsInShot(capturedFrames, rtmPlaybackSeq, kfCurrentIdx, 0, 1);
  if (res && res.swappedFrames > 0) {
    userMarkedKeys.add(kfCurrentIdx);
    refreshPlaybackAfterPostProcess(capturedFrames[kfCurrentIdx]?.t);
    drawKfTimeline();
    el.logLine.textContent = `Đã hoán đổi ID A1 ↔ A2 trên ${res.swappedFrames} frame trong Shot ${res.shotId}.`;
  }
});
window.addEventListener('resize', drawKfTimeline);
el.selScanFps?.addEventListener('change', refreshScanFpsHint);
el.trimStart?.addEventListener('input', refreshScanFpsHint);
el.trimEnd?.addEventListener('input', refreshScanFpsHint);
refreshScanFpsHint();


el.btnKfFirst?.addEventListener('click', () => jumpToKfFrame(0));
el.btnKfLast?.addEventListener('click', () => jumpToKfFrame(Math.max(0, capturedFrames.length - 1)));
el.btnKfPlayToggle?.addEventListener('click', () => el.btnPlayPause?.click());
el.btnKfMarkKey?.addEventListener('click', () => {
  if (capturedFrames.length === 0) return;
  if (userMarkedKeys.has(kfCurrentIdx)) userMarkedKeys.delete(kfCurrentIdx);
  else userMarkedKeys.add(kfCurrentIdx);
  saveManualQaState(currentVideoName, manualQaFlags, userMarkedKeys);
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

document.querySelectorAll('.insp-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    const targetId = btn.dataset.tab;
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

restoreLatestMocapFromServer();


// Sync initial 3-pass Auto Fusion badge + MediaPipe status line
renderMediaPipeStatus();
updateFusionPassBadge();
