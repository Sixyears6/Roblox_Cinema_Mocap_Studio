/**
 * Manual QA Error Flags, Frame-Index Sync & Auto Fusion 3-Pass Status Helpers.
 * Persists user-authored error flags and marked keyframes per clip in localStorage.
 */

const STORAGE_PREFIX = 'rcms_manual_qa_v1::';

export const MANUAL_ERROR_KINDS = [
  'Lật tay / Vai sai',
  'Tay xuyên thân',
  'Chìm sàn / Lơ lửng',
  'Tráo ID nhân vật',
  'Giật khớp / Sai góc',
  'Khác (tự ghi chú)',
];

/**
 * Single source of truth: map any playback timestamp (seconds) to the nearest
 * index in chronologically ordered capturedFrames so timeline playback stays fast.
 */
export function findNearestFrameIndex(capturedFrames = [], tSec = 0) {
  if (!Array.isArray(capturedFrames) || capturedFrames.length === 0) return 0;
  const target = Number.isFinite(tSec) ? tSec : 0;
  let low = 0;
  let high = capturedFrames.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (Number(capturedFrames[mid]?.t ?? 0) < target) low = mid + 1;
    else high = mid;
  }
  if (low === 0) return 0;
  if (low === capturedFrames.length) return capturedFrames.length - 1;
  const before = Number(capturedFrames[low - 1]?.t ?? 0);
  const after = Number(capturedFrames[low]?.t ?? 0);
  return target - before <= after - target ? low - 1 : low;
}

export function buildManualFlagStorageKey(mediaName = '') {
  const clean = String(mediaName || 'untitled').trim().toLowerCase().slice(0, 120);
  return `${STORAGE_PREFIX}${clean || 'untitled'}`;
}

export function saveManualQaState(mediaName, manualFlags = [], markedIndices = [], storage = globalThis?.localStorage) {
  if (!storage || typeof storage.setItem !== 'function') {
    return { ok: false, reason: 'storage_unavailable' };
  }
  try {
    const payload = {
      version: 1,
      updatedAt: Date.now(),
      manualFlags: Array.isArray(manualFlags) ? manualFlags : [],
      markedIndices: Array.from(markedIndices || []).filter((n) => Number.isInteger(n) && n >= 0),
    };
    storage.setItem(buildManualFlagStorageKey(mediaName), JSON.stringify(payload));
    return { ok: true, count: payload.manualFlags.length, markedCount: payload.markedIndices.length };
  } catch (err) {
    return { ok: false, reason: String(err?.message || err || 'save_failed') };
  }
}

export function loadManualQaState(mediaName, storage = globalThis?.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') {
    return { manualFlags: [], markedIndices: [] };
  }
  try {
    const raw = storage.getItem(buildManualFlagStorageKey(mediaName));
    if (!raw) return { manualFlags: [], markedIndices: [] };
    const parsed = JSON.parse(raw);
    const manualFlags = Array.isArray(parsed?.manualFlags)
      ? parsed.manualFlags.filter((f) => f && Number.isFinite(Number(f.t)))
      : [];
    const markedIndices = Array.isArray(parsed?.markedIndices)
      ? parsed.markedIndices.filter((n) => Number.isInteger(n) && n >= 0)
      : [];
    return { manualFlags, markedIndices };
  } catch {
    return { manualFlags: [], markedIndices: [] };
  }
}

export function createManualFlagEntry({ frameIdx, t, actor = 0, kind = '', note = '' }) {
  const cleanKind = String(kind || 'Lỗi thủ công').trim();
  const cleanNote = String(note || '').trim();
  const reason = cleanNote ? `${cleanKind}: ${cleanNote}` : cleanKind;
  return {
    id: `mf_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    frameIdx: Math.max(0, Number.isInteger(frameIdx) ? frameIdx : 0),
    t: Number.isFinite(Number(t)) ? Number(t) : 0,
    actor: Math.max(0, Number.isInteger(actor) ? actor : 0),
    kind: cleanKind,
    note: cleanNote,
    reason,
    manual: true,
  };
}

export function addManualFlag(manualFlags = [], entry) {
  const next = Array.isArray(manualFlags) ? manualFlags.slice() : [];
  if (!entry || !Number.isFinite(Number(entry.t))) return next;
  next.push(entry);
  next.sort((a, b) => (a.t - b.t) || (a.frameIdx - b.frameIdx));
  return next;
}

export function removeManualFlagById(manualFlags = [], flagId) {
  if (!Array.isArray(manualFlags)) return [];
  return manualFlags.filter((f) => f.id !== flagId);
}

/**
 * Merge auto-audit flags and user manual flags without dropping manual entries.
 */
export function mergeAuditAndManualFlags(autoFlags = [], manualFlags = [], maxAuto = 120) {
  const safeAuto = Array.isArray(autoFlags) ? autoFlags.slice(0, maxAuto) : [];
  const safeManual = Array.isArray(manualFlags) ? manualFlags : [];
  return [...safeManual, ...safeAuto].sort((a, b) => Number(a.t || 0) - Number(b.t || 0));
}

/**
 * Build an honest, scannable 3-pass Auto Fusion status badge so the user never
 * assumes Pass 2 (MediaPipe Offline) or Pass 3 (SMPL) ran when assets are absent.
 */
export function formatFusionPassStatus({
  engineChoice = 'auto_fusion',
  mpAvailable = false,
  mpReason = 'local_assets_missing',
  smplFramesCount = 0,
  mpNote = '',
} = {}) {
  const rtmTxt = 'RTMW3D: Sẵn sàng';
  // mpNote: trạng thái thật của landmarker (đang khởi tạo / lỗi gì) khi file có nhưng chưa khởi tạo được.
  const mpTxt = mpAvailable
    ? 'MediaPipe Offline: Sẵn sàng'
    : mpNote
      ? `MediaPipe Offline: ${mpNote}`
      : `MediaPipe Offline: Thiếu vendor/mediapipe (${mpReason === 'local_assets_missing' ? 'chạy scripts/setup_mediapipe_offline.py' : mpReason})`;
  const smplTxt = smplFramesCount > 0
    ? `SMPL: Đã nạp (${smplFramesCount}f)`
    : 'SMPL: Chưa nạp (.npz/.json)';
  if (engineChoice === 'auto_fusion') {
    const activeCount = 1 + (mpAvailable ? 1 : 0) + (smplFramesCount > 0 ? 1 : 0);
    return `Auto Fusion (${activeCount}/3 nguồn hoạt động) · ${rtmTxt} | ${mpTxt} | ${smplTxt}`;
  }
  return `${rtmTxt} | ${mpTxt} | ${smplTxt}`;
}
