// Chọn engine quét và trạng thái MediaPipe Local.
// Nguyên tắc: không bao giờ tự đổi engine người dùng đã chọn. MediaPipe chưa sẵn sàng thì chặn quét và nói rõ lý do;
// chỉ chạy RTMW3D thay khi người dùng bấm nút fallback riêng.

export const MP_STATES = Object.freeze(['idle', 'loading', 'ready', 'error']);

const REASON_TEXT = {
  local_assets_missing: 'Thiếu file MediaPipe trong vendor/mediapipe (cần module .mjs, thư mục wasm/ và model .task). Chạy scripts/setup_mediapipe_offline.py.',
  health_unreachable: 'Không gọi được /api/health để kiểm tra file MediaPipe (server có đang chạy?).',
  no_fetch_env: 'Môi trường không có fetch().',
  asset_unreachable: 'Trình duyệt không tải được file MediaPipe',
  asset_bad_mime: 'Server trả sai kiểu file cho module MediaPipe',
  module_import_failed: 'Không import được module MediaPipe',
  invalid_local_bundle: 'Module MediaPipe không đúng (thiếu FilesetResolver / PoseLandmarker)',
  wasm_load_failed: 'Không nạp được WASM của MediaPipe',
  landmarker_init_failed: 'Không tạo được PoseLandmarker trên cả GPU lẫn CPU',
  init_threw: 'Khởi tạo MediaPipe ném lỗi không mong đợi',
};

/** Câu báo cho người dùng từ kết quả initOfflineMediaPipe / trạng thái controller. */
export function describeMediaPipeStatus(st) {
  if (!st || st.state === 'idle') return { tone: 'idle', text: 'MediaPipe Local: chưa khởi tạo.' };
  if (st.state === 'loading') return { tone: 'busy', text: 'MediaPipe Local: đang khởi tạo (tải module, WASM, model)...' };
  if (st.state === 'ready') {
    const cpuNote = st.delegate === 'CPU' && st.gpuError ? ` GPU lỗi (${st.gpuError}), đang chạy CPU.` : '';
    const handNote = st.handLandmarker ? ' · nhận dạng bàn tay' : (st.handWarning ? ` · ${st.handWarning}` : '');
    return { tone: st.delegate === 'CPU' || st.handWarning ? 'warn' : 'ok', text: `MediaPipe Local sẵn sàng · ${st.delegate || '?'}.${cpuNote}${handNote}` };
  }
  const base = REASON_TEXT[st.reason] || `Lỗi khởi tạo MediaPipe (${st.reason || 'không rõ'})`;
  const detail = st.detail && !base.includes(st.detail) ? `: ${st.detail}` : '';
  return { tone: 'error', text: `MediaPipe Local lỗi — ${base}${detail}` };
}

/**
 * Nút Quét đi đường nào. Không bao giờ trả 'server' khi người dùng chọn MediaPipe:
 * - { route: 'mediapipe' }: MediaPipe sẵn sàng, media là video.
 * - { route: 'server', engine }: engine chạy trên server (rtmw3d / auto_fusion / cinema_smpl).
 * - { route: 'blocked', reason, canFallback }: chưa quét được; báo lý do, có thể đưa nút "Chạy RTMW3D lần này".
 */
export function decideCaptureRoute({ engine, mediaKind, mpState } = {}) {
  const eng = engine || 'auto_fusion';
  if (eng !== 'mediapipe') return { route: 'server', engine: eng };
  if (mediaKind !== 'video') {
    return {
      route: 'blocked',
      reason: 'MediaPipe Local chỉ quét video. Với ảnh / GIF hãy chọn engine khác hoặc bấm "Chạy RTMW3D lần này".',
      canFallback: true,
    };
  }
  const state = mpState?.state || 'idle';
  if (state === 'ready') return { route: 'mediapipe', delegate: mpState.delegate };
  if (state === 'loading' || state === 'idle') {
    return { route: 'blocked', reason: 'MediaPipe Local đang khởi tạo, chờ xong rồi bấm Quét lại.', canFallback: false };
  }
  return { route: 'blocked', reason: describeMediaPipeStatus(mpState).text, canFallback: true };
}

/** Nhãn engine thực sự đã chạy, ghi vào log / metadata xuất file. */
export function engineRunLabel({ engine, delegate, fallbackFrom } = {}) {
  const names = { mediapipe: 'MediaPipe Local', rtmw3d: 'Local RTMW3D', auto_fusion: 'Auto Fusion', cinema_smpl: 'Cinema SMPL' };
  const base = names[engine] || String(engine || 'unknown');
  const dev = delegate ? ` (${delegate})` : '';
  const fb = fallbackFrom ? ` — chạy thay ${names[fallbackFrom] || fallbackFrom} theo yêu cầu người dùng` : '';
  return `${base}${dev}${fb}`;
}

/**
 * Bộ điều khiển trạng thái MediaPipe: một lần khởi tạo tại một thời điểm, lần mới hơn thắng.
 * initFn(maxPoses, healthDoc, deps) -> kết quả initOfflineMediaPipe. onChange(state) mỗi khi đổi trạng thái.
 * Khi đổi maxPoses hoặc thử lại: landmarker cũ được close(); kết quả của lần khởi tạo cũ về muộn bị bỏ và close().
 */
export function createMediaPipeController({ initFn, onChange = () => {}, logger = console } = {}) {
  let gen = 0;
  let current = { state: 'idle', delegate: null, reason: null, detail: '', gpuError: '', landmarker: null, handLandmarker: null, handWarning: '', maxPoses: null };
  let inflight = null;

  const closeQuietly = (lm, why) => {
    if (!lm || typeof lm.close !== 'function') return;
    try { lm.close(); } catch (err) { logger.warn?.(`[MediaPipe] close() lỗi (${why}):`, err); }
  };
  const closeLandmarkers = (state, why) => {
    closeQuietly(state?.landmarker, why);
    if (state?.handLandmarker !== state?.landmarker) closeQuietly(state?.handLandmarker, why);
  };
  const publish = (next) => {
    current = next;
    onChange({ ...current });
  };

  async function init(maxPoses = 4, healthDoc = null, deps = {}) {
    const n = Math.max(1, Number(maxPoses) || 4);
    if (inflight && inflight.maxPoses === n && !deps.forceProbe) return inflight.promise;
    if (current.state === 'ready' && current.maxPoses === n && !deps.forceProbe) return { ...current };
    const myGen = ++gen;
    const old = current;
    publish({ state: 'loading', delegate: null, reason: null, detail: '', gpuError: '', landmarker: null, handLandmarker: null, handWarning: '', maxPoses: n });
    closeLandmarkers(old, 'khởi tạo lại');
    const promise = (async () => {
      let res;
      try {
        res = await initFn(n, healthDoc, deps);
      } catch (err) {
        res = { available: false, reason: 'init_threw', detail: String(err?.message || err) };
      }
      if (myGen !== gen) {
        closeLandmarkers(res, 'kết quả cũ về muộn');
        return { ...current };
      }
      inflight = null;
      if (res?.available && res.landmarker) {
        publish({
          state: 'ready',
          delegate: res.delegate || null,
          reason: null,
          detail: '',
          gpuError: res.gpuError || '',
          landmarker: res.landmarker,
          handLandmarker: res.handLandmarker || null,
          handWarning: res.handWarning || '',
          maxPoses: n,
        });
      } else {
        logger.warn?.('[MediaPipe] Khởi tạo thất bại:', res?.reason, res?.detail || '');
        closeLandmarkers(res, 'Pose Landmarker khởi tạo thất bại');
        publish({ state: 'error', delegate: null, reason: res?.reason || 'unknown', detail: res?.detail || '', gpuError: res?.gpuError || '', landmarker: null, handLandmarker: null, handWarning: '', maxPoses: n });
      }
      return { ...current };
    })();
    inflight = { promise, maxPoses: n };
    return promise;
  }

  return {
    init,
    retry: (maxPoses, deps = {}) => init(maxPoses ?? current.maxPoses ?? 4, null, { ...deps, forceProbe: true }),
    get state() { return { ...current }; },
    get landmarker() { return current.state === 'ready' ? current.landmarker : null; },
    get handLandmarker() { return current.state === 'ready' ? current.handLandmarker : null; },
  };
}
