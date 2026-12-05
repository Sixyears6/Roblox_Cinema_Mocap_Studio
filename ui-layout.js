// Bố cục kiểu Blender: kéo khung Video 2D sang trái/phải, kéo vạch để đổi độ rộng
// khung video và bảng thuộc tính. Lưu lựa chọn vào localStorage.
// Khung 3D và dòng thời gian tự vẽ lại nhờ ResizeObserver trong app.js.

const STORE_KEY = 'mocap_layout_v1';
const DEFAULTS = { side: 'left', propsW: 330 };
const MIN_VIEWPORT_W = 320;

const root = document.documentElement;
const areaRow = document.getElementById('areaRow');
const areaVideo = document.getElementById('areaVideo');
const areaViewport = document.getElementById('areaViewport');
const videoGrip = document.getElementById('videoGrip');
const videoSplitter = document.getElementById('videoSplitter');
const propsSplitter = document.getElementById('propsSplitter');
const btnSwap = document.getElementById('btnSwapVideo');
const dockHint = document.getElementById('dockHint');

// Mặc định khung video chiếm ~40% bề ngang phần video + 3D, nên máy màn nhỏ không bị chật khung 3D.
function defaultVideoW() {
  return Math.round((areaRow?.clientWidth || window.innerWidth * 0.7) * 0.4);
}

const layout = { ...DEFAULTS, videoW: defaultVideoW(), ...loadLayout() };

function loadLayout() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
    const out = {};
    if (raw.side === 'left' || raw.side === 'right') out.side = raw.side;
    if (Number.isFinite(raw.videoW)) out.videoW = raw.videoW;
    if (Number.isFinite(raw.propsW)) out.propsW = raw.propsW;
    return out;
  } catch {
    return {};
  }
}

function saveLayout() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(layout)); } catch {}
}

function clampVideoW(w) {
  const rowW = areaRow?.clientWidth || window.innerWidth;
  const max = Math.max(240, rowW - MIN_VIEWPORT_W - 6);
  return Math.round(Math.min(max, Math.max(240, w)));
}

function clampPropsW(w) {
  const max = Math.max(260, Math.min(560, window.innerWidth - 560));
  return Math.round(Math.min(max, Math.max(260, w)));
}

function applyLayout() {
  layout.videoW = clampVideoW(layout.videoW);
  layout.propsW = clampPropsW(layout.propsW);
  areaRow.dataset.videoSide = layout.side;
  root.style.setProperty('--video-w', `${layout.videoW}px`);
  root.style.setProperty('--props-w', `${layout.propsW}px`);
  videoSplitter.setAttribute('aria-valuenow', String(layout.videoW));
  propsSplitter.setAttribute('aria-valuenow', String(layout.propsW));
  const swapText = layout.side === 'left' ? 'Chuyển khung video sang bên phải' : 'Chuyển khung video sang bên trái';
  btnSwap.setAttribute('aria-label', swapText);
  btnSwap.title = swapText;
}

function setSide(side) {
  if (side !== 'left' && side !== 'right') return;
  layout.side = side;
  applyLayout();
  saveLayout();
}

// ---------- Kéo vạch đổi độ rộng ----------
// sign: +1 khi kéo sang phải làm khung to ra, -1 khi ngược lại.
function bindSplitter(el, { get, set, sign, reset, step = 20 }) {
  let start = null;
  el.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    start = { x: e.clientX, w: get() };
    el.classList.add('active');
    document.body.classList.add('ui-resizing');
  });
  el.addEventListener('pointermove', (e) => {
    if (!start) return;
    set(start.w + (e.clientX - start.x) * sign());
    applyLayout();
  });
  const end = () => {
    if (!start) return;
    start = null;
    el.classList.remove('active');
    document.body.classList.remove('ui-resizing');
    saveLayout();
  };
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
  el.addEventListener('dblclick', () => { reset(); applyLayout(); saveLayout(); });
  el.addEventListener('keydown', (e) => {
    const s = e.shiftKey ? step * 3 : step;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      e.stopPropagation();
      set(get() + (e.key === 'ArrowRight' ? s : -s) * sign());
    } else if (e.key === 'Home') {
      e.preventDefault();
      e.stopPropagation();
      reset();
    } else {
      return;
    }
    applyLayout();
    saveLayout();
  });
}

bindSplitter(videoSplitter, {
  get: () => layout.videoW,
  set: (w) => { layout.videoW = clampVideoW(w); },
  // Video bên trái: kéo vạch sang phải làm video to ra. Video bên phải: ngược lại.
  sign: () => (layout.side === 'left' ? 1 : -1),
  reset: () => { layout.videoW = defaultVideoW(); },
});

bindSplitter(propsSplitter, {
  get: () => layout.propsW,
  set: (w) => { layout.propsW = clampPropsW(w); },
  sign: () => -1, // bảng thuộc tính nằm bên phải vạch
  reset: () => { layout.propsW = DEFAULTS.propsW; },
});

// ---------- Kéo nút ⋮⋮ để đổi bên khung video ----------
let move = null;

function dropTargetAt(clientX) {
  const r = areaViewport.getBoundingClientRect();
  return clientX < r.left + r.width / 2 ? 'left' : 'right';
}

function showDockHint(target) {
  dockHint.classList.remove('left', 'right');
  if (target && target !== layout.side) dockHint.classList.add(target);
}

videoGrip.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  e.preventDefault();
  videoGrip.setPointerCapture(e.pointerId);
  move = { x: e.clientX, dx: 0, target: layout.side };
});

videoGrip.addEventListener('pointermove', (e) => {
  if (!move) return;
  move.dx = e.clientX - move.x;
  if (Math.abs(move.dx) < 5) return;
  move.target = dropTargetAt(e.clientX);
  areaVideo.classList.add('is-moving');
  areaVideo.style.transform = `translateX(${move.dx}px)`;
  document.body.classList.add('ui-dragging');
  showDockHint(move.target);
});

function endMove() {
  if (!move) return;
  const moved = Math.abs(move.dx) >= 5;
  const target = move.target;
  move = null;
  areaVideo.classList.remove('is-moving');
  areaVideo.style.transform = '';
  document.body.classList.remove('ui-dragging');
  showDockHint(null);
  if (moved) setSide(target);
}
videoGrip.addEventListener('pointerup', endMove);
videoGrip.addEventListener('pointercancel', endMove);

// Bàn phím: mũi tên trái/phải trên nút ⋮⋮ cũng đổi bên.
videoGrip.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    e.stopPropagation();
    setSide(e.key === 'ArrowLeft' ? 'left' : 'right');
  }
});

btnSwap.addEventListener('click', () => setSide(layout.side === 'left' ? 'right' : 'left'));

window.addEventListener('resize', applyLayout);
applyLayout();
