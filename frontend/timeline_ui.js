export function renderKfTimeline(state) {
  const {
    kfCanvas: cv,
    capturedFrames = [],
    fps = 12,
    lastAuditFlags = [],
    manualQaFlags = [],
    userMarkedKeys = [],
    timelinePlayheadSec,
    kfCurrentIdx = 0,
  } = state || {};
  if (!cv) return;
  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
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

  if (!capturedFrames.length) {
    ctx.fillStyle = '#d2d0ca';
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Thước này là giây. Mỗi vạch nhỏ sau khi quét là 1 mẫu, không phải 1 khung/giây.', w / 2, Math.round(h * 0.48));
    ctx.fillStyle = '#9a9892';
    ctx.font = '11px sans-serif';
    ctx.fillText(`Mặc định ${fps} mẫu mỗi giây. Anime mượt khi phát 24 khung/giây.`, w / 2, Math.round(h * 0.48) + 18);
    return;
  }

  const t0 = Number(capturedFrames[0].t) || 0;
  const t1 = Number(capturedFrames[capturedFrames.length - 1].t) || t0;
  const span = Math.max(1 / Math.max(1, fps), t1 - t0);
  const padX = 18;
  const usableW = Math.max(1, w - padX * 2);
  const tToX = (t) => padX + ((t - t0) / span) * usableW;
  const idxToX = (i) => tToX(Number(capturedFrames[i]?.t) || t0);
  const tick = span > 12 ? 1 : span > 4 ? 0.5 : 0.25;
  ctx.font = '10px monospace';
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

  const SHOT_SHORT = { EXTREME_CLOSEUP: 'ECU', CLOSEUP: 'CU', MEDIUM: 'MED', FULL: 'FULL', WIDE: 'WIDE' };
  const SHOT_COLORS = ['#2e4a62', '#3d4f3a', '#59422c', '#4a3659', '#2f524f'];
  let shotStart = 0;
  for (let i = 0; i <= capturedFrames.length; i++) {
    const endOfRun = i === capturedFrames.length || capturedFrames[i]?.shotId !== capturedFrames[shotStart]?.shotId;
    if (endOfRun && i > shotStart) {
      const sid = Number(capturedFrames[shotStart]?.shotId) || 0;
      const stype = SHOT_SHORT[capturedFrames[shotStart]?.shotType] || 'FULL';
      const x0 = idxToX(shotStart);
      const x1 = i < capturedFrames.length ? idxToX(i) : w - padX;
      ctx.fillStyle = SHOT_COLORS[Math.abs(sid) % SHOT_COLORS.length];
      ctx.fillRect(x0, 23, Math.max(2, x1 - x0), 12);
      if (x1 - x0 >= 22) {
        ctx.fillStyle = '#e5e3dc';
        ctx.font = 'bold 9px monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`S${sid}:${stype}`, x0 + 3, 32);
      }
      shotStart = i;
    }
  }

  const trackY = Math.round(28 + (h - 28) * 0.55);
  ctx.fillStyle = '#6d6b66';
  for (let i = 0; i < capturedFrames.length; i++) {
    const fr = capturedFrames[i];
    const x = idxToX(i);
    ctx.fillRect(x, trackY - 8, 1, 16);
    if (fr?.cut) {
      ctx.fillStyle = '#dc2626';
      ctx.fillRect(x - 1, 22, 2, h - 22);
      ctx.fillStyle = '#6d6b66';
    }
    const hasDecaying = fr?.groupConfidence && Object.values(fr.groupConfidence).some((g) => g?.state === 'decaying');
    const hasIdAmbig = Boolean(
      fr?.idAmbiguous ||
      fr?.ambiguous ||
      (Array.isArray(fr?.solvedMeta) && fr.solvedMeta.some((m) => m?.idAmbiguous))
    );
    if (hasIdAmbig || hasDecaying) {
      ctx.beginPath();
      ctx.arc(x, trackY - 12, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = hasIdAmbig ? '#f97316' : '#ef4444';
      ctx.fill();
      ctx.fillStyle = '#6d6b66';
    }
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
    const fi = Number.isInteger(fl.frameIdx) && fl.frameIdx >= 0 && fl.frameIdx < capturedFrames.length
      ? fl.frameIdx
      : capturedFrames.findIndex((fr) => Math.abs(fr.t - fl.t) < 0.05);
    if (fi >= 0) drawDiamond(idxToX(fi), trackY, 4.5, '#e05252', '#181817');
  }
  for (const mf of manualQaFlags) {
    const fi = Number.isInteger(mf.frameIdx) && mf.frameIdx >= 0 && mf.frameIdx < capturedFrames.length
      ? mf.frameIdx
      : capturedFrames.findIndex((fr) => Math.abs(fr.t - mf.t) < 0.05);
    if (fi >= 0) drawDiamond(idxToX(fi), trackY - 7, 5.6, '#ff5c8a', '#ffffff');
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
  ctx.font = 'bold 10px monospace';
  ctx.fillText(label, Math.max(2, Math.min(w - bw - 2, px - bw / 2)) + bw / 2, 13.5);
}

export function computeScrubTimeFromClientX(clientX, state) {
  const { kfCanvas: cv, capturedFrames = [] } = state || {};
  if (!cv || capturedFrames.length === 0) return null;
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
  return { frameIdx: best, targetTime: target };
}
