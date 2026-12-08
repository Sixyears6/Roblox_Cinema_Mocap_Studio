export const SHOT_TYPES = ['EXTREME_CLOSEUP', 'CLOSEUP', 'MEDIUM', 'FULL', 'WIDE'];

const HEAD_IDXS = [0, 1, 2, 3, 4, 5, 6];
const SHOULDER_IDXS = [11, 12];
const HIP_IDXS = [23, 24];
const KNEE_IDXS = [25, 26];
const ANKLE_IDXS = [27, 28];

function getVis(lm) {
  if (!lm) return 0;
  return Number.isFinite(lm.visibility) ? lm.visibility : (Number.isFinite(lm.vis) ? lm.vis : 1.0);
}

function anyVisible(lm2d, idxs, visThreshold) {
  for (const idx of idxs) {
    const lm = lm2d[idx];
    if (lm && Number.isFinite(lm.x) && Number.isFinite(lm.y) && getVis(lm) >= visThreshold) {
      return true;
    }
  }
  return false;
}

function computeBBoxStats(lm2d, visThreshold = 0.35) {
  if (!Array.isArray(lm2d) || lm2d.length === 0) {
    return { valid: false, cx: 0.5, cy: 0.5, hRatio: 0 };
  }
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let count = 0;
  for (let i = 0; i < lm2d.length; i++) {
    const lm = lm2d[i];
    if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
    if (getVis(lm) < visThreshold) continue;
    if (lm.x < minX) minX = lm.x;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.y > maxY) maxY = lm.y;
    count++;
  }
  if (count === 0) return { valid: false, cx: 0.5, cy: 0.5, hRatio: 0 };
  return {
    valid: true,
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    hRatio: Math.max(0, maxY - minY),
  };
}

export function classifyFrameFraming(lm2d, visThreshold = 0.35) {
  if (!Array.isArray(lm2d) || lm2d.length === 0) return 'MEDIUM';

  const headVis = anyVisible(lm2d, HEAD_IDXS, visThreshold);
  const shoulderVis = anyVisible(lm2d, SHOULDER_IDXS, visThreshold);
  const hipVis = anyVisible(lm2d, HIP_IDXS, visThreshold);
  const kneeVis = anyVisible(lm2d, KNEE_IDXS, visThreshold);
  const ankleVis = anyVisible(lm2d, ANKLE_IDXS, visThreshold);
  const { hRatio } = computeBBoxStats(lm2d, visThreshold);

  if (headVis && !shoulderVis && !hipVis) return 'EXTREME_CLOSEUP';
  if (headVis && shoulderVis && !hipVis) return 'CLOSEUP';
  if (shoulderVis && hipVis && !kneeVis && !ankleVis) return 'MEDIUM';
  if (shoulderVis && hipVis && ankleVis) {
    return hRatio >= 0.42 ? 'FULL' : 'WIDE';
  }
  if (shoulderVis && hipVis) return 'MEDIUM';
  if (shoulderVis) return 'CLOSEUP';
  return 'MEDIUM';
}

function majorityVote(arr) {
  const counts = new Map();
  let best = arr[0];
  let bestCount = 0;
  for (const item of arr) {
    const c = (counts.get(item) || 0) + 1;
    counts.set(item, c);
    if (c > bestCount) {
      bestCount = c;
      best = item;
    }
  }
  return best;
}

function extractFrameLm2d(fr) {
  if (!fr) return null;
  if (Array.isArray(fr.lm2d)) return fr.lm2d;
  if (Array.isArray(fr.landmarks2d) && Array.isArray(fr.landmarks2d[0])) return fr.landmarks2d[0];
  if (Array.isArray(fr.people) && Array.isArray(fr.people[0]?.lm2d)) return fr.people[0].lm2d;
  return null;
}

export function segmentFramesIntoShots(frames, opts = {}) {
  if (!Array.isArray(frames) || frames.length === 0) return [];

  const visThreshold = Number.isFinite(opts.visThreshold) ? opts.visThreshold : 0.35;
  const windowSize = Math.max(1, Number.isInteger(opts.windowSize) ? opts.windowSize : 5);
  const halfWin = Math.floor(windowSize / 2);

  let currentShotId = 0;
  let prevBBox = null;
  const rawTypes = new Array(frames.length);
  const shotGroups = [];
  let curGroup = null;

  for (let i = 0; i < frames.length; i++) {
    const fr = frames[i];
    const lm2d = extractFrameLm2d(fr);
    const bbox = computeBBoxStats(lm2d, visThreshold);

    let isCut = Boolean(fr?.cut);
    if (i > 0 && !isCut && prevBBox?.valid && bbox.valid) {
      const centerJump = Math.hypot(bbox.cx - prevBBox.cx, bbox.cy - prevBBox.cy);
      const hChange = prevBBox.hRatio > 1e-6
        ? Math.abs(bbox.hRatio - prevBBox.hRatio) / prevBBox.hRatio
        : 0;
      const dx = Math.abs(bbox.cx - prevBBox.cx);
      // Do not mark kneeling/crouching or smooth zoom/pan as a hard cut
      if (centerJump > 0.34 || (hChange > 0.55 && dx > 0.12)) {
        isCut = true;
      }
    }

    if (i > 0 && isCut) {
      currentShotId++;
    }

    if (fr) {
      fr.cut = isCut;
      fr.shotId = currentShotId;
    }

    rawTypes[i] = classifyFrameFraming(lm2d, visThreshold);
    prevBBox = bbox.valid ? bbox : prevBBox;

    if (!curGroup || curGroup.shotId !== currentShotId) {
      curGroup = { shotId: currentShotId, startIdx: i, endIdx: i, dominantType: rawTypes[i] };
      shotGroups.push(curGroup);
    } else {
      curGroup.endIdx = i;
    }
  }

  for (const shot of shotGroups) {
    const smoothedTypes = [];
    for (let i = shot.startIdx; i <= shot.endIdx; i++) {
      const lo = Math.max(shot.startIdx, i - halfWin);
      const hi = Math.min(shot.endIdx, i + halfWin);
      const win = rawTypes.slice(lo, hi + 1);
      const stableType = majorityVote(win);
      if (frames[i]) frames[i].shotType = stableType;
      smoothedTypes.push(stableType);
    }
    shot.dominantType = majorityVote(smoothedTypes);
  }

  return shotGroups;
}
