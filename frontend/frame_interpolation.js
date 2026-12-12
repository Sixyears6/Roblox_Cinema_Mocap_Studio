const lerp = (a, b, t) => a + (b - a) * t;

export function findFrameAtOrBefore(frames, tSec) {
  let low = 0;
  let high = frames.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (Number(frames[mid]?.t ?? 0) <= tSec) low = mid + 1;
    else high = mid;
  }
  return Math.max(0, low - 1);
}

export function blendFingerPoses(pose0, pose1, amount) {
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

