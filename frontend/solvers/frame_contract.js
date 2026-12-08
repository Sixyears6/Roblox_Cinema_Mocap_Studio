/**
 * Unified Frame & Actor Contract (Phase 1)
 * Guarantees stable actor_id validation, phantom-actor rejection,
 * crossing-ambiguity flagging, and consistent metadata from backend to solver/UI.
 */

const safeNum = (v, fb = 0) => (Number.isFinite(v) ? v : fb);

export function isValidActorDetection(det) {
  if (!det || typeof det !== 'object') return false;
  // SMPL or explicit actor_id-only unit-test stubs (without empty wlm array) remain valid
  if (det.source === 'smpl' || det.joint_rotations) return true;
  if (Array.isArray(det.wlm)) {
    if (det.wlm.length === 0) return false;
    const hasVisible = det.wlm.some((p) => p && (safeNum(p.visibility, 0) > 0.05 || safeNum(p.confidence, 0) > 0.05));
    if (!hasVisible) return false;
  }
  return true;
}

function bboxIoU(a, b) {
  if (!Array.isArray(a) || a.length < 4 || !Array.isArray(b) || b.length < 4) return 0;
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
  const areaB = Math.max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function detCenterX(d) {
  if (Array.isArray(d?.bbox) && d.bbox.length >= 4) {
    return 0.5 * (safeNum(d.bbox[0]) + safeNum(d.bbox[2]));
  }
  if (Array.isArray(d?.lm2d) && d.lm2d.length > 24) {
    return 0.5 * (safeNum(d.lm2d[23]?.x, 0.5) + safeNum(d.lm2d[24]?.x, 0.5));
  }
  return null;
}

/**
 * Flags overlapping / crossing actors as `idAmbiguous = true` instead of silently swapping IDs.
 */
export function detectCrossingAmbiguity(slotOf, actorTracks, isCut = false) {
  const activeSlots = [];
  for (let s = 0; s < slotOf.length; s++) {
    const d = slotOf[s];
    if (d) {
      d.idAmbiguous = false;
      activeSlots.push({ slot: s, det: d });
    }
    if (Array.isArray(actorTracks) && actorTracks[s]) {
      actorTracks[s].idAmbiguous = false;
    }
  }
  if (isCut || activeSlots.length < 2) return slotOf;

  for (let i = 0; i < activeSlots.length; i++) {
    for (let j = i + 1; j < activeSlots.length; j++) {
      const a = activeSlots[i];
      const b = activeSlots[j];
      const iou = bboxIoU(a.det.bbox, b.det.bbox);
      const cxA = detCenterX(a.det);
      const cxB = detCenterX(b.det);
      const closeNormX = (cxA !== null && cxB !== null && cxA <= 1.5 && cxB <= 1.5)
        ? Math.abs(cxA - cxB) < 0.08
        : false;
      if (iou >= 0.35 || closeNormX) {
        a.det.idAmbiguous = true;
        b.det.idAmbiguous = true;
        if (Array.isArray(actorTracks)) {
          if (actorTracks[a.slot]) actorTracks[a.slot].idAmbiguous = true;
          if (actorTracks[b.slot]) actorTracks[b.slot].idAmbiguous = true;
        }
      }
    }
  }
  return slotOf;
}

export function normalizeActorFrameContract(rawFrame, slot, actor, det, opts = {}) {
  const actorId = Number.isInteger(det?.actor_id)
    ? det.actor_id
    : (Number.isInteger(actor?.id) ? actor.id : slot);
  return {
    t: safeNum(opts.tOverride ?? rawFrame?.t ?? rawFrame?.timestamp, 0),
    cut: Boolean(opts.isCut || rawFrame?.cut),
    shotId: Number.isInteger(rawFrame?.shotId) ? rawFrame.shotId : 0,
    shotType: typeof rawFrame?.shotType === 'string' ? rawFrame.shotType : (opts.shotType || 'FULL'),
    actor_id: actorId,
    slot,
    bbox: Array.isArray(det?.bbox) && det.bbox.length >= 4 ? det.bbox.slice(0, 4) : null,
    detConfidence: safeNum(det?.confidence ?? det?.detConfidence, 1.0),
    source: actor?.poseSource || det?.source || 'keypoints3d',
    groupConfidence: actor?.groupConfidence || null,
    limbSideState: actor?.limbSideState ? { ...actor.limbSideState } : {},
    limbAmbiguous: actor?.limbAmbiguous ? { ...actor.limbAmbiguous } : {},
    limbOverrides: rawFrame?.limbOverrides || opts.limbOverrides || null,
    rootConfidence: safeNum(actor?.shotRoot?.zConf, 0),
    idAmbiguous: Boolean(det?.idAmbiguous),
  };
}
