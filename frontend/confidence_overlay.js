const GROUP_TO_JOINTS = {
  head: ['neck', 'head'],
  torso: ['lowerTorso', 'midTorso', 'upperTorso'],
  leftArm: ['leftClavicle', 'leftUpperArm', 'leftLowerArm', 'leftHand'],
  rightArm: ['rightClavicle', 'rightUpperArm', 'rightLowerArm', 'rightHand'],
  leftLeg: ['leftUpperLeg', 'leftLowerLeg', 'leftFoot'],
  rightLeg: ['rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
};

const STATE_COLORS = {
  observed: 0x22c55e,
  held: 0xfacc15,
  decaying: 0x94a3b8,
  rest: 0x94a3b8,
  low: 0x94a3b8,
};

function applyTintToNode(node, hexColor, enabled) {
  if (!node) return;
  const mats = [];
  if (node.material) {
    if (Array.isArray(node.material)) mats.push(...node.material);
    else mats.push(node.material);
  }
  if (typeof node.traverse === 'function') {
    node.traverse((child) => {
      if (child !== node && child.material) {
        if (Array.isArray(child.material)) mats.push(...child.material);
        else mats.push(child.material);
      }
    });
  }
  for (const mat of mats) {
    if (!mat || !mat.color) continue;
    if (!mat.userData) mat.userData = {};
    if (mat.userData.__origColorHex === undefined) {
      mat.userData.__origColorHex = mat.color.getHex();
      mat.userData.__origEmissiveHex = mat.emissive ? mat.emissive.getHex() : null;
      mat.userData.__origEmissiveIntensity = Number.isFinite(mat.emissiveIntensity) ? mat.emissiveIntensity : 1;
    }
    if (enabled) {
      mat.color.setHex(hexColor);
      if (mat.emissive) {
        mat.emissive.setHex(hexColor);
        mat.emissiveIntensity = 0.35;
      }
    } else {
      mat.color.setHex(mat.userData.__origColorHex);
      if (mat.emissive && mat.userData.__origEmissiveHex !== null) {
        mat.emissive.setHex(mat.userData.__origEmissiveHex);
        mat.emissiveIntensity = mat.userData.__origEmissiveIntensity;
      }
    }
  }
}

export function updateRigConfidenceColors(actorRig, groupConfidence, enabled) {
  if (!actorRig) return;
  for (const [groupName, joints] of Object.entries(GROUP_TO_JOINTS)) {
    const st = groupConfidence?.[groupName]?.state || 'rest';
    const hex = STATE_COLORS[st] ?? 0x94a3b8;
    for (const jk of joints) {
      const node = actorRig[jk];
      if (node) applyTintToNode(node, hex, Boolean(enabled));
    }
  }
}

export function syncActorsConfidenceOverlay(actors, enabled) {
  for (const a of (actors || [])) {
    updateRigConfidenceColors(a?.rig, a?.groupConfidence, Boolean(enabled));
  }
}

export function toggleLimbOverrideInShot(capturedFrames, curIdx, selectedJointName = '') {
  const cur = capturedFrames?.[curIdx];
  if (!cur) return null;
  const limbKey = String(selectedJointName || '').toLowerCase().includes('right') ? 'rightArm' : 'leftArm';
  const sid = cur.shotId ?? 0;
  const nextSide = (cur.limbOverrides?.[limbKey] === 'back') ? 'front' : 'back';
  const indices = [];
  for (let i = curIdx; i < capturedFrames.length; i++) {
    if (i > curIdx && (capturedFrames[i].cut || (capturedFrames[i].shotId ?? 0) !== sid)) break;
    capturedFrames[i].limbOverrides = { ...(capturedFrames[i].limbOverrides || {}), [limbKey]: nextSide };
    indices.push(i);
  }
  return { limbKey, nextSide, shotId: sid, indices };
}

/**
 * Manual human tool: swap two actor IDs (`slotA` <-> `slotB`) starting from `curIdx`
 * through the end of the current shot (`shotId` / until next `cut`), updating both
 * `capturedFrames` and `rtmPlaybackSeq` (plus 2D `solvedMeta` overlay slots).
 */
export function swapActorIdsInShot(capturedFrames, rtmPlaybackSeq = [], curIdx = 0, slotA = 0, slotB = 1) {
  const cur = capturedFrames?.[curIdx];
  if (!cur || slotA === slotB) return null;
  const sid = cur.shotId ?? 0;
  let swappedFrames = 0;

  const swapInFrame = (fr) => {
    if (!fr || !Array.isArray(fr.actors)) return false;
    const aA = fr.actors.find((a) => a.id === slotA);
    const aB = fr.actors.find((a) => a.id === slotB);
    if (!aA && !aB) return false;
    if (aA) aA.id = slotB;
    if (aB) aB.id = slotA;
    fr.actors.sort((x, y) => x.id - y.id);
    if (fr.actors[0]?.pose) fr.pose = JSON.parse(JSON.stringify(fr.actors[0].pose));
    if (Array.isArray(fr.solvedMeta)) {
      for (const m of fr.solvedMeta) {
        if (m.slot === slotA) m.slot = slotB;
        else if (m.slot === slotB) m.slot = slotA;
      }
    }
    return true;
  };

  for (let i = curIdx; i < capturedFrames.length; i++) {
    if (i > curIdx && (capturedFrames[i].cut || (capturedFrames[i].shotId ?? 0) !== sid)) break;
    if (swapInFrame(capturedFrames[i])) swappedFrames++;
    if (rtmPlaybackSeq?.[i] && rtmPlaybackSeq[i].actors !== capturedFrames[i].actors) {
      swapInFrame(rtmPlaybackSeq[i]);
    }
  }
  return { slotA, slotB, shotId: sid, swappedFrames };
}
