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
