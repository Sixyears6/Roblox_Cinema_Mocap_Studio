function countSkirtWeightedVertices(skinnedMeshes, chains) {
  const skirtBones = new Set(chains.flatMap((chain) => chain.bones));
  let weightedVertices = 0;

  for (const mesh of skinnedMeshes) {
    const skinIndex = mesh.geometry.getAttribute('skinIndex');
    const skinWeight = mesh.geometry.getAttribute('skinWeight');
    if (!skinIndex || !skinWeight) continue;

    const skirtBoneIndices = new Set();
    mesh.skeleton.bones.forEach((bone, index) => {
      if (skirtBones.has(bone)) skirtBoneIndices.add(index);
    });
    if (skirtBoneIndices.size === 0) continue;

    for (let vertex = 0; vertex < skinIndex.count; vertex++) {
      for (let influence = 0; influence < skinIndex.itemSize; influence++) {
        if (
          skirtBoneIndices.has(skinIndex.getComponent(vertex, influence)) &&
          skinWeight.getComponent(vertex, influence) > 1e-4
        ) {
          weightedVertices++;
          break;
        }
      }
    }
  }
  return weightedVertices;
}

export function prepareVrmSkirtRig(rootBoneSet, hipsBone, skinnedMeshes) {
  if (!hipsBone) return null;

  const chains = [];
  const seenRoots = new Set();
  for (const rootBone of rootBoneSet) {
    const boneName = String(rootBone.name || '');
    const normalizedName = boneName.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
    const compact = normalizedName.toLowerCase().replace(/[^a-z0-9]/g, '');
    const match = boneName.match(
      /^J_Sec_([LR])_(Coat)?Skirt(Back|Front|Side)(\d*)$/i
    );
    let side = null;
    let coat = null;
    let direction = null;
    let segmentNumber = '';
    if (match) {
      [, side, coat, direction, segmentNumber] = match;
    } else {
      if (
        !/(?:skirt|dress|cloth|garment|vay)/.test(compact) &&
        !normalizedName.toLowerCase().includes('vay')
      ) continue;
      direction = /back/.test(compact) ? 'Back'
        : /front/.test(compact) ? 'Front'
        : /side/.test(compact) ? 'Side'
        : 'Side';
      if (
        compact.includes('left') ||
        compact.includes('trai') ||
        /(^|[_\-.])l([_\-.]|$)/i.test(normalizedName)
      ) {
        side = 'L';
      } else if (
        compact.includes('right') ||
        compact.includes('phai') ||
        /(^|[_\-.])r([_\-.]|$)/i.test(normalizedName)
      ) {
        side = 'R';
      } else {
        side = 'C';
      }
      coat = /coat/.test(compact) ? 'Coat' : null;
      segmentNumber = String(compact.match(/(\d+)$/)?.[1] || '');
    }
    if (segmentNumber && Number(segmentNumber) > 1) continue;
    if (seenRoots.has(rootBone)) continue;
    seenRoots.add(rootBone);

    const bones = [rootBone];
    let current = rootBone;
    while (bones.length < 3) {
      const child = current.children.find((node) => node.isBone);
      if (!child) break;
      bones.push(child);
      current = child;
    }
    if (bones.length < 2) continue;

    hipsBone.attach(rootBone);
    chains.push({
      direction: direction.toLowerCase(),
      side: side.toUpperCase(),
      layer: coat ? 'coat' : 'main',
      bones,
      preserveNames: !match,
    });
  }

  if (chains.length === 0) return null;
  const weightedVertices = countSkirtWeightedVertices(skinnedMeshes, chains);
  if (weightedVertices === 0) {
    console.warn('[VRM] Skirt bones found without garment skin weights; check the asset weights.');
  }
  console.info(
    `[VRM] Prepared ${chains.length} skirt chains; ${weightedVertices} vertices use skirt weights`
  );
  return { chains, weightedVertices };
}

export function nameVrmSkirtChains(skirtRig) {
  if (!skirtRig) return;

  for (const chain of skirtRig.chains) {
    if (chain.preserveNames) continue;
    const prefix = chain.layer === 'main'
      ? `skirt_${chain.direction}_${chain.side}`
      : `skirt_coat_${chain.direction}_${chain.side}`;
    chain.bones.forEach((bone, index) => {
      bone.name = `${prefix}_${String(index + 1).padStart(2, '0')}`;
    });
  }
}
