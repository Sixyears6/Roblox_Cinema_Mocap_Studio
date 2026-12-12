export function initSceneSet({ THREE, RoundedBoxGeometry, scene, sceneSetGroup, floor, keyLight, el, setLoadedSceneSet }) {
  function renderSceneSet(setData) {
    while (sceneSetGroup.children.length) {
      sceneSetGroup.remove(sceneSetGroup.children[0]);
    }
    setLoadedSceneSet(setData || null);
    if (!setData) return;

    if (setData.world) {
      if (setData.world.skyColor) scene.background = new THREE.Color(setData.world.skyColor);
      if (setData.world.floorColor) floor.material.color = new THREE.Color(setData.world.floorColor);
      if (setData.world.keyLightColor) keyLight.color = new THREE.Color(setData.world.keyLightColor);
      if (setData.world.fogColor && setData.world.fogDensity) {
        scene.fog = new THREE.FogExp2(setData.world.fogColor, setData.world.fogDensity);
      } else {
        scene.fog = null;
      }
    }

    for (const prop of setData.props || []) {
      const pos = prop.pos || [0, 0.5, -2];
      const sz = prop.size || [1, 1, 1];
      if (prop.type === 'point_light') {
        const pl = new THREE.PointLight(prop.color || '#FFF3D6', prop.energy || 2.5, prop.distance || 10);
        pl.position.set(pos[0], pos[1], pos[2]);
        sceneSetGroup.add(pl);
        continue;
      }
      let geo;
      if (prop.type === 'cylinder') geo = new THREE.CylinderGeometry(sz[0] * 0.5, sz[0] * 0.5, sz[1], 24);
      else if (prop.type === 'sphere') geo = new THREE.SphereGeometry(sz[0] * 0.5, 20, 20);
      else geo = new RoundedBoxGeometry(sz[0], sz[1], sz[2], 3, Math.min(0.06, Math.min(...sz) * 0.12));

      const mat = new THREE.MeshStandardMaterial({
        color: prop.color || '#D6D1C4',
        roughness: prop.roughness ?? 0.65,
        metalness: prop.metalness ?? 0.05,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(pos[0], pos[1], pos[2]);
      if (prop.rotY) mesh.rotation.y = (prop.rotY * Math.PI) / 180;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      sceneSetGroup.add(mesh);
    }
  }

  async function loadSceneSetFromServer(notify = false) {
    try {
      const res = await fetch('/api/scene_set');
      const out = await res.json();
      if (out.ok && out.scene_set) {
        renderSceneSet(out.scene_set);
        if (notify) {
          el.logLine.textContent = `Đã nạp Bối Cảnh 3D "${out.scene_set.name || 'AI Scene'}" (${(out.scene_set.props || []).length} vật thể 3D)!`;
        }
      } else if (notify) {
        el.logLine.textContent = 'Chưa có scene_set.json. Hãy quét video rồi nhắn AI "dựng bối cảnh 3D từ log"!';
      }
    } catch (err) {
      console.warn('Scene set load err:', err);
    }
  }
  loadSceneSetFromServer(false);
  el.btnReloadSceneSet.addEventListener('click', () => loadSceneSetFromServer(true));




}
