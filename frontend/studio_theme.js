export function configureRenderer(renderer, el, devicePixelRatio = 1) {
  function describeRenderGpu(gl) {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const raw = String(gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');

    let name = raw;
    const angle = raw.match(/^ANGLE \((.*)\)$/);
    if (angle) {
      const parts = angle[1].split(', ');
      name = parts.length >= 2 ? parts[1] : parts[0];
    }
    name = name.replace(/\s*\(0x[0-9a-f]+\).*$/i, '').replace(/\s+(Direct3D|OpenGL|Vulkan|Metal).*$/i, '').trim() || 'không rõ';
    const software = /swiftshader|llvmpipe|basic render|software/i.test(raw);
    const intelIntegrated = /intel/i.test(raw) && !/\barc\b/i.test(raw);
    const amdIntegrated = /radeon\(tm\) graphics|radeon graphics|vega \d+ graphics/i.test(raw);
    return { raw, name, software, integrated: !software && (intelIntegrated || amdIntegrated) };
  }
  const renderGpu = (() => {
    try { return describeRenderGpu(renderer.getContext()); } catch { return null; }
  })();
  if (renderGpu) {
    const pixelRatio = renderGpu.software
      ? 1
      : renderGpu.integrated
        ? Math.min(devicePixelRatio, 1.25)
        : Math.min(devicePixelRatio, 1.5);
    renderer.setPixelRatio(pixelRatio);
    renderer.shadowMap.enabled = !renderGpu.software;
  }
  if (renderGpu && el.gpuBadge) {
    const fixHint = 'Vào Windows Settings → System → Display → Graphics, thêm Chrome/Edge, chọn High performance, rồi tắt hẳn và mở lại trình duyệt.';
    el.gpuBadge.textContent = `GPU 3D: ${renderGpu.name}`;
    el.gpuBadge.title = `Card đang vẽ khung 3D: ${renderGpu.raw}`;
    if (renderGpu.software) {
      el.gpuBadge.textContent += ' · phần mềm';
      el.gpuBadge.classList.add('warn');
      el.gpuBadge.title += '\nTrình duyệt đang vẽ 3D bằng CPU (rất chậm). Bật "Use graphics acceleration" trong cài đặt trình duyệt.';
    } else if (renderGpu.integrated) {
      el.gpuBadge.textContent += ' · tích hợp';
      el.gpuBadge.classList.add('warn');
      el.gpuBadge.title += `\nKhung 3D đang chạy card tích hợp nên chậm. ${fixHint}\n(Quét AI chạy trên server, không bị ảnh hưởng.)`;
    } else {
      el.gpuBadge.classList.add('active');
    }
    console.info('[GPU] Khung 3D dang ve bang:', renderGpu.raw);
  }

    return renderGpu;
}

export function initializeStudioTheme({ THREE, el, scene, floor, grid, getLoadedSceneSet }) {
  let isDarkTheme = true;
  function applyStudioTheme(dark) {
    isDarkTheme = Boolean(dark);
    document.body.classList.toggle('dark', isDarkTheme);
    if (el.btnThemeToggle) {
      el.btnThemeToggle.textContent = isDarkTheme ? 'Tối' : 'Sáng';
    }
    if (!getLoadedSceneSet()) {

      scene.background = new THREE.Color(isDarkTheme ? 0x393939 : 0xD8D8D8);
      floor.material.color = new THREE.Color(isDarkTheme ? 0x333333 : 0xCFCFCF);
    }
    scene.remove(grid);
    grid = new THREE.GridHelper(
      20,
      20,
      isDarkTheme ? 0x5A5A5A : 0xA8A8A8,
      isDarkTheme ? 0x464646 : 0xBEBEBE
    );
    grid.position.y = 0.004;
    scene.add(grid);
    try { localStorage.setItem('mocap_theme', isDarkTheme ? 'dark' : 'light'); } catch {}
  }

  const savedTheme = (() => { try { return localStorage.getItem('mocap_theme'); } catch { return null; } })();
  applyStudioTheme(savedTheme !== 'light');
  if (el.btnThemeToggle) {
    el.btnThemeToggle.addEventListener('click', () => applyStudioTheme(!isDarkTheme));
  }


    return { applyStudioTheme, get isDarkTheme() { return isDarkTheme; } };
}
