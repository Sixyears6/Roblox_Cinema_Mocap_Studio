import * as THREE from '../vendor/three/build/three.module.js';

export function createDiagnostics({
  el, renderer, camera, scene, actorColors, bonePairs, maxSlots, smoothedCam,
  engineRunLabel, getActors, getCurrentMediaKind, getCurrentMediaFile,
  getCurrentVideoName, getLastEngineRun, getCapturedFrames, getMaxDetectedActors,
  getLastRawResult, getDiagSnapshots, getDiagSampleFrames, getDiagAnomalies,
}) {
  function loadImgPromise(src) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = src;
    });
  }

  const snapshotSideCam = new THREE.PerspectiveCamera(36, 16 / 9, 0.1, 100);
  async function captureSideBySideSnapshot(tSec, previewUrl = null, solvedMeta = null, includeSideView = false) {
    const c = document.createElement('canvas');
    c.width = includeSideView ? 1440 : 960;
    c.height = includeSideView ? 540 : 270;
    const g = c.getContext('2d');
    g.fillStyle = '#181816';
    g.fillRect(0, 0, c.width, c.height);
    try {
      let mediaEl = null;
      let mw = 480, mh = 270;
      if (previewUrl) {
        mediaEl = await loadImgPromise(previewUrl);
        if (mediaEl) { mw = mediaEl.naturalWidth || 480; mh = mediaEl.naturalHeight || 270; }
      } else if (getCurrentMediaKind() === 'video' && getCurrentMediaFile() && el.refVideo.readyState >= 2) {
        if (Math.abs(el.refVideo.currentTime - tSec) > 0.03 && Number.isFinite(el.refVideo.duration)) {
          await new Promise((resolve) => {
            let done = false;
            const finish = () => { if (!done) { done = true; el.refVideo.removeEventListener('seeked', finish); resolve(); } };
            el.refVideo.addEventListener('seeked', finish, { once: true });
            el.refVideo.currentTime = Math.min(el.refVideo.duration, Math.max(0, tSec));
            setTimeout(finish, 180);
          });
        }
        mediaEl = el.refVideo;
        mw = el.refVideo.videoWidth || 480; mh = el.refVideo.videoHeight || 270;
      } else if (el.refImage.naturalWidth > 0) {
        mediaEl = el.refImage;
        mw = el.refImage.naturalWidth; mh = el.refImage.naturalHeight;
      }
      if (mediaEl) {
        const sc = Math.min(480 / mw, 270 / mh);
        const dw = mw * sc, dh = mh * sc;
        const dx = (480 - dw) * 0.5, dy = (270 - dh) * 0.5;
        g.drawImage(mediaEl, dx, dy, dw, dh);
        if (solvedMeta) {
          for (const m of solvedMeta) {
            if (!m.lm2d) continue;
            const col = actorColors[m.slot % actorColors.length];
            g.strokeStyle = col; g.lineWidth = 1.6;
            for (const [a, b] of bonePairs) {
              const pa = m.lm2d[a], pb = m.lm2d[b];
              if ((pa.visibility ?? 0) > 0.34 && (pb.visibility ?? 0) > 0.34) {
                g.beginPath(); g.moveTo(dx + pa.x * dw, dy + pa.y * dh); g.lineTo(dx + pb.x * dw, dy + pb.y * dh); g.stroke();
              }
            }
          }
        } else {
          g.drawImage(el.overlayCanvas, 0, 0, 480, 270);
        }
      }
      scene.updateMatrixWorld(true);
      renderer.render(scene, camera);
      g.drawImage(renderer.domElement, 480, 0, 480, 270);
      if (includeSideView) {
        let cx = 0, cy = 0, cz = 0, cnt = 0;
        const xs = [], zs = [];
        for (let s = 0; s < maxSlots; s++) {
          if (!getActors()[s].active) continue;
          const p = getActors()[s].rig.root.position;
          cx += p.x; cy += p.y; cz += p.z; cnt++;
          xs.push(p.x); zs.push(p.z);
        }
        if (cnt > 0) { cx /= cnt; cy /= cnt; cz /= cnt; }
        const spanX = xs.length > 1 ? (Math.max(...xs) - Math.min(...xs)) : 0;
        const spanZ = zs.length > 1 ? (Math.max(...zs) - Math.min(...zs)) : 0;
        const spanMax = Math.max(spanX, spanZ);
        const distSide = Math.max(4.8, 4.2 + spanZ * 1.9);
        const distTop = Math.max(5.2, 4.4 + spanMax * 1.6);
        const distLow = Math.max(4.4, 3.8 + spanX * 1.5);
        const renderView = (pos, look, dx, dy, label) => {
          snapshotSideCam.position.set(pos[0], pos[1], pos[2]);
          snapshotSideCam.lookAt(look[0], look[1], look[2]);
          snapshotSideCam.updateProjectionMatrix();
          renderer.render(scene, snapshotSideCam);
          g.drawImage(renderer.domElement, dx, dy, 480, 270);
          g.fillStyle = 'rgba(24,24,22,0.84)';
          g.fillRect(dx + 8, dy + 8, Math.max(128, label.length * 7.8 + 14), 22);
          g.fillStyle = '#FDFCF9';
          g.font = '12px monospace';
          g.fillText(label, dx + 14, dy + 23);
        };

        renderView([cx + distSide, cy + 1.35, cz], [cx, cy + 1.05, cz], 960, 0, '3D Ben phai (+X)');

        renderView([cx - distSide, cy + 1.35, cz], [cx, cy + 1.05, cz], 0, 270, '3D Ben trai (-X)');
        renderView([cx, cy + distTop, cz + 0.12], [cx, cy + 1.0, cz], 480, 270, '3D Tu tren (+Y)');
        renderView([cx, cy + 0.22, cz + distLow], [cx, cy + 1.35, cz], 960, 270, '3D Goc thap (duoi)');
        renderer.render(scene, camera);
        g.fillStyle = 'rgba(24,24,22,0.84)';
        g.fillRect(488, 8, 128, 22);
        g.fillStyle = '#FDFCF9';
        g.font = '12px monospace';
        g.fillText('3D Chinh dien', 494, 23);
      }
      g.fillStyle = 'rgba(24,24,22,0.82)';
      g.fillRect(8, 8, 360, 24);
      g.fillStyle = '#FDFCF9';
      g.font = '12px monospace';
      g.fillText(`t=${tSec.toFixed(2)}s | ${el.selEngine.value.toUpperCase()} | ${smoothedCam.shotType}`, 14, 24);
    } catch {}
    return { t: Number(tSec.toFixed(2)), image_b64: c.toDataURL('image/png') };
  }

  async function uploadDiagnosticLog(manual = false) {
    if (manual && getDiagSnapshots().length === 0 && getLastRawResult()) {
      getDiagSnapshots().push(await captureSideBySideSnapshot(el.refVideo.currentTime || 0));
      getDiagSampleFrames().push(getLastRawResult());
    }
    try {
      const res = await fetch('/api/save_diagnostic_log', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scene: getCurrentVideoName(),
          engine: engineRunLabel(getLastEngineRun() || { engine: el.selEngine.value }),
          video_size: [el.refVideo.videoWidth || el.refImage.naturalWidth || 0, el.refVideo.videoHeight || el.refImage.naturalHeight || 0],
          total_frames: getCapturedFrames().length,
          max_actors: getMaxDetectedActors(),
          settings: {
            smooth: parseFloat(el.smoothRange.value),
            scanFps: parseInt(el.selScanFps.value, 10) || 20,
            trimStart: parseFloat(el.trimStart.value) || 0,
            trimEnd: parseFloat(el.trimEnd.value) || 0,
            autoCam: el.chkAutoCam.checked,
            autoMood: el.chkAutoMood.checked,
            snappy: el.chkSnappy.checked,
            shorts: el.chkShorts.checked,
          },
          anomalies: getDiagAnomalies().slice(0, 30),
          sample_frames: getDiagSampleFrames().slice(0, 20),
          snapshots: getDiagSnapshots().slice(0, 5),
        }),
      });
      const out = await res.json();
      if (out.ok) {
        el.logLine.textContent = `Đã lưu Log (${out.snapshots} ảnh so sánh + JSON) vào workspace_data/! Nhắn AI "đọc log sửa chuẩn & dựng bối cảnh 3D".`;
      }
    } catch {}
  }

    return { captureSideBySideSnapshot, uploadDiagnosticLog };
}
