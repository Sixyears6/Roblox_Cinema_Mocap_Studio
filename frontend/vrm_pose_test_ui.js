export function initVrmPoseTestUi({
  THREE, el, getActors, getCapturedFrames, getCurrentVideoName,
  getCurrentFrameIndex, getPlayheadSec, camera, controls, renderer, scene,
  syncVrmRetarget, syncActorJointFromQuat, refreshPlaybackAfterPostProcess,
  syncKfEditorFromFrame, auditKeyframes, markSceneDirty, showPpNotice,
  pushPpUndoSnapshot, findNearestFrameIndex, downloadText,
}) {
  const VRM_POSE_TEST_KEY = 'mocap_vrm_pose_test_v1';

  function clampPoseNumber(input, fallback, min, max) {
    const n = Number(input?.value);
    return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
  }

  function applyVrmPoseLimitOverrides() {
    const headLimit = clampPoseNumber(el.vrmLimitHead, 35, 5, 55);
    const armLimit = clampPoseNumber(el.vrmLimitArm, 100, 5, 110);
    const kneeLimit = clampPoseNumber(el.vrmLimitKnee, 140, 5, 140);
    const halfHead = axis => Object.freeze([-axis, axis]);
    const overrides = {
      neck: { x: halfHead(headLimit), y: halfHead(55), z: halfHead(headLimit) },
      head: { x: halfHead(headLimit), y: halfHead(headLimit), z: halfHead(headLimit) },
    };
    for (const bone of ['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand']) {
      overrides[bone] = {
        x: halfHead(bone.includes('LowerArm') ? armLimit : armLimit),
        y: halfHead(45),
        z: halfHead(armLimit),
      };
    }
    for (const bone of ['leftLowerLeg', 'rightLowerLeg']) {
      overrides[bone] = { x: halfHead(kneeLimit), y: halfHead(20), z: halfHead(20) };
    }
    for (const actor of getActors()) actor.vrmPoseLimitOverrides = overrides;
    markSceneDirty();
  }

  for (const input of [el.vrmLimitHead, el.vrmLimitArm, el.vrmLimitKnee]) {
    input?.addEventListener('change', applyVrmPoseLimitOverrides);
  }
  applyVrmPoseLimitOverrides();

  function quatFromEuler(xDeg, yDeg = 0, zDeg = 0) {
    return new THREE.Quaternion().setFromEuler(
      new THREE.Euler(
        THREE.MathUtils.degToRad(xDeg),
        THREE.MathUtils.degToRad(yDeg),
        THREE.MathUtils.degToRad(zDeg),
        'XYZ'
      )
    ).normalize();
  }

  function applyVrmPosePreset(presetName) {
    if (getCapturedFrames().length === 0) {
      showPpNotice('warn', 'Bộ pose VRM: chưa có khung mocap.\nHãy quét hoặc nhập mocap trước.');
      return false;
    }
    pushPpUndoSnapshot();
    const idx = getCurrentFrameIndex() >= 0 ? getCurrentFrameIndex() : findNearestFrameIndex(getCapturedFrames(), getPlayheadSec());
    const frame = getCapturedFrames()[Math.max(0, Math.min(getCapturedFrames().length - 1, idx))];
    const actorId = Number(el.ppActorSel?.value || 0);
    const liveActor = getActors()[actorId];
    const frameActor = (frame?.actors || []).find((a) => a.id === actorId);
    if (!liveActor || !frameActor) {
      showPpNotice('warn', 'Bộ pose VRM: không tìm thấy nhân vật đã chọn.');
      return false;
    }

    const jointRotations = {
      lowerTorso: quatFromEuler(0),
      midTorso: quatFromEuler(0),
      upperTorso: quatFromEuler(0),
      neck: quatFromEuler(-12),
      head: quatFromEuler(-3),
      leftUpperArm: quatFromEuler(-8, 0, 8),
      leftLowerArm: quatFromEuler(-12, 0, 0),
      rightUpperArm: quatFromEuler(-8, 0, -8),
      rightLowerArm: quatFromEuler(-12, 0, 0),
      leftUpperLeg: quatFromEuler(0),
      leftLowerLeg: quatFromEuler(0),
      rightUpperLeg: quatFromEuler(0),
      rightLowerLeg: quatFromEuler(0),
    };

    if (presetName === 'lean') {
      jointRotations.upperTorso = quatFromEuler(-10, 0, 8);
      jointRotations.neck = quatFromEuler(-8, 0, -4);
    } else if (presetName === 'weight') {
      jointRotations.lowerTorso = quatFromEuler(0, 0, -6);
      jointRotations.leftUpperLeg = quatFromEuler(-12);
      jointRotations.rightUpperLeg = quatFromEuler(8);
    } else if (presetName === 'elbow') {
      jointRotations.leftLowerArm = quatFromEuler(-28);
      jointRotations.rightLowerArm = quatFromEuler(-28);
      jointRotations.leftUpperArm = quatFromEuler(-8, 0, 10);
      jointRotations.rightUpperArm = quatFromEuler(-8, 0, -10);
    } else if (presetName === 'head') {
      jointRotations.neck = quatFromEuler(-15, 0, 8);
      jointRotations.head = quatFromEuler(-10, 18, 0);
    } else {
      jointRotations.neck = quatFromEuler(-10);
    }

    for (const [key, q] of Object.entries(jointRotations)) {
      if (liveActor.quats?.[key]) liveActor.quats[key].copy(q);
      if (frameActor.quats?.[key]) syncActorJointFromQuat(frame, frameActor, key, q);
    }
    liveActor.vrmPoseReset = false;
    syncVrmRetarget(liveActor);
    refreshPlaybackAfterPostProcess(frame.t);
    syncKfEditorFromFrame(idx);
    auditKeyframes();
    markSceneDirty();
    const labels = { stand: 'Đứng thẳng', lean: 'Nghiêng người', weight: 'Dồn trọng lượng', elbow: 'Gập khuỷu nhẹ', head: 'Nghiêng đầu' };
    if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đang thử pose: ${labels[presetName] || presetName} tại frame ${idx + 1}.`;
    return true;
  }

  el.btnApplyVrmPose?.addEventListener('click', () => {
    applyVrmPosePreset(el.vrmPosePreset?.value || 'stand');
  });

  function downloadDataUrl(filename, dataUrl) {
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = filename;
    a.click();
  }

  el.btnCaptureVrmViews?.addEventListener('click', async () => {
    if (!getActors().some((a) => a.isVrmAsset)) {
      showPpNotice('warn', 'Chụp pose VRM: chưa nạp model VRM.');
      return;
    }
    const preset = el.vrmPosePreset?.value || 'stand';
    const oldAutoCam = el.chkAutoCam?.checked;
    if (el.chkAutoCam) el.chkAutoCam.checked = false;
    const views = [
      ['front', new THREE.Vector3(0, 1.55, 4.4)],
      ['side', new THREE.Vector3(4.4, 1.55, 0)],
      ['back', new THREE.Vector3(0, 1.55, -4.4)],
    ];
    for (const [name, position] of views) {
      camera.position.copy(position);
      controls.target.set(0, 1.05, 0);
      controls.update();
      for (const actor of getActors()) syncVrmRetarget(actor);
      renderer.render(scene, camera);
      await new Promise((resolve) => requestAnimationFrame(resolve));
      downloadDataUrl(`${getCurrentVideoName()}_${preset}_${name}.png`, renderer.domElement.toDataURL('image/png'));
    }
    if (el.chkAutoCam) el.chkAutoCam.checked = Boolean(oldAutoCam);
    if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đã chụp 3 góc: trước/ngang/sau cho pose "${preset}".`;
  });

  function collectVrmPoseTestRecord() {
    const record = {
      type: 'vrm_pose_test',
      version: 1,
      scene: getCurrentVideoName(),
      preset: el.vrmPosePreset?.value || 'stand',
      frame_count: getCapturedFrames().length,
      limits_deg: {
        head: clampPoseNumber(el.vrmLimitHead, 35, 5, 55),
        arm: clampPoseNumber(el.vrmLimitArm, 100, 5, 110),
        knee: clampPoseNumber(el.vrmLimitKnee, 140, 5, 140),
      },
      defect_note: el.vrmPoseDefectNote?.value?.trim() || '',
      secondary_vrm_model: el.vrmTestModel?.value?.trim() || '',
      weight_blender_note: el.vrmPoseDefectNote?.value?.trim()
        ? 'Chuyển weight từ cơ thể sang áo, làm mượt ở vùng khuỷu và kiểm tra lại normalized pose.'
        : 'Chưa ghi lỗi méo; tiếp tục kiểm tra weight ở khuỷu nếu cần.',
      bone_limits_shared_test_pass: Boolean(el.vrmTestModel?.value?.trim()),
      updated_at: new Date().toISOString(),
    };
    return record;
  }

  el.btnSaveVrmPoseLog?.addEventListener('click', async () => {
    const record = collectVrmPoseTestRecord();
    record.package_name = `${getCurrentVideoName()}_vrm_pose_test`;
    try {
      localStorage.setItem(VRM_POSE_TEST_KEY, JSON.stringify(record));
    } catch {}
    downloadText(`${record.package_name}.json`, JSON.stringify(record, null, 2));
    try {
      const res = await fetch('/api/save_vrm_pose_test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(record),
      });
      const out = await res.json();
      if (el.vrmPoseTestStatus) {
        el.vrmPoseTestStatus.textContent = out.ok
          ? `Đã lưu nhật ký pose 3.1-3.6: ${out.path}`
          : `Đã tải JSON; server chưa lưu: ${out.error || 'lỗi không rõ'}`;
      }
    } catch (err) {
      if (el.vrmPoseTestStatus) el.vrmPoseTestStatus.textContent = `Đã tải JSON; server chưa lưu: ${err?.message || err}`;
    }
  });

  el.btnExportVrmWeightNotes?.addEventListener('click', () => {
    const record = collectVrmPoseTestRecord();
    const note = [
      '# VRM weight repair note (Blender)',
      `Scene: ${record.scene}`,
      `Pose: ${record.preset}`,
      `Defect: ${record.defect_note || 'Chưa ghi'}`,
      'Action:',
      '1. Chuyển weight từ cơ thể sang phần áo ở vùng méo.',
      '2. Làm mượt weight dọc khuỷu/vai và kiểm tra normalized pose.',
      '3. Không copy strict weight; giữ blend ảnh hưởng tự nhiên.',
      `Limit head/arm/knee: ${record.limits_deg.head}/${record.limits_deg.arm}/${record.limits_deg.knee} deg`,
    ].join('\n');
    downloadText(`${getCurrentVideoName()}_vrm_weight_notes.txt`, note);
  });

}
