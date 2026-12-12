export function createActorFactory({
  THREE,
  RoundedBoxGeometry,
  attachRigHierarchy19,
  scene,
  boneOverlayMeshes,
  actorShirtHex,
}) {
  function makeRobloxLimb(w, h, d, color, offsetY = 0, radius = 0.045) {
    const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.48, metalness: 0.02 });
    const mesh = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 4, radius), mat);
    mesh.position.y = offsetY;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  function makeRobloxHeadMesh() {
    const pts = [
      new THREE.Vector2(0.0, 0.0),
      new THREE.Vector2(0.18, 0.0),
      new THREE.Vector2(0.24, 0.03),
      new THREE.Vector2(0.265, 0.09),
      new THREE.Vector2(0.265, 0.43),
      new THREE.Vector2(0.24, 0.49),
      new THREE.Vector2(0.18, 0.52),
      new THREE.Vector2(0.0, 0.52),
    ];
    const geo = new THREE.LatheGeometry(pts, 32);
    const fc = document.createElement('canvas');
    fc.width = 512;
    fc.height = 256;
    const fctx = fc.getContext('2d');
    fctx.fillStyle = '#EAEAEA';
    fctx.fillRect(0, 0, fc.width, fc.height);
    const cx = 256;
    fctx.fillStyle = '#151515';
    fctx.beginPath(); fctx.ellipse(cx - 19, 112, 5.5, 12, 0, 0, Math.PI * 2); fctx.fill();
    fctx.beginPath(); fctx.ellipse(cx + 19, 112, 5.5, 12, 0, 0, Math.PI * 2); fctx.fill();
    fctx.strokeStyle = '#151515'; fctx.lineWidth = 5; fctx.lineCap = 'round';
    fctx.beginPath(); fctx.moveTo(cx - 20, 158); fctx.quadraticCurveTo(cx, 168, cx + 20, 158); fctx.stroke();

    const tex = new THREE.CanvasTexture(fc);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map: tex, roughness: 0.44 }));
    mesh.rotation.y = Math.PI;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  function addBoneVisual(parent, length, dirY = -1, color = 0x94A3B8) {
    const g = new THREE.Group();
    const h = Math.abs(length);
    const r = Math.max(0.03, h * 0.13);
    const cone1 = new THREE.ConeGeometry(r, h * 0.22, 4);
    const cone2 = new THREE.ConeGeometry(r, h * 0.78, 4);
    const bMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.52, depthTest: false });
    const wMat = new THREE.MeshBasicMaterial({ color: 0x181816, wireframe: true, transparent: true, opacity: 0.72, depthTest: false });
    const m1 = new THREE.Mesh(cone1, bMat), m1w = new THREE.Mesh(cone1, wMat);
    const m2 = new THREE.Mesh(cone2, bMat), m2w = new THREE.Mesh(cone2, wMat);
    if (dirY > 0) {
      m1.rotation.x = Math.PI; m1.position.y = h * 0.11; m2.position.y = h * 0.22 + h * 0.39;
    } else {
      m1.position.y = -h * 0.11; m2.rotation.x = Math.PI; m2.position.y = -(h * 0.22 + h * 0.39);
    }
    m1w.position.copy(m1.position); m1w.rotation.copy(m1.rotation);
    m2w.position.copy(m2.position); m2w.rotation.copy(m2.rotation);
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 8), new THREE.MeshBasicMaterial({ color: 0xFDFCF9, depthTest: false }));
    for (const obj of [m1, m1w, m2, m2w, ball]) { obj.renderOrder = 10; g.add(obj); }
    parent.add(g);
    boneOverlayMeshes.push(g);
  }

  function createR15Actor(slotIndex) {
    const placeholderMeshes = []; // Keep hidden; always render real MrXen0_R15RIG_v1.2.glb
    const root = new THREE.Group();
    root.position.set(0, 1.00, 0);
    root.visible = slotIndex === 0;
    scene.add(root);

    const COL_SKIN = 0xEAEAEA;
    const COL_SHIRT = actorShirtHex[slotIndex % actorShirtHex.length];
    const COL_PANTS = 0x588CC4;

    const lowerTorso = new THREE.Group();
    const mLT = makeRobloxLimb(0.80, 0.24, 0.42, COL_SHIRT, 0.0, 0.04);
    lowerTorso.add(mLT); placeholderMeshes.push(mLT); root.add(lowerTorso);

    const upperTorso = new THREE.Group();
    upperTorso.position.set(0, 0.13, 0);
    const mUT = makeRobloxLimb(0.82, 0.62, 0.43, COL_SHIRT, 0.31, 0.048);
    upperTorso.add(mUT); placeholderMeshes.push(mUT); addBoneVisual(upperTorso, 0.56, 1, 0xCBD5E1);
    lowerTorso.add(upperTorso);

    const head = new THREE.Group();
    head.position.set(0, 0.63, 0);
    const mHead = makeRobloxHeadMesh();
    head.add(mHead); placeholderMeshes.push(mHead); addBoneVisual(head, 0.44, 1, 0xCBD5E1);
    upperTorso.add(head);


    const leftUpperArm = new THREE.Group();
    leftUpperArm.position.set(0.42, 0.46, 0);
    const mLUA = makeRobloxLimb(0.40, 0.42, 0.41, COL_SKIN, -0.20, 0.045);
    leftUpperArm.add(mLUA); placeholderMeshes.push(mLUA); addBoneVisual(leftUpperArm, 0.40, -1, 0x60A5FA);
    upperTorso.add(leftUpperArm);

    const leftLowerArm = new THREE.Group();
    leftLowerArm.position.set(0, -0.41, 0);
    const mLLA = makeRobloxLimb(0.40, 0.32, 0.41, COL_SKIN, -0.16, 0.04);
    const mLH = makeRobloxLimb(0.39, 0.14, 0.40, COL_SKIN, -0.39, 0.038);
    leftLowerArm.add(mLLA, mLH); placeholderMeshes.push(mLLA, mLH); addBoneVisual(leftLowerArm, 0.42, -1, 0x60A5FA);
    leftUpperArm.add(leftLowerArm);

    const rightUpperArm = new THREE.Group();
    rightUpperArm.position.set(-0.42, 0.46, 0);
    const mRUA = makeRobloxLimb(0.40, 0.42, 0.41, COL_SKIN, -0.20, 0.045);
    rightUpperArm.add(mRUA); placeholderMeshes.push(mRUA); addBoneVisual(rightUpperArm, 0.40, -1, 0xCBD5E1);
    upperTorso.add(rightUpperArm);

    const rightLowerArm = new THREE.Group();
    rightLowerArm.position.set(0, -0.41, 0);
    const mRLA = makeRobloxLimb(0.40, 0.32, 0.41, COL_SKIN, -0.16, 0.04);
    const mRH = makeRobloxLimb(0.39, 0.14, 0.40, COL_SKIN, -0.39, 0.038);
    rightLowerArm.add(mRLA, mRH); placeholderMeshes.push(mRLA, mRH); addBoneVisual(rightLowerArm, 0.42, -1, 0xCBD5E1);
    rightUpperArm.add(rightLowerArm);

    const leftUpperLeg = new THREE.Group();
    leftUpperLeg.position.set(0.205, -0.12, 0);
    const mLUL = makeRobloxLimb(0.40, 0.42, 0.41, COL_PANTS, -0.21, 0.042);
    leftUpperLeg.add(mLUL); placeholderMeshes.push(mLUL); addBoneVisual(leftUpperLeg, 0.42, -1, 0xCBD5E1);
    lowerTorso.add(leftUpperLeg);

    const leftLowerLeg = new THREE.Group();
    leftLowerLeg.position.set(0, -0.42, 0);
    const mLLL = makeRobloxLimb(0.40, 0.32, 0.41, COL_PANTS, -0.16, 0.04);
    const mLF = makeRobloxLimb(0.40, 0.14, 0.41, COL_PANTS, -0.39, 0.038);
    leftLowerLeg.add(mLLL, mLF); placeholderMeshes.push(mLLL, mLF); addBoneVisual(leftLowerLeg, 0.42, -1, 0xCBD5E1);
    leftUpperLeg.add(leftLowerLeg);

    const rightUpperLeg = new THREE.Group();
    rightUpperLeg.position.set(-0.205, -0.12, 0);
    const mRUL = makeRobloxLimb(0.40, 0.42, 0.41, COL_PANTS, -0.21, 0.042);
    rightUpperLeg.add(mRUL); placeholderMeshes.push(mRUL); addBoneVisual(rightUpperLeg, 0.42, -1, 0xCBD5E1);
    lowerTorso.add(rightUpperLeg);

    const rightLowerLeg = new THREE.Group();
    rightLowerLeg.position.set(0, -0.42, 0);
    const mRLL = makeRobloxLimb(0.40, 0.32, 0.41, COL_PANTS, -0.16, 0.04);
    const mRF = makeRobloxLimb(0.40, 0.14, 0.41, COL_PANTS, -0.39, 0.038);
    rightLowerLeg.add(mRLL, mRF); placeholderMeshes.push(mRLL, mRF); addBoneVisual(rightLowerLeg, 0.42, -1, 0xCBD5E1);
    rightUpperLeg.add(rightLowerLeg);

    return attachRigHierarchy19({
      id: slotIndex,
      baseRootY: 1.00,
      lastHip2dX: 0.5,
      active: slotIndex === 0,
      customNodes: [],
      rig: {
        root, lowerTorso, upperTorso, head,
        leftUpperArm, leftLowerArm, rightUpperArm, rightLowerArm,
        leftUpperLeg, leftLowerLeg, rightUpperLeg, rightLowerLeg,
        placeholderMeshes: (placeholderMeshes.forEach((m) => { m.visible = false; }), placeholderMeshes),
      },
      quats: {
        lowerTorso: new THREE.Quaternion(),
        upperTorso: new THREE.Quaternion(),
        head: new THREE.Quaternion(),
        leftUpperArm: new THREE.Quaternion(),
        leftLowerArm: new THREE.Quaternion(),
        rightUpperArm: new THREE.Quaternion(),
        rightLowerArm: new THREE.Quaternion(),
        leftUpperLeg: new THREE.Quaternion(),
        leftLowerLeg: new THREE.Quaternion(),
        rightUpperLeg: new THREE.Quaternion(),
        rightLowerLeg: new THREE.Quaternion(),
      },
      pose: {
        rootPos: [0, 0, 0],
        lowerTorso: [0, 0, 0], upperTorso: [0, 0, 0], head: [0, 0, 0],
        leftUpperArm: [0, 0, 0], leftLowerArm: [0, 0, 0],
        rightUpperArm: [0, 0, 0], rightLowerArm: [0, 0, 0],
        leftUpperLeg: [0, 0, 0], leftLowerLeg: [0, 0, 0],
        rightUpperLeg: [0, 0, 0], rightLowerLeg: [0, 0, 0],
      },
    }, THREE);
  }

    return createR15Actor;
}
