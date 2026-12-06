import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../vendor/three/build/three.module.js';
import * as rigSolver from '../rig_solver.js';

const {
  JOINT_KEYS,
  UP_VEC,
  DOWN_VEC,
  swingTwistDecompose,
  clampSwingTwist,
  aimWithPole,
  basisQuatFromLeftUp,
  createSkeletonHierarchy,
  solveSingleActorPose,
  generateBlenderPythonScriptFromPayload,
  generateRobloxLuaScriptFromPayload,
} = rigSolver;

function assertUnitQuat(q, label) {
  assert.ok(q instanceof THREE.Quaternion, `${label} is not a Quaternion`);
  for (const c of ['x', 'y', 'z', 'w']) {
    assert.ok(Number.isFinite(q[c]), `${label}.${c} non-finite (${q[c]})`);
  }
  const norm = Math.hypot(q.x, q.y, q.z, q.w);
  assert.ok(Math.abs(norm - 1) < 1e-3, `${label} non-unit norm=${norm}`);
}

function empty33(val = 0, vis = 0.95) {
  return Array.from({ length: 33 }, () => ({ x: val, y: val, z: val, visibility: vis }));
}

function makePts(overrides = {}) {
  const wlm = empty33(0, 0.95);
  const lm2d = empty33(0.5, 0.95);
  const defs = {
    0: [0, 0.82, 0.14], 2: [0.04, 0.85, 0.10], 5: [-0.04, 0.85, 0.10],
    7: [0.08, 0.83, 0.0], 8: [-0.08, 0.83, 0.0],
    11: [0.20, 0.52, 0.0], 12: [-0.20, 0.52, 0.0],
    13: [0.22, 0.24, 0.0], 14: [-0.22, 0.24, 0.0],
    15: [0.22, -0.02, 0.02], 16: [-0.22, -0.02, 0.02],
    17: [0.22, -0.11, -0.02], 18: [-0.22, -0.11, -0.02],
    19: [0.22, -0.11, 0.05], 20: [-0.22, -0.11, 0.05],
    21: [0.20, -0.08, 0.07], 22: [-0.20, -0.08, 0.07],
    23: [0.11, 0.0, 0.0], 24: [-0.11, 0.0, 0.0],
    25: [0.11, -0.40, 0.0], 26: [-0.11, -0.40, 0.0],
    27: [0.11, -0.80, 0.0], 28: [-0.11, -0.80, 0.0],
    29: [0.11, -0.84, -0.05], 30: [-0.11, -0.84, -0.05],
    31: [0.11, -0.84, 0.14], 32: [-0.11, -0.84, 0.14],
  };
  for (const [k, v] of Object.entries(defs)) {
    const idx = Number(k);
    const p = overrides[idx] || v;
    wlm[idx] = { x: p[0], y: -p[1], z: -p[2], visibility: 0.95 };
    lm2d[idx] = { x: 0.5 + p[0] * 0.35, y: 0.5 - p[1] * 0.35, z: -p[2], visibility: 0.95 };
  }
  return { wlm, lm2d };
}

test('Singularity stress: primitives and pathological solver inputs produce finite unit quats', () => {
  for (const q of [new THREE.Quaternion(0, 0, 0, 0), new THREE.Quaternion(NaN, 0, 0, 1), null]) {
    for (const ax of [new THREE.Vector3(0, 0, 0), new THREE.Vector3(NaN, 1, 0), null]) {
      const dec = swingTwistDecompose(q, ax);
      assertUnitQuat(dec.swing, 'swingTwist.swing');
      assertUnitQuat(dec.twist, 'swingTwist.twist');
      assert.ok(Number.isFinite(dec.twistAngle));
      assertUnitQuat(clampSwingTwist(q, ax, 1.0, -0.5, 0.5), 'clampSwingTwist');
    }
  }
  for (const d of [[0, 1, 0], [0, -1, 0], [0, 0, 0], [NaN, 0, 0]]) {
    assertUnitQuat(aimWithPole([0, -1, 0], d, [0, 0, 1], d), 'aimWithPole');
    assertUnitQuat(basisQuatFromLeftUp(d, d), 'basisQuatFromLeftUp');
  }

  // Zero-length bones
  const aZero = createSkeletonHierarchy(THREE, 0);
  solveSingleActorPose(aZero, empty33(0, 0.95), empty33(0.5, 0.95), { snapInstant: true });
  for (const k of JOINT_KEYS) assertUnitQuat(aZero.quats[k], `zero.${k}`);

  // NaN / Inf landmarks
  const aNan = createSkeletonHierarchy(THREE, 0);
  const nWlm = empty33(NaN, 0.95);
  const nLm2d = empty33(Infinity, 0.95);
  solveSingleActorPose(aNan, nWlm, nLm2d, { snapInstant: true, zScale: NaN, alpha: NaN });
  for (const k of JOINT_KEYS) assertUnitQuat(aNan.quats[k], `nan.${k}`);

  // Corrupt rigSignals
  const aSig = createSkeletonHierarchy(THREE, 0);
  const { wlm, lm2d } = makePts();
  solveSingleActorPose(aSig, wlm, lm2d, {
    snapInstant: true,
    rigSignals: {
      spine3: { conf: 0.95, pelvisUp: [0, 0, 0], midUp: [NaN, 1, 0], chestUp: [Infinity, 0, 0] },
      neckHead: { conf: 0.95, headLeft: [0, 0, 0], headForward: [0, 0, 0] },
      clavicles: { L: { conf: 0.95, elevRad: NaN, protractRad: Infinity } },
      hands: { L: { conf: 0.95, dir: [0, 0, 0], palmNormal: [NaN, 0, 0] } },
      feet: { L: { conf: 0.95, heelToToe: [0, 0, 0], ankleUp: [0, 0, 0] } },
      poles: { armL: [NaN, NaN, NaN] },
      dofBudgets: { spineFlex: NaN, clavicle: -5, extremity: Infinity },
    },
  });
  for (const k of JOINT_KEYS) assertUnitQuat(aSig.quats[k], `corruptSig.${k}`);
});

test('360-degree continuous yaw spin, 100deg bend+90deg twist+overhead, and handstand 180deg', () => {
  // Full 360 yaw spin
  const actor = createSkeletonHierarchy(THREE, 0);
  let prevWorld = null;
  for (let deg = 0; deg <= 360; deg += 5) {
    const qYaw = new THREE.Quaternion().setFromAxisAngle(UP_VEC, THREE.MathUtils.degToRad(deg));
    const rot = (v) => new THREE.Vector3(...v).applyQuaternion(qYaw).toArray();
    const { wlm, lm2d } = makePts({
      0: rot([0, 0.82, 0.14]), 2: rot([0.04, 0.85, 0.10]), 5: rot([-0.04, 0.85, 0.10]),
      7: rot([0.08, 0.83, 0]), 8: rot([-0.08, 0.83, 0]),
      11: rot([0.20, 0.52, 0]), 12: rot([-0.20, 0.52, 0]),
      13: rot([0.22, 0.24, 0.05]), 14: rot([-0.22, 0.24, 0.05]),
      15: rot([0.22, -0.02, 0.12]), 16: rot([-0.22, -0.02, 0.12]),
      17: rot([0.22, -0.11, 0.09]), 18: rot([-0.22, -0.11, 0.09]),
      19: rot([0.22, -0.11, 0.16]), 20: rot([-0.22, -0.11, 0.16]),
      21: rot([0.20, -0.08, 0.18]), 22: rot([-0.20, -0.08, 0.18]),
      23: rot([0.11, 0, 0]), 24: rot([-0.11, 0, 0]),
      25: rot([0.11, -0.40, 0.04]), 26: rot([-0.11, -0.40, 0.04]),
      27: rot([0.11, -0.80, -0.02]), 28: rot([-0.11, -0.80, -0.02]),
      29: rot([0.11, -0.84, -0.06]), 30: rot([-0.11, -0.84, -0.06]),
      31: rot([0.11, -0.84, 0.14]), 32: rot([-0.11, -0.84, 0.14]),
    });
    solveSingleActorPose(actor, wlm, lm2d, { snapInstant: true, zScale: 1.0 });
    actor.rig.root.updateMatrixWorld(true);
    const curWorld = {};
    for (const k of JOINT_KEYS) {
      curWorld[k] = new THREE.Quaternion();
      actor.rig[k].getWorldQuaternion(curWorld[k]);
      assertUnitQuat(curWorld[k], `yaw360.${k}.${deg}`);
      if (prevWorld) {
        const jump = THREE.MathUtils.radToDeg(prevWorld[k].angleTo(curWorld[k]));
        assert.ok(jump < 20, `Yaw 360 jump on ${k} at ${deg}deg: ${jump.toFixed(2)}deg`);
      }
    }
    prevWorld = curWorld;
  }

  // Compound 100deg forward bend + 90deg twist + overhead arms
  const qPelvis = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(100));
  const qChest = qPelvis.clone().multiply(new THREE.Quaternion().setFromAxisAngle(UP_VEC, Math.PI / 2));
  const shMid = new THREE.Vector3(0, 0.52, 0).applyQuaternion(qPelvis);
  const chestUp = new THREE.Vector3(0, 1, 0).applyQuaternion(qChest);
  const chestLeft = new THREE.Vector3(1, 0, 0).applyQuaternion(qChest);
  const lSh = shMid.clone().addScaledVector(chestLeft, 0.20);
  const rSh = shMid.clone().addScaledVector(chestLeft, -0.20);
  const aComp = createSkeletonHierarchy(THREE, 0);
  const compPts = makePts({
    11: lSh.toArray(), 12: rSh.toArray(),
    13: lSh.clone().addScaledVector(chestUp, 0.28).toArray(),
    14: rSh.clone().addScaledVector(chestUp, 0.28).toArray(),
    15: lSh.clone().addScaledVector(chestUp, 0.54).toArray(),
    16: rSh.clone().addScaledVector(chestUp, 0.54).toArray(),
    23: [0.11, 0, 0], 24: [-0.11, 0, 0],
  });
  solveSingleActorPose(aComp, compPts.wlm, compPts.lm2d, { snapInstant: true, zScale: 1.0 });
  aComp.rig.root.updateMatrixWorld(true);
  const qUA = new THREE.Quaternion();
  aComp.rig.leftUpperArm.getWorldQuaternion(qUA);
  const uaErr = THREE.MathUtils.radToDeg(DOWN_VEC.clone().applyQuaternion(qUA).angleTo(chestUp));
  assert.ok(uaErr < 5, `Compound overhead arm aim err ${uaErr.toFixed(2)}deg`);

  // Handstand 180deg
  const qHandstand = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
  const inv = (v) => new THREE.Vector3(...v).applyQuaternion(qHandstand).toArray();
  const aHS = createSkeletonHierarchy(THREE, 0);
  const hsPts = makePts({
    0: inv([0, 0.82, 0.14]), 7: inv([0.08, 0.83, 0]), 8: inv([-0.08, 0.83, 0]),
    11: inv([0.20, 0.52, 0]), 12: inv([-0.20, 0.52, 0]),
    23: inv([0.11, 0, 0]), 24: inv([-0.11, 0, 0]),
  });
  solveSingleActorPose(aHS, hsPts.wlm, hsPts.lm2d, { snapInstant: true, zScale: 1.0 });
  aHS.rig.root.updateMatrixWorld(true);
  const qUT = new THREE.Quaternion();
  aHS.rig.upperTorso.getWorldQuaternion(qUT);
  assert.ok(UP_VEC.clone().applyQuaternion(qUT).y < -0.9, 'Handstand upperTorso must invert');
});

test('Legacy payload and Roblox R_y(pi) world rotation equivalence', () => {
  const legacyPayload = {
    scene: 'legacy_test',
    maxActors: 1,
    frames: [{
      t: 0,
      actors: [{
        id: 0, root: [0.1, 0.0, -0.2],
        lt: [0.1, 0.2, 0], ut: [0.15, -0.1, 0.05], hd: [0.05, 0.3, 0],
        lua: [-0.9, 0.2, 0.3], lla: [-0.8, 0, 0], rua: [-0.5, -0.1, -0.2], rla: [-0.7, 0, 0],
        lul: [-0.4, 0, 0.1], lll: [0.8, 0, 0], rul: [0.3, 0, -0.1], rll: [0.5, 0, 0],
      }],
    }],
  };
  const blPy = generateBlenderPythonScriptFromPayload(legacyPayload, { assetPath: '', assetExt: '' });
  const rbLua = generateRobloxLuaScriptFromPayload(legacyPayload, 'legacy_test');
  assert.ok(!/\b(NaN|Infinity|undefined)\b/.test(blPy));
  assert.ok(!/\b(NaN|Infinity|undefined|null)\b/.test(rbLua));

  const randQ = (rx, ry, rz) => new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'XYZ'));
  const qMap = {
    lt: randQ(0.3, 0.7, -0.2), mt: randQ(-0.25, 0.4, 0.15), ut: randQ(0.2, -0.35, -0.1),
    nk: randQ(0.15, 0.25, 0.05), hd: randQ(-0.2, 0.5, -0.12),
    lc: randQ(0.05, 0.2, 0.3), lua: randQ(-1.2, 0.4, 0.5), lla: randQ(-0.9, 0.2, 0.05), lh: randQ(0.3, -0.4, 0.2),
    rc: randQ(-0.05, -0.2, -0.25), rua: randQ(-0.8, -0.3, -0.4), rla: randQ(-1.1, -0.15, 0.02), rh: randQ(-0.25, 0.3, -0.15),
    lul: randQ(-0.6, 0.2, 0.15), lll: randQ(1.1, 0.05, -0.05), lf: randQ(-0.3, 0.1, 0.08),
    rul: randQ(0.4, -0.15, -0.1), rll: randQ(0.7, -0.05, 0.04), rf: randQ(0.25, -0.1, -0.06),
  };
  const qArr = Object.fromEntries(Object.entries(qMap).map(([k, q]) => [k, [q.x, q.y, q.z, q.w]]));
  const lua = generateRobloxLuaScriptFromPayload({ scene: 'c', maxActors: 1, frames: [{ t: 0, actors: [{ id: 0, root: [0, 0, 0], q: qArr }] }] }, 'c');
  const parseQ = (k) => new THREE.Quaternion(...lua.match(new RegExp(`\\b${k}=\\{([^}]+)\\}`))[1].split(',').map(Number)).normalize();
  const r_lt = parseQ('lt'), r_ut = parseQ('ut'), r_hd = parseQ('hd');
  const r_lua = parseQ('lua'), r_lla = parseQ('lla'), r_lh = parseQ('lh');
  const conj = (q) => new THREE.Quaternion(-q.x, q.y, -q.z, q.w);

  const thLT = qMap.lt.clone();
  const thUT = thLT.clone().multiply(qMap.mt).multiply(qMap.ut);
  const thHD = thUT.clone().multiply(qMap.nk).multiply(qMap.hd);
  const thLUA = thUT.clone().multiply(qMap.lc).multiply(qMap.lua);
  const thLLA = thLUA.clone().multiply(qMap.lla);
  const thLH = thLLA.clone().multiply(qMap.lh);

  const checks = [
    ['LowerTorso', r_lt, conj(thLT)],
    ['UpperTorso', r_lt.clone().multiply(r_ut).normalize(), conj(thUT)],
    ['Head', r_lt.clone().multiply(r_ut).multiply(r_hd).normalize(), conj(thHD)],
    ['LeftUpperArm', r_lt.clone().multiply(r_ut).multiply(r_lua).normalize(), conj(thLUA)],
    ['LeftLowerArm', r_lt.clone().multiply(r_ut).multiply(r_lua).multiply(r_lla).normalize(), conj(thLLA)],
    ['LeftHand', r_lt.clone().multiply(r_ut).multiply(r_lua).multiply(r_lla).multiply(r_lh).normalize(), conj(thLH)],
  ];
  for (const [name, qRb, qExp] of checks) {
    const errDeg = THREE.MathUtils.radToDeg(qRb.angleTo(qExp));
    assert.ok(errDeg < 0.05, `${name} Roblox R_y(pi) err=${errDeg.toFixed(4)}deg`);
  }
});
