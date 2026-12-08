// Tách hai chân theo khoảng cách 3D thật giữa hai đoạn xương (đùi hip->gối, hoặc ống chân gối->cổ chân).
// Dùng chung cho r15_anatomy_fix.js (đùi) và self_collision_solver.js (ống chân).
//
// - Chỉ tác động khi hai đoạn thật sự gần nhau trong 3D: chân co cao / đá lên tách xa theo Y hoặc Z thì bỏ qua,
//   dù X gần nhau.
// - Đẩy theo pháp tuyến 3D giữa hai điểm gần nhất (không xoay cố định quanh trục Z như trước).
// - Xoay đùi bằng quaternion ngắn nhất setFromUnitVectors, tối đa MAX_LEG_PUSH_RAD mỗi lượt (không xoắn chân).
// - Chân đang trụ (footContact) không bị đẩy; chỉ đẩy chân kia.
// - opts.budget = { L, R } (rad) dùng chung cho mọi lượt tách chân trong MỘT frame (đùi rồi ống chân):
//   tổng góc sửa mỗi chân mỗi frame không vượt MAX_LEG_PUSH_RAD.
// Tọa độ: hệ cục bộ của lowerTorso (hông), giống cách tính trước đây; không trộn với tọa độ thế giới.
import * as THREE from '../../vendor/three/build/three.module.js';

export const MAX_LEG_PUSH_RAD = 0.25;
const DOWN = new THREE.Vector3(0, -1, 0);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function closestSegmentPair(a0, a1, b0, b1) {
  const d1 = new THREE.Vector3().subVectors(a1, a0);
  const d2 = new THREE.Vector3().subVectors(b1, b0);
  const r = new THREE.Vector3().subVectors(a0, b0);
  const a = d1.dot(d1);
  const e = d2.dot(d2);
  const f = d2.dot(r);
  let s = 0;
  let t = 0;
  if (a <= 1e-8 && e <= 1e-8) {
    return { pA: a0.clone(), pB: b0.clone(), dist: a0.distanceTo(b0), s: 0, t: 0 };
  }
  if (a <= 1e-8) {
    t = clamp(f / e, 0, 1);
  } else {
    const c = d1.dot(r);
    if (e <= 1e-8) {
      s = clamp(-c / a, 0, 1);
    } else {
      const b = d1.dot(d2);
      const denom = a * e - b * b;
      s = denom > 1e-8 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  const pA = a0.clone().addScaledVector(d1, s);
  const pB = b0.clone().addScaledVector(d2, t);
  return { pA, pB, dist: pA.distanceTo(pB), s, t };
}

/** Vị trí hông, gối, cổ chân của một chân trong hệ hông. */
export function legPoints(qUpper, qLower, hipX, hipY, upperLen, lowerLen, side) {
  const hip = new THREE.Vector3(side === 'L' ? hipX : -hipX, hipY, 0);
  const knee = hip.clone().add(DOWN.clone().multiplyScalar(upperLen).applyQuaternion(qUpper));
  const ankle = knee.clone().add(DOWN.clone().multiplyScalar(lowerLen).applyQuaternion(qUpper.clone().multiply(qLower)));
  return { hip, knee, ankle };
}

/** Ngân sách góc mới cho một frame. */
export function newLegPushBudget() {
  return { L: MAX_LEG_PUSH_RAD, R: MAX_LEG_PUSH_RAD };
}

/** Trọng số đẩy cho mỗi chân: chân trụ 0, chân kia 1; không rõ / cả hai trụ / cả hai tự do: 0.5 mỗi chân. */
export function legPushWeights(footContact) {
  const pL = Boolean(footContact?.L);
  const pR = Boolean(footContact?.R);
  if (pL && !pR) return { L: 0, R: 1 };
  if (pR && !pL) return { L: 1, R: 0 };
  return { L: 0.5, R: 0.5 };
}

function rotateLegToward(qUpper, hip, contact, disp, maxRad) {
  const v = new THREE.Vector3().subVectors(contact, hip);
  if (v.lengthSq() < 1e-4) return 0;
  const vT = v.clone().add(disp);
  const from = v.clone().normalize();
  const to = vT.normalize();
  const qFull = new THREE.Quaternion().setFromUnitVectors(from, to);
  const ang = from.angleTo(to);
  if (!(ang > 1e-6)) return 0;
  const q = ang > maxRad ? new THREE.Quaternion().slerp(qFull, maxRad / ang) : qFull;
  qUpper.premultiply(q).normalize();
  return Math.min(ang, maxRad);
}

/**
 * Đẩy hai chân ra khi hai đoạn (segment 'thigh' = hông->gối, 'shin' = gối->cổ chân) gần hơn minSep.
 * QL/QR: { upper, lower } quaternion của từng chân (bị sửa tại chỗ ở upper).
 * Trả { dist, deficit, rotL, rotR } (rad) để test/chẩn đoán.
 */
export function separateLegs(QL, QR, dims, opts = {}) {
  const { hipX, hipY, upperLen, lowerLen, minSep } = dims;
  const segment = opts.segment === 'shin' ? 'shin' : 'thigh';
  const maxRad = Number.isFinite(opts.maxRad) ? opts.maxRad : MAX_LEG_PUSH_RAD;
  const L = legPoints(QL.upper, QL.lower, hipX, hipY, upperLen, lowerLen, 'L');
  const R = legPoints(QR.upper, QR.lower, hipX, hipY, upperLen, lowerLen, 'R');
  const pair = segment === 'shin'
    ? closestSegmentPair(L.knee, L.ankle, R.knee, R.ankle)
    : closestSegmentPair(L.hip, L.knee, R.hip, R.knee);
  const out = { dist: pair.dist, deficit: 0, rotL: 0, rotR: 0 };
  if (!(pair.dist < minSep)) return out;
  out.deficit = minSep - pair.dist;
  // Pháp tuyến từ chân phải sang chân trái; hai điểm trùng nhau thì mới dùng trục X (trái là +X).
  const n = pair.dist > 1e-4 ? new THREE.Vector3().subVectors(pair.pA, pair.pB).multiplyScalar(1 / pair.dist) : new THREE.Vector3(1, 0, 0);
  const w = legPushWeights(opts.footContact);
  const budget = opts.budget && typeof opts.budget === 'object' ? opts.budget : null;
  const capL = budget ? Math.min(maxRad, Math.max(0, Number(budget.L) || 0)) : maxRad;
  const capR = budget ? Math.min(maxRad, Math.max(0, Number(budget.R) || 0)) : maxRad;
  if (w.L > 0 && capL > 0) out.rotL = rotateLegToward(QL.upper, L.hip, pair.pA, n.clone().multiplyScalar(out.deficit * w.L + 0.004), capL);
  if (w.R > 0 && capR > 0) out.rotR = rotateLegToward(QR.upper, R.hip, pair.pB, n.clone().multiplyScalar(-(out.deficit * w.R + 0.004)), capR);
  if (budget) {
    budget.L = capL - out.rotL;
    budget.R = capR - out.rotR;
  }
  return out;
}
