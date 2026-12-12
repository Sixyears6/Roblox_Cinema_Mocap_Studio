// Bảo vệ dữ liệu quanh bộ va chạm (self_collision_solver.js):
// kiểm tra vector/quaternion đầu vào, chụp snapshot quaternion và khôi phục từng khớp hỏng.
// Không import rig_solver.js để tránh vòng import (rig_solver -> self_collision_solver -> đây).

export const DISTAL_JOINTS = Object.freeze(['leftHand', 'rightHand', 'leftFoot', 'rightFoot']);
const MIN_QUAT_NORM = 1e-6;

/** Mảng có đủ n phần tử đầu và từng phần tử là số hữu hạn. Mảng thưa / null / chuỗi đều bị loại. */
export function isFiniteVec(arr, n = 3) {
  if (!Array.isArray(arr) || arr.length < n) return false;
  for (let i = 0; i < n; i += 1) {
    if (typeof arr[i] !== 'number' || !Number.isFinite(arr[i])) return false;
  }
  return true;
}

/** Đối tượng quaternion ghi được (THREE.Quaternion hoặc tương đương), không phải mảng hay Euler. */
export function isQuatLike(q) {
  return Boolean(q) && typeof q === 'object' && !Array.isArray(q)
    && typeof q.set === 'function' && typeof q.copy === 'function' && 'w' in q;
}

/** Bốn thành phần hữu hạn và độ dài đủ lớn để chuẩn hóa. */
export function isHealthyQuat(q) {
  if (!q || typeof q !== 'object') return false;
  const { x, y, z, w } = q;
  if (![x, y, z, w].every((c) => typeof c === 'number' && Number.isFinite(c))) return false;
  return Math.hypot(x, y, z, w) > MIN_QUAT_NORM;
}

/** Danh sách khớp: theo COMPACT_KEY_MAP của rig config nếu có, nếu không thì mọi quaternion ghi được trong Q. */
export function collisionJointKeys(Q, rigConfig) {
  const map = rigConfig && typeof rigConfig === 'object' ? rigConfig.COMPACT_KEY_MAP : null;
  const fromConfig = map && typeof map === 'object' && !Array.isArray(map) ? Object.keys(map) : [];
  const keys = fromConfig.length ? fromConfig : Object.keys(Q);
  return keys.filter((k) => isQuatLike(Q[k]));
}

/** Chụp giá trị quaternion; khớp đã hỏng từ đầu được ghi là null. */
export function snapshotQuats(Q, keys) {
  const snap = {};
  for (const k of keys) {
    const q = Q[k];
    snap[k] = isHealthyQuat(q) ? [q.x, q.y, q.z, q.w] : null;
  }
  return snap;
}

function recordJoint(list, key) {
  if (!list.includes(key)) list.push(key);
}

// Hai khớp của một tay/chân được giải cùng nhau: một khớp hỏng thì trả cả chuỗi về snapshot,
// tránh để cẳng tay mới gắn với cánh tay cũ.
const LIMB_CHAINS = [
  ['leftUpperArm', 'leftLowerArm'], ['rightUpperArm', 'rightLowerArm'],
  ['leftUpperLeg', 'leftLowerLeg'], ['rightUpperLeg', 'rightLowerLeg'],
];

/**
 * Kiểm tra từng khớp sau một lượt sửa: khớp hỏng (NaN/Infinity/độ dài ~0) được trả về giá trị snapshot của chính nó
 * (cùng khớp kia trong chuỗi tay/chân); snapshot cũng hỏng thì đặt identity. Khớp lành được chuẩn hóa.
 * Trả về true nếu phải sửa khớp nào.
 */
export function repairQuats(Q, keys, snap, diag, where = 'end') {
  const broken = new Set(keys.filter((k) => isQuatLike(Q[k]) && !isHealthyQuat(Q[k])));
  for (const chain of LIMB_CHAINS) {
    if (chain.some((k) => broken.has(k))) {
      // Chỉ kéo theo khớp kia nếu lượt này đã đổi nó (khác snapshot).
      for (const k of chain) {
        const s = snap[k];
        const q = Q[k];
        if (keys.includes(k) && s && isQuatLike(q) && (q.x !== s[0] || q.y !== s[1] || q.z !== s[2] || q.w !== s[3])) broken.add(k);
      }
    }
  }
  let repaired = false;
  for (const k of keys) {
    const q = Q[k];
    if (!isQuatLike(q)) continue;
    if (!broken.has(k)) {
      const n = Math.hypot(q.x, q.y, q.z, q.w);
      if (Math.abs(n - 1) > 1e-9) q.set(q.x / n, q.y / n, q.z / n, q.w / n);
      continue;
    }
    repaired = true;
    const s = snap[k];
    if (s) {
      const n = Math.hypot(s[0], s[1], s[2], s[3]);
      q.set(s[0] / n, s[1] / n, s[2] / n, s[3] / n);
      recordJoint(diag.rolledBack, `${k}@${where}`);
    } else {
      q.set(0, 0, 0, 1);
      recordJoint(diag.resetToIdentity, `${k}@${where}`);
    }
  }
  return repaired;
}

/** Trả mọi khớp về snapshot (dùng khi một lượt sửa ném lỗi giữa chừng, pose có thể đã sửa dở). */
export function restoreSnapshot(Q, keys, snap) {
  for (const k of keys) {
    const s = snap[k];
    if (s && isQuatLike(Q[k])) Q[k].set(s[0], s[1], s[2], s[3]);
  }
}

/** Khóa bốn khớp ngọn về identity (chỉ khi khớp đó là quaternion ghi được). */
export function lockDistalJoints(Q, preserveDistal = false) {
  if (preserveDistal) return;
  for (const k of DISTAL_JOINTS) {
    if (isQuatLike(Q[k])) Q[k].set(0, 0, 0, 1);
  }
}

export function newCollisionDiag() {
  return { rolledBack: [], resetToIdentity: [], skipped: [], errors: [] };
}

export function diagHasIssues(diag) {
  return diag.rolledBack.length > 0 || diag.resetToIdentity.length > 0 || diag.skipped.length > 0 || diag.errors.length > 0;
}

// Cảnh báo console một lần cho mỗi loại sự cố (không lặp lại mỗi frame); đếm số lần để chẩn đoán.
const warnCounts = new Map();

export function warnCollisionOnce(kind, detail) {
  const n = (warnCounts.get(kind) || 0) + 1;
  warnCounts.set(kind, n);
  if (n === 1) console.warn(`[self-collision] ${kind}: ${detail} (các lần sau chỉ đếm, xem state.lastCollisionDiag)`);
}

export function collisionWarnCounts() {
  return Object.fromEntries(warnCounts);
}
