import * as THREE from '../../vendor/three/build/three.module.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function alpha1e(dt, cutoff) {
  const c = Math.max(1e-4, Number.isFinite(cutoff) ? cutoff : 1.0);
  const d = Math.max(1e-4, Number.isFinite(dt) ? dt : 1 / 30);
  const tau = 1.0 / (2.0 * Math.PI * c);
  return 1.0 / (1.0 + tau / d);
}

export function smoothstep(t) {
  const x = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  return x * x * (3 - 2 * x);
}

export function ensureQuatHemisphere(qPrev, qCurr) {
  const out = qCurr.clone().normalize();
  if (qPrev && qPrev.dot(out) < 0) {
    out.set(-out.x, -out.y, -out.z, -out.w);
  }
  return out;
}

export class QuaternionAngularVelocityGate {
  constructor(maxAngularVelocity = 25.0) {
    this.maxAngularVelocity = Math.max(0, Number.isFinite(maxAngularVelocity) ? maxAngularVelocity : 25.0);
    this._accepted = null;
    this._pending = null;
    this._tPrev = null;
  }

  reset() {
    this._accepted = null;
    this._pending = null;
    this._tPrev = null;
  }

  filter(qIn, t = null, dt = null) {
    const q = qIn instanceof THREE.Quaternion
      ? qIn.clone()
      : (Array.isArray(qIn) && qIn.length === 4
        ? new THREE.Quaternion(qIn[0], qIn[1], qIn[2], qIn[3])
        : new THREE.Quaternion());
    if (
      !Number.isFinite(q.x) || !Number.isFinite(q.y) ||
      !Number.isFinite(q.z) || !Number.isFinite(q.w) ||
      q.lengthSq() < 1e-12
    ) {
      return this._accepted ? this._accepted.clone() : new THREE.Quaternion();
    }
    q.normalize();

    if (!this._accepted) {
      this._accepted = q.clone();
      this._tPrev = t;
      return q;
    }

    const rawDt = t !== null && this._tPrev !== null ? Math.abs(t - this._tPrev) : 1 / 30;
    const stepDt = Number.isFinite(dt) && dt > 0
      ? dt
      : (rawDt >= 1e-4 ? rawDt : 1 / 30);
    this._tPrev = t;
    const candidate = ensureQuatHemisphere(this._accepted, q);
    const maxStep = this.maxAngularVelocity * stepDt;

    if (this._pending && this._pending.angleTo(candidate) <= maxStep) {
      this._accepted.copy(candidate);
      this._pending = null;
      return candidate;
    }

    if (this._accepted.angleTo(candidate) <= maxStep) {
      this._accepted.copy(candidate);
      this._pending = null;
      return candidate;
    }

    this._pending = candidate;
    return this._accepted.clone();
  }
}

export class OneEuroFilter1D {
  constructor(minCutoff = 1.0, beta = 0.0, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._xHat = null;
    this._dxHat = 0;
    this._tPrev = null;
  }

  reset() {
    this._xHat = null;
    this._dxHat = 0;
    this._tPrev = null;
  }

  filter(x, t = null, dt = null, minCutoffScale = 1.0) {
    if (!Number.isFinite(x)) return this._xHat ?? 0;
    if (this._xHat === null) {
      this._xHat = x;
      this._dxHat = 0;
      this._tPrev = t;
      return x;
    }
    const rawDt = (t !== null && this._tPrev !== null) ? Math.abs(t - this._tPrev) : (1 / 30);
    const stepDt = dt !== null
      ? Math.max(1e-4, dt)
      : (rawDt >= 1e-4 ? rawDt : 1 / 30);
    this._tPrev = t;
    const dx = (x - this._xHat) / stepDt;
    const aD = alpha1e(stepDt, this.dCutoff);
    this._dxHat = aD * dx + (1 - aD) * this._dxHat;
    const cutoff = this.minCutoff * Math.max(0.05, minCutoffScale) + this.beta * Math.abs(this._dxHat);
    const aX = alpha1e(stepDt, cutoff);
    this._xHat = aX * x + (1 - aX) * this._xHat;
    return this._xHat;
  }
}

export class OneEuroFilter3D {
  constructor(minCutoff = 1.0, beta = 0.0, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._pHat = null;
    this._vHat = new THREE.Vector3();
    this._tPrev = null;
  }

  reset() {
    this._pHat = null;
    this._vHat.set(0, 0, 0);
    this._tPrev = null;
  }

  filter(pos, t = null, dt = null, minCutoffScale = 1.0) {
    const px = Array.isArray(pos) ? pos[0] : pos?.x;
    const py = Array.isArray(pos) ? pos[1] : pos?.y;
    const pz = Array.isArray(pos) ? pos[2] : pos?.z;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
      return this._pHat ? [this._pHat.x, this._pHat.y, this._pHat.z] : [0, 0, 0];
    }
    if (this._pHat === null) {
      this._pHat = new THREE.Vector3(px, py, pz);
      this._vHat.set(0, 0, 0);
      this._tPrev = t;
      return [px, py, pz];
    }
    const rawDt = (t !== null && this._tPrev !== null) ? Math.abs(t - this._tPrev) : (1 / 30);
    const stepDt = dt !== null
      ? Math.max(1e-4, dt)
      : (rawDt >= 1e-4 ? rawDt : 1 / 30);
    this._tPrev = t;
    const vx = (px - this._pHat.x) / stepDt;
    const vy = (py - this._pHat.y) / stepDt;
    const vz = (pz - this._pHat.z) / stepDt;
    const aD = alpha1e(stepDt, this.dCutoff);
    this._vHat.set(
      aD * vx + (1 - aD) * this._vHat.x,
      aD * vy + (1 - aD) * this._vHat.y,
      aD * vz + (1 - aD) * this._vHat.z
    );
    const speed = this._vHat.length();
    const cutoff = this.minCutoff * Math.max(0.05, minCutoffScale) + this.beta * speed;
    const aX = alpha1e(stepDt, cutoff);
    this._pHat.set(
      aX * px + (1 - aX) * this._pHat.x,
      aX * py + (1 - aX) * this._pHat.y,
      aX * pz + (1 - aX) * this._pHat.z
    );
    return [this._pHat.x, this._pHat.y, this._pHat.z];
  }
}

export class QuaternionOneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.5, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._qHat = null;
    this._omegaHat = new THREE.Vector3();
    this._tPrev = null;
  }

  reset() {
    this._qHat = null;
    this._omegaHat.set(0, 0, 0);
    this._tPrev = null;
  }

  filter(qIn, t = null, dt = null, minCutoffScale = 1.0) {
    let q;
    if (qIn instanceof THREE.Quaternion) {
      q = qIn.clone();
    } else if (Array.isArray(qIn) && qIn.length === 4) {
      q = new THREE.Quaternion(qIn[0], qIn[1], qIn[2], qIn[3]);
    } else {
      q = new THREE.Quaternion();
    }
    if (!Number.isFinite(q.x) || !Number.isFinite(q.y) || !Number.isFinite(q.z) || !Number.isFinite(q.w) || q.lengthSq() < 1e-12) {
      return this._qHat ? this._qHat.clone() : new THREE.Quaternion();
    }
    q.normalize();

    if (this._qHat === null) {
      this._qHat = q.clone();
      this._omegaHat.set(0, 0, 0);
      this._tPrev = t;
      return q;
    }

    const rawDt = (t !== null && this._tPrev !== null) ? Math.abs(t - this._tPrev) : (1 / 30);
    const stepDt = dt !== null
      ? Math.max(1e-4, dt)
      : (rawDt >= 1e-4 ? rawDt : 1 / 30);
    this._tPrev = t;


    if (this._qHat.dot(q) < 0) {
      q.set(-q.x, -q.y, -q.z, -q.w);
    }


    const qRel = this._qHat.clone().invert().multiply(q).normalize();
    if (qRel.w < 0) qRel.set(-qRel.x, -qRel.y, -qRel.z, -qRel.w);
    const vNorm = Math.hypot(qRel.x, qRel.y, qRel.z);
    let ox = 0, oy = 0, oz = 0;
    if (vNorm > 1e-9) {
      const ang = 2 * Math.atan2(vNorm, qRel.w);
      const scale = (ang / stepDt) / vNorm;
      ox = qRel.x * scale;
      oy = qRel.y * scale;
      oz = qRel.z * scale;
    }

    const aD = alpha1e(stepDt, this.dCutoff);
    this._omegaHat.set(
      aD * ox + (1 - aD) * this._omegaHat.x,
      aD * oy + (1 - aD) * this._omegaHat.y,
      aD * oz + (1 - aD) * this._omegaHat.z
    );
    const angSpeed = this._omegaHat.length();
    const cutoff = this.minCutoff * Math.max(0.05, minCutoffScale) + this.beta * angSpeed;
    const aQ = alpha1e(stepDt, cutoff);
    this._qHat.slerp(q, aQ).normalize();
    return this._qHat.clone();
  }
}

export function solveTwoBoneLegIK(hip, knee, ankle, targetAnkle, poleHint = null, upperLen = null, lowerLen = null) {
  const h = hip instanceof THREE.Vector3 ? hip.clone() : new THREE.Vector3(...hip);
  const k = knee instanceof THREE.Vector3 ? knee.clone() : new THREE.Vector3(...knee);
  const a = ankle instanceof THREE.Vector3 ? ankle.clone() : new THREE.Vector3(...ankle);
  const tgt = targetAnkle instanceof THREE.Vector3 ? targetAnkle.clone() : new THREE.Vector3(...targetAnkle);

  const l1 = Math.max(1e-4, upperLen ?? h.distanceTo(k));
  const l2 = Math.max(1e-4, lowerLen ?? k.distanceTo(a));
  const vec = new THREE.Vector3().subVectors(tgt, h);
  const rawDist = vec.length();
  const minD = Math.abs(l1 - l2) + 1e-4;
  const maxD = (l1 + l2) - 1e-4;
  const dirN = rawDist < 1e-7 ? new THREE.Vector3(0, -1, 0) : vec.clone().divideScalar(rawDist);
  const dist = clamp(rawDist, minD, maxD);

  let pole = poleHint
    ? (poleHint instanceof THREE.Vector3 ? poleHint.clone() : new THREE.Vector3(...poleHint))
    : new THREE.Vector3().subVectors(k, h);
  pole.addScaledVector(dirN, -pole.dot(dirN));
  if (pole.lengthSq() < 1e-10) {
    pole.set(0, 0, 1).addScaledVector(dirN, -dirN.z);
    if (pole.lengthSq() < 1e-10) {
      pole.set(1, 0, 0).addScaledVector(dirN, -dirN.x);
    }
  }
  pole.normalize();

  const cosA = clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  const newKnee = h.clone().addScaledVector(dirN, l1 * cosA).addScaledVector(pole, l1 * sinA);
  const newAnkle = h.clone().addScaledVector(dirN, dist);
  return {
    knee: newKnee,
    ankle: newAnkle,
    reached: rawDist >= minD && rawDist <= maxD,
    stretch: Math.max(0, rawDist - maxD),
  };
}
