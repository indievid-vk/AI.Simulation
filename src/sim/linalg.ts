import { zeros, zeros2, type Mat, type Vec } from "./math";

/** C = A·B, A is (m×k), B is (k×n). */
export function matmul(A: Mat, B: Mat): Mat {
  const m = A.length;
  const k = B.length;
  const n = B[0]?.length ?? 0;
  const C = zeros2(m, n);
  for (let i = 0; i < m; i++) {
    const Ai = A[i];
    const Ci = C[i];
    for (let p = 0; p < k; p++) {
      const a = Ai[p];
      if (a === 0) continue;
      const Bp = B[p];
      for (let j = 0; j < n; j++) Ci[j] += a * Bp[j];
    }
  }
  return C;
}

/** C = Aᵀ·B, A is (m×k), B is (m×n) → (k×n). */
export function matTmul(A: Mat, B: Mat): Mat {
  const m = A.length;
  const k = A[0]?.length ?? 0;
  const n = B[0]?.length ?? 0;
  const C = zeros2(k, n);
  for (let i = 0; i < m; i++) {
    const Ai = A[i];
    const Bi = B[i];
    for (let p = 0; p < k; p++) {
      const a = Ai[p];
      if (a === 0) continue;
      const Cp = C[p];
      for (let j = 0; j < n; j++) Cp[j] += a * Bi[j];
    }
  }
  return C;
}

/** C = A·Bᵀ, A is (m×k), B is (n×k) → (m×n). */
export function matmulT(A: Mat, B: Mat): Mat {
  const m = A.length;
  const n = B.length;
  const k = A[0]?.length ?? 0;
  const C = zeros2(m, n);
  for (let i = 0; i < m; i++) {
    const Ai = A[i];
    const Ci = C[i];
    for (let j = 0; j < n; j++) {
      const Bj = B[j];
      let s = 0;
      for (let p = 0; p < k; p++) s += Ai[p] * Bj[p];
      Ci[j] = s;
    }
  }
  return C;
}

export function transpose(A: Mat): Mat {
  const m = A.length;
  const n = A[0]?.length ?? 0;
  const T = zeros2(n, m);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) T[j][i] = A[i][j];
  return T;
}

/** Y = X·W + b (row-wise affine), X is (T×in), W is (in×out). */
export function linear(X: Mat, W: Mat, b: Vec): Mat {
  const Y = matmul(X, W);
  for (let i = 0; i < Y.length; i++) {
    const row = Y[i];
    for (let j = 0; j < row.length; j++) row[j] += b[j];
  }
  return Y;
}

/** Row-wise softmax, numerically stable. */
export function softmaxRows(X: Mat): Mat {
  return X.map((row) => {
    if (row.length === 0) return [];
    const m = Math.max(...row);
    if (Number.isNaN(m)) throw new RangeError("softmax row contains NaN");
    // +Infinity is a valid limiting case: distribute evenly among its maxima.
    if (m === Infinity) {
      const n = row.filter((v) => v === Infinity).length;
      return row.map((v) => (v === Infinity ? 1 / n : 0));
    }
    // An entirely masked row has no probability mass. Causal rows never take
    // this branch because their diagonal is always allowed.
    if (m === -Infinity) return row.map(() => 0);
    const ex = row.map((v) => (v === -Infinity ? 0 : Math.exp(v - m)));
    const s = ex.reduce((a, b) => a + b, 0);
    return ex.map((v) => v / s);
  });
}

/** Cross-entropy of every row against a target index. */
export function crossEntropyRow(probs: Vec, target: number): number {
  return -Math.log(Math.max(1e-12, probs[target] ?? 1e-12));
}

/* ------------------------------------------------------------ LayerNorm -- */
export interface LNCache {
  mean: Vec;
  inv: Vec;
  xhat: Mat;
}

export function layerNorm(X: Mat, gamma: Vec, beta: Vec, eps = 1e-5): { Y: Mat; cache: LNCache } {
  const T = X.length;
  const D = X[0]?.length ?? 0;
  const mean = zeros(T);
  const inv = zeros(T);
  const xhat = zeros2(T, D);
  const Y = zeros2(T, D);
  for (let i = 0; i < T; i++) {
    const row = X[i];
    let mu = 0;
    for (let j = 0; j < D; j++) mu += row[j];
    mu /= D;
    let varSum = 0;
    for (let j = 0; j < D; j++) {
      const d = row[j] - mu;
      varSum += d * d;
    }
    const iv = 1 / Math.sqrt(varSum / D + eps);
    mean[i] = mu;
    inv[i] = iv;
    for (let j = 0; j < D; j++) {
      const xh = (row[j] - mu) * iv;
      xhat[i][j] = xh;
      Y[i][j] = xh * gamma[j] + beta[j];
    }
  }
  return { Y, cache: { mean, inv, xhat } };
}

/** Backward of layerNorm. Returns dX and accumulates dGamma/dBeta. */
export function layerNormBackward(
  dY: Mat,
  X: Mat,
  cache: LNCache,
  gamma: Vec,
  dGamma: Vec,
  dBeta: Vec,
): Mat {
  const T = X.length;
  const D = X[0]?.length ?? 0;
  const dX = zeros2(T, D);
  for (let i = 0; i < T; i++) {
    const iv = cache.inv[i];
    const mu = cache.mean[i];
    let sumDxhat = 0;
    let sumDxhatCentered = 0;
    for (let j = 0; j < D; j++) {
      const dxh = dY[i][j] * gamma[j];
      sumDxhat += dxh;
      sumDxhatCentered += dxh * (X[i][j] - mu);
      dGamma[j] += dY[i][j] * cache.xhat[i][j];
      dBeta[j] += dY[i][j];
    }
    const dvar = sumDxhatCentered * -0.5 * iv * iv * iv;
    const dmu = -iv * sumDxhat;
    for (let j = 0; j < D; j++) {
      const dxh = dY[i][j] * gamma[j];
      dX[i][j] = dxh * iv + dvar * (2 * (X[i][j] - mu)) / D + dmu / D;
    }
  }
  return dX;
}

/* ----------------------------------------------------------------- GELU -- */
const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_C = 0.044715;

/** GELU, tanh approximation (GPT-2 style). */
export function gelu(x: number): number {
  const u = SQRT_2_OVER_PI * (x + GELU_C * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

export function geluPrime(x: number): number {
  const u = SQRT_2_OVER_PI * (x + GELU_C * x * x * x);
  const t = Math.tanh(u);
  const du = SQRT_2_OVER_PI * (1 + 3 * GELU_C * x * x);
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du;
}

export function geluRows(X: Mat): Mat {
  return X.map((row) => row.map(gelu));
}

export function geluPrimeRows(X: Mat): Mat {
  return X.map((row) => row.map(geluPrime));
}

/* --------------------------------------------------------------- helpers -- */
export function addMat(A: Mat, B: Mat, scale = 1): Mat {
  return A.map((row, i) => row.map((v, j) => v + B[i][j] * scale));
}

export function scaleMat(A: Mat, s: number): Mat {
  return A.map((row) => row.map((v) => v * s));
}

export function rowSums(A: Mat): Vec {
  const out = zeros(A[0]?.length ?? 0);
  for (const row of A) for (let j = 0; j < row.length; j++) out[j] += row[j];
  return out;
}

export function frobenius(A: Mat): number {
  let s = 0;
  for (const row of A) for (const v of row) s += v * v;
  return Math.sqrt(s);
}

export function maxAbsDiff(A: Mat, B: Mat): number {
  let m = 0;
  for (let i = 0; i < A.length; i++)
    for (let j = 0; j < A[i].length; j++) m = Math.max(m, Math.abs(A[i][j] - B[i][j]));
  return m;
}

export function cloneParams<T>(p: T): T {
  return JSON.parse(JSON.stringify(p)) as T;
}
