/** Small linear-algebra helpers shared by the Transformer implementation. */

export type Vec = number[];
export type Mat = number[][];

export function zeros(n: number): Vec {
  return Array.from({ length: n }, () => 0);
}

export function zeros2(r: number, c: number): Mat {
  return Array.from({ length: r }, () => zeros(c));
}

export function randn(rng: () => number, n: number, scale: number): Vec {
  // Box–Muller
  const out = zeros(n);
  for (let i = 0; i < n; i++) {
    const u = Math.max(1e-9, rng());
    const v = rng();
    out[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * scale;
  }
  return out;
}

export function randn2(rng: () => number, r: number, c: number, scale: number): Mat {
  return Array.from({ length: r }, () => randn(rng, c, scale));
}

export function clone(v: Vec): Vec {
  return v.slice();
}

export function clone2(m: Mat): Mat {
  return m.map((row) => row.slice());
}

export function addIn(a: Vec, b: Vec, scale = 1) {
  for (let i = 0; i < a.length; i++) a[i] += b[i] * scale;
}

export function addIn2(a: Mat, b: Mat, scale = 1) {
  for (let i = 0; i < a.length; i++) addIn(a[i], b[i], scale);
}

export function scaleIn(a: Vec, s: number) {
  for (let i = 0; i < a.length; i++) a[i] *= s;
}

export function scaleIn2(a: Mat, s: number) {
  for (let i = 0; i < a.length; i++) scaleIn(a[i], s);
}

export function meanRows(m: Mat): Vec {
  if (m.length === 0) return [];
  const d = m[0].length;
  const out = zeros(d);
  for (const row of m) addIn(out, row);
  scaleIn(out, 1 / m.length);
  return out;
}

/** y = A x + b, A is (out × in) */
export function affine(A: Mat, x: Vec, b: Vec): Vec {
  const out = zeros(A.length);
  for (let i = 0; i < A.length; i++) {
    let s = b[i];
    const row = A[i];
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}

export function relu(z: Vec): Vec {
  return z.map((v) => (v > 0 ? v : 0));
}

export function reluMask(z: Vec): Vec {
  return z.map((v) => (v > 0 ? 1 : 0));
}

export function softmax(z: Vec): Vec {
  if (z.length === 0) return [];
  const m = Math.max(...z);
  if (Number.isNaN(m)) throw new RangeError("softmax input contains NaN");
  if (m === Infinity) {
    const n = z.filter((v) => v === Infinity).length;
    return z.map((v) => (v === Infinity ? 1 / n : 0));
  }
  if (m === -Infinity) return z.map(() => 0);
  const ex = z.map((v) => (v === -Infinity ? 0 : Math.exp(v - m)));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / s);
}

export function outer(a: Vec, b: Vec): Mat {
  return a.map((ai) => b.map((bj) => ai * bj));
}

/** A^T v */
export function matTvec(A: Mat, v: Vec): Vec {
  if (A.length === 0) return [];
  const out = zeros(A[0].length);
  for (let i = 0; i < A.length; i++) {
    const row = A[i];
    const vi = v[i];
    for (let j = 0; j < row.length; j++) out[j] += row[j] * vi;
  }
  return out;
}

export function mul(a: Vec, b: Vec): Vec {
  return a.map((v, i) => v * b[i]);
}

export function norm(v: Vec): number {
  let s = 0;
  for (const x of v) s += x * x;
  return Math.sqrt(s);
}

export function norm2(m: Mat): number {
  let s = 0;
  for (const row of m) for (const x of row) s += x * x;
  return Math.sqrt(s);
}

export function argmax(v: Vec): number {
  let i = 0;
  for (let k = 1; k < v.length; k++) if (v[k] > v[i]) i = k;
  return i;
}

export function oneHot(i: number, n: number): Vec {
  const y = zeros(n);
  if (i >= 0 && i < n) y[i] = 1;
  return y;
}

export function dot(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** y = M v (square-ish matrix times vector) */
export function matVec(M: Mat, v: Vec): Vec {
  const out = zeros(M.length);
  for (let i = 0; i < M.length; i++) {
    const row = M[i];
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * v[j];
    out[i] = s;
  }
  return out;
}

export function fmt(v: number, d = 3): string {
  if (Number.isNaN(v)) return "NaN";
  if (v === Infinity) return "∞";
  if (v === -Infinity) return "−∞";
  const s = v.toFixed(d);
  if (Number(s) === 0) return (0).toFixed(d);
  return s.replace("-", "−");
}

export function fmtVec(v: Vec, take = 4, d = 2): string {
  const head = v.slice(0, take).map((x) => fmt(x, d));
  return v.length > take ? `[${head.join(", ")}, …]` : `[${head.join(", ")}]`;
}

export interface MutableRng {
  (): number;
  getState: () => number;
  setState: (state: number) => void;
}

export function mulberry32(seed: number): MutableRng {
  let a = seed >>> 0;
  const rng = (() => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }) as MutableRng;
  rng.getState = () => a >>> 0;
  rng.setState = (state: number) => {
    a = state >>> 0;
  };
  return rng;
}

export function hash32(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
