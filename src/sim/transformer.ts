import {
  addIn,
  addIn2,
  mulberry32,
  randn2,
  zeros,
  zeros2,
  type Mat,
  type Vec,
} from "./math";
import {
  addMat,
  cloneParams,
  crossEntropyRow,
  frobenius,
  geluPrimeRows,
  geluRows,
  layerNorm,
  layerNormBackward,
  linear,
  matmul,
  matTmul,
  rowSums,
  scaleMat,
  softmaxRows,
  transpose,
  type LNCache,
} from "./linalg";
import { bpeDecode, bpeEncode, bpeTokens, encodeSequence, type BpeModel } from "./bpe";

/* -------------------------------------------------------------- config ---- */
export interface GPTConfig {
  dModel: number;
  nHeads: number;
  nLayers: number;
  dFF: number;
  maxLen: number;
  lr: number;
  seed: number;
}

export const DEFAULT_GPT: GPTConfig = {
  dModel: 16,
  nHeads: 2,
  nLayers: 1,
  dFF: 32,
  maxLen: 16,
  lr: 0.01,
  seed: 7,
};

/* -------------------------------------------------------------- params ---- */
export interface LayerParams {
  ln1g: Vec;
  ln1b: Vec;
  Wq: Mat;
  bq: Vec;
  Wk: Mat;
  bk: Vec;
  Wv: Mat;
  bv: Vec;
  Wo: Mat;
  bo: Vec;
  ln2g: Vec;
  ln2b: Vec;
  W1: Mat;
  b1: Vec;
  W2: Mat;
  b2: Vec;
}

export interface GPTParams {
  E: Mat;
  P: Mat;
  layers: LayerParams[];
  lnfg: Vec;
  lnfb: Vec;
}

export type GPTGrads = GPTParams;

export interface AdamState {
  m: GPTParams;
  v: GPTParams;
  step: number;
}

function likeParams(p: GPTParams): GPTParams {
  const z = (m: Mat) => zeros2(m.length, m[0]?.length ?? 0);
  const zv = (v: Vec) => zeros(v.length);
  return {
    E: z(p.E),
    P: z(p.P),
    layers: p.layers.map((l) => ({
      ln1g: zv(l.ln1g), ln1b: zv(l.ln1b),
      Wq: z(l.Wq), bq: zv(l.bq), Wk: z(l.Wk), bk: zv(l.bk),
      Wv: z(l.Wv), bv: zv(l.bv), Wo: z(l.Wo), bo: zv(l.bo),
      ln2g: zv(l.ln2g), ln2b: zv(l.ln2b),
      W1: z(l.W1), b1: zv(l.b1), W2: z(l.W2), b2: zv(l.b2),
    })),
    lnfg: zv(p.lnfg),
    lnfb: zv(p.lnfb),
  };
}

export function initParams(cfg: GPTConfig, vocabSize: number): GPTParams {
  const rng = mulberry32(cfg.seed);
  const D = cfg.dModel;
  const F = cfg.dFF;
  const proj = 1 / Math.sqrt(D);
  const layer = (): LayerParams => ({
    ln1g: Array.from({ length: D }, () => 1),
    ln1b: zeros(D),
    Wq: randn2(rng, D, D, proj), bq: zeros(D),
    Wk: randn2(rng, D, D, proj), bk: zeros(D),
    Wv: randn2(rng, D, D, proj), bv: zeros(D),
    Wo: randn2(rng, D, D, proj), bo: zeros(D),
    ln2g: Array.from({ length: D }, () => 1),
    ln2b: zeros(D),
    W1: randn2(rng, D, F, Math.sqrt(2 / (D + F))), b1: zeros(F),
    W2: randn2(rng, F, D, Math.sqrt(2 / (F + D))), b2: zeros(D),
  });
  return {
    E: randn2(rng, vocabSize, D, 0.3),
    P: randn2(rng, cfg.maxLen, D, 0.1),
    layers: Array.from({ length: cfg.nLayers }, layer),
    lnfg: Array.from({ length: D }, () => 1),
    lnfb: zeros(D),
  };
}

/* ------------------------------------------------------------- forward ---- */
export interface LayerTrace {
  ln1Out: Mat;
  Q: Mat;
  K: Mat;
  V: Mat;
  scoresRaw: Mat[];
  attn: Mat[];
  attnConcat: Mat;
  attnOut: Mat;
  afterRes1: Mat;
  ln2Out: Mat;
  ffHidden: Mat;
  ffOut: Mat;
  out: Mat;
}

export interface GPTTrace {
  ids: number[];
  tokens: string[];
  embeddings: Mat;
  positions: Mat;
  x0: Mat;
  layers: LayerTrace[];
  hFinal: Mat;
  logits: Mat;
  probs: Mat;
  targets: number[];
  loss: number;
  accuracy: number;
}

interface LayerCache {
  xIn: Mat;
  ln1: LNCache;
  a: Mat;
  Q: Mat;
  K: Mat;
  V: Mat;
  attn: Mat[];
  O: Mat;
  attnOut: Mat;
  xMid: Mat;
  ln2: LNCache;
  b: Mat;
  f1: Mat;
  g: Mat;
  f2: Mat;
  xOut: Mat;
}

export interface ForwardCache {
  ids: number[];
  T: number;
  layers: LayerCache[];
  lnf: LNCache;
  H: Mat;
  logits: Mat;
  probs: Mat;
}

export function forward(params: GPTParams, cfg: GPTConfig, ids: number[]): ForwardCache {
  const T = ids.length;
  const D = cfg.dModel;
  const dk = D / cfg.nHeads;
  const scale = 1 / Math.sqrt(dk);

  let X: Mat = ids.map((id, t) => {
    const row = zeros(D);
    const e = params.E[id];
    const p = params.P[t];
    for (let j = 0; j < D; j++) row[j] = e[j] + p[j];
    return row;
  });

  const layers: LayerCache[] = [];
  for (const lp of params.layers) {
    const { Y: a, cache: ln1 } = layerNorm(X, lp.ln1g, lp.ln1b);
    const Q = linear(a, lp.Wq, lp.bq);
    const K = linear(a, lp.Wk, lp.bk);
    const V = linear(a, lp.Wv, lp.bv);

    const attn: Mat[] = [];
    const heads: Mat[] = [];
    for (let h = 0; h < cfg.nHeads; h++) {
      const s = h * dk;
      const Qh = Q.map((r) => r.slice(s, s + dk));
      const Kh = K.map((r) => r.slice(s, s + dk));
      const Vh = V.map((r) => r.slice(s, s + dk));
      const scores = matmul(Qh, transpose(Kh)).map((row, i) =>
        row.map((v, j) => (j > i ? -1e9 : v * scale)),
      );
      const w = softmaxRows(scores);
      attn.push(w);
      heads.push(matmul(w, Vh));
    }
    const O: Mat = X.map((_, i) => {
      const row = zeros(D);
      heads.forEach((hd, h) => {
        for (let j = 0; j < dk; j++) row[h * dk + j] = hd[i][j];
      });
      return row;
    });
    const attnOut = linear(O, lp.Wo, lp.bo);
    const xMid = addMat(X, attnOut);

    const { Y: b, cache: ln2 } = layerNorm(xMid, lp.ln2g, lp.ln2b);
    const f1 = linear(b, lp.W1, lp.b1);
    const g = geluRows(f1);
    const f2 = linear(g, lp.W2, lp.b2);
    const xOut = addMat(xMid, f2);

    layers.push({ xIn: X, ln1, a, Q, K, V, attn, O, attnOut, xMid, ln2, b, f1, g, f2, xOut });
    X = xOut;
  }

  const { Y: H, cache: lnf } = layerNorm(X, params.lnfg, params.lnfb);
  const logits = matmul(H, transpose(params.E));
  const probs = softmaxRows(logits);
  return { ids, T, layers, lnf, H, logits, probs };
}

export function lossOf(cache: ForwardCache, targets: number[]): number {
  let sum = 0;
  for (let t = 0; t < targets.length; t++) sum += crossEntropyRow(cache.probs[t], targets[t]);
  return sum / Math.max(1, targets.length);
}

export function accuracyOf(cache: ForwardCache, targets: number[]): number {
  let ok = 0;
  for (let t = 0; t < targets.length; t++) {
    const row = cache.probs[t];
    let best = 0;
    for (let j = 1; j < row.length; j++) if (row[j] > row[best]) best = j;
    if (best === targets[t]) ok++;
  }
  return ok / Math.max(1, targets.length);
}

/* -------------------------------------------------------------- backward -- */
export function backward(
  params: GPTParams,
  cfg: GPTConfig,
  cache: ForwardCache,
  targets: number[],
): { grads: GPTGrads; loss: number } {
  const { T } = cache;
  const D = cfg.dModel;
  const dk = D / cfg.nHeads;
  const scale = 1 / Math.sqrt(dk);
  const n = Math.max(1, targets.length);
  const loss = lossOf(cache, targets);

  const grads = likeParams(params);

  // head: logits = H·Eᵀ, dLogits = (p − onehot) / n
  const dLogits: Mat = cache.probs.map((row, t) =>
    row.map((p, j) => (p - (j === targets[t] ? 1 : 0)) / n),
  );
  let dX = matmul(dLogits, params.E);
  addIn2(grads.E, matTmul(dLogits, cache.H));

  dX = layerNormBackward(dX, cache.layers[cache.layers.length - 1]?.xOut ?? cache.H, cache.lnf, params.lnfg, grads.lnfg, grads.lnfb);

  for (let li = cfg.nLayers - 1; li >= 0; li--) {
    const lp = params.layers[li];
    const gr = grads.layers[li];
    const c = cache.layers[li];

    // FFN: xOut = xMid + f2
    const dF2 = dX;
    const dG = matmul(dF2, transpose(lp.W2));
    addIn2(gr.W2, matTmul(c.g, dF2));
    addIn(gr.b2, rowSums(dF2));
    const dF1 = dG.map((row, i) => row.map((v, j) => v * geluPrimeRows(c.f1)[i][j]));
    addIn2(gr.W1, matTmul(c.b, dF1));
    addIn(gr.b1, rowSums(dF1));
    const dB = matmul(dF1, transpose(lp.W1));
    dX = addMat(dX, layerNormBackward(dB, c.xMid, c.ln2, lp.ln2g, gr.ln2g, gr.ln2b));

    // attention output projection
    const dAttnOut = dX;
    const dO = matmul(dAttnOut, transpose(lp.Wo));
    addIn2(gr.Wo, matTmul(c.O, dAttnOut));
    addIn(gr.bo, rowSums(dAttnOut));

    // per head
    const dQ = zeros2(T, D);
    const dK = zeros2(T, D);
    const dV = zeros2(T, D);
    for (let h = 0; h < cfg.nHeads; h++) {
      const s = h * dk;
      const dOh = dO.map((r) => r.slice(s, s + dk));
      const Vh = c.V.map((r) => r.slice(s, s + dk));
      const Kh = c.K.map((r) => r.slice(s, s + dk));
      const Qh = c.Q.map((r) => r.slice(s, s + dk));
      const A = c.attn[h];
      const dA = matmul(dOh, transpose(Vh));
      const dVh = matmul(transpose(A), dOh);
      // softmax jacobian, row-wise
      const dS = A.map((row, i) => {
        let dot = 0;
        for (let j = 0; j < T; j++) dot += dA[i][j] * row[j];
        return row.map((a, j) => a * (dA[i][j] - dot));
      });
      const dQh = scaleMat(matmul(dS, Kh), scale);
      const dKh = scaleMat(matmul(transpose(dS), Qh), scale);
      for (let i = 0; i < T; i++) {
        for (let j = 0; j < dk; j++) {
          dQ[i][s + j] += dQh[i][j];
          dK[i][s + j] += dKh[i][j];
          dV[i][s + j] += dVh[i][j];
        }
      }
    }
    addIn2(gr.Wq, matTmul(c.a, dQ));
    addIn(gr.bq, rowSums(dQ));
    addIn2(gr.Wk, matTmul(c.a, dK));
    addIn(gr.bk, rowSums(dK));
    addIn2(gr.Wv, matTmul(c.a, dV));
    addIn(gr.bv, rowSums(dV));
    const dAin = addMat(
      addMat(matmul(dQ, transpose(lp.Wq)), matmul(dK, transpose(lp.Wk))),
      matmul(dV, transpose(lp.Wv)),
    );
    dX = addMat(dX, layerNormBackward(dAin, c.xIn, c.ln1, lp.ln1g, gr.ln1g, gr.ln1b));
  }

  // embeddings: token + position
  for (let t = 0; t < T; t++) {
    addIn(grads.E[cache.ids[t]], dX[t]);
    addIn(grads.P[t], dX[t]);
  }

  return { grads, loss };
}

/* -------------------------------------------------------------- Adam ------ */
export function adamStep(params: GPTParams, grads: GPTGrads, state: AdamState, lr: number) {
  state.step += 1;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, state.step);
  const bc2 = 1 - Math.pow(b2, state.step);
  const apply = (p: unknown, g: unknown, m: unknown, v: unknown) => {
    if (Array.isArray(p)) {
      if (Array.isArray(p[0])) {
        // matrix: recurse into rows
        (p as Mat).forEach((row, i) => apply(row, (g as Mat)[i], (m as Mat)[i], (v as Mat)[i]));
      } else if (p[0] && typeof p[0] === "object") {
        // array of objects (the layers list): recurse into elements
        p.forEach((item, i) => apply(item, (g as unknown[])[i], (m as unknown[])[i], (v as unknown[])[i]));
      } else {
        const pv = p as Vec;
        const gv = g as Vec;
        const mv = m as Vec;
        const vv = v as Vec;
        for (let i = 0; i < pv.length; i++) {
          mv[i] = b1 * mv[i] + (1 - b1) * gv[i];
          vv[i] = b2 * vv[i] + (1 - b2) * gv[i] * gv[i];
          const mh = mv[i] / bc1;
          const vh = vv[i] / bc2;
          pv[i] -= (lr * mh) / (Math.sqrt(vh) + eps);
        }
      }
      return;
    }
    if (p && typeof p === "object") {
      for (const k of Object.keys(p as Record<string, unknown>)) {
        apply(
          (p as Record<string, unknown>)[k],
          (g as Record<string, unknown>)[k],
          (m as Record<string, unknown>)[k],
          (v as Record<string, unknown>)[k],
        );
      }
    }
  };
  apply(params, grads, state.m, state.v);
}

export function newAdamState(params: GPTParams): AdamState {
  return { m: likeParams(params), v: likeParams(params), step: 0 };
}

/* ------------------------------------------------------------ the model --- */
export interface SplitData {
  train: string[];
  val: string[];
  test: string[];
}

export interface EvalResult {
  loss: number;
  accuracy: number;
  n: number;
}

export class GPTNet {
  cfg: GPTConfig;
  bpe: BpeModel;
  params: GPTParams;
  adam: AdamState;
  steps = 0;

  constructor(cfg: GPTConfig, bpe: BpeModel) {
    this.cfg = cfg;
    this.bpe = bpe;
    this.params = initParams(cfg, bpe.vocabSize);
    this.adam = newAdamState(this.params);
  }

  reset(seed = this.cfg.seed) {
    this.cfg = { ...this.cfg, seed };
    this.params = initParams(this.cfg, this.bpe.vocabSize);
    this.adam = newAdamState(this.params);
    this.steps = 0;
  }

  encode(text: string): number[] {
    return encodeSequence(this.bpe, text);
  }

  /** ids → targets for next-token training (teacher forcing). */
  pairs(text: string): { ids: number[]; targets: number[] } {
    const ids = this.encode(text).slice(0, this.cfg.maxLen + 1);
    return { ids: ids.slice(0, -1), targets: ids.slice(1) };
  }

  forward(ids: number[]): ForwardCache {
    return forward(this.params, this.cfg, ids);
  }

  trace(text: string): GPTTrace {
    const ids = this.encode(text).slice(0, this.cfg.maxLen + 1);
    const input = ids.slice(0, -1);
    const targets = ids.slice(1);
    const cache = this.forward(input);
    const layers: LayerTrace[] = cache.layers.map((c, li) => {
      const lp = this.params.layers[li];
      const dk = this.cfg.dModel / this.cfg.nHeads;
      const scoresRaw = c.attn.map((_, h) => {
        const s = h * dk;
        const Qh = c.Q.map((r) => r.slice(s, s + dk));
        const Kh = c.K.map((r) => r.slice(s, s + dk));
        return matmul(Qh, transpose(Kh)).map((row) => row.map((v) => v / Math.sqrt(dk)));
      });
      void lp;
      return {
        ln1Out: c.a,
        Q: c.Q,
        K: c.K,
        V: c.V,
        scoresRaw,
        attn: c.attn,
        attnConcat: c.O,
        attnOut: c.attnOut,
        afterRes1: c.xMid,
        ln2Out: c.b,
        ffHidden: c.g,
        ffOut: c.f2,
        out: c.xOut,
      };
    });
    return {
      ids: input,
      tokens: bpeTokens(this.bpe, input),
      embeddings: input.map((id) => this.params.E[id].slice()),
      positions: input.map((_, t) => this.params.P[t].slice()),
      x0: input.map((id, t) => this.params.E[id].map((v, j) => v + this.params.P[t][j])),
      layers,
      hFinal: cache.H,
      logits: cache.logits,
      probs: cache.probs,
      targets,
      loss: lossOf(cache, targets),
      accuracy: accuracyOf(cache, targets),
    };
  }

  /** One real training step on one text. Returns the loss before the update. */
  trainOn(text: string): number {
    const { ids, targets } = this.pairs(text);
    if (ids.length === 0) return 0;
    const cache = this.forward(ids);
    const { grads, loss } = backward(this.params, this.cfg, cache, targets);
    adamStep(this.params, grads, this.adam, this.cfg.lr);
    this.steps += 1;
    return loss;
  }

  trainEpoch(texts: string[]): number {
    let sum = 0;
    let n = 0;
    for (const t of texts) {
      const l = this.trainOn(t);
      if (l > 0) {
        sum += l;
        n += 1;
      }
    }
    return n ? sum / n : 0;
  }

  evaluate(texts: string[]): EvalResult {
    let loss = 0;
    let ok = 0;
    let total = 0;
    for (const t of texts) {
      const { ids, targets } = this.pairs(t);
      if (ids.length === 0) continue;
      const cache = this.forward(ids);
      loss += lossOf(cache, targets) * targets.length;
      ok += accuracyOf(cache, targets) * targets.length;
      total += targets.length;
    }
    return { loss: total ? loss / total : 0, accuracy: total ? ok / total : 0, n: texts.length };
  }

  /** Next-token distribution after the given prefix. */
  nextDistribution(prefix: string): { probs: Vec; logits: Vec; ids: number[] } {
    const ids = this.encode(prefix).slice(0, this.cfg.maxLen);
    const cache = this.forward(ids);
    const last = cache.probs.length - 1;
    return { probs: cache.probs[last], logits: cache.logits[last], ids };
  }

  generate(prefix: string, count: number, mode: "greedy" | "sample", temperature = 1, topK = 5): { ids: number[]; steps: { id: number; prob: number }[] } {
    const rng = mulberry32(this.cfg.seed + this.steps);
    let ids = this.encode(prefix).slice(0, this.cfg.maxLen);
    const steps: { id: number; prob: number }[] = [];
    for (let s = 0; s < count; s++) {
      const cache = this.forward(ids);
      const row = cache.probs[cache.probs.length - 1];
      let next: number;
      if (mode === "greedy") {
        next = row.indexOf(Math.max(...row));
      } else {
        const scaled = row.map((p) => Math.pow(Math.max(p, 1e-12), 1 / Math.max(0.05, temperature)));
        const order = scaled
          .map((p, i) => [p, i] as const)
          .sort((a, b) => b[0] - a[0])
          .slice(0, Math.max(1, topK));
        const total = order.reduce((a, [p]) => a + p, 0);
        let r = rng() * total;
        next = order[order.length - 1][1];
        for (const [p, i] of order) {
          r -= p;
          if (r <= 0) {
            next = i;
            break;
          }
        }
      }
      steps.push({ id: next, prob: row[next] });
      ids = [...ids, next].slice(-this.cfg.maxLen);
    }
    return { ids, steps };
  }

  decode(ids: number[]): string {
    return bpeDecode(this.bpe, ids);
  }

  topCandidates(probs: Vec, k = 5): { id: number; token: string; prob: number }[] {
    const inv = new Map<number, string>();
    this.bpe.vocab.forEach((id, s) => inv.set(id, s));
    return probs
      .map((p, id) => ({ id, token: inv.get(id) ?? "?", prob: p }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, k);
  }

  snapshot(): string {
    return JSON.stringify({ params: this.params, steps: this.steps, cfg: this.cfg });
  }

  restore(raw: string) {
    const s = JSON.parse(raw) as { params: GPTParams; steps: number; cfg: GPTConfig };
    this.params = s.params;
    this.steps = s.steps;
    this.cfg = s.cfg;
    this.adam = newAdamState(this.params);
  }
}

/* ------------------------------------------------------- split & corpus --- */
export function splitCorpus(texts: string[], seed: number): SplitData {
  const rng = mulberry32(seed);
  const arr = texts.slice();
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  const nTrain = Math.max(1, Math.floor(arr.length * 0.7));
  const nVal = Math.max(1, Math.floor(arr.length * 0.15));
  return {
    train: arr.slice(0, nTrain),
    val: arr.slice(nTrain, nTrain + nVal),
    test: arr.slice(nTrain + nVal),
  };
}

/** Frobenius norm of several matrices/vectors at once. */
function normOf(...xs: (Mat | Vec)[]): number {
  let s = 0;
  for (const x of xs) {
    for (const row of x) {
      if (Array.isArray(row)) for (const v of row) s += v * v;
      else s += (row as number) * (row as number);
    }
  }
  return Math.sqrt(s);
}

/** Largest absolute change between two parameter sets, per block. */
function maxDelta(a: GPTParams, b: GPTParams): Record<string, number> {
  const out: Record<string, number> = {};
  const d = (x: Mat | Vec, y: Mat | Vec) => {
    let m = 0;
    for (let i = 0; i < x.length; i++) {
      const xr = x[i];
      const yr = y[i];
      if (Array.isArray(xr)) {
        for (let j = 0; j < xr.length; j++) m = Math.max(m, Math.abs(xr[j] - (yr as Vec)[j]));
      } else m = Math.max(m, Math.abs((xr as number) - (yr as number)));
    }
    return m;
  };
  out["эмбеддинги токенов"] = d(a.E, b.E);
  out["позиции"] = d(a.P, b.P);
  b.layers.forEach((l, i) => {
    const o = a.layers[i];
    out[`слой ${i + 1} · Q,K,V`] = Math.max(d(o.Wq, l.Wq), d(o.Wk, l.Wk), d(o.Wv, l.Wv));
    out[`слой ${i + 1} · выход внимания`] = d(o.Wo, l.Wo);
    out[`слой ${i + 1} · FFN`] = Math.max(d(o.W1, l.W1), d(o.W2, l.W2));
  });
  return out;
}

/** Gradient norms per block, for the backpropagation step. */
export function gradNorms(grads: GPTGrads): Record<string, number> {
  const out: Record<string, number> = {
    "эмбеддинги токенов": frobenius(grads.E),
    "позиции": frobenius(grads.P),
    "финальная нормализация": normOf(grads.lnfg, grads.lnfb),
  };
  grads.layers.forEach((l, i) => {
    out[`слой ${i + 1} · Q,K,V`] = normOf(l.Wq, l.Wk, l.Wv);
    out[`слой ${i + 1} · выход внимания`] = frobenius(l.Wo);
    out[`слой ${i + 1} · FFN`] = normOf(l.W1, l.W2);
    out[`слой ${i + 1} · нормы`] = normOf(l.ln1g, l.ln1b, l.ln2g, l.ln2b);
  });
  return out;
}

/** What one real Adam step would change, without changing the model. */
export function previewUpdate(net: GPTNet, text: string) {
  const { ids, targets } = net.pairs(text);
  const cache = net.forward(ids);
  const { grads, loss } = backward(net.params, net.cfg, cache, targets);
  const clone = cloneParams(net.params);
  const state: AdamState = { m: cloneParams(net.adam.m), v: cloneParams(net.adam.v), step: net.adam.step };
  adamStep(clone, grads, state, net.cfg.lr);
  const deltas = maxDelta(net.params, clone);
  const after = forward(clone, net.cfg, ids);
  return { grads, loss, deltas, lossAfter: lossOf(after, targets) };
}

export { bpeEncode };
