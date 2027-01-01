import {
  addIn,
  addIn2,
  mulberry32,
  randn2,
  zeros,
  zeros2,
  type Mat,
  type MutableRng,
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
import { BOS, EOS, bpeDecode, bpeEncode, bpeTokens, encodeSequence, type BpeModel } from "./bpe";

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

/** Shape/seed changes require new parameters; lr alone does not. */
export function isStructuralGPTConfigChange(a: GPTConfig, b: GPTConfig): boolean {
  return (["dModel", "nHeads", "nLayers", "dFF", "maxLen", "seed"] as const)
    .some((key) => a[key] !== b[key]);
}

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
  /** Scores after the causal mask; forbidden cells contain -Infinity. */
  scoresMasked: Mat[];
  attn: Mat[];
  attnConcat: Mat;
  attnOut: Mat;
  afterRes1: Mat;
  ln2Normalized: Mat;
  ln2Out: Mat;
  ffHidden: Mat;
  ffOut: Mat;
  out: Mat;
}

export interface GPTTrace {
  /** Full teacher-forcing sequence, including BOS and EOS. */
  sequence: number[];
  /** Input context passed to forward (all but the final target). */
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

export interface LayerCache {
  xIn: Mat;
  ln1: LNCache;
  a: Mat;
  Q: Mat;
  K: Mat;
  V: Mat;
  scores: Mat[];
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

/** Keep the newest `maxLen` tokens when a sequence exceeds the context window. */
export function recentWindow(ids: number[], maxLen: number): number[] {
  if (!Number.isInteger(maxLen) || maxLen < 1) {
    throw new RangeError("maxLen must be a positive integer");
  }
  return ids.length > maxLen ? ids.slice(ids.length - maxLen) : ids.slice();
}

export function forward(params: GPTParams, cfg: GPTConfig, ids: number[]): ForwardCache {
  if (!Number.isInteger(cfg.maxLen) || cfg.maxLen < 1) {
    throw new RangeError("maxLen must be a positive integer");
  }
  if (!Number.isInteger(cfg.nHeads) || cfg.nHeads < 1 || cfg.dModel % cfg.nHeads !== 0) {
    throw new RangeError("dModel must be divisible by a positive nHeads");
  }
  // A transformer has a finite context window. Keep the most recent tokens,
  // rather than failing with an incidental undefined-matrix TypeError.
  const contextIds = recentWindow(ids, cfg.maxLen);
  if (contextIds.length === 0) throw new RangeError("forward() needs at least one token");
  for (const id of contextIds) {
    if (!Number.isInteger(id) || !params.E[id]) {
      throw new RangeError(`Token id ${id} is outside the embedding table`);
    }
  }
  const T = contextIds.length;
  const D = cfg.dModel;
  const dk = D / cfg.nHeads;
  const scale = 1 / Math.sqrt(dk);

  let X: Mat = contextIds.map((id, t) => {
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
    const scoresByHead: Mat[] = [];
    const heads: Mat[] = [];
    for (let h = 0; h < cfg.nHeads; h++) {
      const s = h * dk;
      const Qh = Q.map((r) => r.slice(s, s + dk));
      const Kh = K.map((r) => r.slice(s, s + dk));
      const Vh = V.map((r) => r.slice(s, s + dk));
      const scores = matmul(Qh, transpose(Kh)).map((row, i) =>
        row.map((v, j) => (j > i ? -Infinity : v * scale)),
      );
      const w = softmaxRows(scores);
      scoresByHead.push(scores);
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

    layers.push({ xIn: X, ln1, a, Q, K, V, scores: scoresByHead, attn, O, attnOut, xMid, ln2, b, f1, g, f2, xOut });
    X = xOut;
  }

  const { Y: H, cache: lnf } = layerNorm(X, params.lnfg, params.lnfb);
  const logits = matmul(H, transpose(params.E));
  const probs = softmaxRows(logits);
  return { ids: contextIds, T, layers, lnf, H, logits, probs };
}

function validateTargets(cache: ForwardCache, targets: number[]): void {
  if (targets.length !== cache.probs.length) {
    throw new RangeError("targets must have the same length as the forward context");
  }
  targets.forEach((target, t) => {
    if (!Number.isInteger(target) || target < 0 || target >= (cache.probs[t]?.length ?? 0)) {
      throw new RangeError(`Invalid target id ${target} at position ${t}`);
    }
  });
}

export function lossOf(cache: ForwardCache, targets: number[]): number {
  validateTargets(cache, targets);
  if (targets.length === 0) return NaN;
  let sum = 0;
  for (let t = 0; t < targets.length; t++) sum += crossEntropyRow(cache.probs[t], targets[t]);
  return sum / targets.length;
}

export function accuracyOf(cache: ForwardCache, targets: number[]): number {
  validateTargets(cache, targets);
  if (targets.length === 0) return NaN;
  let ok = 0;
  for (let t = 0; t < targets.length; t++) {
    const row = cache.probs[t];
    let best = 0;
    for (let j = 1; j < row.length; j++) if (row[j] > row[best]) best = j;
    if (best === targets[t]) ok++;
  }
  return ok / targets.length;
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
  if (T === 0 || targets.length === 0) return { grads, loss };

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
  private rng: MutableRng;

  constructor(cfg: GPTConfig, bpe: BpeModel) {
    this.cfg = { ...cfg };
    this.bpe = bpe;
    this.params = initParams(this.cfg, bpe.vocabSize);
    this.adam = newAdamState(this.params);
    this.rng = mulberry32(cfg.seed);
  }

  reset(seed = this.cfg.seed) {
    this.cfg = { ...this.cfg, seed };
    this.params = initParams(this.cfg, this.bpe.vocabSize);
    this.adam = newAdamState(this.params);
    this.rng = mulberry32(seed);
    this.steps = 0;
  }

  encode(text: string): number[] {
    return encodeSequence(this.bpe, text);
  }

  /** Encode an inference prefix without appending EOS. BOS is retained when it fits. */
  encodePrefix(text: string): number[] {
    const bos = this.bpe.vocab.get(BOS) ?? 0;
    return [bos, ...bpeEncode(this.bpe, text)];
  }

  /** ids → targets for next-token training (teacher forcing). */
  pairs(text: string): { ids: number[]; targets: number[] } {
    const sequence = recentWindow(this.encode(text), this.cfg.maxLen + 1);
    return { ids: sequence.slice(0, -1), targets: sequence.slice(1) };
  }

  forward(ids: number[]): ForwardCache {
    return forward(this.params, this.cfg, ids);
  }

  trace(text: string): GPTTrace {
    const sequence = recentWindow(this.encode(text), this.cfg.maxLen + 1);
    const input = sequence.slice(0, -1);
    const targets = sequence.slice(1);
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
        scoresMasked: c.scores,
        attn: c.attn,
        attnConcat: c.O,
        attnOut: c.attnOut,
        afterRes1: c.xMid,
        ln2Normalized: c.ln2.xhat,
        ln2Out: c.b,
        ffHidden: c.g,
        ffOut: c.f2,
        out: c.xOut,
      };
    });
    return {
      sequence,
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

  /** Apply one real update to explicit input/target pairs. */
  trainPairs(ids: number[], targets: number[]): number {
    if (ids.length === 0 || targets.length === 0) return NaN;
    const cache = this.forward(ids);
    const { grads, loss } = backward(this.params, this.cfg, cache, targets);
    adamStep(this.params, grads, this.adam, this.cfg.lr);
    this.steps += 1;
    return loss;
  }

  /** One real training step on one text. Returns the loss before the update. */
  trainOn(text: string): number {
    const { ids, targets } = this.pairs(text);
    return this.trainPairs(ids, targets);
  }

  trainEpoch(texts: string[]): number {
    let sum = 0;
    let n = 0;
    for (const t of texts) {
      const l = this.trainOn(t);
      if (Number.isFinite(l)) {
        sum += l;
        n += 1;
      }
    }
    return n ? sum / n : NaN;
  }

  evaluate(texts: string[]): EvalResult {
    let loss = 0;
    let ok = 0;
    let total = 0;
    let examples = 0;
    for (const t of texts) {
      const { ids, targets } = this.pairs(t);
      if (ids.length === 0 || targets.length === 0) continue;
      const cache = this.forward(ids);
      loss += lossOf(cache, targets) * targets.length;
      ok += accuracyOf(cache, targets) * targets.length;
      total += targets.length;
      examples += 1;
    }
    return {
      loss: total ? loss / total : NaN,
      accuracy: total ? ok / total : NaN,
      n: examples,
    };
  }

  /** Next-token distribution after the given prefix, without an artificial EOS input. */
  nextDistribution(prefix: string): { probs: Vec; logits: Vec; ids: number[] } {
    const ids = recentWindow(this.encodePrefix(prefix), this.cfg.maxLen);
    const cache = this.forward(ids);
    const last = cache.probs.length - 1;
    return { probs: cache.probs[last], logits: cache.logits[last], ids };
  }

  generate(prefix: string, count: number, mode: "greedy" | "sample", temperature = 1, topK = 5): { ids: number[]; steps: { id: number; prob: number }[] } {
    let ids = recentWindow(this.encodePrefix(prefix), this.cfg.maxLen);
    const steps: { id: number; prob: number }[] = [];
    const eos = this.bpe.vocab.get(EOS);
    for (let s = 0; s < Math.max(0, Math.floor(count)); s++) {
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
        let r = this.rng() * total;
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
      ids = recentWindow([...ids, next], this.cfg.maxLen);
      // EOS terminates a phrase; do not feed it back as though more text followed.
      if (eos !== undefined && next === eos) break;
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
    return JSON.stringify({
      params: this.params,
      adam: this.adam,
      steps: this.steps,
      cfg: this.cfg,
      bpe: {
        vocab: [...this.bpe.vocab.entries()],
        merges: this.bpe.merges,
        vocabSize: this.bpe.vocabSize,
      },
      rngState: this.rng.getState(),
    });
  }

  restore(raw: string) {
    const s = JSON.parse(raw) as {
      params: GPTParams;
      adam?: AdamState;
      steps: number;
      cfg: GPTConfig;
      bpe?: {
        vocab: [string, number][];
        merges: [string, string][];
        vocabSize: number;
      };
      rngState?: number;
    };
    if (s.bpe) {
      this.bpe = {
        vocab: new Map(s.bpe.vocab),
        merges: s.bpe.merges.map(([a, b]) => [a, b]),
        vocabSize: s.bpe.vocabSize,
      };
    }
    this.params = s.params;
    this.steps = s.steps;
    this.cfg = { ...DEFAULT_GPT, ...s.cfg };
    // Old snapshots did not contain Adam or RNG state. They remain loadable,
    // while new snapshots resume the exact same optimization trajectory.
    this.adam = s.adam
      ? {
          m: cloneParams(s.adam.m),
          v: cloneParams(s.adam.v),
          step: s.adam.step,
        }
      : { ...newAdamState(this.params), step: s.steps };
    if (!s.adam) this.adam.step = s.steps;
    if (s.rngState !== undefined) this.rng.setState(s.rngState);
    else this.rng = mulberry32(this.cfg.seed + this.steps);
  }
}

/* ------------------------------------------------------- split & corpus --- */
export function splitCorpus(texts: string[], seed: number): SplitData {
  // Duplicate phrases must not land in both train and test. Keep the first
  // occurrence, then make a deterministic shuffle of the unique examples.
  const byNormalizedText = new Map<string, string>();
  for (const text of texts) {
    const trimmed = text.trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase().replace(/ё/g, "е").replace(/\s+/g, " ");
    if (!byNormalizedText.has(key)) byNormalizedText.set(key, trimmed);
  }
  const unique = [...byNormalizedText.values()];
  const rng = mulberry32(seed);
  const arr = unique.slice();
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  const n = arr.length;
  if (n === 0) return { train: [], val: [], test: [] };
  if (n === 1) return { train: arr.slice(), val: [], test: [] };
  if (n === 2) return { train: arr.slice(0, 1), val: arr.slice(1), test: [] };

  // For three or more examples, reserve at least one item for each holdout
  // split. This avoids silently reporting an empty val/test set as zero loss.
  const nVal = Math.max(1, Math.floor(n * 0.15));
  const nTest = Math.max(1, Math.floor(n * 0.15));
  const nTrain = Math.max(1, n - nVal - nTest);
  return {
    train: arr.slice(0, nTrain),
    val: arr.slice(nTrain, nTrain + nVal),
    test: arr.slice(nTrain + nVal, nTrain + nVal + nTest),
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
  out["финальная нормализация · γ"] = d(a.lnfg, b.lnfg);
  out["финальная нормализация · β"] = d(a.lnfb, b.lnfb);
  b.layers.forEach((l, i) => {
    const o = a.layers[i];
    out[`слой ${i + 1} · Q,K,V`] = Math.max(d(o.Wq, l.Wq), d(o.Wk, l.Wk), d(o.Wv, l.Wv));
    out[`слой ${i + 1} · Q,K,V · смещения`] = Math.max(d(o.bq, l.bq), d(o.bk, l.bk), d(o.bv, l.bv));
    out[`слой ${i + 1} · выход внимания`] = d(o.Wo, l.Wo);
    out[`слой ${i + 1} · выход внимания · смещение`] = d(o.bo, l.bo);
    out[`слой ${i + 1} · FFN`] = Math.max(d(o.W1, l.W1), d(o.W2, l.W2));
    out[`слой ${i + 1} · FFN · смещения`] = Math.max(d(o.b1, l.b1), d(o.b2, l.b2));
    out[`слой ${i + 1} · нормы`] = Math.max(
      d(o.ln1g, l.ln1g), d(o.ln1b, l.ln1b), d(o.ln2g, l.ln2g), d(o.ln2b, l.ln2b),
    );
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
    out[`слой ${i + 1} · Q,K,V · смещения`] = normOf(l.bq, l.bk, l.bv);
    out[`слой ${i + 1} · выход внимания`] = frobenius(l.Wo);
    out[`слой ${i + 1} · выход внимания · смещение`] = frobenius([l.bo]);
    out[`слой ${i + 1} · FFN`] = normOf(l.W1, l.W2);
    out[`слой ${i + 1} · FFN · смещения`] = normOf(l.b1, l.b2);
    out[`слой ${i + 1} · нормы`] = normOf(l.ln1g, l.ln1b, l.ln2g, l.ln2b);
  });
  return out;
}

/** Preview one real Adam step for explicit input/target pairs. */
export function previewUpdatePairs(net: GPTNet, ids: number[], targets: number[]) {
  if (ids.length === 0 || targets.length === 0) {
    const grads = likeParams(net.params);
    return { grads, loss: NaN, deltas: maxDelta(net.params, net.params), lossAfter: NaN };
  }
  const cache = net.forward(ids);
  const { grads, loss } = backward(net.params, net.cfg, cache, targets);
  const clone = cloneParams(net.params);
  const state: AdamState = { m: cloneParams(net.adam.m), v: cloneParams(net.adam.v), step: net.adam.step };
  adamStep(clone, grads, state, net.cfg.lr);
  const deltas = maxDelta(net.params, clone);
  const after = forward(clone, net.cfg, ids);
  return { grads, loss, deltas, lossAfter: lossOf(after, targets) };
}

/** What one real Adam step would change, without changing the model. */
export function previewUpdate(net: GPTNet, text: string) {
  const { ids, targets } = net.pairs(text);
  return previewUpdatePairs(net, ids, targets);
}

export { bpeEncode };
