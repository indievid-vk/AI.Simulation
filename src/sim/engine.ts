import {
  type Mat,
  type MutableRng,
  type Vec,
  addIn,
  addIn2,
  affine,
  argmax,
  clone,
  clone2,
  dot,
  fmt,
  fmtVec,
  hash32,
  matTvec,
  matVec,
  meanRows,
  mul,
  mulberry32,
  norm,
  norm2,
  oneHot,
  outer,
  randn,
  randn2,
  relu,
  reluMask,
  scaleIn,
  softmax,
  zeros,
  zeros2,
} from "./math";

export const EMBED_DIM = 8;
export const HIDDEN = 12;
export const DEFAULT_LR = 0.18;
export const MAX_TOKENS = 12;

export interface Token {
  text: string;
  id: number;
  oov: boolean;
  embedding: Vec;
}

export interface Example {
  id: string;
  text: string;
  label: string;
}

export interface Gradients {
  dW1: Mat;
  db1: Vec;
  dW2: Mat;
  db2: Vec;
  dE: Map<number, Vec>;
}

export interface Trace {
  phrase: string;
  label: string;
  tokens: Token[];
  pooled: Vec;
  hiddenPre: Vec;
  hidden: Vec;
  logits: Vec;
  probs: Vec;
  classes: string[];
  trueIndex: number;
  predIndex: number;
  oneHot: Vec;
  loss: number;
  grad: Gradients;
  gradW1: number;
  gradW2: number;
  gradE: number;
  dz2: Vec;
  lr: number;
  correct: boolean;
}

export interface EvalResult {
  acc: number;
  meanLoss: number;
  n: number;
}

export function tokenize(text: string): string[] {
  const t = text.toLowerCase().replace(/ё/g, "е").trim();
  const parts = t.match(/[a-zа-я0-9]+/gi);
  if (!parts || parts.length === 0) return ["<пусто>"];
  return parts.slice(0, MAX_TOKENS);
}

export class TinyNet {
  vocab: Map<string, number> = new Map();
  invVocab: string[] = [];
  classes: string[] = [];
  E: Mat = [];
  W1: Mat = [];
  b1: Vec = [];
  W2: Mat = [];
  b2: Vec = [];
  lr = DEFAULT_LR;
  seed: number;
  private rng: MutableRng;
  steps = 0;

  constructor(classes: string[], seed = 7) {
    this.seed = seed;
    this.rng = mulberry32(seed);
    this.classes = classes.slice();
    this.initCore();
    this.initHead();
    this.addToken("<unk>", true);
    this.addToken("<пусто>", true);
  }

  private initCore() {
    const d = EMBED_DIM;
    const h = HIDDEN;
    this.W1 = randn2(this.rng, h, d, Math.sqrt(2 / (d + h)));
    this.b1 = zeros(h);
  }

  private initHead() {
    const h = HIDDEN;
    const c = Math.max(1, this.classes.length);
    this.W2 = randn2(this.rng, c, h, Math.sqrt(2 / (h + c)));
    this.b2 = zeros(c);
  }

  setClasses(classes: string[]) {
    const prev = this.classes.slice();
    this.classes = classes.slice();
    const c = Math.max(1, this.classes.length);
    const h = HIDDEN;
    const W2 = zeros2(c, h);
    const b2 = zeros(c);
    for (let i = 0; i < c; i++) {
      const old = prev.indexOf(this.classes[i]);
      if (old >= 0 && old < this.W2.length) {
        W2[i] = clone(this.W2[old]);
        b2[i] = this.b2[old];
      } else {
        W2[i] = randn(this.rng, h, Math.sqrt(2 / (h + c)));
      }
    }
    this.W2 = W2;
    this.b2 = b2;
  }

  reset(seed = this.seed) {
    this.seed = seed;
    this.rng = mulberry32(seed);
    this.vocab = new Map();
    this.invVocab = [];
    this.E = [];
    this.steps = 0;
    this.initCore();
    this.initHead();
    this.addToken("<unk>", true);
    this.addToken("<пусто>", true);
  }

  private addToken(text: string, special = false): number {
    const existing = this.vocab.get(text);
    if (existing !== undefined) return existing;
    const id = this.invVocab.length;
    this.vocab.set(text, id);
    this.invVocab.push(text);
    const rng = mulberry32(hash32(text) ^ this.seed ^ (special ? 0x9e3779b9 : 0));
    this.E.push(randn(rng, EMBED_DIM, 0.35));
    return id;
  }

  /** Add words to the training vocabulary explicitly; never call this from eval. */
  learn(text: string): void {
    for (const word of tokenize(text)) this.addToken(word);
  }

  /** Encode without mutating the vocabulary. Unknown words share the UNK row. */
  encode(text: string): Token[] {
    const unk = this.vocab.get("<unk>") ?? 0;
    return tokenize(text).map((w) => {
      const known = this.vocab.get(w);
      const id = known ?? unk;
      return {
        text: w,
        id,
        oov: known === undefined,
        embedding: this.E[id] ? clone(this.E[id]) : zeros(EMBED_DIM),
      };
    });
  }

  classIndex(label: string): number {
    return this.classes.indexOf(label);
  }

  forwardTrace(text: string, label: string): Trace {
    const trueIndex = this.classIndex(label);
    if (trueIndex < 0) throw new RangeError(`Unknown class label: ${JSON.stringify(label)}`);
    const tokens = this.encode(text);
    const embs = tokens.map((t) => this.E[t.id] ?? zeros(EMBED_DIM));
    const pooled = meanRows(embs);
    const hiddenPre = affine(this.W1, pooled, this.b1);
    const hidden = relu(hiddenPre);
    const logits = affine(this.W2, hidden, this.b2);
    const probs = softmax(logits);
    const predIndex = argmax(probs);
    const pTrue = Math.max(1e-12, probs[trueIndex] ?? 1e-12);
    const loss = -Math.log(pTrue);

    const dz2 = clone(probs);
    dz2[trueIndex] -= 1;
    const dW2 = outer(dz2, hidden);
    const db2 = clone(dz2);
    const dHidden = matTvec(this.W2, dz2);
    const dz1 = mul(dHidden, reluMask(hiddenPre));
    const dW1 = outer(dz1, pooled);
    const db1 = clone(dz1);
    const dPooled = matTvec(this.W1, dz1);
    const dE = new Map<number, Vec>();
    const invT = 1 / Math.max(1, tokens.length);
    for (const tok of tokens) {
      const acc = dE.get(tok.id) ?? zeros(EMBED_DIM);
      addIn(acc, dPooled, invT);
      dE.set(tok.id, acc);
    }

    let gE = 0;
    dE.forEach((v) => {
      gE += norm(v) ** 2;
    });

    return {
      phrase: text,
      label,
      tokens: tokens.map((t) => ({ ...t, embedding: clone(t.embedding) })),
      pooled,
      hiddenPre,
      hidden,
      logits,
      probs,
      classes: this.classes.slice(),
      trueIndex,
      predIndex,
      oneHot: oneHot(trueIndex, this.classes.length),
      loss,
      grad: { dW1, db1, dW2, db2, dE },
      gradW1: norm2(dW1),
      gradW2: norm2(dW2),
      gradE: Math.sqrt(gE),
      dz2,
      lr: this.lr,
      correct: predIndex === trueIndex,
    };
  }

  apply(grad: Gradients) {
    // Clip the gradient, not the weights. In particular, a zero gradient must
    // be a true no-op even when the current weights happen to be large.
    let squaredNorm = norm2(grad.dW1) ** 2 + norm(grad.db1) ** 2 +
      norm2(grad.dW2) ** 2 + norm(grad.db2) ** 2;
    grad.dE.forEach((g) => {
      squaredNorm += norm(g) ** 2;
    });
    if (squaredNorm === 0) return;
    const clip = squaredNorm > 144 ? 12 / Math.sqrt(squaredNorm) : 1;
    const eta = -this.lr * clip;
    addIn2(this.W1, grad.dW1, eta);
    addIn(this.b1, grad.db1, eta);
    addIn2(this.W2, grad.dW2, eta);
    addIn(this.b2, grad.db2, eta);
    grad.dE.forEach((g, id) => {
      if (this.E[id]) addIn(this.E[id], g, eta);
    });
    this.steps += 1;
  }

  trainOne(text: string, label: string): Trace {
    if (this.classIndex(label) < 0) throw new RangeError(`Unknown class label: ${JSON.stringify(label)}`);
    this.learn(text);
    const tr = this.forwardTrace(text, label);
    this.apply(tr.grad);
    return tr;
  }

  evaluate(data: Example[]): EvalResult {
    if (data.length === 0) return { acc: NaN, meanLoss: NaN, n: 0 };
    let ok = 0;
    let loss = 0;
    for (const ex of data) {
      const tr = this.forwardTrace(ex.text, ex.label);
      if (tr.correct) ok += 1;
      loss += tr.loss;
    }
    return { acc: ok / data.length, meanLoss: loss / data.length, n: data.length };
  }

  snapshot(): string {
    return JSON.stringify({
      vocab: this.invVocab,
      classes: this.classes,
      E: this.E,
      W1: this.W1,
      b1: this.b1,
      W2: this.W2,
      b2: this.b2,
      lr: this.lr,
      steps: this.steps,
      seed: this.seed,
      rngState: this.rng.getState(),
    });
  }

  restore(raw: string) {
    const s = JSON.parse(raw) as {
      vocab: string[];
      classes: string[];
      E: Mat;
      W1: Mat;
      b1: Vec;
      W2: Mat;
      b2: Vec;
      lr: number;
      steps: number;
      seed: number;
      rngState?: number;
    };
    this.invVocab = s.vocab;
    this.vocab = new Map(s.vocab.map((w: string, i: number) => [w, i]));
    this.classes = s.classes;
    this.E = clone2(s.E);
    this.W1 = clone2(s.W1);
    this.b1 = clone(s.b1);
    this.W2 = clone2(s.W2);
    this.b2 = clone(s.b2);
    this.lr = s.lr;
    this.steps = s.steps;
    this.seed = s.seed;
    this.rng = mulberry32(s.seed);
    if (s.rngState !== undefined) this.rng.setState(s.rngState);
  }
}

export function liveCaption(stageId: number, tr: Trace | null): string {
  if (!tr) {
    const fallback = [
      "(X, y) ~ D",
      "w → id",
      "x = E[id]",
      "σ(Wx+b)",
      "L = −ln p",
      "∇W = ∂L/∂W",
      "W ← W−η∇W",
      "snapshot()/restore()",
    ];
    return fallback[stageId - 1] ?? "";
  }
  switch (stageId) {
    case 1: {
      const clip = tr.phrase.length > 18 ? tr.phrase.slice(0, 16) + "…" : tr.phrase;
      return `X: «${clip}»`;
    }
    case 2:
      return `${tr.tokens.length} ток.  «${tr.tokens[0]?.text ?? ""}»→#${tr.tokens[0]?.id ?? 0}`;
    case 3:
      return `x̄ = ${fmtVec(tr.pooled, 3, 2)}`;
    case 4: {
      const p = tr.probs[tr.predIndex] ?? 0;
      return `${tr.classes[tr.predIndex]} ${Math.round(p * 100)}%`;
    }
    case 5:
      return `L = ${fmt(tr.loss)}   p*=${fmt(tr.probs[tr.trueIndex], 2)}`;
    case 6: {
      let squared = norm2(tr.grad.dW1) ** 2 + norm(tr.grad.db1) ** 2 +
        norm2(tr.grad.dW2) ** 2 + norm(tr.grad.db2) ** 2;
      tr.grad.dE.forEach((g) => {
        squared += norm(g) ** 2;
      });
      return `‖∇θ‖ ${fmt(Math.sqrt(squared), 2)}`;
    }
    case 7:
      return `η=${fmt(tr.lr, 2)}  optimizer: SGD`;
    case 8:
      return tr.correct ? "eval()  верно" : "eval()  ошибка";
    default:
      return "";
  }
}

export interface EmbedPoint {
  word: string;
  x: number;
  y: number;
  active: boolean;
}

export interface SpacePoint {
  id: string;
  text: string;
  label: string;
  x: number;
  y: number;
  z: number;
  highlight: boolean;
  /** full 8-D vector of the phrase */
  vec: Vec;
  /** current phrase that is not part of the dataset */
  extra: boolean;
}

/**
 * 3-D projection (PCA onto 3 principal axes) of *example* embeddings:
 * each training pair is mean-pooled to a vector, then projected.
 */
export function exampleSpace(net: TinyNet, data: Example[], current: Trace | null): SpacePoint[] {
  const vectors: Vec[] = [];
  const meta: Example[] = [];
  const outside =
    current && !data.some((d) => d.text === current.phrase && d.label === current.label)
      ? { id: "current", text: current.phrase, label: current.label }
      : null;
  for (const ex of outside ? [...data, outside] : data) {
    // Use the same read-only encoding as the network. OOV words map to UNK;
    // they must not disappear from the plot or grow the vocabulary here.
    const rows = net.encode(ex.text)
      .map((token) => net.E[token.id])
      .filter((row): row is Vec => Boolean(row));
    if (rows.length === 0) continue;
    vectors.push(meanRows(rows));
    meta.push(ex);
  }
  if (vectors.length === 0) return [];

  const proj = pca3(vectors);
  const curKey = current ? `${current.phrase}::${current.label}` : "";
  return meta.map((ex, i) => ({
    id: ex.id,
    text: ex.text,
    label: ex.label,
    x: proj[i].x,
    y: proj[i].y,
    z: proj[i].z,
    highlight: `${ex.text}::${ex.label}` === curKey,
    vec: vectors[i],
    extra: ex === outside,
  }));
}

/** PCA projection onto 3 axes, each coordinate normalised to [-1, 1]. */
export function pca3(X: Mat): { x: number; y: number; z: number }[] {
  const n = X.length;
  if (n === 0) return [];
  const d = X[0].length;
  if (n < 2) return X.map(() => ({ x: 0, y: 0, z: 0 }));

  const mean = zeros(d);
  for (const r of X) addIn(mean, r);
  scaleIn(mean, 1 / n);
  const C = X.map((r) => r.map((v, i) => v - mean[i]));

  const cov = zeros2(d, d);
  for (const r of C) {
    for (let i = 0; i < d; i++) {
      const ri = r[i];
      for (let j = 0; j < d; j++) cov[i][j] += (ri * r[j]) / n;
    }
  }

  const axes: Vec[] = [];
  let M = cov.map((row) => row.slice());
  for (let k = 0; k < 3 && k < d; k++) {
    const v = powerAxis(M, 31 + k * 17);
    const big = v.reduce((m, c) => (Math.abs(c) > Math.abs(m) ? c : m), 0);
    if (big < 0) scaleIn(v, -1);
    axes.push(v);
    const lam = dot(v, matVec(M, v));
    M = M.map((row, i) => row.map((val, j) => val - lam * v[i] * v[j]));
  }
  while (axes.length < 3) axes.push(zeros(d));

  let maxAbs = 1e-9;
  const raw = C.map((r) => {
    const p = {
      x: dot(r, axes[0]),
      y: dot(r, axes[1]),
      z: dot(r, axes[2]),
    };
    maxAbs = Math.max(maxAbs, Math.abs(p.x), Math.abs(p.y), Math.abs(p.z));
    return p;
  });
  return raw.map((p) => ({
    x: p.x / maxAbs,
    y: p.y / maxAbs,
    z: p.z / maxAbs,
  }));
}

function powerAxis(M: Mat, seed: number): Vec {
  const d = M.length;
  if (d === 0) return [];
  const rng = mulberry32(seed);
  let v = randn(rng, d, 1);
  for (let k = 0; k < 60; k++) {
    v = matVec(M, v);
    const len = norm(v) || 1e-9;
    scaleIn(v, 1 / len);
  }
  return v;
}

/** PCA-projection of the embedding table onto a plane, normalised to [-1, 1]. */
export function pca2(E: Mat): { x: number; y: number }[] {
  const n = E.length;
  if (n === 0) return [];
  const d = E[0].length;
  if (n < 2) return [{ x: 0, y: 0 }];

  const mean = zeros(d);
  for (const r of E) addIn(mean, r);
  scaleIn(mean, 1 / n);
  const X = E.map((r) => r.map((v, i) => v - mean[i]));

  const cov = zeros2(d, d);
  for (const r of X) {
    for (let i = 0; i < d; i++) {
      const ri = r[i];
      for (let j = 0; j < d; j++) cov[i][j] += (ri * r[j]) / n;
    }
  }

  const power = powerAxis;

  const v1 = power(cov, 11);
  const lam1 = dot(v1, matVec(cov, v1));
  const M2 = cov.map((row, i) => row.map((v, j) => v - lam1 * v1[i] * v1[j]));
  const v2 = power(M2, 23);

  let maxAbs = 1e-9;
  const pts = X.map((r) => {
    const x = dot(r, v1);
    const y = dot(r, v2);
    maxAbs = Math.max(maxAbs, Math.abs(x), Math.abs(y));
    return { x, y };
  });
  return pts.map((p) => ({ x: p.x / maxAbs, y: p.y / maxAbs }));
}

export function uid() {
  return Math.random().toString(36).slice(2, 9);
}
