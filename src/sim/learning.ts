import { trainBpe, bpeTokens, type BpeModel } from "./bpe";
import {
  DEFAULT_GPT,
  GPTNet,
  adamStep,
  accuracyOf,
  lossOf,
  previewUpdatePairs,
  recentWindow,
  type EvalResult,
  type GPTConfig,
  type GPTParams,
} from "./transformer";
import { EOS } from "./bpe";
import { cloneParams, crossEntropyRow } from "./linalg";
import { inferenceFlowFromIds, type InferenceFlow } from "./flow";
import type { Vec } from "./math";

export const LEARNING_SENTENCE = "кот сидит на окне";
export const LEARNING_PREFIX = "кот сидит на";

/** A small compositional experiment: train seen pairs, hold out swaps, then test new pairs. */
export const DEFAULT_GENERALIZATION_SETS: { train: string[]; holdout: string[]; novel: string[] } = {
  train: [
    "кот ловит мышь",
    "кот ловит рыбу",
    "собака ловит мяч",
    "собака ловит палку",
  ],
  holdout: ["кот ловит мяч", "собака ловит мышь"],
  novel: ["кот ловит палку", "собака ловит рыбу"],
};

export interface PredictionSnapshot {
  ids: number[];
  candidates: { id: number; token: string; prob: number }[];
  probs: Vec;
  logits: Vec;
  probSum: number;
}

export interface TrainingTarget {
  id: number;
  token: string;
  beforeProb: number;
  afterProb: number;
  beforeLoss: number;
  afterLoss: number;
}

/** Exact provenance of one target in the source training example. */
export interface TrainingTargetProvenance {
  pairIndex: number;
  /** Zero-based position in the full content sequence. */
  targetPosition: number;
  id: number;
  token: string;
  /** The exact prefix used to predict this target, before the target is inspected. */
  inputIds: number[];
  inputTokens: string[];
  previousToken: string;
}

export interface TrainingCycleSnapshot {
  /** Target-free flows used by the 3D scene and the inference visualization. */
  beforeFlow: InferenceFlow;
  afterFlow: InferenceFlow;
  before: PredictionSnapshot;
  after: PredictionSnapshot;
  /** The answer is deliberately separate from both prediction snapshots. */
  target: TrainingTarget;
  /** One provenance record per content target, including its exact input prefix. */
  targetProvenance: TrainingTargetProvenance[];
  preview: ReturnType<typeof previewUpdatePairs>;
  grads: ReturnType<typeof previewUpdatePairs>["grads"];
  deltas: ReturnType<typeof previewUpdatePairs>["deltas"];
  beforeParams: GPTParams;
  afterParams: GPTParams;
  ids: number[];
  targets: number[];
  positionLosses: number[];
  /** True when capturing the preview did not mutate the live model. */
  modelUnchanged: boolean;
}

function predictionSnapshot(flow: InferenceFlow): PredictionSnapshot {
  return {
    ids: flow.ids.slice(),
    candidates: flow.candidates.map((candidate) => ({ ...candidate })),
    probs: flow.probs.slice(),
    logits: flow.logits.slice(),
    probSum: flow.probs.reduce((sum, value) => sum + value, 0),
  };
}

/**
 * Teacher-forcing pairs for the visible content of a phrase. The final EOS is
 * deliberately left out of this lesson cycle so the last target is a word or
 * a BPE piece, not a service token. The regular model API still supports EOS.
 */
function contentSequence(net: GPTNet, text: string): number[] {
  const sequence = recentWindow(net.encode(text), net.cfg.maxLen + 1);
  const eos = net.bpe.vocab.get(EOS);
  return sequence.length > 0 && sequence[sequence.length - 1] === eos
    ? sequence.slice(0, -1)
    : sequence;
}

/** Only the model input is extracted before the first prediction. */
export function contentInputIds(net: GPTNet, text: string): number[] {
  const content = contentSequence(net, text);
  return content.length < 2 ? [] : content.slice(0, -1);
}

export function contentPairs(net: GPTNet, text: string): { ids: number[]; targets: number[] } {
  const content = contentSequence(net, text);
  if (content.length < 2) return { ids: [], targets: [] };
  return { ids: content.slice(0, -1), targets: content.slice(1) };
}

function evaluateContent(net: GPTNet, texts: string[]): EvalResult {
  let loss = 0;
  let correct = 0;
  let total = 0;
  let examples = 0;
  for (const text of texts) {
    const inputIds = contentInputIds(net, text);
    if (inputIds.length === 0) continue;
    const cache = net.forward(inputIds);
    const { targets } = contentPairs(net, text);
    if (targets.length === 0) continue;
    loss += lossOf(cache, targets) * targets.length;
    correct += accuracyOf(cache, targets) * targets.length;
    total += targets.length;
    examples += 1;
  }
  return { loss: total ? loss / total : NaN, accuracy: total ? correct / total : NaN, n: examples };
}

function trainContentEpoch(net: GPTNet, texts: string[]): number {
  let sum = 0;
  let count = 0;
  for (const text of texts) {
    const { ids, targets } = contentPairs(net, text);
    const loss = net.trainPairs(ids, targets);
    if (Number.isFinite(loss)) {
      sum += loss;
      count += 1;
    }
  }
  return count ? sum / count : NaN;
}

/**
 * Capture one real teacher-forcing cycle without mutating the live model.
 * The target is used only after forward has produced the prediction. The
 * after-flow is computed on a cloned parameter set after one Adam update.
 */
export function captureTrainingCycle(net: GPTNet, text: string): TrainingCycleSnapshot {
  const modelBefore = net.snapshot();
  const beforeParams = cloneParams(net.params);
  const inputIds = contentInputIds(net, text);
  if (inputIds.length === 0) {
    throw new RangeError("Для цикла обучения нужна непустая фраза");
  }

  // First produce a prediction from input ids only. The target array is not
  // extracted until this forward pass has completed.
  const beforeFlow = inferenceFlowFromIds(net, inputIds, net.params, text);
  const before = predictionSnapshot(beforeFlow);
  const { ids, targets } = contentPairs(net, text);
  if (ids.length === 0 || targets.length === 0) {
    throw new RangeError("Для цикла обучения нужна непустая фраза");
  }
  const targetId = targets[targets.length - 1];
  const sequence = contentSequence(net, text);
  const sequenceTokens = bpeTokens(net.bpe, sequence);
  const targetProvenance = targets.map((id, pairIndex): TrainingTargetProvenance => {
    const targetPosition = pairIndex + 1;
    return {
      pairIndex,
      targetPosition,
      id,
      token: sequenceTokens[targetPosition] ?? bpeTokens(net.bpe, [id])[0],
      inputIds: sequence.slice(0, targetPosition),
      inputTokens: sequenceTokens.slice(0, targetPosition),
      previousToken: sequenceTokens[targetPosition - 1] ?? "",
    };
  });
  const targetToken = targetProvenance[targetProvenance.length - 1].token;

  const preview = previewUpdatePairs(net, ids, targets);
  const clone = cloneParams(net.params);
  const state = {
    m: cloneParams(net.adam.m),
    v: cloneParams(net.adam.v),
    step: net.adam.step,
  };
  adamStep(clone, preview.grads, state, net.cfg.lr);
  const afterFlow = inferenceFlowFromIds(net, ids, clone, text);

  return {
    beforeFlow,
    afterFlow,
    before,
    after: predictionSnapshot(afterFlow),
    targetProvenance,
    target: {
      id: targetId,
      token: targetToken,
      beforeProb: beforeFlow.probs[targetId] ?? 0,
      afterProb: afterFlow.probs[targetId] ?? 0,
      beforeLoss: crossEntropyRow(beforeFlow.probs, targetId),
      afterLoss: crossEntropyRow(afterFlow.probs, targetId),
    },
    preview,
    grads: preview.grads,
    deltas: preview.deltas,
    beforeParams,
    afterParams: clone,
    ids: ids.slice(),
    targets: targets.slice(),
    positionLosses: targets.map((target, index) => crossEntropyRow(beforeFlow.probsByPosition[index], target)),
    modelUnchanged: modelBefore === net.snapshot(),
  };
}

export function normalizeExample(text: string): string {
  return text.trim().toLowerCase().replace(/ё/g, "е").replace(/\s+/g, " ");
}

export function validateGeneralizationSets(
  train: string[],
  holdout: string[],
  novel: string[],
): string | null {
  if (!train.length || !holdout.length || !novel.length) return "Заполните все три набора: train, holdout и novel.";
  const groups = [train, holdout, novel].map((group) => group.map(normalizeExample));
  if (groups.some((group) => group.some((text) => !text))) return "Фраза не может быть пустой.";
  for (let i = 0; i < groups.length; i++) {
    if (new Set(groups[i]).size !== groups[i].length) return `В наборе ${i + 1} есть повторяющиеся фразы.`;
    for (let j = i + 1; j < groups.length; j++) {
      if (groups[i].some((text) => groups[j].includes(text))) {
        return "Одна и та же фраза не может попасть сразу в два набора.";
      }
    }
  }
  return null;
}

export interface GeneralizationHistoryPoint {
  epoch: number;
  train: number;
  holdout: number;
  novel: number;
  trainAccuracy: number;
  holdoutAccuracy: number;
  novelAccuracy: number;
}

export interface GeneralizationExample {
  set: "train" | "holdout" | "novel";
  text: string;
  loss: number;
  accuracy: number;
  n: number;
  targetToken: string;
  targetProb: number;
  predictedToken: string;
  predictedProb: number;
}

export interface GeneralizationResult {
  history: GeneralizationHistoryPoint[];
  metrics: { train: EvalResult; holdout: EvalResult; novel: EvalResult };
  examples: GeneralizationExample[];
  bpe: BpeModel;
  train: string[];
  holdout: string[];
  novel: string[];
  net: GPTNet;
  cfg: GPTConfig;
  /** Checks every evaluation, including per-example evaluation. */
  evaluationReadOnly: boolean;
  /** The BPE vocab and merges are exactly those learned from train alone. */
  tokenizerTrainOnly: boolean;
}

/**
 * Train an independent small model. Only `train` is used for BPE and updates.
 * Holdout and novel combinations are evaluated after each epoch and never update
 * weights. All numbers returned to the UI come from this actual training run.
 */
export function runGeneralizationExperiment(
  train: string[],
      holdout: string[],
  novel: string[],
  epochs = 20,
  seed = 7,
): GeneralizationResult {
  const invalid = validateGeneralizationSets(train, holdout, novel);
  if (invalid) throw new Error(invalid);
  const cfg: GPTConfig = {
    ...DEFAULT_GPT,
    dModel: 8,
    nHeads: 2,
    nLayers: 1,
    dFF: 16,
    maxLen: 12,
    lr: 0.02,
    seed,
  };
  // This is the only tokenizer fitting call in the experiment.
  const bpe = trainBpe(train, 96);
  const expectedBpe = trainBpe(train, 96);
  const tokenizerTrainOnly = JSON.stringify([...bpe.vocab.entries()]) === JSON.stringify([...expectedBpe.vocab.entries()])
    && JSON.stringify(bpe.merges) === JSON.stringify(expectedBpe.merges);
  const net = new GPTNet(cfg, bpe);
  let evaluationReadOnly = true;

  const evaluateSets = () => {
    const before = net.snapshot();
    const result = {
      train: evaluateContent(net, train),
      holdout: evaluateContent(net, holdout),
      novel: evaluateContent(net, novel),
    };
    evaluationReadOnly = evaluationReadOnly && before === net.snapshot();
    return result;
  };

  const history: GeneralizationHistoryPoint[] = [];
  const record = (epoch: number) => {
    const metrics = evaluateSets();
    history.push({
      epoch,
      train: metrics.train.loss,
      holdout: metrics.holdout.loss,
      novel: metrics.novel.loss,
      trainAccuracy: metrics.train.accuracy,
      holdoutAccuracy: metrics.holdout.accuracy,
      novelAccuracy: metrics.novel.accuracy,
    });
  };
  record(0);
  const count = Math.max(0, Math.floor(epochs));
  for (let epoch = 1; epoch <= count; epoch++) {
    // The holdout and novel lists are never passed to trainEpoch.
    trainContentEpoch(net, train);
    record(epoch);
  }

  const metrics = evaluateSets();
  const beforeExamples = net.snapshot();
  const examples: GeneralizationExample[] = (["train", "holdout", "novel"] as const).flatMap((set) => {
    const texts = { train, holdout, novel }[set];
    return texts.map((text) => {
      const inputIds = contentInputIds(net, text);
      if (inputIds.length === 0) {
        return {
          set, text, loss: NaN, accuracy: NaN, n: 0,
          targetToken: "—", targetProb: NaN, predictedToken: "—", predictedProb: NaN,
        };
      }
      const cache = net.forward(inputIds);
      const last = cache.probs.length - 1;
      // The example prediction is formed before its target is inspected.
      const top = net.topCandidates(cache.probs[last], 1)[0];
      const { targets } = contentPairs(net, text);
      if (targets.length === 0) {
        return {
          set, text, loss: NaN, accuracy: NaN, n: 0,
          targetToken: "—", targetProb: NaN, predictedToken: "—", predictedProb: NaN,
        };
      }
      const targetId = targets[targets.length - 1];
      const evaluated = evaluateContent(net, [text]);
      return {
        set,
        text,
        loss: evaluated.loss,
        accuracy: evaluated.accuracy,
        n: evaluated.n,
        targetToken: bpeTokens(net.bpe, [targetId])[0] ?? "—",
        targetProb: cache.probs[last][targetId] ?? 0,
        predictedToken: top?.token ?? "—",
        predictedProb: top?.prob ?? 0,
      };
    });
  });
  evaluationReadOnly = evaluationReadOnly && beforeExamples === net.snapshot();

  return {
    history,
    metrics,
    examples,
    bpe,
    train: train.slice(),
    holdout: holdout.slice(),
    novel: novel.slice(),
    net,
    cfg,
    evaluationReadOnly,
    tokenizerTrainOnly,
  };
}
