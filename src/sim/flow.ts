import { bpeTokens } from "./bpe";
import { forward, recentWindow, type GPTNet, type GPTParams, type GPTTrace } from "./transformer";
import { matmul, transpose } from "./linalg";
import type { Mat, Vec } from "./math";

/** The public, target-free part of a layer trace used by the visual lessons. */
export type InferenceLayer = GPTTrace["layers"][number];

/** A real inference pass, split into the values shown by the visual flow.
 *
 * Unlike GPTTrace, this object deliberately has no targets, loss or accuracy.
 * The caller can therefore use it for inference without exposing a teacher-forcing
 * answer to the model or accidentally presenting it as an inference input.
 */
export interface InferenceFlow {
  text: string;
  ids: number[];
  tokens: string[];
  embeddings: Mat;
  positions: Mat;
  x0: Mat;
  probs: Vec;
  logits: Vec;
  /** All rows are predictions; targets are not stored in this flow. */
  probsByPosition: Mat;
  logitsByPosition: Mat;
  candidates: { id: number; token: string; prob: number }[];
  attention: Mat[];
  layers: InferenceLayer[];
}

function publicLayers(
  net: GPTNet,
  cache: ReturnType<typeof forward>,
): InferenceLayer[] {
  const dk = net.cfg.dModel / net.cfg.nHeads;
  return cache.layers.map((layer) => {
    const scoresRaw = Array.from({ length: net.cfg.nHeads }, (_, head) => {
      const start = head * dk;
      const Qh = layer.Q.map((row) => row.slice(start, start + dk));
      const Kh = layer.K.map((row) => row.slice(start, start + dk));
      return matmul(Qh, transpose(Kh)).map((row) => row.map((value) => value / Math.sqrt(dk)));
    });
    return {
      ln1Out: layer.a,
      Q: layer.Q,
      K: layer.K,
      V: layer.V,
      scoresRaw,
      scoresMasked: layer.scores,
      attn: layer.attn,
      attnConcat: layer.O,
      attnOut: layer.attnOut,
      afterRes1: layer.xMid,
      ln2Normalized: layer.ln2.xhat,
      ln2Out: layer.b,
      ffHidden: layer.g,
      ffOut: layer.f2,
      out: layer.xOut,
    };
  });
}

/**
 * Build a flow from explicit token ids. This is useful for teacher-forcing:
 * the ids contain the model input, while targets remain a separate argument
 * in the training code and are not part of this object.
 */
export function inferenceFlowFromIds(
  net: GPTNet,
  ids: number[],
  params: GPTParams = net.params,
  text = net.decode(ids),
): InferenceFlow {
  const contextIds = recentWindow(ids, net.cfg.maxLen);
  const cache = forward(params, net.cfg, contextIds);
  const last = cache.probs.length - 1;
  const layers = publicLayers(net, cache);
  const embeddings = contextIds.map((id) => params.E[id].slice());
  const positions = contextIds.map((_, position) => params.P[position].slice());
  const x0 = embeddings.map((row, position) =>
    row.map((value, dimension) => value + positions[position][dimension]),
  );
  return {
    text,
    ids: contextIds,
    tokens: bpeTokens(net.bpe, contextIds),
    embeddings,
    positions,
    x0,
    probs: cache.probs[last],
    logits: cache.logits[last],
    probsByPosition: cache.probs,
    logitsByPosition: cache.logits,
    candidates: net.topCandidates(cache.probs[last], 5),
    attention: layers[layers.length - 1]?.attn ?? [],
    layers,
  };
}

/** Use the inference prefix (BOS, but no artificial EOS), just like generation. */
export function inferenceFlow(net: GPTNet, text: string): InferenceFlow {
  const ids = recentWindow(net.encodePrefix(text), net.cfg.maxLen);
  return inferenceFlowFromIds(net, ids, net.params, text);
}

export function tokenLabel(token: string): string {
  return token.replace(/Ġ/g, "␣");
}
