import { bpeTokens } from "./bpe";
import type { GPTNet } from "./transformer";
import type { Mat, Vec } from "./math";

/** A real inference pass, split into the values shown by the visual flow. */
export interface InferenceFlow {
  text: string;
  ids: number[];
  tokens: string[];
  embeddings: Mat;
  positions: Mat;
  x0: Mat;
  probs: Vec;
  logits: Vec;
  candidates: { id: number; token: string; prob: number }[];
  attention: Mat[];
}

/**
 * Use the inference prefix (BOS, but no artificial EOS), just like generation.
 * The training trace is deliberately different: it also contains target tokens.
 */
export function inferenceFlow(net: GPTNet, text: string): InferenceFlow {
  const distribution = net.nextDistribution(text);
  const cache = net.forward(distribution.ids);
  const lastLayer = cache.layers[cache.layers.length - 1];
  const embeddings = distribution.ids.map((id) => net.params.E[id].slice());
  const positions = distribution.ids.map((_, position) => net.params.P[position].slice());
  const x0 = embeddings.map((row, position) =>
    row.map((value, dimension) => value + positions[position][dimension]),
  );

  return {
    text,
    ids: distribution.ids,
    tokens: bpeTokens(net.bpe, distribution.ids),
    embeddings,
    positions,
    x0,
    probs: distribution.probs,
    logits: distribution.logits,
    candidates: net.topCandidates(distribution.probs, 5),
    attention: lastLayer ? lastLayer.attn : [],
  };
}

export function tokenLabel(token: string): string {
  return token.replace(/Ġ/g, "␣");
}
