/**
 * Учебный BPE-токенизатор в стиле GPT-2:
 * пробел заменяется маркером «Ġ», затем текст разбивается на символы,
 * и жадно применяются выученные слияния (по порядку их частоты в корпусе).
 *
 * Токенизатор полностью детерминирован: одинаковый training corpus и размер
 * словаря всегда дают один и тот же словарь и одни и те же ID. Регистр и `ё`
 * нормализуются; неизвестные части обозначаются `<unk>`.
 */

export const BOS = "<bos>";
export const EOS = "<eos>";
export const UNK = "<unk>";
export const SPACE = "Ġ";

export interface BpeModel {
  vocab: Map<string, number>;
  merges: [string, string][];
  vocabSize: number;
}

function normalize(text: string): string {
  // Keep training and inference in the same normalized space. The original
  // casing is intentionally not part of this small educational vocabulary.
  return text
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/ /g, SPACE);
}

function pairKey(a: string, b: string) {
  return `${a}${b}`;
}

/** Learn merges from a corpus. Deterministic: ties broken by the pair itself. */
export function trainBpe(texts: string[], vocabSize: number): BpeModel {
  const vocab = new Map<string, number>();
  const add = (s: string) => {
    if (!vocab.has(s)) vocab.set(s, vocab.size);
  };
  add(BOS);
  add(EOS);
  add(UNK);

  // base symbols: every character that appears, in code-point order
  const chars = new Set<string>();
  for (const t of texts) for (const ch of normalize(t)) chars.add(ch);
  for (const ch of [...chars].sort()) add(ch);

  // Word frequencies over the supplied training corpus only.
  const freq = new Map<string, number>();
  for (const t of texts) {
    for (const w of normalize(t).split(/(?=Ġ)/)) {
      if (w) freq.set(w, (freq.get(w) ?? 0) + 1);
    }
  }
  const words = [...freq.entries()].map(([w, f]) => ({ parts: [...w], f }));

  const merges: [string, string][] = [];
  while (vocab.size < vocabSize) {
    const counts = new Map<string, number>();
    for (const { parts, f } of words) {
      for (let i = 0; i + 1 < parts.length; i++) {
        const k = pairKey(parts[i], parts[i + 1]);
        counts.set(k, (counts.get(k) ?? 0) + f);
      }
    }
    if (counts.size === 0) break;
    let best = "";
    let bestCount = -1;
    for (const [k, c] of counts) {
      if (c > bestCount || (c === bestCount && k < best)) {
        best = k;
        bestCount = c;
      }
    }
    const [a, b] = best.split("");
    const merged = a + b;
    if (vocab.has(merged)) break;
    merges.push([a, b]);
    add(merged);
    for (const w of words) {
      const next: string[] = [];
      for (let i = 0; i < w.parts.length; i++) {
        if (i + 1 < w.parts.length && w.parts[i] === a && w.parts[i + 1] === b) {
          next.push(merged);
          i++;
        } else next.push(w.parts[i]);
      }
      w.parts = next;
    }
  }
  return { vocab, merges, vocabSize: vocab.size };
}

export function bpeEncode(model: BpeModel, text: string): number[] {
  const rank = new Map<string, number>();
  model.merges.forEach(([a, b], i) => rank.set(pairKey(a, b), i));
  const ids: number[] = [];
  // split before each space marker, so "Ġкот" stays one chunk and spaces survive decoding
  for (const word of normalize(text).split(/(?=Ġ)/)) {
    if (!word) continue;
    let parts = [...word];
    for (;;) {
      let bestRank = Infinity;
      let bestAt = -1;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = rank.get(pairKey(parts[i], parts[i + 1]));
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestAt = i;
        }
      }
      if (bestAt < 0) break;
      parts = [
        ...parts.slice(0, bestAt),
        parts[bestAt] + parts[bestAt + 1],
        ...parts.slice(bestAt + 2),
      ];
    }
    for (const p of parts) {
      ids.push(model.vocab.get(p) ?? model.vocab.get(UNK) ?? 0);
    }
  }
  return ids;
}

export function bpeDecode(model: BpeModel, ids: number[]): string {
  const inv = new Map<number, string>();
  model.vocab.forEach((id, s) => inv.set(id, s));
  let out = "";
  for (const id of ids) {
    const s = inv.get(id);
    if (s === BOS || s === EOS) continue;
    // UNK is information too: never silently delete an unknown input token.
    out += s === undefined || s === UNK ? UNK : s;
  }
  return out.replace(/Ġ/g, " ").trim();
}

export function bpeTokens(model: BpeModel, ids: number[]): string[] {
  const inv = new Map<number, string>();
  model.vocab.forEach((id, s) => inv.set(id, s));
  return ids.map((id) => inv.get(id) ?? UNK);
}

/** Full sequence for language modelling: <bos> … <eos>. */
export function encodeSequence(model: BpeModel, text: string): number[] {
  const bos = model.vocab.get(BOS) ?? 0;
  const eos = model.vocab.get(EOS) ?? 0;
  return [bos, ...bpeEncode(model, text), eos];
}
