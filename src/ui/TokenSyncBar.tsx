import type { InferenceFlow } from "../sim/flow";
import { tokenLabel } from "../sim/flow";
import { fmt } from "../sim/math";
import { TOKEN_SELECT_CLASS } from "../tokenSelection";

function tokenWords(flow: InferenceFlow): number[] {
  const result: number[] = [];
  let word = 0;
  let hasContent = false;
  for (const token of flow.tokens) {
    if (token === "<bos>" || token === "<eos>") {
      result.push(-1);
      continue;
    }
    if (token === "Ġ") {
      if (hasContent) word += 1;
      hasContent = false;
      result.push(-1);
      continue;
    }
    if (token.startsWith("Ġ")) {
      if (hasContent) word += 1;
      hasContent = true;
      result.push(word);
      continue;
    }
    hasContent = true;
    result.push(word);
  }
  return result;
}

/** Original casing is retained here; BPE normalization remains in the model. */
export function PhraseText({
  flow,
  selectedToken,
  onTokenSelect,
}: {
  flow: InferenceFlow;
  selectedToken: number;
  onTokenSelect: (index: number) => void;
}) {
  const parts = flow.text.trim().split(/(\s+)/).filter(Boolean);
  const owners = tokenWords(flow);
  const firstTokenForWord = new Map<number, number>();
  owners.forEach((word, index) => {
    if (word >= 0 && !firstTokenForWord.has(word)) firstTokenForWord.set(word, index);
  });
  const selectedIndex = Math.max(0, Math.min(selectedToken, flow.tokens.length - 1));
  const selectedWord = owners[selectedIndex] ?? -1;
  let wordIndex = 0;
  return (
    <p className="phrase-text flex flex-wrap items-center gap-1 font-sans text-[12px] leading-relaxed" aria-label="Исходная фраза с выбранным словом" data-phrase-text>
      <span className="text-slate-500">«</span>
      {parts.map((part, index) => {
        if (/^\s+$/.test(part)) return <span key={index} className="text-slate-500">{part}</span>;
        const currentWord = wordIndex++;
        const selected = currentWord === selectedWord;
        const firstToken = firstTokenForWord.get(currentWord) ?? 0;
        return (
          <button
            type="button"
            key={`${part}-${index}`}
            data-phrase-word={currentWord}
            data-phrase-word-selected={selected ? "true" : undefined}
            aria-pressed={selected}
            onClick={() => onTokenSelect(firstToken)}
            className={`rounded px-1.5 py-0.5 font-semibold ${selected ? TOKEN_SELECT_CLASS : "text-slate-200 hover:bg-white/5"}`}
          >
            {part}
          </button>
        );
      })}
      <span className="text-slate-500">»</span>
    </p>
  );
}

/** A small, shared source of truth for token selection, IDs and embeddings. */
export function TokenSyncBar({
  flow,
  selectedToken,
  onTokenSelect,
  compact = false,
}: {
  flow: InferenceFlow;
  selectedToken: number;
  onTokenSelect: (index: number) => void;
  compact?: boolean;
}) {
  const index = Math.max(0, Math.min(selectedToken, flow.tokens.length - 1));
  const embedding = flow.embeddings[index] ?? [];
  const position = flow.positions[index] ?? [];
  const combined = flow.x0[index] ?? [];
  const values = (vector: number[]) => vector.slice(0, 2).map((value) => fmt(value, 3)).join(", ");
  return (
    <div className={`token-sync-bar flex w-full items-center gap-1.5 border-t border-white/10 pt-2 ${compact ? "token-sync-bar--compact flex-nowrap overflow-x-auto" : "flex-wrap"}`} data-token-sync data-selected-token-id={flow.ids[index]}>
      {!compact && <PhraseText flow={flow} selectedToken={index} onTokenSelect={onTokenSelect} />}
      <span className="token-sync-label mr-1 shrink-0 text-[10px] font-semibold uppercase tracking-[0.1em] text-slate-500">Токен во всех представлениях</span>
      {flow.tokens.map((token, tokenIndex) => (
        <button
          key={`${token}-${tokenIndex}`}
          type="button"
          data-sync-token={tokenIndex}
          data-token-id={flow.ids[tokenIndex]}
          data-token-label={tokenLabel(token)}
          data-token-selected={index === tokenIndex ? "true" : "false"}
          aria-pressed={index === tokenIndex}
          onClick={() => onTokenSelect(tokenIndex)}
          className={`shrink-0 rounded-md border px-2 py-1 font-mono text-[10px] ${index === tokenIndex ? TOKEN_SELECT_CLASS : "border-white/10 bg-white/5 text-slate-400"}`}
        >
          {tokenLabel(token)} <span className="opacity-60">#{flow.ids[tokenIndex]}</span>
        </button>
      ))}
      <span className={`${compact ? "ml-auto shrink-0 whitespace-nowrap" : "mt-1 max-w-full break-words"} font-mono text-[10px] text-violet-200`} data-selected-embedding data-embedding-values={embedding.join(",")} data-position-values={position.join(",")} data-combined-values={combined.join(",")}>
        выбран #{flow.ids[index]} · E[id][:2] [{values(embedding)}] · P[pos][:2] [{values(position)}] · E+P[:2] [{values(combined)}] · d_model={embedding.length}
      </span>
    </div>
  );
}
