import type { ReactNode } from "react";
import type { Trace } from "../sim/engine";
import { fmt, fmtVec } from "../sim/math";
import { Rich } from "./Terms";

export function Pipeline({ trace, stage }: { trace: Trace; stage: number }) {
  const highlight = (n: number) =>
    stage === n ? "border-white/30 bg-white/10" : "border-white/10 bg-white/[0.03]";

  return (
    <div className="pointer-events-auto overflow-x-auto rounded-2xl border border-white/10 bg-[#0a1020]/80 p-2 shadow-2xl backdrop-blur-xl">
      <div className="flex min-w-max items-stretch gap-1.5">
        <Box className={highlight(0)} label="1 · фраза X">
          <span className="block max-w-[180px] truncate text-[12px] text-slate-100" title={trace.phrase}>
            «{trace.phrase}»
          </span>
        </Box>
        <Arrow />
        <Box className={highlight(1)} label="2 · токены (token ids)">
          <div className="grid grid-flow-col grid-rows-2 justify-start gap-1">
            {trace.tokens.map((t) => (
              <span
                key={t.id + t.text}
                className="whitespace-nowrap rounded bg-violet-400/20 px-1.5 py-0.5 font-mono text-[10px] text-violet-100"
                title={`#${t.id}  ${fmtVec(t.embedding)}`}
              >
                {t.text}
                <span className="ml-1 text-[9px] text-violet-300/70">#{t.id}</span>
              </span>
            ))}
          </div>
        </Box>
        <Arrow />
        <Box className={highlight(2)} label="3 · эмбеддинги ℝ⁸">
          <span className="font-mono text-[10px] text-sky-200">{fmtVec(trace.pooled)}</span>
        </Box>
        <Arrow />
        <Box className={highlight(3)} label="4 · softmax">
          <div className="flex gap-2">
            {trace.classes.map((c, i) => (
              <span
                key={c}
                className={`text-[10px] ${i === trace.predIndex ? "font-bold text-cyan-200" : "text-slate-400"}`}
              >
                {c} {Math.round(trace.probs[i] * 100)}%
              </span>
            ))}
          </div>
        </Box>
        <Arrow />
        <Box className={highlight(4)} label="5 · loss">
          {stage < 4 ? (
            <span className="text-[12px] text-slate-500">ещё не посчитан</span>
          ) : (
            <span className="font-mono text-[12px] text-orange-200">{fmt(trace.loss)}</span>
          )}
        </Box>
        <Arrow />
        <Box className={highlight(5)} label="y · метка">
          {stage < 4 ? (
            <span
              className="flex items-center gap-1 text-[11px] text-amber-300"
              title="Метка хранится в датасете, но скрыта от модели до блока 5 (Loss)"
            >
              🔒 скрыто
            </span>
          ) : (
            <span className="text-[12px] text-emerald-300">
              {trace.label}
              {trace.correct ? (
                <span className="ml-1 text-[10px] text-emerald-400">✓</span>
              ) : (
                <span className="ml-1 text-[10px] text-rose-300">✗</span>
              )}
            </span>
          )}
        </Box>
      </div>
    </div>
  );
}

function Box({
  label,
  children,
  className,
}: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={`rounded-xl border px-2.5 py-1.5 ${className ?? ""}`}>
      <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-500">
        <Rich text={label} />
      </div>
      <div className="mt-0.5">{children}</div>
    </div>
  );
}

function Arrow() {
  return (
    <div className="flex items-center px-0.5 text-slate-600" aria-hidden>
      →
    </div>
  );
}

/** GPT pipeline strip: text → BPE tokens → ids → vectors → logits → next token. */
export function GptPipeline({
  text,
  tokens,
  ids,
  top,
  stage,
}: {
  text: string;
  tokens: string[];
  ids: number[];
  top: { token: string; prob: number }[];
  stage: number;
}) {
  const highlight = (n: number) =>
    stage === n ? "border-white/30 bg-white/10" : "border-white/10 bg-white/[0.03]";
  const show = (t: string) => t.replace(/Ġ/g, "␣");
  return (
    <div className="pointer-events-auto overflow-x-auto rounded-2xl border border-white/10 bg-[#0a1020]/80 p-2 shadow-2xl backdrop-blur-xl">
      <div className="flex min-w-max items-stretch gap-1.5">
        <Box className={highlight(0)} label="1 · текст">
          <span className="block max-w-[180px] truncate text-[12px] text-slate-100" title={text}>
            «{text}»
          </span>
        </Box>
        <Arrow />
        <Box className={highlight(1)} label="2 · BPE-токены">
          <div className="grid grid-flow-col grid-rows-2 justify-start gap-1">
            {tokens.slice(0, 10).map((t, i) => (
              <span key={i} className="whitespace-nowrap rounded bg-purple-400/20 px-1.5 py-0.5 font-mono text-[10px] text-purple-100">
                {show(t)}
              </span>
            ))}
            {tokens.length > 10 && <span className="text-[10px] text-slate-400">+{tokens.length - 10}</span>}
          </div>
        </Box>
        <Arrow />
        <Box className={highlight(2)} label="3 · ID">
          <span className="font-mono text-[10px] text-slate-200">[{ids.slice(0, 8).join(", ")}{ids.length > 8 ? ", …" : ""}]</span>
        </Box>
        <Arrow />
        <Box className={highlight(3)} label="4 · векторы">
          <span className="font-mono text-[10px] text-sky-200">{tokens.length} векторов</span>
        </Box>
        <Arrow />
        <Box className={highlight(4)} label="5 · logits">
          <div className="flex gap-2">
            {top.slice(0, 3).map((c) => (
              <span key={c.token} className="text-[10px] text-slate-300">
                {show(c.token)} {(c.prob * 100).toFixed(0)}%
              </span>
            ))}
          </div>
        </Box>
      </div>
    </div>
  );
}
