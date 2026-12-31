import { useMemo, useState } from "react";
import type { GPTNet, SplitData } from "../sim/transformer";
import { fmt } from "../sim/math";
import { Rich } from "./Terms";

export function GptStudio({
  net,
  text,
  onText,
  splits,
  epoch,
  version,
  onTrain,
  onOpenLab,
}: {
  net: GPTNet;
  text: string;
  onText: (t: string) => void;
  splits: SplitData;
  epoch: number;
  version: number;
  onTrain: (epochs: number) => void;
  onOpenLab: () => void;
}) {
  const [mode, setMode] = useState<"greedy" | "sample">("greedy");
  const [temp, setTemp] = useState(1);
  const [continuation, setContinuation] = useState<string | null>(null);

  const dist = useMemo(() => net.nextDistribution(text), [net, text, version]);
  const top = useMemo(() => net.topCandidates(dist.probs, 5), [net, dist]);
  const evals = useMemo(
    () => ({
      train: net.evaluate(splits.train),
      val: net.evaluate(splits.val),
      test: net.evaluate(splits.test),
    }),
    [net, splits, version],
  );

  const show = (t: string) => t.replace(/Ġ/g, "␣");

  return (
    <div className="pointer-events-auto flex max-h-[42rem] w-[min(calc(100vw-1.5rem),340px)] flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#0a1020]/88 shadow-2xl backdrop-blur-xl">
      <div className="flex items-center gap-2 border-b border-white/10 px-3 py-2.5">
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-cyan-500/30 text-sm">GPT</span>
        <div className="min-w-0 flex-1">
          <div className="text-[11px] font-bold uppercase tracking-[0.16em] text-slate-300">
            Языковая модель
          </div>
          <div className="truncate text-[10px] leading-tight text-slate-500">
            <Rich text="Предсказание следующего токена" />
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
        <section>
          <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
            Начало фразы
          </div>
          <textarea
            value={text}
            onChange={(e) => {
              onText(e.target.value);
              setContinuation(null);
            }}
            rows={2}
            placeholder="кот сидит на"
            className="mt-1.5 w-full resize-none rounded-xl border border-white/10 bg-white/5 px-2.5 py-2 text-[13px] leading-snug text-slate-100 outline-none ring-cyan-400/40 placeholder:text-slate-600 focus:ring-2"
          />
          <div className="mt-1 text-[10px] text-slate-500">
            Модель продолжит фразу по одному токену за раз.
          </div>
        </section>

        <section>
          <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
            Следующий токен
          </div>
          <div className="mt-1.5 space-y-1">
            {top.map((c, i) => (
              <div key={c.id} className="flex items-center gap-2 text-[12px]">
                <span className="w-36 truncate font-mono text-slate-200">
                  {i === 0 ? "▸ " : ""}{show(c.token)}
                </span>
                <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10">
                  <span className="block h-full rounded-full bg-cyan-400" style={{ width: `${c.prob * 100}%` }} />
                </span>
                <span className="w-12 text-right font-mono tabular-nums text-slate-300">{(c.prob * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </section>

        <section>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => setMode("greedy")}
              className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold ${mode === "greedy" ? "border-cyan-400 bg-cyan-500/20 text-cyan-100" : "border-white/10 bg-white/5 text-slate-300"}`}
            >
              Жадный
            </button>
            <button
              onClick={() => setMode("sample")}
              className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold ${mode === "sample" ? "border-cyan-400 bg-cyan-500/20 text-cyan-100" : "border-white/10 bg-white/5 text-slate-300"}`}
            >
              Случайный
            </button>
            {mode === "sample" && (
              <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                темп.
                <input type="range" min={0.3} max={2} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} className="w-16" />
                {temp.toFixed(1)}
              </label>
            )}
          </div>
          <button
            onClick={() => {
              const g = net.generate(text, 10, mode, temp, 5);
              setContinuation(net.decode(g.ids));
            }}
            className="mt-1.5 w-full rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 px-3 py-2 text-[12px] font-bold uppercase tracking-wide text-white transition hover:brightness-110 active:scale-95"
          >
            Продолжить на 10 токенов
          </button>
          {continuation && (
            <p className="mt-1.5 break-words rounded-lg bg-white/5 px-2.5 py-2 text-[13px] leading-snug text-slate-100">
              «{continuation}»
            </p>
          )}
        </section>

        <section>
          <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
            Качество · эпоха {epoch}
          </div>
          <div className="mt-1.5 grid grid-cols-3 gap-1.5 text-center text-[11px]">
            {(["train", "val", "test"] as const).map((k) => (
              <div key={k} className="rounded bg-white/5 px-1 py-1.5">
                <div className="uppercase tracking-wide text-slate-500">{k}</div>
                <div className="font-mono tabular-nums text-slate-100">{Number.isFinite(evals[k].loss) ? fmt(evals[k].loss, 3) : "—"}</div>
                <div className="font-mono tabular-nums text-slate-400">{Number.isFinite(evals[k].accuracy) ? `${(evals[k].accuracy * 100).toFixed(0)}%` : "—"}</div>
              </div>
            ))}
          </div>
          <p className="mt-1 text-[10px] text-slate-500">
            train {splits.train.length} · val {splits.val.length} · test {splits.test.length} фраз. Тест в
            обучении не участвует.
          </p>
        </section>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={() => onTrain(10)}
            className="rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 px-2 py-2 text-[11px] font-bold uppercase tracking-wide text-white transition hover:brightness-110 active:scale-95"
          >
            Обучить 10 эпох
          </button>
          <button
            onClick={onOpenLab}
            className="rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-2 py-2 text-[11px] font-bold uppercase tracking-wide text-cyan-100 transition hover:bg-cyan-500/35 active:scale-95"
          >
            Лаборатория
          </button>
        </div>
      </div>
    </div>
  );
}
