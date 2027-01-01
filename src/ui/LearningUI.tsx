import type { ReactNode } from "react";
import { fmt } from "../sim/math";

export type ExplanationLevel = 0 | 1 | 2;
export type Provenance = "real" | "simplification" | "illustration";

export function ProvenanceBadge({ type }: { type: Provenance }) {
  const content = {
    real: { label: "Реальное вычисление модели", className: "border-emerald-300/30 bg-emerald-400/10 text-emerald-200" },
    simplification: { label: "Учебное упрощение", className: "border-amber-300/30 bg-amber-400/10 text-amber-200" },
    illustration: { label: "Условная иллюстрация", className: "border-slate-500/40 bg-slate-400/10 text-slate-300" },
  }[type];
  return <span className={`inline-flex rounded-full border px-2 py-0.5 text-[9px] font-semibold ${content.className}`}>{content.label}</span>;
}

export function ExplanationControls({
  level,
  onLevel,
  step,
  total,
  onPrev,
  onNext,
}: {
  level: ExplanationLevel;
  onLevel: (level: ExplanationLevel) => void;
  step: number;
  total: number;
  onPrev: () => void;
  onNext: () => void;
}) {
  return (
    <div className="mt-4 space-y-3 border-t border-white/10 pt-3">
      <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Уровень объяснения">
        <button type="button" onClick={() => onLevel(0)} aria-pressed={level === 0} className={`rounded-lg px-2.5 py-1.5 text-[10px] font-semibold ${level === 0 ? "bg-cyan-400/20 text-cyan-100" : "bg-white/5 text-slate-400"}`}>Объяснить проще</button>
        <button type="button" onClick={() => onLevel(1)} aria-pressed={level === 1} className={`rounded-lg px-2.5 py-1.5 text-[10px] font-semibold ${level === 1 ? "bg-cyan-400/20 text-cyan-100" : "bg-white/5 text-slate-400"}`}>Показать подробнее</button>
        <button type="button" onClick={() => onLevel(2)} aria-pressed={level === 2} className={`rounded-lg px-2.5 py-1.5 text-[10px] font-semibold ${level === 2 ? "bg-cyan-400/20 text-cyan-100" : "bg-white/5 text-slate-400"}`}>Показать формулу</button>
        <span className="ml-auto text-[10px] text-slate-500">уровень {level + 1} из 3</span>
      </div>
      <div className="flex items-center justify-between gap-2">
        <button type="button" onClick={onPrev} disabled={step === 0} className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-[11px] text-slate-300 disabled:opacity-30">← Предыдущий шаг</button>
        <span className="font-mono text-[10px] text-slate-500">{step + 1} / {total}</span>
        <button type="button" onClick={onNext} disabled={step === total - 1} className="rounded-lg bg-cyan-500 px-3 py-1.5 text-[11px] font-semibold text-white disabled:opacity-30">Следующий шаг →</button>
      </div>
    </div>
  );
}

export function ExplanationBody({ simple, detailed, technical, level }: {
  simple: string;
  detailed: string;
  technical: string;
  level: ExplanationLevel;
}) {
  return (
    <div className="mt-3 text-[12px] leading-relaxed text-slate-300">
      <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-cyan-300/80">Что сейчас происходит?</div>
      <p className="mt-1">{simple}</p>
      {level >= 1 && <p className="mt-2 text-slate-400">{detailed}</p>}
      {level >= 2 && <p className="mt-2 rounded-lg border border-white/10 bg-white/[0.03] p-2 font-mono text-[11px] text-cyan-100">{technical}</p>}
    </div>
  );
}

export interface ChartHistoryPoint {
  epoch: number;
  train: number;
  holdout: number;
  novel: number;
  trainAccuracy?: number;
  holdoutAccuracy?: number;
  novelAccuracy?: number;
}

export type ChartKey = "train" | "holdout" | "novel";

export function MetricChart({
  history,
  metric = "loss",
  keys,
  labels: labelOverrides,
}: {
  history: ChartHistoryPoint[];
  metric?: "loss" | "accuracy";
  keys?: ChartKey[];
  labels?: Record<ChartKey, string>;
}) {
  const shownKeys = keys ?? ["train", "holdout", "novel"] as const;
  const colors = { train: "#34d399", holdout: "#fbbf24", novel: "#f87171" };
  const labels = labelOverrides ?? { train: "train", holdout: "holdout", novel: "новые" };
  const valueFor = (point: ChartHistoryPoint, key: ChartKey) => metric === "loss" ? point[key] : point[`${key}Accuracy`];
  const finite = history.flatMap((point) => shownKeys.map((key) => valueFor(point, key))).filter((value): value is number => Number.isFinite(value));
  const max = metric === "accuracy" ? 1 : Math.max(0.5, ...finite);
  const width = 520;
  const height = 160;
  const x = (index: number) => 30 + index * ((width - 50) / Math.max(1, history.length - 1));
  const y = (value: number) => 14 + (1 - value / max) * (height - 38);
  return (
    <div className="mt-3 overflow-x-auto" aria-label={`График реальных значений ${metric === "loss" ? "loss" : "accuracy"}`}>
      {history.length === 0 || finite.length === 0 ? <p className="py-6 text-center text-[11px] text-slate-500">Нет конечных значений для графика</p> : (
        <svg viewBox={`0 0 ${width} ${height}`} className="min-w-[420px] w-full" role="img" aria-label={`Изменение ${metric} по эпохам`}>
          <line x1="30" y1={height - 24} x2={width - 20} y2={height - 24} stroke="#334155" />
          <line x1="30" y1="14" x2="30" y2={height - 24} stroke="#334155" />
          <text x="4" y="18" fill="#64748b" fontSize="9">{metric === "loss" ? `loss ≤ ${fmt(max, 2)}` : "accuracy 0–1"}</text>
          {shownKeys.map((key) => {
            const points = history.map((point, index) => ({ point, index, value: valueFor(point, key) }))
              .filter((item): item is { point: ChartHistoryPoint; index: number; value: number } => Number.isFinite(item.value));
            return <polyline key={key} points={points.map(({ index, value }) => `${x(index)},${y(value)}`).join(" ")} fill="none" stroke={colors[key]} strokeWidth="2"><title>{labels[key]}: реальные значения по эпохам</title></polyline>;
          })}
          {history.map((point, index) => <text key={point.epoch} x={x(index)} y={height - 7} textAnchor="middle" fill="#64748b" fontSize="9">{point.epoch}</text>)}
        </svg>
      )}
      <div className="flex flex-wrap gap-3 text-[10px]">
        {shownKeys.map((key) => <span key={key} style={{ color: colors[key] }}>— {labels[key]}</span>)}
        <span className="text-slate-500">значения измерены после каждой эпохи; эпоха 0 — до обучения</span>
      </div>
    </div>
  );
}

export function LossChart({ history, keys, labels }: { history: ChartHistoryPoint[]; keys?: ChartKey[]; labels?: Record<ChartKey, string> }) {
  return <MetricChart history={history} metric="loss" keys={keys} labels={labels} />;
}

export function AccuracyChart({ history, keys, labels }: { history: ChartHistoryPoint[]; keys?: ChartKey[]; labels?: Record<ChartKey, string> }) {
  return <MetricChart history={history} metric="accuracy" keys={keys} labels={labels} />;
}

export function MetricCard({ label, value, note, tone = "cyan" }: { label: string; value: ReactNode; note?: string; tone?: "cyan" | "green" | "amber" | "rose" }) {
  const colors = { cyan: "text-cyan-200", green: "text-emerald-200", amber: "text-amber-200", rose: "text-rose-200" };
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
      <div className="text-[10px] uppercase tracking-[0.12em] text-slate-500">{label}</div>
      <div className={`mt-1 font-mono text-[16px] ${colors[tone]}`}>{value}</div>
      {note && <div className="mt-1 text-[10px] leading-relaxed text-slate-500">{note}</div>}
    </div>
  );
}
