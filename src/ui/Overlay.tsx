import { STAGES, TRAIN_STAGES } from "../data/stages";
import { fmt } from "../sim/math";

const MAX_EPOCHS = 16;

interface TelemetryProps {
  epoch: number;
  loss: number;
  acc: number;
  lr: number;
  history: number[];
  running: boolean;
}

function Stat({
  label,
  value,
  sub,
  color,
  progress,
}: {
  label: string;
  value: string;
  sub?: string;
  color: string;
  progress?: number;
}) {
  return (
    <div className="min-w-[86px] flex-1">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">
        {label}
      </div>
      <div className="font-mono text-lg leading-tight text-white tabular-nums">{value}</div>
      {sub && <div className="text-[10px] text-slate-500">{sub}</div>}
      {progress !== undefined && (
        <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-white/10">
          <div
            className="h-full rounded-full transition-[width] duration-700 ease-out"
            style={{ width: `${Math.max(2, Math.min(100, progress * 100))}%`, background: color }}
          />
        </div>
      )}
    </div>
  );
}

export function Telemetry({ epoch, loss, acc, lr, history, running }: TelemetryProps) {
  const w = 120;
  const h = 30;
  const pts = history.length > 1
    ? history
        .map((v, i) => ({ v, i }))
        .filter(({ v }) => Number.isFinite(v))
        .map(({ v, i }) => {
          const x = (i / (history.length - 1)) * w;
          const y = h - (v / 2.5) * h;
          return `${x.toFixed(1)},${Math.max(1, Math.min(h, y)).toFixed(1)}`;
        })
        .join(" ")
    : "";

  return (
    <div className="pointer-events-auto rounded-2xl border border-white/10 bg-[#0a1020]/80 p-3.5 shadow-2xl backdrop-blur-xl">
      <div className="mb-2.5 flex items-center gap-2">
        <span
          className={`inline-block h-2 w-2 rounded-full ${running ? "animate-pulse bg-emerald-400" : "bg-slate-500"}`}
        />
        <span className="text-[11px] font-bold uppercase tracking-[0.18em] text-slate-300">
          Режим обучения
        </span>
      </div>
      <div className="flex gap-3 divide-x divide-white/5">
        <Stat
          label="Эпоха"
          value={`${Math.min(epoch, MAX_EPOCHS)}/${MAX_EPOCHS}`}
          color="#818cf8"
          progress={epoch / MAX_EPOCHS}
        />
        <Stat
          label="Loss"
          value={Number.isFinite(loss) ? fmt(loss, 3) : "—"}
          sub="cross-entropy"
          color="#fb923c"
          progress={Number.isFinite(loss) ? loss / 2.5 : undefined}
        />
        <Stat
          label="Accuracy"
          value={Number.isFinite(acc) ? `${(acc * 100).toFixed(1)}%` : "—"}
          color="#34d399"
          progress={Number.isFinite(acc) ? acc : undefined}
        />
        <Stat label="LR (η)" value={lr.toExponential(1)} color="#22d3ee" />
      </div>
      {pts && (
        <svg viewBox={`0 0 ${w} ${h}`} className="mt-2.5 h-8 w-full" preserveAspectRatio="none">
          <polyline
            points={pts}
            fill="none"
            stroke="#fb923c"
            strokeWidth={1.6}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        </svg>
      )}
    </div>
  );
}

interface StageCardProps {
  id: number;
  onClose: () => void;
  onPrev: () => void;
  onNext: () => void;
}

export function StageCard({ id, onClose, onPrev, onNext }: StageCardProps) {
  const stage = STAGES.find((s) => s.id === id)!;
  return (
    <div className="pointer-events-auto flex max-h-full flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#0a1020]/85 shadow-2xl backdrop-blur-xl">
      <div
        className="relative px-4 py-3"
        style={{
          background: `linear-gradient(120deg, ${stage.color}33, transparent 70%)`,
          borderBottom: `1px solid ${stage.color}44`,
        }}
      >
        <div className="flex items-start gap-3">
          <div
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm font-bold text-white shadow-lg"
            style={{ background: stage.color, boxShadow: `0 0 22px ${stage.color}66` }}
          >
            {stage.id}
          </div>
          <div className="min-w-0">
            <h2 className="truncate text-base font-bold uppercase tracking-wide text-white">
              {stage.title}
            </h2>
            <p className="truncate text-xs font-medium" style={{ color: stage.accent }}>
              {stage.subtitle}
            </p>
          </div>
          <button
            onClick={onClose}
            className="ml-auto rounded-lg border border-white/10 px-2 py-1 text-xs text-slate-400 transition hover:bg-white/10 hover:text-white"
            aria-label="Закрыть"
          >
            ✕
          </button>
        </div>
        <div
          className="mt-2.5 inline-block rounded-lg border px-2.5 py-1 font-mono text-[13px]"
          style={{ borderColor: `${stage.color}66`, color: stage.accent, background: `${stage.color}18` }}
        >
          {stage.formula}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-3 text-sm leading-relaxed text-slate-300">
        <p>{stage.body}</p>
        <ul className="mt-3 space-y-1.5">
          {stage.bullets.map((b) => (
            <li key={b} className="flex gap-2 text-[13px] text-slate-400">
              <span style={{ color: stage.color }}>▸</span>
              <span>{b}</span>
            </li>
          ))}
        </ul>
        <div className="mt-3 rounded-xl border border-white/10 bg-white/5 px-3 py-2">
          <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
            Выход этапа
          </div>
          <div className="text-[13px] font-medium text-slate-200">{stage.output}</div>
        </div>
      </div>

      <div className="flex items-center gap-2 border-t border-white/10 px-3 py-2.5">
        <button
          onClick={onPrev}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          ← Назад
        </button>
        <button
          onClick={onNext}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          Далее →
        </button>
        <span className="ml-auto text-[10px] text-slate-500">клавиши 1–7, ← →</span>
      </div>
    </div>
  );
}

interface StepperProps {
  activeStep: number | null;
  selected: number | null;
  visited: number[];
  finished: boolean;
  onPick: (id: number) => void;
  onHover: (id: number | null) => void;
}

export function Stepper({
  activeStep,
  selected,
  visited,
  finished,
  onPick,
  onHover,
}: StepperProps) {
  const all = [...TRAIN_STAGES, STAGES[7]];
  return (
    <div className="pointer-events-auto flex items-stretch gap-1.5 overflow-x-auto rounded-2xl sm:flex-wrap border border-white/10 bg-[#0a1020]/80 p-2 shadow-2xl backdrop-blur-xl">
      {all.map((s, i) => {
        const isActive = activeStep === i || (finished && s.id === 8);
        const isSel = selected === s.id;
        return (
          <button
            key={s.id}
            onClick={() => onPick(s.id)}
            onMouseEnter={() => onHover(s.id)}
            onMouseLeave={() => onHover(null)}
            title={`${s.id}. ${s.title} — ${s.subtitle}`}
            className="group relative flex min-w-[86px] flex-1 flex-col items-center gap-0.5 rounded-xl border px-1.5 py-1.5 transition-all duration-200"
            style={{
              borderColor: isActive || isSel ? s.color : "rgba(255,255,255,0.08)",
              background: isActive
                ? `${s.color}26`
                : isSel
                  ? `${s.color}18`
                  : "rgba(255,255,255,0.03)",
              boxShadow: isActive ? `0 0 18px ${s.color}44` : "none",
            }}
          >
            <div className="flex w-full min-w-0 items-center justify-center gap-1">
              <span
                className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[9px] font-bold text-white"
                style={{ background: s.color }}
              >
                {s.id}
              </span>
              <span className="min-w-0 truncate text-[10px] font-semibold text-slate-200">
                {s.short}
              </span>
            </div>
            <span className="w-full min-w-0 truncate text-center text-[8px] leading-tight text-slate-500 group-hover:text-slate-400">
              {s.subtitle}
            </span>
            {visited.includes(s.id) && !isActive && (
              <span className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-emerald-400" />
            )}
          </button>
        );
      })}
    </div>
  );
}

export const MAX_EPOCHS_EXPORT = MAX_EPOCHS;
