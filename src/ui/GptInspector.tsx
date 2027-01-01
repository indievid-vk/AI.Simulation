import { Rich } from "./Terms";

interface GptInspectorProps {
  step: number;
  title: string;
  subtitle: string;
  caption?: string;
  onClose: () => void;
  onPrev: () => void;
  onNext: () => void;
  onOpenLab: () => void;
}

/** Compact stage details kept beside the scene; the full lab is a separate dialog. */
export function GptInspector({
  step,
  title,
  subtitle,
  caption,
  onClose,
  onPrev,
  onNext,
  onOpenLab,
}: GptInspectorProps) {
  return (
    <div className="pointer-events-auto flex min-h-0 max-h-[42rem] w-full flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#0a1020]/88 shadow-2xl backdrop-blur-xl lg:max-h-full">
      <div className="shrink-0 border-b border-cyan-400/20 bg-cyan-400/5 px-4 py-3">
        <div className="flex items-start gap-3">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-cyan-500 text-sm font-bold text-white">
            {step + 1}
          </span>
          <div className="min-w-0">
            <h2 className="text-sm font-bold uppercase tracking-wide text-white">{title}</h2>
            <p className="mt-0.5 text-xs font-medium text-cyan-200">{subtitle}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="ml-auto rounded-lg border border-white/10 px-2 py-1 text-xs text-slate-400 transition hover:bg-white/10 hover:text-white"
            aria-label="Закрыть"
          >
            ✕
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3 text-sm leading-relaxed text-slate-300">
        <p className="text-[13px] text-slate-400">
          Пояснение к текущему этапу и живые значения для вашего примера.
        </p>
        {caption ? (
          <div className="mt-3 rounded-xl border border-cyan-400/20 bg-cyan-400/5 px-3 py-2.5">
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-[0.14em] text-cyan-300">
              Текущий пример
            </div>
            <Rich text={caption} color="#a5f3fc" />
          </div>
        ) : (
          <div className="mt-3 rounded-xl border border-dashed border-white/10 px-3 py-2 text-xs text-slate-500">
            Введите начало фразы, чтобы увидеть значения этого этапа.
          </div>
        )}
        <p className="mt-3 text-[12px] leading-relaxed text-slate-500">
          Матрицы, Attention и параметры обучения доступны в лаборатории. Она открывается отдельно,
          чтобы не закрывать схему процесса.
        </p>
        <button
          type="button"
          onClick={onOpenLab}
          className="mt-3 w-full rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 text-[11px] font-bold uppercase tracking-wide text-cyan-100 transition hover:bg-cyan-500/35"
        >
          Открыть лабораторию
        </button>
      </div>

      <div className="flex shrink-0 items-center gap-2 border-t border-white/10 px-3 py-2.5">
        <button
          type="button"
          onClick={onPrev}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          ← Назад
        </button>
        <button
          type="button"
          onClick={onNext}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          Далее →
        </button>
        <span className="ml-auto text-[10px] text-slate-500">этап {step + 1} из 18</span>
      </div>
    </div>
  );
}
