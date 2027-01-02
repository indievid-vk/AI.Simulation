import { useMemo, useState } from "react";
import {
  DEFAULT_GENERALIZATION_SETS,
  runGeneralizationExperiment,
  validateGeneralizationSets,
  type GeneralizationResult,
} from "../sim/learning";
import { tokenLabel } from "../sim/flow";
import { fmt } from "../sim/math";
import { AccuracyChart, ExplanationBody, ExplanationControls, LossChart, MetricCard, ProvenanceBadge, type ExplanationLevel } from "./LearningUI";
import { StageExplanation } from "./StageExplanation";
import type { FlowStageId } from "../data/stages";

const STEPS = [
  { title: "Наборы и отсутствие leakage", simple: "Сначала фиксируем, какие фразы попали в train, holdout и novel. BPE и веса учатся только на train.", detailed: "Holdout содержит переставленные пары субъекта и объекта; novel содержит новые комбинации. Одинаковые нормализованные фразы не могут быть в двух наборах.", technical: "BPE = fit(train); θ updates = train only; evaluation(holdout/novel) = read-only" },
  { title: "Реальные loss и accuracy", simple: "Графики показывают измерения после каждой эпохи, включая эпоху 0 до обучения.", detailed: "Loss — cross-entropy, accuracy — доля правильно предсказанных content-токенов. Они вычисляются на каждом наборе отдельно.", technical: "L = mean(−ln p(target)); accuracy = correct / total tokens" },
  { title: "Примеры и predictions", simple: "Смотрим не только средние числа, но и отдельные фразы: какая цель была и что модель предсказала.", detailed: "Для каждого примера показаны реальный loss, accuracy, target и top-1 prediction. Это позволяет увидеть, где модель ошибается.", technical: "example_metrics = evaluateContent(model, [phrase])" },
  { title: "Запоминание и обобщение", simple: "Сравниваем train, holdout и novel. Высокий train и низкий holdout могут означать запоминание; небольшой gap не доказывает понимание.", detailed: "Мы не утверждаем, что модель понимает текст как человек. Вывод ограничен этим маленьким корпусом и этой архитектурой.", technical: "gap = accuracy(train) − accuracy(holdout/novel); interpret only observed values" },
] as const;

function lines(text: string): string[] {
  return text.split("\n").map((line) => line.trim()).filter(Boolean);
}

export function GeneralizationExperiment({
  level,
  onLevel,
  step: controlledStep,
  onStep,
  stage,
  onCloseStage,
}: {
  level: ExplanationLevel;
  onLevel: (level: ExplanationLevel) => void;
  step?: number;
  onStep?: (step: number) => void;
  stage?: FlowStageId | null;
  onCloseStage?: () => void;
}) {
  const [internalStep, setInternalStep] = useState(0);
  const step = Math.min(Math.max(controlledStep ?? internalStep, 0), STEPS.length - 1);
  const setStep = (next: number) => {
    const clamped = Math.max(0, Math.min(STEPS.length - 1, next));
    if (onStep) onStep(clamped);
    else setInternalStep(clamped);
  };
  const [epochs, setEpochs] = useState(20);
  const [trainDraft, setTrainDraft] = useState(DEFAULT_GENERALIZATION_SETS.train.join("\n"));
  const [holdoutDraft, setHoldoutDraft] = useState(DEFAULT_GENERALIZATION_SETS.holdout.join("\n"));
  const [novelDraft, setNovelDraft] = useState(DEFAULT_GENERALIZATION_SETS.novel.join("\n"));
  const [result, setResult] = useState<GeneralizationResult | null>(() => {
    try {
      return runGeneralizationExperiment(DEFAULT_GENERALIZATION_SETS.train, DEFAULT_GENERALIZATION_SETS.holdout, DEFAULT_GENERALIZATION_SETS.novel, 20);
    } catch { return null; }
  });
  const [error, setError] = useState<string | null>(null);
  const draftError = useMemo(() => validateGeneralizationSets(lines(trainDraft), lines(holdoutDraft), lines(novelDraft)), [trainDraft, holdoutDraft, novelDraft]);

  const run = () => {
    try {
      const next = runGeneralizationExperiment(lines(trainDraft), lines(holdoutDraft), lines(novelDraft), epochs);
      setResult(next);
      setError(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Не удалось запустить эксперимент");
    }
  };
  const go = (next: number) => setStep(Math.max(0, Math.min(STEPS.length - 1, next)));
  const current = STEPS[step];
  const metrics = result?.metrics;
  const trainAccuracy = metrics?.train.accuracy ?? NaN;
  const holdoutAccuracy = metrics?.holdout.accuracy ?? NaN;
  const novelAccuracy = metrics?.novel.accuracy ?? NaN;
  const accuracyGap = Math.max(holdoutAccuracy, novelAccuracy);
  const lossGap = metrics ? Math.min(metrics.holdout.loss, metrics.novel.loss) - metrics.train.loss : NaN;
  const interpretation = metrics && Number.isFinite(lossGap)
    ? lossGap > 0.5 || trainAccuracy - accuracyGap > 0.2
      ? `В этом запуске train loss ${fmt(metrics.train.loss, 3)} заметно ниже holdout/novel (${fmt(metrics.holdout.loss, 3)} / ${fmt(metrics.novel.loss, 3)}), а train accuracy ${fmt(trainAccuracy, 3)} против ${fmt(accuracyGap, 3)}. Это наблюдаемый признак запоминания отдельных связей; ограниченное обобщение проверяется именно на holdout/novel.`
      : `В этом запуске разница train и holdout/novel небольшая: loss ${fmt(metrics.train.loss, 3)} против ${fmt(Math.min(metrics.holdout.loss, metrics.novel.loss), 3)}, accuracy ${fmt(trainAccuracy, 3)} против ${fmt(accuracyGap, 3)}. Нужно больше данных и запусков для выводов.`
    : "Запустите эксперимент, чтобы увидеть измеренную интерпретацию.";

  return (
    <section className="lesson-section h-full overflow-y-auto rounded-2xl border border-amber-300/20 bg-[#0d1628]/95 p-4 md:p-5" aria-label="Эксперимент по обобщению модели" data-experiment-panel>
      <div className="flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-amber-300">Независимый эксперимент</div>
          <h2 className="mt-1 text-[17px] font-bold text-white">Запоминание и ограниченное обобщение</h2>
          <p className="mt-1 text-[11px] text-slate-500">Content next-token · BPE и updates только на train · evaluation read-only</p>
        </div>
        <ProvenanceBadge type="real" />
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-slate-500">3D справа показывает живую модель и сквозную фразу из шапки; loss/accuracy ниже вычислены независимой моделью эксперимента.</p>
      {stage && <StageExplanation stage={stage} level={level} onClose={() => onCloseStage?.()} />}

      <div className="mt-4 flex flex-wrap items-end gap-2 rounded-xl border border-white/10 bg-white/[0.02] p-3">
        <label className="text-[11px] text-slate-400">Эпох <select aria-label="Эпох эксперимента" value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} className="ml-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-white">{[10, 20, 40, 60].map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
        <button type="button" onClick={run} className="rounded-xl bg-amber-400 px-4 py-2 text-[11px] font-bold text-slate-950">Запустить эксперимент заново</button>
        {result && <span className="text-[10px] text-slate-500">последний запуск: {result.history.length - 1} эпох · seed 7</span>}
      </div>
      {(error || draftError) && <p role="alert" className="mt-2 rounded-lg bg-rose-400/10 p-2 text-[11px] text-rose-200">{error ?? draftError}</p>}

      <nav className="mt-4 flex flex-wrap gap-1.5" aria-label="Этапы эксперимента">
        {STEPS.map((item, index) => <button key={item.title} type="button" onClick={() => go(index)} aria-pressed={step === index} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${step === index ? "border-amber-300/60 bg-amber-400/15 text-amber-100" : "border-white/10 bg-white/[0.03] text-slate-400"}`}>{index + 1}. {item.title}</button>)}
      </nav>

      <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
        <h3 className="text-[14px] font-bold text-white">{current.title}</h3>
        <ExplanationBody simple={current.simple} detailed={current.detailed} technical={current.technical} level={level} />
      </div>

      {step === 0 && <div className="mt-3 grid gap-3 lg:grid-cols-3">
        {([
          ["train", trainDraft, setTrainDraft, "Train · только здесь учатся BPE и веса", "text-emerald-200"],
          ["holdout", holdoutDraft, setHoldoutDraft, "Holdout · переставленные пары, только evaluation", "text-amber-200"],
          ["novel", novelDraft, setNovelDraft, "Novel · новые комбинации, только evaluation", "text-rose-200"],
        ] as const).map(([key, value, setter, note, color]) => <label key={key} className="block rounded-xl border border-white/10 bg-white/[0.02] p-3"><span className={`text-[11px] font-bold ${color}`}>{key === "train" ? "Train" : key === "holdout" ? "Holdout" : "Novel"}</span><span className="mt-1 block text-[10px] leading-relaxed text-slate-500">{note}</span><textarea aria-label={`${key} фразы эксперимента`} value={value} onChange={(event) => setter(event.target.value)} rows={6} className="mt-2 w-full resize-y rounded-lg border border-white/10 bg-white/5 p-2 font-mono text-[11px] leading-relaxed text-slate-200" /></label>)}
      </div>}
      {step === 0 && result && <div className="mt-3 flex flex-wrap gap-2"><span className="rounded-lg border border-emerald-300/20 bg-emerald-400/10 px-2 py-1 text-[10px] text-emerald-200">evaluation read-only: {String(result.evaluationReadOnly)}</span><span className="rounded-lg border border-emerald-300/20 bg-emerald-400/10 px-2 py-1 text-[10px] text-emerald-200">BPE train-only: {String(result.tokenizerTrainOnly)}</span><span className="rounded-lg bg-white/5 px-2 py-1 font-mono text-[10px] text-slate-400">BPE vocab: {result.bpe.vocabSize}</span></div>}

      {step === 1 && result && <div className="mt-3 space-y-4"><div className="grid gap-2 sm:grid-cols-3">{(["train", "holdout", "novel"] as const).map((key) => <MetricCard key={key} label={key} value={`${fmt(result.metrics[key].loss, 4)} loss`} note={`accuracy ${fmt(result.metrics[key].accuracy, 3)} · n=${result.metrics[key].n}`} tone={key === "train" ? "green" : key === "holdout" ? "amber" : "rose"} />)}</div><div className="rounded-xl border border-white/10 bg-white/[0.02] p-3"><h4 className="text-[12px] font-semibold text-slate-200">Loss по эпохам</h4><LossChart history={result.history} /></div><div className="rounded-xl border border-white/10 bg-white/[0.02] p-3"><h4 className="text-[12px] font-semibold text-slate-200">Accuracy по эпохам</h4><AccuracyChart history={result.history} /></div></div>}

      {step === 2 && result && <div className="mt-3 space-y-3">{(["train", "holdout", "novel"] as const).map((set) => <div key={set}><h4 className="mb-2 text-[11px] font-bold uppercase tracking-[0.12em] text-slate-500">{set}</h4><div className="grid gap-2 md:grid-cols-2">{result.examples.filter((example) => example.set === set).map((example) => <div key={`${set}-${example.text}`} className="rounded-xl border border-white/10 bg-white/[0.03] p-3"><p className="text-[12px] text-slate-200">«{example.text}»</p><div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[10px]"><span className="text-slate-500">loss <b className="text-orange-200">{fmt(example.loss, 3)}</b></span><span className="text-slate-500">acc <b className="text-emerald-200">{fmt(example.accuracy, 3)}</b></span><span className="text-slate-500">target <b className="text-amber-200">{tokenLabel(example.targetToken)}</b> · {fmt(example.targetProb, 3)}</span><span className="text-slate-500">top-1 <b className="text-cyan-200">{tokenLabel(example.predictedToken)}</b> · {fmt(example.predictedProb, 3)}</span></div></div>)}</div></div>)}</div>}

      {step === 3 && <div className="mt-3 space-y-3"><div className="rounded-xl border border-amber-300/20 bg-amber-400/[0.05] p-3"><ProvenanceBadge type="simplification" /><p className="mt-2 text-[12px] leading-relaxed text-amber-100">{interpretation}</p></div><div className="grid gap-2 sm:grid-cols-3"><MetricCard label="train accuracy" value={fmt(trainAccuracy, 3)} note="измерено на train" tone="green" /><MetricCard label="holdout accuracy" value={fmt(holdoutAccuracy, 3)} note="read-only evaluation" tone="amber" /><MetricCard label="novel accuracy" value={fmt(novelAccuracy, 3)} note="read-only evaluation" tone="rose" /></div><p className="text-[11px] leading-relaxed text-slate-400">Запоминание — улучшение на повторяющихся train-fразах. Ограниченное обобщение — перенос на новые комбинации. Ни один из этих терминов не означает человеческое понимание.</p></div>}

      <ExplanationControls level={level} onLevel={onLevel} step={step} total={STEPS.length} onPrev={() => go(step - 1)} onNext={() => go(step + 1)} />
    </section>
  );
}
