import { useState } from "react";
import { inferenceFlow, tokenLabel } from "../sim/flow";
import type { GPTNet } from "../sim/transformer";
import { ExplanationBody, ExplanationControls, ProvenanceBadge, type ExplanationLevel } from "./LearningUI";
import { StageExplanation } from "./StageExplanation";
import type { FlowStageId } from "../data/stages";

const COMPARISON_STEPS = [
  {
    title: "Использование модели",
    simple: "При использовании модель только читает вход и выдаёт вероятности. Target, loss, gradient и Adam не нужны.",
    detailed: "Forward и generation могут много раз вызываться подряд. Веса и training step counter остаются неизменными; sampling может менять только RNG.",
    technical: "inference: p = softmax(f(θ, prefix)); ∂L/∂θ не вычисляется",
  },
  {
    title: "Обучение модели",
    simple: "При обучении prediction сравнивается с отдельным target. Затем считаются loss и градиенты, и Adam меняет веса.",
    detailed: "Каждый update выполняется только по явной команде. Preview на клоне не изменяет live-модель, а кнопка применения меняет её реально.",
    technical: "L = CE(p, target); ∇L = backprop(L); θ ← Adam(θ, ∇L)",
  },
] as const;

interface CheckResult {
  action: "inference" | "training";
  weightsUnchanged: boolean;
  stepsUnchanged: boolean;
  stepAdvanced: boolean;
  prediction: string;
}

export function ModeComparison({
  net,
  text,
  onTrainContent,
  level,
  onLevel,
  step,
  onStep,
  stage,
  onCloseStage,
}: {
  net: GPTNet;
  text: string;
  onTrainContent: (text: string) => void;
  level: ExplanationLevel;
  onLevel: (level: ExplanationLevel) => void;
  step?: number;
  onStep?: (step: number) => void;
  stage?: FlowStageId | null;
  onCloseStage?: () => void;
}) {
  const [result, setResult] = useState<CheckResult | null>(null);
  const [internalCompareStep, setInternalCompareStep] = useState(0);
  // The scene has five forward stages; the comparison has two conceptual
  // chapters. Clamp the chapter while keeping the scene's own step intact.
  const compareStep = Math.min(Math.max(step ?? internalCompareStep, 0), COMPARISON_STEPS.length - 1);
  const setCompareStep = (next: number) => {
    const clamped = Math.max(0, Math.min(COMPARISON_STEPS.length - 1, next));
    if (onStep) onStep(clamped);
    else setInternalCompareStep(clamped);
  };
  const safeText = text.trim() || "Кот сидит на окне";

  const checkInference = () => {
    const before = JSON.stringify(net.params);
    const steps = net.steps;
    const flow = inferenceFlow(net, safeText);
    net.nextDistribution(safeText);
    const generated = net.generate(safeText, 3, "greedy");
    setResult({
      action: "inference",
      weightsUnchanged: before === JSON.stringify(net.params),
      stepsUnchanged: steps === net.steps,
      stepAdvanced: net.steps !== steps,
      prediction: `${tokenLabel(flow.candidates[0]?.token ?? "—")} · ${((flow.candidates[0]?.prob ?? 0) * 100).toFixed(2)}% · generation: «${net.decode(generated.steps.map((step) => step.id))}»`,
    });
  };

  const checkTraining = () => {
    const before = JSON.stringify(net.params);
    const steps = net.steps;
    onTrainContent(safeText);
    setResult({
      action: "training",
      weightsUnchanged: before === JSON.stringify(net.params),
      stepsUnchanged: steps === net.steps,
      stepAdvanced: net.steps === steps + 1,
      prediction: `trainOn content-pairs · steps ${steps} → ${net.steps}`,
    });
  };

  const rows = [
    { label: "Вход", inference: "только префикс и IDs", training: "ids + отдельный target после prediction" },
    { label: "Forward", inference: "да", training: "да" },
    { label: "Loss / error", inference: "нет", training: "да, после prediction" },
    { label: "Backpropagation / gradient", inference: "нет", training: "да" },
    { label: "Adam update", inference: "нет", training: "да, по явной команде" },
    { label: "Веса", inference: "не изменяются", training: "изменяются реальным шагом" },
  ];

  return (
    <section className="lesson-section h-full overflow-y-auto rounded-2xl border border-white/10 bg-[#0d1628]/95 p-4 md:p-5" aria-label="Сравнение обучения и использования модели" data-comparison-panel>
      <div className="flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-violet-300">Сравнение режимов</div>
          <h2 className="mt-1 text-[17px] font-bold text-white">Обучение и использование модели</h2>
          <p className="mt-1 text-[11px] text-slate-500">Одна и та же модель, разные операции. Проверка выполняется на живых весах.</p>
        </div>
        <ProvenanceBadge type="real" />
      </div>

      {stage && <StageExplanation stage={stage} level={level} onClose={() => onCloseStage?.()} />}

      <div className="mt-4 overflow-x-auto rounded-xl border border-white/10">
        <table className="w-full min-w-[560px] border-collapse text-left text-[11px]">
          <thead><tr className="bg-white/[0.04] text-slate-400"><th className="p-2.5 font-normal">Операция</th><th className="p-2.5 font-normal text-cyan-200">Использование · inference</th><th className="p-2.5 font-normal text-emerald-200">Обучение · training</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.label} className="border-t border-white/5"><th className="p-2.5 font-normal text-slate-500">{row.label}</th><td className="p-2.5 text-slate-300">{row.inference}</td><td className="p-2.5 text-slate-300">{row.training}</td></tr>)}</tbody>
        </table>
      </div>

      <div className="mt-4 grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-cyan-300/20 bg-cyan-400/[0.04] p-3">
          <h3 className="text-[13px] font-bold text-cyan-100">Запустить inference</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">Forward, next distribution и greedy generation. Target, loss, gradient и Adam не вызываются.</p>
          <button type="button" onClick={checkInference} className="mt-3 rounded-lg bg-cyan-500 px-3 py-2 text-[11px] font-bold text-white">Проверить неизменность весов</button>
        </div>
        <div className="rounded-xl border border-emerald-300/20 bg-emerald-400/[0.04] p-3">
          <h3 className="text-[13px] font-bold text-emerald-100">Запустить один training шаг</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">Prediction → target → loss → backward → Adam. Это изменение весов происходит только по кнопке.</p>
          <button type="button" onClick={checkTraining} className="mt-3 rounded-lg bg-emerald-500 px-3 py-2 text-[11px] font-bold text-white">Проверить training update</button>
        </div>
      </div>

      {result && <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.03] p-3" aria-live="polite"><div className="flex flex-wrap items-center gap-2"><h3 className="text-[12px] font-semibold text-white">Результат проверки: {result.action === "inference" ? "inference" : "training"}</h3><ProvenanceBadge type="real" /></div><div className="mt-2 grid gap-2 sm:grid-cols-3"><div className="rounded-lg bg-white/5 p-2 text-[11px]">веса не изменились: <b className={result.weightsUnchanged ? "text-emerald-200" : "text-rose-200"}>{String(result.weightsUnchanged)}</b></div><div className="rounded-lg bg-white/5 p-2 text-[11px]">step counter не изменился: <b className={result.stepsUnchanged ? "text-emerald-200" : "text-rose-200"}>{String(result.stepsUnchanged)}</b></div><div className="rounded-lg bg-white/5 p-2 text-[11px]">step увеличился: <b className={result.stepAdvanced ? "text-emerald-200" : "text-slate-400"}>{String(result.stepAdvanced)}</b></div></div><p className="mt-2 break-words font-mono text-[10px] text-slate-400">{result.prediction}</p></div>}

      <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.02] p-3">
        <h3 className="text-[13px] font-bold text-white">{COMPARISON_STEPS[compareStep].title}</h3>
        <ExplanationBody
          level={level}
          simple={COMPARISON_STEPS[compareStep].simple}
          detailed={`${COMPARISON_STEPS[compareStep].detailed} Текущий training step counter: ${net.steps}.`}
          technical={COMPARISON_STEPS[compareStep].technical}
        />
        <ExplanationControls level={level} onLevel={onLevel} step={compareStep} total={COMPARISON_STEPS.length} onPrev={() => setCompareStep(compareStep - 1)} onNext={() => setCompareStep(compareStep + 1)} />
      </div>
      <p className="mt-3 text-[10px] text-slate-500">Последний prediction: {result ? result.prediction : `запустите проверку; текущий top-1 ${tokenLabel(inferenceFlow(net, safeText).candidates[0]?.token ?? "—")}`}</p>
    </section>
  );
}
