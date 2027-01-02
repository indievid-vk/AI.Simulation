import { useEffect, useMemo, useState } from "react";
import { gradNorms, type GPTNet } from "../sim/transformer";
import {
  captureTrainingCycle,
  LEARNING_SENTENCE,
  type PredictionSnapshot,
  type TrainingCycleSnapshot,
} from "../sim/learning";
import { inferenceFlow, tokenLabel } from "../sim/flow";
import { fmt } from "../sim/math";
import type { HistoryPoint } from "./TransformerLab";
import { MatrixTable } from "./MatrixTable";
import { SceneExplorer } from "./SceneExplorer";
import { TokenSyncBar } from "./TokenSyncBar";
import { FLOW_STAGE_BY_ID, TRAINING_FLOW_STAGES, type FlowStageId } from "../data/stages";
import {
  ExplanationBody,
  ExplanationControls,
  LossChart,
  MetricCard,
  ProvenanceBadge,
  type ExplanationLevel,
} from "./LearningUI";

const STEPS = [
  {
    title: "Prediction · только вход",
    short: "Prediction",
    simple: "Сначала модель получает только входные токены и считает вероятности следующего токена. Правильный ответ ещё не нужен.",
    detailed: "Это forward-проход. В входном списке ids нет target: цель появится на следующем шаге урока, отдельно от predictions.",
    technical: "ids → E[id] + P[pos] → Transformer → logits → softmax → p",
  },
  {
    title: "Target · ответ отдельно",
    short: "Target",
    simple: "Теперь добавляем правильный следующий токен как target. Это не вход модели и не часть её predictions.",
    detailed: "Target нужен только для сравнения предсказанной вероятности с правильным ответом. BPE может разбить слово на несколько target-токенов.",
    technical: "target = sequence[t + 1]; ids = sequence[0…t]; target ∉ ids по построению пары",
  },
  {
    title: "Loss · насколько ошиблась",
    short: "Loss",
    simple: "Loss показывает, насколько мала была вероятность правильного токена. Чем меньше вероятность, тем больше ошибка.",
    detailed: "Cross-entropy считается для каждой позиции, затем усредняется. Последняя позиция и средний loss — разные числа.",
    technical: "L_t = −ln p_t(target_t); L = (1/T) Σ L_t",
  },
  {
    title: "Backpropagation · градиенты",
    short: "Backprop",
    simple: "Backpropagation считает, как изменить каждый параметр, чтобы уменьшить loss. Пока это только вычисление градиентов.",
    detailed: "Градиент течёт назад через выходной слой, FFN, attention, нормализации и эмбеддинги. Веса в этом шаге ещё не меняются.",
    technical: "∇θ = ∂L/∂θ; затем один реальный backward-pass",
  },
  {
    title: "Adam · обновление весов",
    short: "Adam",
    simple: "Adam немного сдвигает веса в сторону уменьшения ошибки. Ниже видно реальное изменение параметров после одного шага.",
    detailed: "Preview использует клон весов и клон Adam-state. Нажатие ниже применяет именно этот шаг к live-модели; preview сам ничего не меняет.",
    technical: "m = β₁m + (1−β₁)g; v = β₂v + (1−β₂)g²; θ ← θ − lr·m̂/(√v̂+ε)",
  },
  {
    title: "Новое предсказание · после шага",
    short: "После шага",
    simple: "Теперь повторяем forward с обновлёнными весами и сравниваем predictions до и после обучения.",
    detailed: "Это не гарантирует, что каждая отдельная вероятность улучшится. Сравниваем именно измеренные значения текущего запуска.",
    technical: "θ_new = Adam(θ_old, ∇L); p_new = softmax(f(θ_new, ids))",
  },
] as const;

function PredictionList({ title, snapshot, tone = "cyan" }: {
  title: string;
  snapshot: PredictionSnapshot;
  tone?: "cyan" | "amber";
}) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h4 className="text-[12px] font-semibold text-slate-200">{title}</h4>
        <ProvenanceBadge type="real" />
      </div>
      <div className="space-y-2">
        {snapshot.candidates.map((candidate) => (
          <div key={candidate.id}>
            <div className="mb-1 flex justify-between gap-2 font-mono text-[11px]"><span className="text-slate-200">{tokenLabel(candidate.token)}</span><span className={tone === "amber" ? "text-amber-200" : "text-cyan-200"}>{(candidate.prob * 100).toFixed(2)}%</span></div>
            <div className="h-1.5 overflow-hidden rounded-full bg-white/10"><div className={`h-full rounded-full ${tone === "amber" ? "bg-amber-300" : "bg-cyan-300"}`} style={{ width: `${candidate.prob * 100}%` }} /></div>
          </div>
        ))}
      </div>
      <p className="mt-2 font-mono text-[10px] text-slate-500">сумма всех вероятностей = {fmt(snapshot.probSum, 6)}</p>
    </div>
  );
}

function ParameterChanges({ cycle, full = false }: { cycle: TrainingCycleSnapshot; full?: boolean }) {
  const entries = Object.entries(cycle.deltas);
  const max = Math.max(0.000001, ...entries.map(([, value]) => value));
  const examples = [
    { name: "E[первый id] · d1", before: cycle.beforeParams.E[cycle.ids[0]]?.[0], after: cycle.afterParams.E[cycle.ids[0]]?.[0] },
    { name: "P[0] · d1", before: cycle.beforeParams.P[0]?.[0], after: cycle.afterParams.P[0]?.[0] },
    { name: "Wq[0][0]", before: cycle.beforeParams.layers[0]?.Wq[0]?.[0], after: cycle.afterParams.layers[0]?.Wq[0]?.[0] },
    { name: "W1[0][0]", before: cycle.beforeParams.layers[0]?.W1[0]?.[0], after: cycle.afterParams.layers[0]?.W1[0]?.[0] },
  ];
  return (
    <div className="mt-3 space-y-3">
      <div className="grid gap-2 sm:grid-cols-2">
        {examples.map((example) => <div key={example.name} data-parameter-change={full ? undefined : example.name} data-full-parameter-change={full ? example.name : undefined} data-before={fmt(example.before ?? NaN, 5)} data-after={fmt(example.after ?? NaN, 5)} className="rounded-lg bg-white/[0.03] p-2 font-mono text-[11px]"><div className="mb-1 text-slate-500">{example.name}</div><div><span className="text-slate-400">до </span><span className="text-slate-200">{fmt(example.before ?? NaN, 5)}</span><span className="mx-2 text-slate-600">→</span><span className="text-emerald-200">после {fmt(example.after ?? NaN, 5)}</span></div></div>)}
      </div>
      <div className="space-y-1.5" aria-label="Изменение параметров после Adam">
        {entries.map(([name, value]) => <div key={name} className="grid grid-cols-[minmax(0,1fr)_54px] items-center gap-2 text-[10px]"><span className="truncate text-slate-400" title={name}>{name}</span><span className="text-right font-mono text-teal-200">Δ {fmt(value, 4)}</span><div className="col-span-2 h-1 overflow-hidden rounded-full bg-white/10"><div className="h-full rounded-full bg-teal-300" style={{ width: `${Math.min(100, value / max * 100)}%` }} /></div></div>)}
      </div>
      {cycle.preview && <p className="text-[11px] text-slate-400">Средний loss всей пары: <span className="font-mono text-emerald-200">{fmt(cycle.preview.loss, 4)}</span> → <span className="font-mono text-emerald-200">{fmt(cycle.preview.lossAfter, 4)}</span></p>}
    </div>
  );
}

function TrainingPositions({ cycle }: { cycle: TrainingCycleSnapshot }) {
  return (
    <div className="training-positions" data-training-position-table>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h4 className="text-[12px] font-semibold text-white">Полный процесс · все целевые позиции</h4>
        <ProvenanceBadge type="real" />
      </div>
      <p className="mb-2 text-[10px] leading-relaxed text-slate-400">
        Teacher forcing: для каждой позиции forward получает только префикс input. Target берётся из видимого обучающего примера отдельно и сравнивается в Loss.
      </p>
      <div className="overflow-x-auto rounded-lg border border-white/10">
        <table className="w-full min-w-[560px] border-collapse text-left font-mono text-[10px]">
          <thead><tr className="bg-white/[0.04] text-slate-400"><th className="p-2 font-normal">t</th><th className="p-2 font-normal text-cyan-200">input prefix → IDs</th><th className="p-2 font-normal text-yellow-200">target отдельно</th><th className="p-2 font-normal">p(target)</th><th className="p-2 font-normal text-emerald-200">Lₜ</th><th className="p-2 font-normal text-emerald-200">Lₜ после preview</th></tr></thead>
          <tbody>
            {cycle.targetProvenance.map((target, index) => {
              const probability = cycle.beforeFlow.probsByPosition[index]?.[target.id] ?? 0;
              const afterProbability = cycle.afterFlow.probsByPosition[index]?.[target.id] ?? 0;
              return (
                <tr key={`${target.pairIndex}-${target.id}`} className="border-t border-white/5" data-training-position={index}>
                  <td className="p-2 text-slate-500">{index + 1}</td>
                  <td className="max-w-[220px] p-2 text-cyan-100"><span className="break-words">{target.inputTokens.map(tokenLabel).join(" ") || "∅"}</span><span className="mt-1 block text-slate-500">[{target.inputIds.join(", ")}]</span></td>
                  <td className="p-2 text-yellow-100">{tokenLabel(target.token)} <span className="text-yellow-200/70">#{target.id}</span></td>
                  <td className="p-2 text-cyan-200">{(probability * 100).toFixed(2)}%</td>
                  <td className="p-2 text-emerald-200">{fmt(cycle.positionLosses[index], 5)}</td>
                  <td className="p-2 text-emerald-200">{fmt(-Math.log(Math.max(afterProbability, 1e-12)), 5)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <MetricCard label="Средний Loss · все позиции" value={fmt(cycle.preview.loss, 5)} note="mean(−ln p(target_t)); не только последняя позиция" tone="green" />
        <MetricCard label="Loss после preview Adam" value={fmt(cycle.preview.lossAfter, 5)} note="реальный forward на клоне весов" tone="green" />
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-slate-500">Target не добавляется в ids текущего forward. На следующей сдвинутой позиции он может быть предыдущим входом — это teacher forcing, а не подсказка для собственного предсказания.</p>
      <div className="mt-3 rounded-lg border border-white/10 bg-white/[0.02] p-2">
        <h4 className="mb-2 text-[11px] font-semibold text-emerald-100">Реальные градиенты после backpropagation</h4>
        <div className="grid gap-2 sm:grid-cols-2">{Object.entries(gradNorms(cycle.grads)).map(([name, value]) => <MetricCard key={name} label={name} value={fmt(value, 5)} note="Frobenius norm · реальный backward" tone="green" />)}</div>
      </div>
      <div className="mt-3"><h4 className="mb-2 text-[11px] font-semibold text-emerald-100">Параметры до и после одного Adam-шага</h4><ParameterChanges cycle={cycle} full /></div>
    </div>
  );
}

function EpochsPanel({ history, epoch, onTrain }: { history: HistoryPoint[]; epoch: number; onTrain: (epochs: number) => void }) {
  const [count, setCount] = useState(5);
  const chartHistory = history.map((point) => ({ epoch: point.epoch, train: point.train, holdout: point.val, novel: point.test }));
  return (
    <details className="training-epochs mt-4 rounded-xl border border-white/10 bg-white/[0.02]">
      <summary className="cursor-pointer px-3 py-2.5 text-[12px] font-semibold text-slate-300">Запустить несколько эпох на train</summary>
      <div className="training-epochs-content border-t border-white/10 p-3">
        <p className="text-[11px] leading-relaxed text-slate-400">Эпоха проходит только по train-corpus. val/test используются только для read-only оценки.</p>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <label className="text-[11px] text-slate-400">Эпох <input type="number" min={1} max={100} value={count} onChange={(event) => setCount(Number(event.target.value))} aria-label="Эпох для учебного цикла" className="ml-1 w-20 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-white" /></label>
          <button type="button" onClick={() => onTrain(count)} className="rounded-lg bg-emerald-500 px-3 py-1.5 text-[11px] font-bold text-white">Запустить эпохи</button>
          <span className="text-[10px] text-slate-500">сейчас эпоха {epoch}</span>
        </div>
        {chartHistory.length > 0 && <LossChart history={chartHistory} labels={{ train: "train", holdout: "val", novel: "test" }} />}
      </div>
    </details>
  );
}

export function TrainingJourney({
  net,
  version,
  text,
  onText,
  onTrainContent,
  onTrain,
  epoch,
  history,
  level,
  onLevel,
  initialTraining = true,
  trainingLocked = false,
}: {
  net: GPTNet;
  version: number;
  text: string;
  onText: (text: string) => void;
  onTrainContent: (text: string) => void;
  onTrain: (epochs: number) => void;
  epoch: number;
  history: HistoryPoint[];
  level: ExplanationLevel;
  onLevel: (level: ExplanationLevel) => void;
  initialTraining?: boolean;
  trainingLocked?: boolean;
}) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sceneTraining, setSceneTraining] = useState(initialTraining);
  const [trainingLevel, setTrainingLevel] = useState<"simple" | "full">("simple");
  const [forwardStage, setForwardStage] = useState<FlowStageId | null>(null);
  const [selectedToken, setSelectedToken] = useState(0);
  const [head, setHead] = useState(0);
  const [applied, setApplied] = useState<{ text: string; cycle: TrainingCycleSnapshot } | null>(null);
  const safeText = text.trim() || LEARNING_SENTENCE;
  const currentCycle = useMemo(() => {
    // Inference must not even capture a training preview: that would run
    // backward and Adam on a clone behind the user's back.
    if (!sceneTraining) return null;
    try { return captureTrainingCycle(net, safeText); } catch { return null; }
  }, [net, safeText, version, sceneTraining]);
  const fallbackFlow = useMemo(() => inferenceFlow(net, safeText), [net, safeText, version]);
  // After an applied update, keep showing the exact snapshot that was applied.
  // A new live preview is used only when the user applies the next step.
  const cycle = sceneTraining
    ? applied?.text === safeText ? applied.cycle : currentCycle
    : null;
  const flow = cycle?.beforeFlow ?? fallbackFlow;
  const norms = cycle ? gradNorms(cycle.grads) : {};

  useEffect(() => { setApplied(null); setStep(0); }, [text, epoch]);
  useEffect(() => { setStep(0); setPlaying(false); setForwardStage(null); }, [sceneTraining]);

  const go = (next: number) => {
    setStep(Math.max(0, Math.min(STEPS.length - 1, next)));
    setPlaying(false);
    setForwardStage(null);
  };

  const handleStage = (id: FlowStageId) => {
    if (!sceneTraining) return;
    const trainingStep = id === "target" ? 1 : id === "loss" ? 2 : id === "backprop" ? 3 : id === "adam" ? 4 : -1;
    if (trainingStep >= 0) {
      go(trainingStep);
      return;
    }
    // Forward blocks have their own explanation instead of being incorrectly
    // presented as the prediction/target/loss step.
    setForwardStage(id);
    setPlaying(false);
  };

  const apply = () => {
    if (!currentCycle) return;
    onTrainContent(safeText);
    setApplied({ text: safeText, cycle: currentCycle });
  };

  const current = STEPS[step];
  const activeForwardStage = forwardStage
    ? FLOW_STAGE_BY_ID.get(forwardStage) ?? TRAINING_FLOW_STAGES.find((stage) => stage.id === forwardStage)
    : undefined;
  const displayedBefore = cycle?.before;
  const displayedAfter = cycle?.after;
  const displayedTarget = cycle?.target;
  const sceneFlow = !sceneTraining ? fallbackFlow : flow;
  const sceneAfterFlow = sceneTraining ? cycle?.afterFlow : undefined;
  const trainingInputPanel = (
    <>
      <label className="training-input mt-3 block">
        <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">{sceneTraining ? "Фраза для цикла обучения" : "Входной текст для использования модели"}</span>
        <input value={text} onChange={(event) => onText(event.target.value)} aria-label="Фраза для цикла обучения" placeholder={LEARNING_SENTENCE} className="mt-2 w-full rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-[14px] text-slate-100 outline-none focus:border-emerald-300/60" />
      </label>
      {cycle && <p className="training-ids mt-2 text-[10px] text-slate-500" data-preview-live-unchanged={cycle.modelUnchanged ? "true" : "false"}>ids: [{cycle.ids.join(", ")}] · targets хранятся отдельно: [{cycle.targets.join(", ")}] · preview на клоне: live-параметры {cycle.modelUnchanged ? "не изменены" : "изменены (ошибка)"}</p>}
      {sceneTraining && !cycle && <p role="alert" className="mt-2 rounded-lg bg-rose-400/10 p-2 text-[11px] text-rose-200">Не удалось построить цикл: введите непустую фразу.</p>}
      {sceneTraining && (
        <div className="training-level mt-2 flex flex-wrap items-center gap-1.5" role="group" aria-label="Уровень процесса обучения" data-training-level={trainingLevel}>
          <span className="mr-1 text-[10px] text-slate-500">Уровень:</span>
          <button type="button" data-training-level-option="simple" aria-pressed={trainingLevel === "simple"} onClick={() => setTrainingLevel("simple")} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${trainingLevel === "simple" ? "border-emerald-300/50 bg-emerald-400/15 text-emerald-100" : "border-white/10 bg-white/5 text-slate-400"}`}>Простой пример · один next-token</button>
          <button type="button" data-training-level-option="full" aria-pressed={trainingLevel === "full"} onClick={() => setTrainingLevel("full")} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${trainingLevel === "full" ? "border-emerald-300/50 bg-emerald-400/15 text-emerald-100" : "border-white/10 bg-white/5 text-slate-400"}`}>Полный процесс · все target-позиции</button>
        </div>
      )}
      {sceneTraining && cycle && <p className="mt-1 text-[10px] text-slate-500" data-training-level-description>{trainingLevel === "simple" ? "Простой уровень: один next-token prediction, его target, Loss и один реальный Adam-шаг." : "Полный уровень: сдвинутая последовательность, Loss по каждой target-позиции, средний Loss, градиенты и изменение параметров."}</p>}
    </>
  );

  return (
    <section className={`training-focus lesson-section rounded-2xl border border-emerald-300/20 bg-[#0d1628]/95 p-4 md:p-5 lg:flex lg:min-h-0 lg:flex-1 lg:flex-col lg:overflow-hidden`} aria-label="Учебный цикл обучения" data-live-steps={net.steps} data-model-version={version}>
      <div className="training-heading flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-emerald-300">{sceneTraining ? "Режим B · реальный training cycle" : "Режим C · использование модели"}</div>
          <h2 className="mt-1 text-[17px] font-bold text-white">{sceneTraining ? "Как нейросеть обучается?" : "Как используется обученная модель?"}</h2>
          <p className="training-heading-subtitle mt-1 text-[11px] text-slate-500">{sceneTraining ? "Prediction и target разделены: жёлтый поток идёт в Loss в обход Transformer." : "Только forward и предсказание. Target, Loss, Backpropagation и Adam не выполняются."}</p>
        </div>
        <ProvenanceBadge type="real" />
      </div>

      <div className="lesson-workspace training-grid mt-3 grid min-h-0 gap-3 lg:flex-1 lg:grid-cols-[minmax(0,0.75fr)_minmax(0,1.25fr)] lg:grid-rows-1" data-lesson-workspace="learning">
        <div className="training-scene lesson-scene min-h-0 overflow-hidden" data-scene-panel>
        <SceneExplorer
          compact
          net={net}
          flow={sceneFlow}
          afterFlow={sceneAfterFlow}
          training={sceneTraining}
          onTrainingChange={trainingLocked ? undefined : setSceneTraining}
          trainingCycle={cycle}
          selectedStage={sceneTraining ? forwardStage ?? undefined : undefined}
          onStageSelect={sceneTraining ? handleStage : undefined}
          showArchitecture
          selectedToken={selectedToken}
          onTokenSelect={setSelectedToken}
          head={head}
          onHead={setHead}
          step={step}
          onStep={go}
          playing={playing}
          onPlaying={setPlaying}
          gradientNorm={sceneTraining ? cycle ? norms["слой 1 · Q,K,V"] ?? 0 : 0 : 0}
        />
        </div>
        <div className="training-panel lesson-explanation relative min-h-0 lg:flex lg:flex-col lg:overflow-hidden" data-explanation-panel>
      {trainingInputPanel}
      <div className="training-token-sync mt-3 rounded-lg bg-white/[0.02] px-2 py-1.5"><TokenSyncBar compact flow={sceneFlow} selectedToken={selectedToken} onTokenSelect={setSelectedToken} /></div>
      {sceneTraining && activeForwardStage ? (
        <div className="training-forward-panel mt-4 rounded-xl border border-cyan-300/20 bg-cyan-400/[0.04] p-3.5" data-forward-stage={forwardStage}>
          <div className="flex items-center gap-2"><span className="font-mono text-[11px] text-cyan-300">3D</span><h3 className="text-[14px] font-bold text-white">{activeForwardStage.title}</h3></div>
          <ExplanationBody simple={activeForwardStage.description} detailed={`Выбран токен ${selectedToken + 1} из ${sceneFlow.tokens.length}; ID ${sceneFlow.ids[selectedToken] ?? "—"}. Значения в панели выше взяты из того же forward.`} technical={activeForwardStage.formula} level={level} />
          <div className="mt-3 flex flex-wrap items-center gap-2"><ProvenanceBadge type="real" /><button type="button" onClick={() => go(0)} className="rounded-lg bg-cyan-500 px-3 py-1.5 text-[11px] font-semibold text-white">Вернуться к Prediction</button></div>
        </div>
      ) : sceneTraining ? <>
      <nav className="training-steps mt-4 flex shrink-0 flex-wrap gap-1.5" aria-label="Этапы обучения">
        {STEPS.map((item, index) => <button key={item.title} type="button" title={item.title} aria-label={item.title} onClick={() => go(index)} aria-pressed={step === index} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${step === index ? "border-emerald-300/60 bg-emerald-400/15 text-emerald-100" : "border-white/10 bg-white/[0.03] text-slate-400"}`}><span className="mr-1 font-mono opacity-60">{index + 1}</span>{item.short}</button>)}
      </nav>

      <div className="training-explanation training-step-explanation mt-4 shrink-0 rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
        <div className="flex items-center gap-2"><span className="font-mono text-[11px] text-emerald-300">0{step + 1}</span><h3 className="text-[14px] font-bold text-white">{current.title}</h3></div>
        <ExplanationBody simple={current.simple} detailed={current.detailed} technical={current.technical} level={level} />
      </div>

      <div className="training-controls shrink-0"><ExplanationControls level={level} onLevel={onLevel} step={step} total={STEPS.length} onPrev={() => go(step - 1)} onNext={() => go(step + 1)} /></div>
      <div className="training-secondary min-h-0 lg:flex-1 lg:overflow-y-auto">
      {sceneTraining && trainingLevel === "full" && cycle && <div className="training-full-process mt-3 rounded-xl border border-emerald-300/20 bg-emerald-400/[0.03] p-3"><TrainingPositions cycle={cycle} /></div>}
      <details className="training-step-details mt-3 rounded-xl border border-white/10 bg-white/[0.02]">
        <summary className="cursor-pointer px-3 py-2 text-[11px] font-semibold text-slate-300">Данные текущего шага</summary>
        <div className="training-step-details-content max-h-[45vh] overflow-y-auto border-t border-white/10 p-3">
      {step === 0 && cycle && <div className="mt-3 grid gap-3 lg:grid-cols-2"><PredictionList title="Prediction до target" snapshot={cycle.before} /><div className="rounded-xl border border-cyan-300/20 bg-cyan-400/[0.05] p-3"><div className="text-[11px] font-semibold text-cyan-100">Что видит forward</div><p className="mt-2 break-words font-mono text-[12px] text-slate-300">[{cycle.ids.join(", ")}]</p><p className="mt-2 text-[11px] leading-relaxed text-slate-400">Target здесь ещё не показан и не передан в forward.</p><ProvenanceBadge type="real" /></div></div>}

      {step === 1 && cycle && <div className="mt-3 grid gap-3 sm:grid-cols-3"><MetricCard label="Target токен" value={tokenLabel(cycle.target.token)} note={`ID ${cycle.target.id} · показан только теперь`} tone="amber" /><MetricCard label="p(target) до обучения" value={`${(cycle.target.beforeProb * 100).toFixed(2)}%`} note="реальная вероятность из prediction" tone="cyan" /><MetricCard label="Loss последней позиции" value={fmt(cycle.target.beforeLoss, 4)} note="−ln p(target)" tone="green" /></div>}

      {step === 2 && cycle && <div className="mt-3 space-y-3" data-loss-level={trainingLevel}>
        {trainingLevel === "simple" ? <div className="grid gap-2 sm:grid-cols-2"><MetricCard label="Loss одного next-token" value={fmt(cycle.target.beforeLoss, 4)} note="−ln p(target) для видимого примера" tone="green" /><MetricCard label="p(target) до обучения" value={`${(cycle.target.beforeProb * 100).toFixed(2)}%`} note="реальная вероятность текущего forward" tone="cyan" /></div> : <><div className="grid gap-2 sm:grid-cols-3"><MetricCard label="Loss последней позиции" value={fmt(cycle.target.beforeLoss, 4)} note="−ln вероятности target" tone="green" /><MetricCard label="Средний loss пары" value={fmt(cycle.preview.loss, 4)} note="среднее по всем content-позициям" tone="green" /><MetricCard label="Loss после preview Adam" value={fmt(cycle.preview.lossAfter, 4)} note="на клоне весов" tone="green" /></div><div className="flex flex-wrap gap-1.5">{cycle.positionLosses.map((value, index) => <span key={index} className="rounded-lg bg-white/5 px-2 py-1 font-mono text-[10px] text-slate-300">t{index + 1}: {fmt(value, 3)}</span>)}</div></>}
        <p className="text-[10px] text-slate-500"><ProvenanceBadge type="real" /> Все значения пересчитаны из current forward и target.</p>
      </div>}

      {step === 3 && cycle && <div className="mt-3 space-y-3"><div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{Object.entries(norms).map(([name, value]) => <MetricCard key={name} label={name} value={fmt(value, 4)} note="Frobenius norm реального градиента" tone="green" />)}</div>{(level >= 1 || trainingLevel === "full") && <MatrixTable matrix={cycle.grads.layers[0]?.Wq ?? []} rowLabels={Array.from({ length: cycle.grads.layers[0]?.Wq.length ?? 0 }, (_, index) => `Wq ${index + 1}`)} maxRows={4} maxColumns={4} heat ariaLabel="Реальный градиент Wq после backpropagation" />}</div>}

      {step === 4 && cycle && <div className="mt-3"><ParameterChanges cycle={cycle} /><button type="button" data-action="apply-adam" onClick={apply} className="mt-3 rounded-xl bg-emerald-500 px-4 py-2 text-[12px] font-bold text-white">Применить Adam-шаг</button><p className="mt-2 text-[10px] text-slate-500">Кнопка применяет content-пары к live-модели. До нажатия preview работал только на клоне; improvement каждого предсказания не гарантируется.</p></div>}

      {step === 5 && <>
        <div className="mt-3 grid gap-3 lg:grid-cols-2">
          <PredictionList title={applied?.text === safeText ? "Prediction до применённого шага" : "Prediction до Adam"} snapshot={displayedBefore ?? fallbackFlowToSnapshot(fallbackFlow)} />
          <PredictionList title={applied?.text === safeText ? "Prediction после применённого Adam-шага" : "Prediction после Adam · preview"} snapshot={displayedAfter ?? fallbackFlowToSnapshot(fallbackFlow)} />
        </div>
        {displayedTarget && <div className="mt-3 max-w-sm"><MetricCard label="p(target) после шага" value={`${(displayedTarget.afterProb * 100).toFixed(2)}%`} note={applied?.text === safeText ? "значение после реально применённого шага" : "значение на клоне preview"} tone="cyan" /></div>}
      </>}
      {applied?.text === safeText && <p data-adam-applied="true" className="mt-3 rounded-lg border border-emerald-300/20 bg-emerald-400/[0.06] p-2 text-[11px] text-emerald-100">Adam-шаг применён. Live-модель изменилась; ниже можно сравнить новое prediction с сохранённым до-шагом.</p>}
        </div>
      </details>

      <EpochsPanel history={history} epoch={epoch} onTrain={onTrain} />
      </div>
      </> : <div className="training-inference-panel mt-4 min-h-0 rounded-xl border border-cyan-300/20 bg-cyan-400/[0.04] p-3.5 lg:flex lg:flex-1 lg:flex-col lg:overflow-hidden" data-inference-panel>
        <div className="training-inference-copy shrink-0">
        <div className="flex items-center gap-2"><span className="font-mono text-[11px] text-cyan-300">01</span><h3 className="text-[14px] font-bold text-white">Использование модели · только forward</h3></div>
        <ExplanationBody
          level={level}
          simple="Модель получает входной текст, токенизирует его и вычисляет предсказание. Правильный ответ не нужен и не передаётся в Transformer."
          detailed="В этом режиме не вызываются captureTrainingCycle, loss, backward и Adam. Веса и training step counter остаются неизменными."
          technical="inference: ids → E[id] + P[pos] → Transformer → logits → softmax; target = ∅"
        />
        </div>
        <details className="training-inference-details mt-3 min-h-0 rounded-xl border border-white/10 bg-white/[0.02]">
          <summary className="cursor-pointer px-3 py-2 text-[11px] font-semibold text-slate-300">Prediction и IDs</summary>
          <div className="training-inference-details-content max-h-[45vh] overflow-y-auto border-t border-white/10 p-3">
        <div className="grid gap-3 lg:grid-cols-2">
          <PredictionList title="Предсказание без target" snapshot={fallbackFlowToSnapshot(fallbackFlow)} />
          <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="text-[11px] font-semibold text-cyan-100">Что участвует в вычислении</div>
            <p className="mt-2 break-words font-mono text-[11px] text-slate-300">ids: [{fallbackFlow.ids.join(", ")}]</p>
            <p className="mt-2 text-[11px] leading-relaxed text-slate-400">Loss, Backpropagation и Adam отсутствуют. live steps: {net.steps}.</p>
            <ProvenanceBadge type="real" />
          </div>
        </div>
          </div>
        </details>
        <div className="training-controls shrink-0"><ExplanationControls level={level} onLevel={onLevel} step={0} total={1} onPrev={() => {}} onNext={() => {}} /></div>
      </div>}
        </div>
      </div>
    </section>
  );
}

function fallbackFlowToSnapshot(flow: ReturnType<typeof inferenceFlow>): PredictionSnapshot {
  return { ids: flow.ids.slice(), candidates: flow.candidates, probs: flow.probs.slice(), logits: flow.logits.slice(), probSum: flow.probs.reduce((sum, value) => sum + value, 0) };
}
