import { useMemo, useState } from "react";
import { gradNorms, type GPTNet } from "../sim/transformer";
import { inferenceFlow } from "../sim/flow";
import { captureTrainingCycle } from "../sim/learning";
import type { FlowStageId } from "../data/stages";
import type { HistoryPoint } from "./TransformerLab";
import { LearningJourney } from "./LearningJourney";
import { TrainingJourney } from "./TrainingJourney";
import { ModeComparison } from "./ModeComparison";
import { GeneralizationExperiment } from "./GeneralizationExperiment";
import { SceneExplorer } from "./SceneExplorer";
import { LessonWorkspace } from "./LessonWorkspace";
import { TokenSyncBar } from "./TokenSyncBar";
import { ProvenanceBadge, type ExplanationLevel } from "./LearningUI";

export type LearningMode = "learning" | "inference" | "journey" | "compare" | "experiment";

/** The order is part of the lesson: training first, inference second. */
export const LEARNING_MODES: { id: LearningMode; short: string; title: string }[] = [
  { id: "learning", short: "Обучение", title: "Реальный цикл обучения" },
  { id: "inference", short: "Использование модели", title: "Только forward" },
  { id: "journey", short: "Понимание текста", title: "От текста до вероятностей" },
  { id: "compare", short: "Сравнение", title: "Обучение и использование" },
  { id: "experiment", short: "Эксперимент — запоминание и обобщение", title: "Train, holdout и novel" },
];

export function LearningHome({
  net,
  version,
  text,
  onText,
  epoch,
  history,
  onTrain,
  onReset,
  onTrainContent,
  onOpenLab,
}: {
  net: GPTNet;
  version: number;
  text: string;
  onText: (text: string) => void;
  epoch: number;
  history: HistoryPoint[];
  onTrain: (epochs: number) => void;
  onReset: () => void;
  onTrainContent: (text: string) => void;
  onOpenLab: () => void;
}) {
  const [mode, setMode] = useState<LearningMode>("learning");
  const [level, setLevel] = useState<ExplanationLevel>(0);
  const [lessonStep, setLessonStep] = useState(0);
  const [sceneStep, setSceneStep] = useState(0);
  const [sceneStage, setSceneStage] = useState<FlowStageId | null>(null);
  const [selectedToken, setSelectedToken] = useState(0);
  const [head, setHead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [compareTraining, setCompareTraining] = useState(false);
  const flow = useMemo(() => inferenceFlow(net, text), [net, text, version]);
  const comparisonCycle = useMemo(() => {
    if (mode !== "compare" || !compareTraining) return null;
    try { return captureTrainingCycle(net, text); } catch { return null; }
  }, [mode, compareTraining, net, text, version]);
  const displayedFlow = mode === "compare" && comparisonCycle ? comparisonCycle.beforeFlow : flow;
  const currentMode = LEARNING_MODES.find((item) => item.id === mode)!;

  const changeMode = (next: LearningMode) => {
    setMode(next);
    setLessonStep(0);
    setSceneStep(0);
    setSceneStage(null);
    setSelectedToken(0);
    setHead(0);
    setPlaying(false);
  };

  const changeLessonStep = (next: number) => {
    setSceneStage(null);
    setLessonStep(next);
    if (mode === "journey" || mode === "inference") {
      // Two explanation chapters share the Transformer block: attention and
      // the complete block. The final chapter is the next-token block.
      const sceneSteps = [0, 1, 2, 3, 3, 4];
      setSceneStep(sceneSteps[next] ?? next);
    } else {
      setSceneStep(next);
    }
  };
  const changeSceneStep = (next: number) => {
    setSceneStage(null);
    setSceneStep(next);
    if (mode === "journey" || mode === "inference") {
      setLessonStep(next === 4 ? 5 : next);
    } else {
      setLessonStep(next);
    }
  };
  const changeCompareTraining = (training: boolean) => {
    setSceneStage(null);
    setCompareTraining(training);
    setLessonStep(0);
    setSceneStep(0);
    setPlaying(false);
  };

  const handleSceneStage = (id: FlowStageId) => {
    if (mode !== "compare" && mode !== "experiment") return;
    setSceneStage(id);
    setPlaying(false);
  };

  const scene = (
    <SceneExplorer
      compact
      net={net}
      flow={displayedFlow}
      afterFlow={mode === "compare" && comparisonCycle ? comparisonCycle.afterFlow : undefined}
      training={mode === "compare" && compareTraining}
      onTrainingChange={mode === "compare" ? changeCompareTraining : undefined}
      trainingCycle={mode === "compare" && comparisonCycle ? comparisonCycle : null}
      selectedStage={sceneStage ?? undefined}
      onStageSelect={mode === "compare" || mode === "experiment" ? handleSceneStage : undefined}
      showArchitecture={mode === "compare"}
      gradientNorm={mode === "compare" && comparisonCycle ? gradNorms(comparisonCycle.grads)["слой 1 · Q,K,V"] ?? 0 : 0}
      selectedToken={selectedToken}
      onTokenSelect={setSelectedToken}
      head={head}
      onHead={setHead}
      step={sceneStep}
      onStep={changeSceneStep}
      playing={playing}
      onPlaying={setPlaying}
    />
  );

  return (
    <div className="learning-app min-h-screen bg-[#070d19] text-slate-200 lg:h-screen lg:overflow-hidden lg:flex lg:flex-col" data-learning-home data-active-mode={mode} data-live-steps={net.steps} data-model-version={version}>
      <header className="learning-header shrink-0 border-b border-white/10 bg-[#0a1222]/95">
        <div className="header-inner mx-auto max-w-[1500px] px-4 py-3 md:px-7">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-indigo-500 font-mono text-[12px] font-bold text-white shadow-lg shadow-cyan-950/30">T</div>
            <div className="mr-auto">
              <div className="text-[13px] font-bold tracking-wide text-white">Transformer Studio</div>
              <div className="header-subtitle text-[10px] uppercase tracking-[0.16em] text-slate-500">интерактивный учебный тренажёр</div>
            </div>
            <button type="button" onClick={onOpenLab} className="rounded-xl border border-cyan-300/30 bg-cyan-400/10 px-3 py-2 text-[11px] font-semibold text-cyan-100 transition hover:bg-cyan-400/20">Подробная лаборатория</button>
            <button type="button" onClick={onReset} className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-[11px] text-slate-300 transition hover:bg-white/10">Сбросить веса</button>
          </div>
          <nav className="mt-3 flex gap-1 overflow-x-auto pb-1" aria-label="Учебные режимы">
            {LEARNING_MODES.map((item, index) => (
              <button
                key={item.id}
                type="button"
                data-learning-mode={item.id}
                data-mode-number={index + 1}
                onClick={() => changeMode(item.id)}
                aria-pressed={mode === item.id}
                className={`min-w-[164px] rounded-xl border px-3 py-2 text-left transition lg:min-w-0 lg:flex-1 ${mode === item.id ? "border-cyan-300/50 bg-cyan-400/15 text-cyan-100" : "border-white/10 bg-white/[0.02] text-slate-400 hover:bg-white/[0.06]"}`}
              >
                <span className="block text-[11px] font-semibold"><span className="mr-1 font-mono opacity-60">{index + 1}.</span>{item.short}</span>
                <span className="mt-0.5 block truncate text-[9px] opacity-70">{item.title}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="learning-main mx-auto w-full max-w-[1500px] px-4 py-3 md:px-7 lg:flex lg:min-h-0 lg:flex-1 lg:flex-col lg:overflow-hidden lg:py-3">
        {mode !== "learning" && (
          <div className="phrase-editor mb-3 flex shrink-0 flex-wrap items-end gap-3 rounded-xl border border-white/10 bg-[#0d1628]/90 p-3" data-phrase-editor>
            <label className="min-w-0 flex-1">
              <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">Сквозная фраза · {currentMode.short}</span>
              <input
                value={text}
                onChange={(event) => onText(event.target.value)}
                aria-label="Сквозная фраза"
                placeholder="Кот сидит на окне"
                className="mt-1.5 w-full rounded-lg border border-white/10 bg-white/[0.04] px-3 py-2 text-[13px] text-slate-100 outline-none focus:border-cyan-300/60"
              />
            </label>
            <div className="flex flex-wrap gap-2"><ProvenanceBadge type="real" /><ProvenanceBadge type="simplification" /></div>
          </div>
        )}

        {mode === "learning" && (
          <TrainingJourney
            key="learning"
            net={net}
            version={version}
            text={text}
            onText={onText}
            onTrainContent={onTrainContent}
            onTrain={onTrain}
            epoch={epoch}
            history={history}
            level={level}
            onLevel={setLevel}
          />
        )}

        {(mode === "journey" || mode === "inference") && (
          <LessonWorkspace
            mode={mode}
            className="min-h-0 lg:flex-1"
            tokenSync={<TokenSyncBar flow={displayedFlow} selectedToken={selectedToken} onTokenSelect={setSelectedToken} />}
            explanation={(
              <LearningJourney
                net={net}
                flow={flow}
                nextFlow={flow}
                step={lessonStep}
                onStep={changeLessonStep}
                selectedToken={selectedToken}
                onTokenSelect={setSelectedToken}
                level={level}
                onLevel={setLevel}
                variant={mode === "inference" ? "inference" : "understanding"}
              />
            )}
            scene={scene}
          />
        )}

        {mode === "compare" && (
          <LessonWorkspace
            mode={mode}
            className="min-h-0 lg:flex-1"
            tokenSync={<TokenSyncBar flow={displayedFlow} selectedToken={selectedToken} onTokenSelect={setSelectedToken} />}
            explanation={(
              <ModeComparison
                net={net}
                text={text}
                onTrainContent={onTrainContent}
                level={level}
                onLevel={setLevel}
                step={lessonStep}
                onStep={changeLessonStep}
                stage={sceneStage}
                onCloseStage={() => setSceneStage(null)}
              />
            )}
            scene={scene}
          />
        )}

        {mode === "experiment" && (
          <LessonWorkspace
            mode={mode}
            className="min-h-0 lg:flex-1"
            tokenSync={<TokenSyncBar flow={displayedFlow} selectedToken={selectedToken} onTokenSelect={setSelectedToken} />}
            explanation={(
              <GeneralizationExperiment
                level={level}
                onLevel={setLevel}
                step={lessonStep}
                onStep={changeLessonStep}
                stage={sceneStage}
                onCloseStage={() => setSceneStage(null)}
              />
            )}
            scene={scene}
          />
        )}

        <footer className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3 text-[10px] text-slate-500 lg:hidden">
          <span>Реальный Transformer · BPE · forward · backward · Adam · causal attention</span>
          <button type="button" onClick={onOpenLab} className="text-cyan-300 hover:text-cyan-100">Открыть полные тензоры и тесты →</button>
        </footer>
      </main>
    </div>
  );
}
