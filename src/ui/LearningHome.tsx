import { useMemo, useState } from "react";
import type { GPTNet } from "../sim/transformer";
import { inferenceFlow } from "../sim/flow";
import type { HistoryPoint } from "./TransformerLab";
import { LearningJourney } from "./LearningJourney";
import { TrainingJourney } from "./TrainingJourney";
import { ModeComparison } from "./ModeComparison";
import { GeneralizationExperiment } from "./GeneralizationExperiment";
import { SceneExplorer } from "./SceneExplorer";
import { ProvenanceBadge, type ExplanationLevel } from "./LearningUI";

type LearningMode = "journey" | "learning" | "compare" | "experiment";

const MODES: { id: LearningMode; short: string; title: string }[] = [
  { id: "journey", short: "Понимание текста", title: "Как нейросеть понимает текст?" },
  { id: "learning", short: "Обучение", title: "Как нейросеть обучается?" },
  { id: "compare", short: "Сравнение", title: "Обучение и использование" },
  { id: "experiment", short: "Эксперимент", title: "Запоминание и обобщение" },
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
  const [mode, setMode] = useState<LearningMode>("journey");
  const [level, setLevel] = useState<ExplanationLevel>(0);
  const [journeyStep, setJourneyStep] = useState(0);
  const [selectedToken, setSelectedToken] = useState(0);
  const [head, setHead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const flow = useMemo(() => inferenceFlow(net, text), [net, text, version]);
  const currentMode = MODES.find((item) => item.id === mode)!;

  const changeMode = (next: LearningMode) => {
    setMode(next);
    setPlaying(false);
  };

  return (
    <div className={`min-h-screen bg-[#070d19] text-slate-200 ${mode === "learning" ? "lg:flex lg:h-screen lg:flex-col lg:overflow-hidden" : ""}`}>
      <header className={`shrink-0 border-b border-white/10 bg-[#0a1222]/95 ${mode === "learning" ? "learning-header" : ""}`}>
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
          <nav className="mt-3 grid grid-cols-2 gap-1 pb-1 sm:flex sm:overflow-x-auto" aria-label="Учебные режимы">
            {MODES.map((item) => <button key={item.id} type="button" data-learning-mode={item.id} onClick={() => changeMode(item.id)} aria-pressed={mode === item.id} className={`min-w-0 rounded-xl border px-3 py-2 text-left transition sm:shrink-0 ${mode === item.id ? "border-cyan-300/50 bg-cyan-400/15 text-cyan-100" : "border-white/10 bg-white/[0.02] text-slate-400 hover:bg-white/[0.06]"}`}><span className="block text-[11px] font-semibold">{item.short}</span><span className="mt-0.5 block text-[9px] opacity-70">{item.title}</span></button>)}
          </nav>
        </div>
      </header>

      <main className={`mx-auto max-w-[1500px] px-4 md:px-7 ${mode === "learning" ? "min-h-0 py-3 lg:flex lg:min-h-0 lg:flex-1 lg:flex-col lg:py-4" : "py-5 md:py-6"}`}>
        {mode !== "learning" && <div className="mb-5 flex flex-wrap items-end gap-3">
          <div className="mr-auto max-w-3xl">
            <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-cyan-300">От простой идеи к формуле</div>
            <h1 className="mt-1 text-[24px] font-bold tracking-tight text-white md:text-[30px]">{currentMode.title}</h1>
            <p className="mt-2 text-[12px] leading-relaxed text-slate-400">Сначала объяснение простыми словами. Научный термин и формула открываются по запросу. Все числа помечены как реальный расчёт или упрощение.</p>
          </div>
          <div className="flex flex-wrap gap-2"><ProvenanceBadge type="real" /><ProvenanceBadge type="simplification" /><ProvenanceBadge type="illustration" /></div>
        </div>}

        {(mode === "journey" || mode === "compare") && <label className="mb-5 block rounded-2xl border border-white/10 bg-[#0d1628]/90 p-4">
          <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">Входной текст</span>
          <textarea value={text} onChange={(event) => onText(event.target.value)} rows={2} aria-label="Начало фразы" placeholder="кот сидит на окне" className="mt-2 w-full resize-y rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-[14px] normal-case leading-snug text-slate-100 outline-none placeholder:text-slate-600 focus:border-cyan-300/60" />
          <span className="mt-1 block text-[10px] text-slate-500">Измените фразу — токены, векторы, attention и predictions пересчитаются реальной моделью.</span>
        </label>}

        {mode === "journey" && <div className="grid items-start gap-5 2xl:grid-cols-[minmax(0,1fr)_420px]">
          <LearningJourney net={net} flow={flow} nextFlow={flow} step={journeyStep} onStep={setJourneyStep} selectedToken={selectedToken} onTokenSelect={setSelectedToken} level={level} onLevel={setLevel} />
          <SceneExplorer net={net} flow={flow} selectedToken={selectedToken} onTokenSelect={setSelectedToken} head={head} onHead={setHead} step={journeyStep} onStep={setJourneyStep} playing={playing} onPlaying={setPlaying} />
        </div>}

        {mode === "learning" && <TrainingJourney net={net} version={version} text={text} onText={onText} onTrainContent={onTrainContent} onTrain={onTrain} epoch={epoch} history={history} level={level} onLevel={setLevel} />}
        {mode === "compare" && <ModeComparison net={net} text={text} onTrainContent={onTrainContent} level={level} onLevel={setLevel} />}
        {mode === "experiment" && <GeneralizationExperiment level={level} onLevel={setLevel} />}

        <footer className={`${mode === "learning" ? "hidden" : "mt-6"} flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-4 text-[10px] text-slate-500`}>
          <span>Реальный Transformer · BPE · forward · backward · Adam · causal attention</span>
          <button type="button" onClick={onOpenLab} className="text-cyan-300 hover:text-cyan-100">Открыть полные тензоры и тесты →</button>
        </footer>
      </main>
    </div>
  );
}
