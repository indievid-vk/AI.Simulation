import { useEffect, useState, type ReactNode } from "react";
import type { InferenceFlow } from "../sim/flow";
import { tokenLabel } from "../sim/flow";
import type { GPTNet } from "../sim/transformer";
import type { TrainingCycleSnapshot } from "../sim/learning";
import type { FlowStageId } from "../data/stages";
import { fmt } from "../sim/math";
import { TransformerScene } from "../scene/TransformerScene";
import { DataFlowDiagram } from "./DataFlowDiagram";
import { MatrixTable } from "./MatrixTable";
import { ProvenanceBadge } from "./LearningUI";
import { TOKEN_SELECT_CLASS } from "../tokenSelection";

type DataView = "ep" | "qkv" | "attention" | "ffn";

function CollapsiblePanel({ compact, summary, children }: { compact: boolean; summary: string; children: ReactNode }) {
  if (!compact) return <>{children}</>;
  return <details className="scene-data-panel mt-2"><summary className="cursor-pointer text-[10px] font-semibold text-slate-300">{summary}</summary><div className="scene-data-content mt-2 max-h-[45vh] overflow-auto">{children}</div></details>;
}

function Vector({ label, values, tone = "cyan" }: { label: string; values: number[]; tone?: "cyan" | "violet" | "amber" }) {
  const color = tone === "violet" ? "text-violet-200" : tone === "amber" ? "text-amber-200" : "text-cyan-200";
  return (
    <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2.5">
      <div className="text-[10px] uppercase tracking-[0.1em] text-slate-500">{label}</div>
      <div className="mt-2 flex flex-wrap gap-1 font-mono text-[10px]">
        {values.slice(0, 8).map((value, index) => <span key={index} className={color}>{value >= 0 ? "+" : ""}{fmt(value, 3)}</span>)}
        {values.length > 8 && <span className="text-slate-500">… +{values.length - 8}</span>}
      </div>
    </div>
  );
}

function headSlice(flow: InferenceFlow, matrix: number[], head: number): number[] {
  const heads = Math.max(1, flow.attention.length);
  const width = Math.max(1, Math.floor(matrix.length / heads));
  const start = Math.min(head, heads - 1) * width;
  return matrix.slice(start, start + width);
}

export function SceneExplorer({
  net,
  flow,
  afterFlow,
  training = false,
  onTrainingChange,
  selectedStage,
  onStageSelect,
  selectedToken,
  onTokenSelect,
  head,
  onHead,
  step,
  onStep,
  playing,
  onPlaying,
  gradientNorm = 0,
  trainingCycle = null,
  showArchitecture = false,
  compact = false,
}: {
  net: GPTNet;
  flow: InferenceFlow;
  afterFlow?: InferenceFlow;
  training?: boolean;
  trainingCycle?: TrainingCycleSnapshot | null;
  selectedStage?: FlowStageId;
  onStageSelect?: (id: FlowStageId) => void;
  showArchitecture?: boolean;
  compact?: boolean;
  onTrainingChange?: (training: boolean) => void;
  selectedToken: number;
  onTokenSelect: (index: number) => void;
  head: number;
  onHead: (head: number) => void;
  step: number;
  onStep: (step: number) => void;
  playing: boolean;
  onPlaying: (playing: boolean) => void;
  gradientNorm?: number;
}) {
  const [view, setView] = useState<DataView>("ep");
  const [fullscreen, setFullscreen] = useState(false);
  const tokenIndex = Math.max(0, Math.min(selectedToken, flow.tokens.length - 1));
  const headIndex = Math.max(0, Math.min(head, Math.max(0, flow.attention.length - 1)));
  const lastLayer = flow.layers[flow.layers.length - 1];

  useEffect(() => { onTokenSelect(0); }, [flow.ids.join(",")]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!fullscreen) return;
    const previousOverflow = document.body.style.overflow;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setFullscreen(false);
    };
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", closeOnEscape);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", closeOnEscape);
    };
  }, [fullscreen]);

  const views: { id: DataView; label: string }[] = [
    { id: "ep", label: "E / P / E+P" },
    { id: "qkv", label: "Q / K / V" },
    { id: "attention", label: "Attention" },
    { id: "ffn", label: "FFN" },
  ];

  return (
    <section className={`overflow-hidden rounded-xl border border-white/10 bg-[#080f1e] ${compact ? "scene-compact relative lg:flex lg:h-full lg:min-h-0 lg:flex-col" : ""} ${fullscreen ? "scene-fullscreen" : ""}`} aria-label="Интерактивная 3D-схема передачи данных" role={fullscreen ? "dialog" : undefined} aria-modal={fullscreen ? true : undefined}>
      <div className="scene-header flex shrink-0 flex-wrap items-center gap-2 border-b border-white/10 px-3 py-2">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-cyan-300">3D data flow · пять блоков</div>
          <p className="scene-header-subtitle mt-0.5 text-[10px] text-slate-500">{training ? "два потока: вход + отдельный target → Loss → backward → Adam" : "один поток: вход → Transformer → предсказание; веса не изменяются"}</p>
        </div>
        {onTrainingChange && (!showArchitecture || compact) && <div className="flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5" role="group" aria-label="Режим 3D-схемы">
          <button type="button" onClick={() => onTrainingChange(true)} aria-pressed={training} className={`rounded-md px-2 py-1 text-[10px] ${training ? "bg-emerald-400/20 text-emerald-100" : "text-slate-400"}`}>Обучение</button>
          <button type="button" onClick={() => onTrainingChange(false)} aria-pressed={!training} className={`rounded-md px-2 py-1 text-[10px] ${!training ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>Использование модели</button>
        </div>}
        {compact && <button type="button" onClick={() => setFullscreen((value) => !value)} aria-label={fullscreen ? "Вернуться к текущему объяснению" : "Развернуть 3D на весь экран"} className="shrink-0 rounded-lg border border-cyan-300/30 bg-cyan-400/10 px-2 py-1 text-[10px] font-semibold text-cyan-100">{fullscreen ? "← К объяснению" : "⛶ Развернуть 3D"}</button>}
        <ProvenanceBadge type="real" />
      </div>

      {showArchitecture && (compact ? <details className="scene-architecture shrink-0 border-b border-white/10 bg-[#091222]">
        <summary className="cursor-pointer px-3 py-2 text-[10px] font-semibold text-slate-300">Схема информационных потоков</summary>
        <div className="scene-architecture-content max-h-[60vh] overflow-auto"><DataFlowDiagram
          training={training}
          net={net}
          flow={flow}
          cycle={training ? trainingCycle : null}
          gradientNorm={gradientNorm}
          onTrainingChange={onTrainingChange}
        /></div>
      </details> : <DataFlowDiagram
        training={training}
        net={net}
        flow={flow}
        cycle={training ? trainingCycle : null}
        gradientNorm={gradientNorm}
        onTrainingChange={onTrainingChange}
      />)}

      <TransformerScene
        net={net}
        flow={flow}
        afterFlow={afterFlow}
        training={training}
        trainingCycle={trainingCycle}
        selected={selectedStage}
        onStageSelect={onStageSelect}
        selectedToken={tokenIndex}
        onTokenSelect={onTokenSelect}
        head={headIndex}
        gradientNorm={gradientNorm}
        step={step}
        onStep={onStep}
        playing={playing}
        onPlaying={onPlaying}
        compact={compact}
      />

      <div className="scene-token-panel shrink-0 border-t border-white/10 p-3">
        <div className="scene-tokens flex flex-wrap items-center gap-2">
          <span className="text-[10px] uppercase tracking-[0.12em] text-slate-500">Токен в 3D</span>
          <div className="flex max-w-full flex-wrap gap-1">
            {flow.tokens.map((token, index) => <button key={`${token}-${index}`} type="button" data-scene-token={index} data-token-id={flow.ids[index]} data-token-label={tokenLabel(token)} data-token-selected={tokenIndex === index ? "true" : "false"} style={{ animationDelay: `${index * 55}ms` }} onClick={() => onTokenSelect(index)} aria-pressed={tokenIndex === index} className={`token-reveal rounded-md border px-2 py-1 font-mono text-[10px] ${tokenIndex === index ? TOKEN_SELECT_CLASS : "border-white/10 bg-white/5 text-slate-400"}`}>{tokenLabel(token)} <span className="opacity-60">#{flow.ids[index]}</span></button>)}
          </div>
          <label className="ml-auto text-[10px] text-slate-500">голова <select aria-label="Голова 3D-схемы" value={headIndex} onChange={(event) => onHead(Number(event.target.value))} className="ml-1 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-white">{flow.attention.map((_, index) => <option key={index} value={index}>{index + 1}</option>)}</select></label>
        </div>

        <CollapsiblePanel compact={compact} summary="Данные 3D">
        <div className="mt-3 flex flex-wrap gap-1" role="group" aria-label="Данные 3D-схемы">
          {views.map((item) => <button key={item.id} type="button" onClick={() => setView(item.id)} aria-pressed={view === item.id} className={`rounded-lg px-2.5 py-1.5 text-[10px] font-semibold ${view === item.id ? "bg-cyan-400/20 text-cyan-100" : "bg-white/5 text-slate-400"}`}>{item.label}</button>)}
        </div>

        <div className="mt-3">
          {view === "ep" && <div className="grid gap-2 md:grid-cols-3"><Vector label={`E[id] · токен ${tokenLabel(flow.tokens[tokenIndex])}`} values={flow.embeddings[tokenIndex] ?? []} tone="violet" /><Vector label={`P[pos=${tokenIndex}]`} values={flow.positions[tokenIndex] ?? []} /><Vector label="E + P · вход Transformer" values={flow.x0[tokenIndex] ?? []} /></div>}
          {view === "qkv" && lastLayer && <div className="grid gap-2 md:grid-cols-3"><Vector label={`Q · голова ${headIndex + 1}`} values={headSlice(flow, lastLayer.Q[tokenIndex] ?? [], headIndex)} /><Vector label={`K · голова ${headIndex + 1}`} values={headSlice(flow, lastLayer.K[tokenIndex] ?? [], headIndex)} tone="violet" /><Vector label={`V · голова ${headIndex + 1}`} values={headSlice(flow, lastLayer.V[tokenIndex] ?? [], headIndex)} tone="amber" /></div>}
          {view === "attention" && <div><MatrixTable matrix={lastLayer?.attn[headIndex] ?? []} rowLabels={flow.tokens.map(tokenLabel)} columnLabels={flow.tokens.map(tokenLabel)} heat selectedRow={tokenIndex} selectedColumn={tokenIndex} onSelectRow={onTokenSelect} onSelectColumn={onTokenSelect} ariaLabel="Тепловая карта attention 3D-схемы" /><p className="mt-1 text-[10px] text-slate-500">Нули в верхнем треугольнике — causal mask. Веса — реальный softmax выбранной головы.</p></div>}
          {view === "ffn" && lastLayer && <div className="grid gap-2 md:grid-cols-2"><Vector label="FFN · скрытый слой после GELU" values={lastLayer.ffHidden[tokenIndex] ?? []} tone="violet" /><Vector label="FFN · выход" values={lastLayer.ffOut[tokenIndex] ?? []} /></div>}
        </div>

        {training && afterFlow && <div className="mt-3 grid gap-2 sm:grid-cols-3"><div className="rounded-lg bg-white/[0.03] p-2"><div className="text-[10px] text-slate-500">prediction до</div><div className="mt-1 font-mono text-[11px] text-cyan-200">{tokenLabel(flow.candidates[0]?.token ?? "—")} · {((flow.candidates[0]?.prob ?? 0) * 100).toFixed(2)}%</div></div><div className="rounded-lg bg-white/[0.03] p-2"><div className="text-[10px] text-slate-500">prediction после</div><div className="mt-1 font-mono text-[11px] text-cyan-200">{tokenLabel(afterFlow.candidates[0]?.token ?? "—")} · {((afterFlow.candidates[0]?.prob ?? 0) * 100).toFixed(2)}%</div></div><div className="rounded-lg bg-emerald-400/[0.06] p-2"><div className="text-[10px] text-slate-500">‖∇ Q,K,V‖</div><div className="mt-1 font-mono text-[11px] text-emerald-200">{fmt(gradientNorm, 5)}</div></div></div>}
        </CollapsiblePanel>
      </div>
    </section>
  );
}
