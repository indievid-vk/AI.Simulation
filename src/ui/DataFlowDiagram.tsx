import { useEffect, useId, useMemo, useState } from "react";
import type { GPTNet } from "../sim/transformer";
import { tokenLabel, type InferenceFlow } from "../sim/flow";
import type { TrainingCycleSnapshot } from "../sim/learning";
import { fmt } from "../sim/math";

const CYAN = "#67e8f9";
const YELLOW = "#facc15";
const GREEN = "#4ade80";

function clip(value: string, length: number): string {
  return value.length > length ? `${value.slice(0, length - 1)}…` : value;
}

function FlowLine({ d, color, dashed = false, marker }: {
  d: string;
  color: string;
  dashed?: boolean;
  marker: string;
}) {
  return <path d={d} fill="none" stroke={color} strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={dashed ? "8 7" : undefined} markerEnd={`url(#${marker})`} />;
}

function MobileFlowNode({ title, lines, color, onClick, testId }: {
  title: string;
  lines: string[];
  color: string;
  onClick?: () => void;
  testId: string;
}) {
  return (
    <div
      data-mobile-flow-node={testId}
      role={onClick ? "button" : undefined}
      tabIndex={onClick ? 0 : undefined}
      onClick={onClick}
      onKeyDown={onClick ? (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onClick();
        }
      } : undefined}
      className={`rounded-lg border bg-[#0b1424] p-2.5 ${onClick ? "cursor-pointer" : ""}`}
      style={{ borderColor: color }}
    >
      <div className="text-[12px] font-bold" style={{ color }}>{title}{onClick ? " · нажмите" : ""}</div>
      {lines.map((line, index) => <div key={`${line}-${index}`} className="mt-1 break-words font-mono text-[10px] leading-relaxed text-slate-300">{line}</div>)}
    </div>
  );
}

function MobileArrow({ color, label }: { color: string; label?: string }) {
  return <div className="flex items-center justify-center gap-2 py-0.5 text-center text-[10px]" style={{ color }}><span aria-hidden="true">↓</span>{label && <span>{label}</span>}</div>;
}

function FlowNode({ x, y, w, h = 100, title, lines, color, onClick, testId }: {
  x: number;
  y: number;
  w: number;
  h?: number;
  title: string;
  lines: string[];
  color: string;
  onClick?: () => void;
  testId?: string;
}) {
  return (
    <g
      data-flow-node={testId}
      role={onClick ? "button" : undefined}
      tabIndex={onClick ? 0 : undefined}
      aria-label={onClick ? title : undefined}
      onClick={onClick}
      onKeyDown={onClick ? (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onClick();
        }
      } : undefined}
      style={onClick ? { cursor: "pointer" } : undefined}
    >
      <rect x={x} y={y} width={w} height={h} rx={14} fill="#0b1424" stroke={color} strokeWidth={onClick ? 2.5 : 1.5} />
      <text x={x + 14} y={y + 25} fill={color} fontSize={14} fontWeight={700}>{title}</text>
      {lines.map((line, index) => <text key={`${line}-${index}`} x={x + 14} y={y + 49 + index * 18} fill="#cbd5e1" fontSize={11.5} fontFamily="monospace">{line}</text>)}
      {onClick && <text x={x + w - 14} y={y + 25} textAnchor="end" fill={color} fontSize={10}>нажмите</text>}
    </g>
  );
}

/**
 * A data-flow diagram, not a decorative animation. The training view has two
 * independent inputs which meet only at cross-entropy; the inference view has
 * exactly one input path and no training operations.
 */
export function DataFlowDiagram({
  training,
  net,
  flow,
  cycle,
  gradientNorm,
  onTrainingChange,
}: {
  training: boolean;
  net: GPTNet;
  flow: InferenceFlow;
  cycle: TrainingCycleSnapshot | null;
  gradientNorm: number;
  onTrainingChange?: (training: boolean) => void;
}) {
  const markerId = useId().replace(/:/g, "");
  const [selectedTarget, setSelectedTarget] = useState(() => Math.max(0, (cycle?.targetProvenance.length ?? 1) - 1));

  useEffect(() => {
    setSelectedTarget(Math.max(0, (cycle?.targetProvenance.length ?? 1) - 1));
  }, [cycle]);

  const selected = cycle?.targetProvenance[selectedTarget] ?? cycle?.targetProvenance[cycle.targetProvenance.length - 1];
  const selectedLoss = selected && cycle ? cycle.positionLosses[selected.pairIndex] : NaN;
  const selectedProb = selected && cycle ? cycle.beforeFlow.probsByPosition[selected.pairIndex]?.[selected.id] ?? 0 : NaN;
  const top = flow.candidates[0];
  const fullSequence = useMemo(() => {
    if (!cycle || cycle.targetProvenance.length === 0) return { ids: [] as number[], tokens: [] as string[] };
    const last = cycle.targetProvenance[cycle.targetProvenance.length - 1];
    return { ids: [...cycle.ids, cycle.target.id], tokens: [...last.inputTokens, last.token] };
  }, [cycle]);

  const marker = (color: string) => `${markerId}-${color.replace("#", "")}`;
  const arrow = (color: string) => <marker id={marker(color)} viewBox="0 0 10 10" refX={9} refY={5} markerWidth={7} markerHeight={7} orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill={color} /></marker>;

  return (
    <section className="border-b border-white/10 bg-[#091222] p-3" aria-label="Схема информационных потоков" data-flow-diagram data-flow-mode={training ? "training" : "inference"}>
      <div className="flex flex-wrap items-start gap-2">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">Архитектура данных · не декоративная анимация</div>
          <h3 className="mt-1 text-[13px] font-bold text-white">{training ? "Обучение: два параллельных потока" : "Использование модели: один поток"}</h3>
        </div>
        {onTrainingChange && <div className="flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5" role="group" aria-label="Режим схемы данных">
          <button type="button" data-flow-mode-button="training" onClick={() => onTrainingChange(true)} aria-pressed={training} className={`rounded-md px-2.5 py-1.5 text-[10px] font-semibold ${training ? "bg-emerald-400/20 text-emerald-100" : "text-slate-400"}`}>Обучение</button>
          <button type="button" data-flow-mode-button="inference" onClick={() => onTrainingChange(false)} aria-pressed={!training} className={`rounded-md px-2.5 py-1.5 text-[10px] font-semibold ${!training ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>Использование модели</button>
        </div>}
      </div>

      <div className="mt-2 flex flex-wrap gap-3 text-[10px]">
        <span className="flex items-center gap-1.5 text-cyan-200"><i className="h-2 w-2 rounded-full bg-cyan-300" />вход и prediction</span>
        {training && <><span className="flex items-center gap-1.5 text-yellow-200"><i className="h-2 w-2 rounded-full bg-yellow-300" />правильный ответ</span><span className="flex items-center gap-1.5 text-emerald-200"><i className="h-2 w-2 rounded-full bg-emerald-400" />error / gradients / Adam</span></>}
      </div>
      {training && <p className="mt-2 text-[10px] leading-relaxed text-slate-400">В Flow A forward получает только input IDs. Target извлекается из обучающего примера после prediction и идёт отдельным жёлтым путём непосредственно в Loss.</p>}

      <div className="mt-2 space-y-2 md:hidden" data-flow-mobile>
        <div className="text-[10px] font-bold tracking-wide" style={{ color: CYAN }}>ПОТОК A · ВХОДНЫЕ ДАННЫЕ</div>
        <MobileFlowNode testId="input" title="Исходный текст" lines={training ? [`«${clip(flow.text.trim() || "—", 34)}»`, `model ids: [${flow.ids.join(",")}]`, "target отдельно"] : [`«${clip(flow.text.trim() || "—", 34)}»`]} color={CYAN} />
        <MobileArrow color={CYAN} />
        <MobileFlowNode testId="tokens" title="Токенизация" lines={[`ids [${flow.ids.join(",")}]`, "BPE → ID"]} color={CYAN} />
        <MobileArrow color={CYAN} />
        <MobileFlowNode testId="vectors" title="Векторы" lines={["E[id] + P[pos]", `d_model = ${net.cfg.dModel}`]} color={CYAN} />
        <MobileArrow color={CYAN} />
        <MobileFlowNode testId="transformer" title="Transformer" lines={[`${net.cfg.nLayers} блок · ${net.cfg.nHeads} heads`, "только входные ids"]} color={CYAN} />
        <MobileArrow color={CYAN} />
        <MobileFlowNode testId="prediction" title="Предсказанные вероятности" lines={[top ? `${tokenLabel(top.token)} · ${(top.prob * 100).toFixed(2)}%` : "—", "softmax · реальный forward"]} color={CYAN} />
        {training ? <>
          <div className="pt-2 text-[10px] font-bold tracking-wide" style={{ color: YELLOW }}>ПОТОК B · ПРАВИЛЬНЫЕ ОТВЕТЫ · ОБХОД TRANSFORMER</div>
          <MobileFlowNode testId="training-example" title="Обучающая выборка" lines={[`train: «${clip(flow.text.trim(), 34)}»`, "источник правильных ответов"]} color={YELLOW} />
          <MobileArrow color={YELLOW} />
          <MobileFlowNode testId="target" title="Выделение target" lines={["target = sequence[t+1]", selected ? `ID ${selected.id} · ${tokenLabel(selected.token)}` : "target не извлечён"]} color={YELLOW} onClick={cycle ? () => setSelectedTarget(Math.max(0, cycle.targetProvenance.length - 1)) : undefined} />
          <div className="grid grid-cols-2 gap-2 rounded-lg border border-white/10 p-2 text-center text-[10px]">
            <span style={{ color: CYAN }}>prediction ↓</span><span style={{ color: YELLOW }}>target ↓</span>
          </div>
          <div className="text-center text-[10px] text-slate-400">Оба потока встречаются в Loss</div>
          <MobileFlowNode testId="loss" title="Loss · ошибка" lines={[`L = ${fmt(cycle?.preview.loss ?? NaN, 4)}`, "CE(prediction, target)"]} color={GREEN} />
          <MobileArrow color={GREEN} label="error" />
          <MobileFlowNode testId="backprop" title="Backpropagation" lines={["∇θ = ∂L/∂θ", `‖∇ Q,K,V‖ ${fmt(gradientNorm, 4)}`]} color={GREEN} />
          <MobileArrow color={GREEN} label="градиенты" />
          <MobileFlowNode testId="adam" title="Adam" lines={[`lr = ${net.cfg.lr}`, `live steps = ${net.adam.step}`]} color={GREEN} />
          <MobileArrow color={GREEN} label="обновление параметров" />
          <MobileFlowNode testId="parameters" title="Параметры модели θ" lines={["реальные веса", "preview — на клоне", "update только по команде"]} color={GREEN} />
        </> : <>
          <MobileArrow color={CYAN} label="prediction" />
          <MobileFlowNode testId="inference-prediction" title="Предсказание" lines={[top ? `${tokenLabel(top.token)} · ${(top.prob * 100).toFixed(2)}%` : "—", "только forward", "веса не меняются"]} color={CYAN} />
          <MobileFlowNode testId="inference-note" title="Только один информационный поток" lines={["правильный ответ не используется", "Loss / Backpropagation / Adam не участвуют"]} color={CYAN} />
        </>}
      </div>

      <div className="mt-2 hidden overflow-x-auto rounded-lg border border-white/10 bg-[#070d19] md:block">
        <svg viewBox={training ? "0 0 1200 710" : "0 0 1200 450"} className="h-auto w-full" role="group" aria-label={training ? "Два потока: входные данные и правильные ответы встречаются в Loss" : "Один поток: входные данные до предсказания"} data-flow-svg>
          <defs>{arrow(CYAN)}{arrow(YELLOW)}{arrow(GREEN)}</defs>
          <text x={30} y={32} fill={CYAN} fontSize={12} fontWeight={700}>ПОТОК A · ВХОДНЫЕ ДАННЫЕ</text>
          <FlowNode x={30} y={70} w={190} title="Исходный текст" lines={training ? [`«${clip(flow.text.trim() || "—", 24)}»`, `model ids: [${clip(flow.ids.join(","), 20)}]`, "target отдельно"] : [`«${clip(flow.text.trim() || "—", 24)}»`, `input: ${clip(flow.text.trim(), 22)}`]} color={CYAN} testId="input" />
          <FlowLine d="M220 120 H250" color={CYAN} marker={marker(CYAN)} />
          <FlowNode x={250} y={70} w={190} title="Токенизация" lines={[`ids [${clip(flow.ids.join(","), 25)}]`, "BPE → ID"]} color={CYAN} testId="tokens" />
          <FlowLine d="M440 120 H470" color={CYAN} marker={marker(CYAN)} />
          <FlowNode x={470} y={70} w={190} title="Векторы" lines={["E[id] + P[pos]", `d_model = ${net.cfg.dModel}`]} color={CYAN} testId="vectors" />
          <FlowLine d="M660 120 H690" color={CYAN} marker={marker(CYAN)} />
          <FlowNode x={690} y={70} w={190} title="Transformer" lines={[`${net.cfg.nLayers} блок · ${net.cfg.nHeads} heads`, "только входные ids"]} color={CYAN} testId="transformer" />
          <FlowLine d="M880 120 H910" color={CYAN} marker={marker(CYAN)} />
          <FlowNode x={910} y={70} w={260} title="Предсказанные вероятности" lines={[top ? `${tokenLabel(top.token)} · ${(top.prob * 100).toFixed(2)}%` : "—", "softmax · реальный forward"]} color={CYAN} testId="prediction" />

          {training ? <>
            <FlowLine d="M1040 170 V250" color={CYAN} marker={marker(CYAN)} />
            <text x={1052} y={205} fill={CYAN} fontSize={11}>prediction</text>
            <FlowNode x={30} y={300} w={250} h={110} title="Обучающая выборка" lines={[`train: «${clip(flow.text.trim(), 22)}»`, "источник правильных ответов"]} color={YELLOW} testId="training-example" />
            <FlowLine d="M280 355 H330" color={YELLOW} marker={marker(YELLOW)} />
            <FlowNode x={330} y={300} w={250} h={110} title="Выделение target" lines={[`target = sequence[t+1]`, selected ? `ID ${selected.id} · ${tokenLabel(selected.token)}` : "target не извлечён"]} color={YELLOW} onClick={cycle ? () => setSelectedTarget(Math.max(0, cycle.targetProvenance.length - 1)) : undefined} testId="target" />
            <FlowLine d="M455 410 V550 H850 V305 H900" color={YELLOW} marker={marker(YELLOW)} />
            <text x={490} y={535} fill={YELLOW} fontSize={11} fontWeight={700}>жёлтый путь обходит все блоки Transformer</text>
            <FlowNode x={900} y={250} w={260} h={110} title="Loss · ошибка" lines={[`L = ${fmt(cycle?.preview.loss ?? NaN, 4)}`, "CE(prediction, target)"]} color={GREEN} testId="loss" />
            <FlowLine d="M1040 360 V430" color={GREEN} marker={marker(GREEN)} />
            <FlowNode x={900} y={430} w={260} h={100} title="Backpropagation" lines={[`∇θ = ∂L/∂θ`, `‖∇ Q,K,V‖ ${fmt(gradientNorm, 4)}`]} color={GREEN} testId="backprop" />
            <FlowLine d="M1040 530 V580" color={GREEN} marker={marker(GREEN)} />
            <FlowNode x={900} y={580} w={260} h={100} title="Adam" lines={[`lr = ${net.cfg.lr}`, `live steps = ${net.adam.step}`]} color={GREEN} testId="adam" />
            <FlowLine d="M900 630 H840" color={GREEN} marker={marker(GREEN)} />
            <FlowNode x={560} y={580} w={280} h={100} title="Параметры модели θ" lines={["реальные веса", "preview — на клоне", "update только по команде"]} color={GREEN} testId="parameters" />
            <text x={30} y={675} fill="#94a3b8" fontSize={11}>Циан: вход и prediction · жёлтый: target напрямую в Loss · зелёный: error → gradients → Adam</text>
          </> : <>
            <FlowLine d="M1040 170 V300" color={CYAN} marker={marker(CYAN)} />
            <FlowNode x={900} y={300} w={260} h={130} title="Предсказание" lines={[top ? `${tokenLabel(top.token)} · ${(top.prob * 100).toFixed(2)}%` : "—", "только forward", "веса не меняются"]} color={CYAN} testId="inference-prediction" />
            <FlowNode x={30} y={300} w={700} h={110} title="Только один информационный поток" lines={["правильный ответ не используется", "Loss / Backpropagation / Adam не участвуют"]} color={CYAN} testId="inference-note" />
            <text x={30} y={425} fill="#94a3b8" fontSize={11}>В этом режиме нет жёлтого target-пути и зелёных training-блоков.</text>
          </>}
        </svg>
      </div>

      {training && cycle && <div className="mt-3 rounded-lg border border-yellow-300/20 bg-yellow-300/[0.04] p-3" data-target-provenance>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold text-yellow-100">Правильные ответы · нажмите, чтобы увидеть источник</span>
          {cycle.targetProvenance.map((target, index) => <button key={`${target.pairIndex}-${target.id}`} type="button" data-target-answer={index} onClick={() => setSelectedTarget(index)} aria-pressed={selectedTarget === index} className={`rounded-md border px-2 py-1 font-mono text-[10px] ${selectedTarget === index ? "border-yellow-300 bg-yellow-300/20 text-yellow-100" : "border-yellow-300/20 bg-white/5 text-yellow-200"}`}>{tokenLabel(target.token)} #{target.id}</button>)}
        </div>
        {selected && <div className="mt-2 text-[11px] leading-relaxed text-slate-300" aria-live="polite">
          <div><span className="text-yellow-200">Источник:</span> обучающий пример «{flow.text}» · content-позиция {selected.targetPosition + 1} из {fullSequence.ids.length}.</div>
          <div className="mt-2 flex max-w-full flex-wrap gap-1" aria-label="Исходная последовательность с target">
            {fullSequence.ids.map((id, index) => <span key={`${id}-${index}`} className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${index === selected.targetPosition ? "bg-yellow-300/25 text-yellow-100 ring-1 ring-yellow-300" : "bg-white/5 text-slate-400"}`}>{tokenLabel(fullSequence.tokens[index])} #{id}{index === selected.targetPosition ? " · target" : ""}</span>)}
          </div>
          <div className="mt-2 font-mono text-[10px] text-slate-400">input = sequence[0…{selected.targetPosition - 1}] · ids [{selected.inputIds.join(",")}]</div>
          <div className="mt-1 font-mono text-[10px] text-slate-400">target = sequence[{selected.targetPosition}] = {tokenLabel(selected.token)} · предыдущий вход: {tokenLabel(selected.previousToken)}</div>
          <div className="mt-1 font-mono text-[10px] text-cyan-200">p(target) = {(selectedProb * 100).toFixed(2)}% · L<sub>t</sub> = {fmt(selectedLoss, 5)}</div>
        </div>}
      </div>}
    </section>
  );
}

