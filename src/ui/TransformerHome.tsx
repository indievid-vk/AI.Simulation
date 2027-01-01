import { useMemo, useState } from "react";
import { FLOW_STAGES, FLOW_STAGE_BY_ID, type FlowStageId } from "../data/stages";
import { inferenceFlow, tokenLabel } from "../sim/flow";
import { parameterCount } from "../sim/parameters";
import { fmt } from "../sim/math";
import type { GPTConfig, GPTNet, SplitData } from "../sim/transformer";
import type { HistoryPoint } from "./TransformerLab";
import { MatrixTable } from "./MatrixTable";
import { EmbeddingMatrixWindow, NeuronParametersWindow } from "./ModelWindows";
import { TransformerScene } from "../scene/TransformerScene";

const show = tokenLabel;

function ProbabilityBar({ value, tone = "cyan" }: { value: number; tone?: "cyan" | "amber" }) {
  return (
    <span className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
      <span
        className={`block h-full rounded-full ${tone === "amber" ? "bg-amber-300" : "bg-cyan-300"}`}
        style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}
      />
    </span>
  );
}

/* The preview component is kept separate so every card has the same compact footprint. */
function Preview({ stageId, net, flow }: { stageId: FlowStageId; net: GPTNet; flow: ReturnType<typeof inferenceFlow> }) {
  if (stageId === "phrase") {
    return <span className="mt-auto block pt-3 text-[11px] leading-snug text-slate-400">«{flow.text.trim() || "Введите фразу"}»</span>;
  }
  if (stageId === "tokens") {
    return (
      <span className="mt-auto block pt-3">
        <span className="flex flex-wrap gap-1">
          {flow.tokens.slice(0, 4).map((token, index) => (
            <span key={`${token}-${index}`} className="rounded bg-violet-400/15 px-1.5 py-1 font-mono text-[10px] text-violet-100">
              {show(token)} <span className="text-violet-300/70">#{flow.ids[index]}</span>
            </span>
          ))}
          {flow.tokens.length > 4 && <span className="px-1 py-1 text-[10px] text-slate-500">+{flow.tokens.length - 4}</span>}
        </span>
        <span className="mt-2 block text-[10px] text-slate-500">{flow.tokens.length} токенов · словарь {net.bpe.vocabSize}</span>
      </span>
    );
  }
  if (stageId === "vectors") {
    const rows = flow.embeddings.slice(0, 4);
    const max = Math.max(0.0001, ...rows.flatMap((row) => row.slice(0, 4).map(Math.abs)));
    return (
      <span className="mt-auto block pt-3">
        <span className="grid grid-cols-4 gap-1" aria-label="Миниатюра матрицы эмбеддингов">
          {rows.flatMap((row, rowIndex) => row.slice(0, 4).map((value, column) => (
            <span
              key={`${rowIndex}-${column}`}
              title={`${show(flow.tokens[rowIndex])} · d${column + 1}: ${fmt(value, 4)}`}
              className="h-3 rounded-sm"
              style={{ background: value < 0 ? `rgba(251,113,133,${Math.abs(value) / max * 0.75})` : `rgba(129,140,248,${Math.abs(value) / max * 0.75})` }}
            />
          )))}
        </span>
        <span className="mt-2 block font-mono text-[9px] leading-relaxed text-slate-400">
          {flow.embeddings[0]?.slice(0, 3).map((value) => value.toFixed(2)).join(" ") ?? "—"} …
        </span>
        <span className="mt-1 block text-[10px] text-slate-500">{flow.embeddings.length} × {net.cfg.dModel} векторов</span>
      </span>
    );
  }
  if (stageId === "transformer") {
    const weights = flow.attention[0]?.[flow.attention[0].length - 1] ?? [];
    return (
      <span className="mt-auto block pt-3">
        <span className="space-y-1">
          {weights.slice(0, 4).map((weight, index) => (
            <span key={index} className="flex items-center gap-1.5">
              <span className="w-10 truncate font-mono text-[9px] text-slate-500">{show(flow.tokens[index])}</span>
              <span className="h-1 flex-1 overflow-hidden rounded-full bg-white/10"><span className="block h-full rounded-full bg-teal-300" style={{ width: `${weight * 100}%` }} /></span>
            </span>
          ))}
        </span>
        <span className="mt-2 block text-[10px] text-slate-500">attention · голова 1</span>
      </span>
    );
  }
  const best = flow.candidates[0];
  return (
    <span className="mt-auto block pt-3">
      <span className="block truncate font-mono text-[13px] font-bold text-amber-200">{best ? show(best.token) : "—"}</span>
      <span className="mt-2 block"><ProbabilityBar value={best?.prob ?? 0} tone="amber" /></span>
      <span className="mt-1 block text-[10px] text-slate-500">{best ? `${(best.prob * 100).toFixed(1)}% · ID ${best.id}` : "Введите фразу"}</span>
    </span>
  );
}

function FlowSchema({ net, flow, selected, onSelect }: { net: GPTNet; flow: ReturnType<typeof inferenceFlow>; selected: FlowStageId; onSelect: (id: FlowStageId) => void }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5" aria-label="Схема фраза → токены → векторы">
      {FLOW_STAGES.map((stage) => (
        <FlowCardWithPreview key={stage.id} stageId={stage.id} net={net} flow={flow} selected={selected} onSelect={onSelect} />
      ))}
    </div>
  );
}

function FlowCardWithPreview(props: { stageId: FlowStageId; net: GPTNet; flow: ReturnType<typeof inferenceFlow>; selected: FlowStageId; onSelect: (id: FlowStageId) => void }) {
  const stage = FLOW_STAGE_BY_ID.get(props.stageId)!;
  return (
    <button
      type="button"
      onClick={() => props.onSelect(props.stageId)}
      aria-pressed={props.selected === props.stageId}
      data-flow-stage={props.stageId}
      className={`group relative min-w-0 text-left transition focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300 ${props.selected === props.stageId ? "-translate-y-0.5" : "hover:-translate-y-0.5"}`}
    >
      <span
        className={`flex min-h-[184px] flex-col rounded-xl border p-3 transition ${props.selected === props.stageId ? "border-cyan-300/70 bg-white/[0.07] shadow-lg shadow-cyan-950/20" : "border-white/10 bg-white/[0.025] group-hover:border-white/25 group-hover:bg-white/[0.05]"}`}
        style={props.selected === props.stageId ? { boxShadow: `inset 0 0 0 1px ${stage.color}22` } : undefined}
      >
        <span className="flex items-center justify-between gap-2">
          <span className="font-mono text-[10px] tracking-[0.14em]" style={{ color: stage.color }}>{stage.number}</span>
          <span className="h-2 w-2 rounded-full" style={{ background: stage.color, boxShadow: `0 0 12px ${stage.color}` }} />
        </span>
        <span className="mt-2 block text-[13px] font-bold leading-tight text-white">{stage.title}</span>
        <span className="mt-0.5 block text-[10px] leading-tight text-slate-500">{stage.subtitle}</span>
        <Preview stageId={props.stageId} net={props.net} flow={props.flow} />
      </span>
      {props.stageId !== "next" && <span aria-hidden="true" className="absolute -right-[15px] top-1/2 z-10 hidden -translate-y-1/2 text-[15px] text-slate-600 lg:block">→</span>}
    </button>
  );
}

function FlowDetails({ net, flow, selected, onOpenEmbeddings, onOpenParameters }: {
  net: GPTNet;
  flow: ReturnType<typeof inferenceFlow>;
  selected: FlowStageId;
  onOpenEmbeddings: () => void;
  onOpenParameters: () => void;
}) {
  const stage = FLOW_STAGE_BY_ID.get(selected)!;
  return (
    <section aria-label={`Детали блока: ${stage.title}`} className="overflow-hidden rounded-2xl border border-white/10 bg-[#0d1628]/95 shadow-xl">
      <div className="border-b border-white/10 px-4 py-3" style={{ background: `linear-gradient(110deg, ${stage.soft}, transparent)` }}>
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] tracking-[0.14em]" style={{ color: stage.color }}>{stage.number}</span>
          <span className="rounded-full border border-white/10 px-2 py-0.5 text-[9px] uppercase tracking-[0.12em] text-slate-400">детали блока</span>
        </div>
        <h2 className="mt-2 text-[16px] font-bold text-white">{stage.title}</h2>
        <p className="mt-1 font-mono text-[11px] text-slate-400">{stage.formula}</p>
      </div>
      <div className="max-h-[52vh] overflow-y-auto p-4 xl:max-h-[calc(100vh-300px)]">
        <p className="text-[12px] leading-relaxed text-slate-400">{stage.description}</p>
        {selected === "phrase" && (
          <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.03] p-3">
            <div className="text-[10px] uppercase tracking-[0.12em] text-slate-500">Текущий ввод</div>
            <p className="mt-2 break-words text-[14px] leading-relaxed text-slate-100">«{flow.text || "—"}»</p>
            <p className="mt-2 text-[11px] text-slate-500">{flow.text.length} символов · инференс без искусственного EOS</p>
          </div>
        )}
        {selected === "tokens" && (
          <div className="mt-4 space-y-2">
            {flow.tokens.map((token, index) => (
              <div key={`${token}-${index}`} className="flex items-center justify-between gap-2 rounded-lg bg-violet-400/10 px-2.5 py-2 text-[12px]">
                <span className="font-mono text-violet-100">{show(token)}</span>
                <span className="font-mono text-[11px] text-violet-300">ID {flow.ids[index]}</span>
              </div>
            ))}
            <p className="text-[11px] leading-relaxed text-slate-500">Первый токен — специальный BOS. EOS используется как цель при обучении, но не подаётся в инференс.</p>
          </div>
        )}
        {selected === "vectors" && (
          <div className="mt-4 space-y-3">
            <div className="flex items-center justify-between text-[11px] text-slate-400"><span>Строки для вашей фразы</span><span>{flow.embeddings.length} × {net.cfg.dModel}</span></div>
            <MatrixTable matrix={flow.embeddings} rowLabels={flow.tokens.map(show)} maxRows={6} maxColumns={8} heat ariaLabel="Векторы текущей фразы" />
            <button type="button" onClick={onOpenEmbeddings} className="w-full rounded-xl border border-indigo-300/40 bg-indigo-400/15 px-3 py-2 text-[12px] font-semibold text-indigo-100 transition hover:bg-indigo-400/25">Открыть полную матрицу</button>
          </div>
        )}
        {selected === "transformer" && (
          <div className="mt-4 space-y-3">
            <div className="text-[11px] text-slate-400">Веса attention, голова 1</div>
            <MatrixTable matrix={flow.attention[0] ?? []} rowLabels={flow.tokens.map(show)} columnLabels={flow.tokens.map(show)} maxRows={6} maxColumns={8} heat ariaLabel="Веса attention текущей фразы" />
            <p className="text-[11px] leading-relaxed text-slate-500">Заштрихованные будущие позиции недоступны из-за causal-маски. FFN и его веса доступны в окне параметров.</p>
            <button type="button" onClick={onOpenParameters} className="w-full rounded-xl border border-teal-300/40 bg-teal-400/15 px-3 py-2 text-[12px] font-semibold text-teal-100 transition hover:bg-teal-400/25">Посмотреть веса нейронов</button>
          </div>
        )}
        {selected === "next" && (
          <div className="mt-4 space-y-3">
            {flow.candidates.map((candidate) => (
              <div key={candidate.id} className="rounded-lg bg-white/[0.03] p-2.5">
                <div className="mb-1.5 flex items-center justify-between gap-2 text-[12px]"><span className="font-mono text-slate-200">{show(candidate.token)}</span><span className="font-mono text-amber-200">{(candidate.prob * 100).toFixed(1)}%</span></div>
                <ProbabilityBar value={candidate.prob} tone="amber" />
              </div>
            ))}
            <p className="text-[11px] leading-relaxed text-slate-500">Вероятности считаются по всем {net.bpe.vocabSize} ID словаря.</p>
          </div>
        )}
      </div>
    </section>
  );
}

function TrainingPanel({
  net,
  cfg,
  corpus,
  splits,
  epoch,
  history,
  version,
  onCfg,
  onTrain,
  onReset,
  onCorpus,
}: {
  net: GPTNet;
  cfg: GPTConfig;
  corpus: string[];
  splits: SplitData;
  epoch: number;
  history: HistoryPoint[];
  version: number;
  onCfg: (cfg: GPTConfig) => void;
  onTrain: (epochs: number) => void;
  onReset: () => void;
  onCorpus: (corpus: string[]) => void;
}) {
  const [epochs, setEpochs] = useState(10);
  const [draft, setDraft] = useState(corpus.join("\n"));
  const evals = useMemo(() => ({
    train: net.evaluate(splits.train),
    val: net.evaluate(splits.val),
    test: net.evaluate(splits.test),
  }), [net, splits, version]);
  const select = (label: string, value: number, options: number[], apply: (value: number) => void) => (
    <label className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
      {label}
      <select aria-label={label} value={value} onChange={(event) => apply(Number(event.target.value))} className="rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-white">
        {options.map((option) => <option key={option} value={option}>{option}</option>)}
      </select>
    </label>
  );

  return (
    <section className="rounded-2xl border border-white/10 bg-[#0d1628]/90 p-4 md:p-5" aria-label="Обучение Transformer">
      <div className="flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <h2 className="text-[15px] font-bold text-white">Обучение на следующем токене</h2>
          <p className="mt-1 text-[11px] text-slate-500">Эпоха {epoch} · {parameterCount(net).toLocaleString("ru-RU")} параметров · Adam</p>
        </div>
        <div className="flex items-center gap-2">
          <input type="number" min={1} max={200} value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} aria-label="Количество эпох" className="w-20 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-[12px] text-white" />
          <button type="button" onClick={() => onTrain(epochs)} className="rounded-xl bg-emerald-500 px-3 py-2 text-[11px] font-bold text-white transition hover:bg-emerald-400">Обучить</button>
          <button type="button" onClick={onReset} className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-[11px] text-slate-300 transition hover:bg-white/10">Сбросить</button>
        </div>
      </div>
      <div className="mt-4 grid grid-cols-3 gap-2">
        {(["train", "val", "test"] as const).map((key) => (
          <div key={key} className="rounded-xl border border-white/5 bg-white/[0.03] px-3 py-2">
            <div className="text-[10px] uppercase tracking-[0.12em] text-slate-500">{key}</div>
            <div className="mt-1 font-mono text-[13px] text-slate-100">{Number.isFinite(evals[key].loss) ? fmt(evals[key].loss, 3) : "—"}</div>
            <div className="mt-0.5 text-[10px] text-slate-500">{Number.isFinite(evals[key].accuracy) ? `${(evals[key].accuracy * 100).toFixed(0)}% точных токенов` : "нет примеров"}</div>
          </div>
        ))}
      </div>
      {history.length > 1 && (
        <div className="mt-3 flex items-end gap-1" aria-label="История loss">
          {history.slice(-30).map((point, index) => {
            const height = Number.isFinite(point.train) ? Math.max(3, Math.min(34, 34 - point.train * 5)) : 3;
            return <span key={`${point.epoch}-${index}`} title={`Эпоха ${point.epoch}: train ${fmt(point.train, 3)}`} className="w-full max-w-5 rounded-t bg-emerald-400/60" style={{ height }} />;
          })}
        </div>
      )}
      <details className="mt-4 rounded-xl border border-white/10 bg-white/[0.02]">
        <summary className="cursor-pointer px-3 py-2.5 text-[12px] font-semibold text-slate-300">Корпус и архитектура</summary>
        <div className="space-y-4 border-t border-white/10 p-3">
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {select("d_model", cfg.dModel, [8, 16, 24, 32], (value) => onCfg({ ...cfg, dModel: value, nHeads: Math.min(cfg.nHeads, value) }))}
            {select("Головы", cfg.nHeads, [1, 2, 4].filter((head) => cfg.dModel % head === 0), (value) => onCfg({ ...cfg, nHeads: value }))}
            {select("Слои", cfg.nLayers, [1, 2], (value) => onCfg({ ...cfg, nLayers: value }))}
            {select("FFN", cfg.dFF, [16, 32, 64], (value) => onCfg({ ...cfg, dFF: value }))}
            {select("Контекст", cfg.maxLen, [8, 12, 16, 24], (value) => onCfg({ ...cfg, maxLen: value }))}
          </div>
          <label className="block">
            <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">Корпус · одна фраза на строку</span>
            <textarea aria-label="Корпус · одна фраза на строку" value={draft} onChange={(event) => setDraft(event.target.value)} rows={5} className="mt-2 w-full resize-y rounded-xl border border-white/10 bg-white/5 px-3 py-2 font-mono text-[11px] normal-case leading-relaxed tracking-normal text-slate-200 outline-none focus:border-cyan-400/50" />
          </label>
          <div className="flex flex-wrap items-center gap-3">
            <button type="button" onClick={() => onCorpus(draft.split("\n").map((line) => line.trim()).filter(Boolean))} className="rounded-lg border border-cyan-300/30 bg-cyan-400/10 px-3 py-1.5 text-[11px] text-cyan-100">Применить корпус</button>
            <span className="text-[10px] text-slate-500">train {splits.train.length} · val {splits.val.length} · test {splits.test.length}</span>
          </div>
        </div>
      </details>
    </section>
  );
}

export function TransformerHome({
  net,
  version,
  text,
  onText,
  cfg,
  corpus,
  splits,
  epoch,
  history,
  onCfg,
  onTrain,
  onReset,
  onCorpus,
  onOpenLab,
}: {
  net: GPTNet;
  version: number;
  text: string;
  onText: (text: string) => void;
  cfg: GPTConfig;
  corpus: string[];
  splits: SplitData;
  epoch: number;
  history: HistoryPoint[];
  onCfg: (cfg: GPTConfig) => void;
  onTrain: (epochs: number) => void;
  onReset: () => void;
  onCorpus: (corpus: string[]) => void;
  onOpenLab: () => void;
}) {
  const [selected, setSelected] = useState<FlowStageId>("vectors");
  const [sceneMode, setSceneMode] = useState<"3d" | "flat">("3d");
  const [dialog, setDialog] = useState<"embeddings" | "parameters" | null>(null);
  const [mode, setMode] = useState<"greedy" | "sample">("greedy");
  const [temperature, setTemperature] = useState(1);
  const [generated, setGenerated] = useState<string | null>(null);
  const flow = useMemo(() => inferenceFlow(net, text), [net, text, version]);
  const currentStage = FLOW_STAGE_BY_ID.get(selected)!;

  return (
    <div className="min-h-screen bg-[#070d19] text-slate-200">
      <header className="border-b border-white/10 bg-[#0a1222]/90">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-3 px-4 py-3 md:px-7">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-indigo-500 font-mono text-[12px] font-bold text-white shadow-lg shadow-cyan-950/30">T</div>
          <div className="mr-auto">
            <div className="text-[13px] font-bold tracking-wide text-white">Transformer Studio</div>
            <div className="text-[10px] uppercase tracking-[0.16em] text-slate-500">интерактивная лаборатория</div>
          </div>
          <span className="rounded-full border border-emerald-300/25 bg-emerald-400/10 px-3 py-1 text-[10px] font-semibold text-emerald-200">Единый режим · генерация текста</span>
          <button type="button" onClick={onOpenLab} className="rounded-xl border border-cyan-300/30 bg-cyan-400/10 px-3 py-2 text-[11px] font-semibold text-cyan-100 transition hover:bg-cyan-400/20">Пошаговая лаборатория</button>
        </div>
      </header>

      <main className="mx-auto max-w-[1500px] px-4 py-5 md:px-7 md:py-6">
        <div className="mb-5 flex flex-wrap items-end gap-4">
          <div className="mr-auto max-w-2xl">
            <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-cyan-300">От текста к вероятности</div>
            <h1 className="mt-1 text-[24px] font-bold tracking-tight text-white md:text-[30px]">Как Transformer продолжает фразу</h1>
            <p className="mt-2 text-[12px] leading-relaxed text-slate-400 md:text-[13px]">Один реальный проход модели: фраза → токены → векторы → Transformer → следующий токен.</p>
          </div>
          <div className="flex gap-2 text-[10px] text-slate-500">
            <span className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5">BPE · {net.bpe.vocabSize} токенов</span>
            <span className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5">d_model · {net.cfg.dModel}</span>
          </div>
        </div>

        <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_350px]">
          <div className="min-w-0 space-y-5">
            <section className="rounded-2xl border border-white/10 bg-[#0d1628]/90 p-4 shadow-xl md:p-5" aria-label="Схема генерации">
              <div className="flex flex-wrap items-center gap-2">
                <div className="mr-auto">
                  <h2 className="text-[15px] font-bold text-white">Схема одного прохода</h2>
                  <p className="mt-1 text-[11px] text-slate-500">Нажмите на блок, чтобы увидеть детали в отдельной панели</p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-lg bg-white/[0.04] px-2.5 py-1 font-mono text-[10px] text-slate-400">текст → ID → E[id] + P[pos] → softmax</span>
                  <div role="group" aria-label="Вид схемы" className="flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
                    <button type="button" onClick={() => setSceneMode("3d")} aria-pressed={sceneMode === "3d"} className={`rounded-md px-2.5 py-1 text-[10px] font-semibold ${sceneMode === "3d" ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>3D</button>
                    <button type="button" onClick={() => setSceneMode("flat")} aria-pressed={sceneMode === "flat"} className={`rounded-md px-2.5 py-1 text-[10px] font-semibold ${sceneMode === "flat" ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>Плоская</button>
                  </div>
                </div>
              </div>

              <label className="mt-4 block">
                <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">Начало фразы</span>
                <textarea
                  value={text}
                  onChange={(event) => { onText(event.target.value); setGenerated(null); }}
                  rows={2}
                  aria-label="Начало фразы"
                  placeholder="кот сидит на"
                  className="mt-2 w-full resize-none rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-[14px] font-normal normal-case leading-snug tracking-normal text-slate-100 outline-none placeholder:text-slate-600 focus:border-cyan-300/60 focus:ring-2 focus:ring-cyan-400/10"
                />
              </label>

              <div className="mt-4">
                {sceneMode === "3d" ? (
                  <>
                    <TransformerScene flow={flow} net={net} selected={selected} onSelect={setSelected} />
                    <div className="mt-2 grid grid-cols-2 gap-1 sm:grid-cols-5" aria-label="Выбор блока 3D-схемы">
                      {FLOW_STAGES.map((stage) => (
                        <button
                          key={stage.id}
                          type="button"
                          data-flow-stage={stage.id}
                          aria-pressed={selected === stage.id}
                          onClick={() => setSelected(stage.id)}
                          className={`min-w-0 truncate rounded-lg border px-2 py-1.5 text-left text-[9px] transition sm:text-[10px] ${selected === stage.id ? "border-cyan-300/60 bg-cyan-400/15 text-cyan-100" : "border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/[0.07]"}`}
                          title={stage.title}
                        >
                          <span className="mr-1 font-mono opacity-60">{stage.number}</span>{stage.title}
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <FlowSchema net={net} flow={flow} selected={selected} onSelect={setSelected} />
                )}
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-white/10 pt-4">
                <div className="flex rounded-xl border border-white/10 bg-white/[0.03] p-1">
                  <button type="button" onClick={() => setMode("greedy")} className={`rounded-lg px-3 py-1.5 text-[11px] font-semibold ${mode === "greedy" ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>Жадный</button>
                  <button type="button" onClick={() => setMode("sample")} className={`rounded-lg px-3 py-1.5 text-[11px] font-semibold ${mode === "sample" ? "bg-cyan-400/20 text-cyan-100" : "text-slate-400"}`}>Случайный</button>
                </div>
                {mode === "sample" && (
                  <label className="flex items-center gap-2 text-[11px] text-slate-400">температура <input type="range" min={0.3} max={2} step={0.1} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} className="w-24" /><span className="w-8 font-mono">{temperature.toFixed(1)}</span></label>
                )}
                <button type="button" disabled={!text.trim()} onClick={() => {
                  const result = net.generate(text, 10, mode, temperature, 5);
                  setGenerated(net.decode(result.steps.map((step) => step.id)));
                }} className="ml-auto rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2 text-[11px] font-bold text-white shadow-lg shadow-cyan-950/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40">Продолжить на 10 токенов</button>
              </div>
              {generated !== null && <p className="mt-3 break-words rounded-xl border border-cyan-300/20 bg-cyan-400/[0.07] px-3 py-2.5 text-[13px] leading-relaxed text-cyan-50">«{generated}»</p>}
            </section>

            <TrainingPanel net={net} cfg={cfg} corpus={corpus} splits={splits} epoch={epoch} history={history} version={version} onCfg={onCfg} onTrain={onTrain} onReset={onReset} onCorpus={onCorpus} />
          </div>

          <aside className="min-w-0 space-y-3 xl:sticky xl:top-5 xl:max-h-[calc(100vh-40px)] xl:overflow-y-auto" aria-label="Детали выбранного блока">
            <FlowDetails net={net} flow={flow} selected={selected} onOpenEmbeddings={() => setDialog("embeddings")} onOpenParameters={() => setDialog("parameters")} />
            <div className="grid grid-cols-2 gap-2">
              <button type="button" onClick={() => setDialog("embeddings")} className="rounded-xl border border-indigo-300/30 bg-indigo-400/10 px-2 py-2.5 text-[11px] font-semibold text-indigo-100 transition hover:bg-indigo-400/20">Матрица эмбеддингов</button>
              <button type="button" onClick={() => setDialog("parameters")} className="rounded-xl border border-teal-300/30 bg-teal-400/10 px-2 py-2.5 text-[11px] font-semibold text-teal-100 transition hover:bg-teal-400/20">Параметры нейронов</button>
            </div>
            <div className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-2.5 text-[10px] leading-relaxed text-slate-500">
              Выбрано: <span style={{ color: currentStage.color }}>{currentStage.title}</span>. Панель деталей не перекрывает схему.
            </div>
          </aside>
        </div>
      </main>

      {dialog === "embeddings" && <EmbeddingMatrixWindow net={net} version={version} currentIds={flow.ids} onClose={() => setDialog(null)} />}
      {dialog === "parameters" && <NeuronParametersWindow net={net} version={version} onClose={() => setDialog(null)} />}
    </div>
  );
}
