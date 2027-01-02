import { useState } from "react";
import type { GPTNet } from "../sim/transformer";
import type { InferenceFlow } from "../sim/flow";
import { tokenLabel } from "../sim/flow";
import { fmt } from "../sim/math";
import { MatrixTable } from "./MatrixTable";
import { TOKEN_SELECT_CLASS } from "../tokenSelection";
import {
  ExplanationBody,
  ExplanationControls,
  MetricCard,
  ProvenanceBadge,
  type ExplanationLevel,
} from "./LearningUI";

const STEPS = [
  {
    title: "Исходный текст",
    scene: "phrase",
    simple: "Нейросеть не воспринимает слова так, как человек. Сначала она должна преобразовать предложение в числовую форму.",
    detailed: "Это входные данные модели. Пока текст не разбит на токены и не превращён в векторы, сеть не выполняет вычисления над словами.",
    technical: "input text → BPE token ids → embedding matrix E",
  },
  {
    title: "Токенизация",
    scene: "tokens",
    simple: "Токен — это кусочек текста, который модель обрабатывает как отдельную единицу. Иногда это слово, иногда часть слова, иногда знак.",
    detailed: "BPE постепенно объединяет частые пары символов. Поэтому одно слово может стать несколькими токенами, а каждый токен получает числовой ID из словаря.",
    technical: "BPE: найди наиболее частую пару → объединяй → присвой ID из vocab",
  },
  {
    title: "Векторы и позиция",
    scene: "vectors",
    simple: "Вектор — это список чисел, с помощью которого модель представляет токен. К нему добавляется информация о позиции в предложении.",
    detailed: "Строка матрицы E превращает ID в вектор. Обучаемый вектор P[pos] прибавляется к нему, поэтому одинаковый токен в разных местах получает различные входные представления.",
    technical: "x₀ = E[id] + P[pos], где E — vocab × d_model",
  },
  {
    title: "Внимание",
    scene: "transformer",
    simple: "Внимание помогает модели определить, на какие другие части текста стоит обратить внимание при обработке текущего токена. Это не понимание как у человека.",
    detailed: "Q описывает, что текущий токен ищет; K — по каким признакам другие токены могут быть найдены; V — какую информацию они передают. Causal-маска запрещает заглядывать в будущее.",
    technical: "Attention = softmax(mask(QKᵀ / √dₖ))V; j > i → weight 0",
  },
  {
    title: "Внутри Transformer",
    scene: "transformer",
    simple: "Внутри Transformer информация проходит через attention, остаточные связи, нормализацию и Feed Forward Network. Каждый блок имеет свою задачу.",
    detailed: "Self-Attention обменивается информацией между токенами. Residual Connection сохраняет исходный сигнал. LayerNorm стабилизирует представления. FFN отдельно преобразует каждый токен.",
    technical: "x + Attention(LN(x)) → x + FFN(LN(x)) → LayerNorm",
  },
  {
    title: "Следующий токен",
    scene: "next",
    simple: "Модель получает вероятности возможных продолжений. Самый вероятный токен можно добавить к тексту, а затем повторить процесс.",
    detailed: "Softmax превращает logits в вероятности. Жадный выбор берёт максимум; случайный выбор использует распределение вероятностей.",
    technical: "p = softmax(logits); next = argmax(p) or sample(p)",
  },
] as const;

function tokenReason(token: string): { title: string; note: string } {
  if (token === "<bos>" || token === "<eos>") return { title: "служебный токен", note: "BOS/EOS не являются словами; их ID добавляет Sequence API." };
  if (token === "<unk>") return { title: "неизвестная часть", note: "Эта часть отсутствует в train-словаре и обозначена <unk>." };
  if (token === "Ġ") return { title: "маркер пробела", note: "Ġ обозначает пробел перед следующим фрагментом текста." };
  if (token.length > 1) return { title: "BPE-слияние", note: "Частые пары символов были объединены при обучении токенизатора на train." };
  return { title: "отдельный символ", note: "Этот символ присутствует в базовом словаре BPE." };
}

function VectorValues({ values, label }: { values: number[]; label: string }) {
  return (
    <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2.5">
      <div className="mb-1.5 text-[10px] uppercase tracking-[0.1em] text-slate-500">{label}</div>
      <div className="flex flex-wrap gap-1 font-mono text-[11px] text-slate-200">
        {values.slice(0, 6).map((value, index) => <span key={index} className="rounded bg-white/5 px-1.5 py-0.5">{value >= 0 ? "+" : ""}{fmt(value, 3)}</span>)}
        {values.length > 6 && <span className="px-1 text-slate-500">… ещё {values.length - 6}</span>}
      </div>
    </div>
  );
}

function AttentionMatrix({
  matrix,
  tokens,
  selectedToken,
  onSelectToken,
  tokenIds,
}: {
  matrix: number[][];
  tokens: string[];
  selectedToken: number;
  onSelectToken: (index: number) => void;
  tokenIds?: number[];
}) {
  return (
    <div className="overflow-x-auto rounded-lg border border-white/10">
      <table className="border-collapse font-mono text-[10px] tabular-nums">
        <thead><tr><th className="p-1.5 text-left font-normal text-slate-500">токен</th>{tokens.map((token, index) => <th key={index} className="min-w-10 px-1.5 py-1.5 text-center font-normal text-slate-500">{tokenLabel(token)}</th>)}</tr></thead>
        <tbody>{matrix.map((row, rowIndex) => (
          <tr key={rowIndex} className={rowIndex === selectedToken ? "bg-violet-400/10" : ""}>
            <th className="p-1.5 text-right font-normal"><button type="button" data-token-index={rowIndex} data-token-id={tokenIds?.[rowIndex]} data-token-label={tokenLabel(tokens[rowIndex])} data-token-selected={rowIndex === selectedToken ? "true" : "false"} aria-pressed={rowIndex === selectedToken} onClick={() => onSelectToken(rowIndex)} className={`rounded px-1 ${rowIndex === selectedToken ? TOKEN_SELECT_CLASS : "text-slate-400 hover:text-cyan-200"}`}>{tokenLabel(tokens[rowIndex])}</button></th>
            {row.map((value, column) => {
              const masked = column > rowIndex;
              return <td key={column} title={masked ? "будущее запрещено causal-маской" : `${fmt(value, 3)}`} className="h-7 min-w-10 border border-white/5 px-1 text-center" style={masked ? { background: "repeating-linear-gradient(45deg,#182338 0 3px,transparent 3px 6px)" } : { background: `rgba(34,211,238,${0.06 + value * 0.8})` }}>{masked ? "×" : fmt(value, 2)}</td>;
            })}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function LearningJourney({
  net,
  flow,
  nextFlow,
  step,
  onStep,
  selectedToken,
  onTokenSelect,
  level,
  onLevel,
  variant = "understanding",
}: {
  net: GPTNet;
  flow: InferenceFlow;
  nextFlow: InferenceFlow;
  step: number;
  onStep: (step: number) => void;
  selectedToken: number;
  onTokenSelect: (index: number) => void;
  level: ExplanationLevel;
  onLevel: (level: ExplanationLevel) => void;
  variant?: "understanding" | "inference";
}) {
  const [head, setHead] = useState(0);
  const inference = variant === "inference";
  const [generated, setGenerated] = useState<string | null>(null);
  const last = flow.layers[flow.layers.length - 1];
  const tokenIndex = Math.max(0, Math.min(selectedToken, flow.tokens.length - 1));
  const current = STEPS[step];
  const reason = tokenReason(flow.tokens[tokenIndex] ?? "");
  const attention = flow.attention[head] ?? flow.attention[0] ?? [];
  const go = (next: number) => {
    onStep(Math.max(0, Math.min(STEPS.length - 1, next)));
    setGenerated(null);
  };

  return (
    <section className={`lesson-section h-full rounded-2xl border border-cyan-300/20 bg-[#0d1628]/95 p-4 md:p-5 ${inference ? "inference-lesson" : ""}`} aria-label={inference ? "Использование модели: только forward" : "Учебный путь: как нейросеть понимает текст"} data-inference-panel={inference ? "" : undefined}>
      <div className="flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-cyan-300">{inference ? "Режим · использование модели" : "Режим · пошаговое понимание текста"}</div>
          <h2 className="mt-1 text-[17px] font-bold text-white">{inference ? "Как используется обученная модель?" : "Как нейросеть понимает текст?"}</h2>
          <p className="mt-1 text-[11px] text-slate-500">{inference ? "Один голубой поток: текст → токены → векторы → Transformer → вероятности. Target, Loss, Backpropagation и Adam не участвуют." : "Сначала простая идея, затем научное название и формулы — только по запросу."}</p>
        </div>
        <ProvenanceBadge type="real" />
      </div>

      <nav className="mt-4 flex flex-wrap gap-1.5" aria-label="Этапы понимания текста">
        {STEPS.map((item, index) => <button key={item.title} type="button" onClick={() => go(index)} aria-pressed={step === index} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${step === index ? "border-cyan-300/60 bg-cyan-400/15 text-cyan-100" : "border-white/10 bg-white/[0.03] text-slate-400"}`}><span className="mr-1 font-mono opacity-60">{index + 1}</span>{item.title}</button>)}
      </nav>

      <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.02] p-3.5">
        <div className="flex items-center gap-2"><span className="font-mono text-[11px] text-cyan-300">0{step + 1}</span><h3 className="text-[14px] font-bold text-white">{current.title}</h3></div>
        <ExplanationBody simple={current.simple} detailed={current.detailed} technical={current.technical} level={level} />
      </div>

      {step === 0 && (
        <div className="mt-3 rounded-xl border border-cyan-300/20 bg-cyan-400/[0.06] p-3">
          <div className="flex items-center justify-between gap-2"><span className="text-[10px] uppercase tracking-[0.12em] text-slate-500">Пример для путешествия</span><ProvenanceBadge type="real" /></div>
          <p className="mt-2 text-[17px] font-semibold text-white">«{flow.text}»</p>
          <p className="mt-1 text-[11px] text-slate-400">Можно изменить входной текст на главном экране — числа ниже будут пересчитаны.</p>
        </div>
      )}

      {step === 1 && (
        <div className="mt-3 space-y-3">
          <div className="flex flex-wrap gap-1.5" aria-label="Токены предложения">
            {flow.tokens.map((token, index) => <button key={`${token}-${index}`} type="button" data-token-index={index} data-token-id={flow.ids[index]} data-token-label={tokenLabel(token)} data-token-selected={tokenIndex === index ? "true" : "false"} style={{ animationDelay: `${index * 55}ms` }} onClick={() => onTokenSelect(index)} aria-pressed={tokenIndex === index} className={`token-reveal rounded-lg border px-2.5 py-1.5 font-mono text-[11px] ${tokenIndex === index ? TOKEN_SELECT_CLASS : "border-white/10 bg-white/5 text-slate-300"}`}>{tokenLabel(token)} <span className="ml-1 text-violet-300">#{flow.ids[index]}</span></button>)}
          </div>
          <div className="grid gap-2 sm:grid-cols-3">
            <MetricCard label="Исходный фрагмент" value={tokenLabel(flow.tokens[tokenIndex])} note="именно этот кусочек текста обрабатывается отдельно" />
            <MetricCard label="ID токена" value={`#${flow.ids[tokenIndex]}`} note="номер строки в словаре и матрице E" tone="green" />
            <MetricCard label="Почему так разделилось?" value={reason.title} note={reason.note} tone="amber" />
          </div>
        </div>
      )}

      {step === 2 && (
        <div className="mt-3 space-y-3">
          <div className="flex flex-wrap gap-1.5">{flow.tokens.map((token, index) => <button key={index} type="button" data-token-index={index} data-token-id={flow.ids[index]} data-token-label={tokenLabel(token)} data-token-selected={tokenIndex === index ? "true" : "false"} onClick={() => onTokenSelect(index)} aria-pressed={tokenIndex === index} className={`rounded-md border px-2 py-1 font-mono text-[10px] ${tokenIndex === index ? TOKEN_SELECT_CLASS : "border-white/10 bg-white/5 text-slate-400"}`}>{tokenLabel(token)}</button>)}</div>
          <div className="grid gap-2 md:grid-cols-3">
            <VectorValues label={`E[id] · реальный вектор`} values={flow.embeddings[tokenIndex]} />
            <VectorValues label={`P[pos] · позиция`} values={flow.positions[tokenIndex]} />
            <VectorValues label={`E + P · вход Transformer`} values={flow.x0[tokenIndex]} />
          </div>
          {level >= 1 && <div className="grid gap-2 lg:grid-cols-3"><MatrixTable matrix={flow.embeddings} rowLabels={flow.tokens.map(tokenLabel)} selectedRow={tokenIndex} onSelectRow={onTokenSelect} maxColumns={8} ariaLabel="Эмбеддинги токенов: ID выбирает строку E" /><MatrixTable matrix={flow.positions} rowLabels={flow.tokens.map((_, index) => `позиция ${index}`)} selectedRow={tokenIndex} onSelectRow={onTokenSelect} maxColumns={8} ariaLabel="Позиционные векторы" /><MatrixTable matrix={flow.x0} rowLabels={flow.tokens.map(tokenLabel)} selectedRow={tokenIndex} onSelectRow={onTokenSelect} maxColumns={8} ariaLabel="Сумма эмбеддинга и позиции" /></div>}
          <div className="rounded-lg border border-amber-300/20 bg-amber-400/[0.05] p-2.5 text-[11px] text-amber-100"><ProvenanceBadge type="illustration" /><span className="ml-2">Учебный пример формата: [0.25, −0.41, 0.83, 0.12]. Настоящие значения выше вычислены моделью; их размерность — {net.cfg.dModel}.</span></div>
        </div>
      )}

      {step === 3 && (
        <div className="mt-3 space-y-3">
          <div className="flex flex-wrap items-center gap-2"><label className="text-[11px] text-slate-400">Голова <select aria-label="Голова внимания" value={head} onChange={(event) => setHead(Number(event.target.value))} className="ml-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-white">{flow.attention.map((_, index) => <option key={index} value={index}>голова {index + 1}</option>)}</select></label><span className="text-[10px] text-slate-500">нажмите на токен слева, чтобы изменить строку внимания</span></div>
          <AttentionMatrix matrix={attention} tokens={flow.tokens} tokenIds={flow.ids} selectedToken={tokenIndex} onSelectToken={onTokenSelect} />
          <p className="text-[10px] text-slate-500">× — будущий токен, запрещённый causal-маской. Значения весов — реальный softmax модели.</p>
          {level >= 1 && <div className="grid gap-2 md:grid-cols-3"><VectorValues label="Q · что ищет текущий токен" values={last.Q[tokenIndex]} /><VectorValues label="K · как другие могут быть найдены" values={last.K[tokenIndex]} /><VectorValues label="V · какую информацию передаёт" values={last.V[tokenIndex]} /></div>}
          {level >= 2 && <p className="rounded-lg bg-white/[0.03] p-2 font-mono text-[11px] text-cyan-100">scores = QKᵀ / √dₖ → causal mask → softmax → weights × V</p>}
        </div>
      )}

      {step === 4 && (
        <div className="mt-3 space-y-3">
          <div className="grid gap-2 sm:grid-cols-2">
            {[
              ["Self-Attention", "Обменивается информацией между токенами."],
              ["Residual Connection", "Сохраняет исходный сигнал и помогает градиенту."],
              ["Layer Normalization", "Приводит представления к удобному масштабу."],
              ["Feed Forward Network", "Отдельно преобразует каждый токен."],
            ].map(([title, body]) => <div key={title} className="rounded-xl border border-white/10 bg-white/[0.03] p-3"><div className="text-[12px] font-semibold text-teal-200">{title}</div><p className="mt-1 text-[11px] leading-relaxed text-slate-400">{body}</p></div>)}
          </div>
          {level >= 1 && <div className="grid gap-2 lg:grid-cols-2"><MatrixTable matrix={last.ffHidden} rowLabels={flow.tokens.map(tokenLabel)} maxRows={4} maxColumns={8} heat ariaLabel="Скрытый слой FFN" /><MatrixTable matrix={last.ffOut} rowLabels={flow.tokens.map(tokenLabel)} maxRows={4} maxColumns={8} heat ariaLabel="Выход FFN" /></div>}
          {level >= 2 && <p className="rounded-lg bg-white/[0.03] p-2 font-mono text-[11px] text-cyan-100">x = x + Attention(LN(x)); x = x + FFN(LN(x)); FFN = Linear → GELU → Linear</p>}
        </div>
      )}

      {step === 5 && (
        <div className="mt-3 space-y-3">
          <div className="grid gap-2 sm:grid-cols-3"><MetricCard label="Вход для предсказания" value={`«${nextFlow.text}»`} note="правильный ответ заранее не подаётся" /><MetricCard label="Токенов в контексте" value={nextFlow.ids.length} note="реальный инференс-префикс" tone="green" /><MetricCard label="Вероятностей" value={net.bpe.vocabSize} note="по всем ID словаря" tone="amber" /></div>
          <div className="space-y-2">{nextFlow.candidates.map((candidate) => <div key={candidate.id} className="rounded-lg bg-white/[0.03] p-2.5"><div className="mb-1.5 flex justify-between gap-2 text-[12px]"><span className="font-mono text-slate-200">{tokenLabel(candidate.token)}</span><span className="font-mono text-amber-200">{(candidate.prob * 100).toFixed(1)}%</span></div><div className="h-1.5 overflow-hidden rounded-full bg-white/10"><div className="h-full rounded-full bg-amber-300" style={{ width: `${candidate.prob * 100}%` }} /></div></div>)}</div>
          <p className="text-[10px] text-slate-500"><ProvenanceBadge type="real" /> Проценты ниже не заданы вручную: они посчитаны текущей моделью.</p>
          <button type="button" onClick={() => { const result = net.generate(nextFlow.text, 6, "greedy", 1, 5); setGenerated(net.decode(result.steps.map((item) => item.id))); }} className="rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-3 py-2 text-[11px] font-bold text-white">Сгенерировать продолжение</button>
          {generated && <p className="break-words rounded-lg bg-cyan-400/[0.07] p-2.5 text-[13px] text-cyan-50">«{generated}»</p>}
        </div>
      )}

      <ExplanationControls level={level} onLevel={onLevel} step={step} total={STEPS.length} onPrev={() => go(Math.max(0, step - 1))} onNext={() => go(Math.min(STEPS.length - 1, step + 1))} />
    </section>
  );
}
