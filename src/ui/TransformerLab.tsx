import { useMemo, useState, type ReactNode } from "react";
import {
  GPTNet,
  gradNorms,
  previewUpdate,
  type GPTConfig,
  type GPTTrace,
  type SplitData,
} from "../sim/transformer";
import { runTests, type TestResult } from "../sim/tests";
import { fmt, type Mat, type Vec } from "../sim/math";
import { Rich } from "./Terms";

export interface HistoryPoint {
  epoch: number;
  train: number;
  val: number;
  test: number;
}

export const GPT_STEPS: { title: string; short: string }[] = [
  { title: "Ввод текста", short: "Текст" },
  { title: "Токенизация (BPE)", short: "BPE" },
  { title: "Присвоение ID", short: "ID" },
  { title: "Embeddings", short: "Embeddings" },
  { title: "Позиционная информация", short: "Позиции" },
  { title: "Вычисление Q, K, V", short: "Q, K, V" },
  { title: "Self-Attention", short: "Attention" },
  { title: "Causal Masking", short: "Маска" },
  { title: "Multi-Head Attention", short: "Головы" },
  { title: "Feed Forward Network", short: "FFN" },
  { title: "Residual Connections", short: "Остаток" },
  { title: "Layer Normalization", short: "Norm" },
  { title: "Logits", short: "Logits" },
  { title: "Softmax", short: "Softmax" },
  { title: "Предсказание следующего токена", short: "Прогноз" },
  { title: "Loss", short: "Loss" },
  { title: "Backpropagation", short: "Backprop" },
  { title: "Обновление весов", short: "Adam" },
];

/* ------------------------------------------------------------ small UI ---- */
function Num({ v, d = 2 }: { v: number; d?: number }) {
  return <span className="tabular-nums">{fmt(v, d)}</span>;
}

function MatView({
  m,
  rows = 8,
  cols = 8,
  rowLabel,
  colLabel,
  highlightRow,
}: {
  m: Mat;
  rows?: number;
  cols?: number;
  rowLabel?: (i: number) => string;
  colLabel?: (j: number) => string;
  highlightRow?: number;
}) {
  const R = Math.min(rows, m.length);
  const C = Math.min(cols, m[0]?.length ?? 0);
  return (
    <div className="overflow-x-auto">
      <table className="border-collapse font-mono text-[11px] tabular-nums">
        <tbody>
          {Array.from({ length: R }).map((_, i) => (
            <tr key={i} className={highlightRow === i ? "bg-cyan-400/10" : ""}>
              {rowLabel && <td className="pr-2 text-right text-slate-500">{rowLabel(i)}</td>}
              {Array.from({ length: C }).map((_, j) => (
                <td key={j} className="px-1 py-0.5 text-slate-200">
                  {fmt(m[i][j], 2)}
                </td>
              ))}
              {C < (m[0]?.length ?? 0) && <td className="px-1 text-slate-500">…</td>}
            </tr>
          ))}
        </tbody>
        {colLabel && (
          <tfoot>
            <tr>
              {rowLabel && <td />}
              {Array.from({ length: C }).map((_, j) => (
                <td key={j} className="px-1 pt-0.5 text-slate-500">{colLabel(j)}</td>
              ))}
            </tr>
          </tfoot>
        )}
      </table>
      {R < m.length && <div className="mt-0.5 text-[11px] text-slate-500">… ещё {m.length - R} строк</div>}
    </div>
  );
}

/** Attention weights with the causal mask drawn over the forbidden cells. */
function AttnHeat({ attn, tokens }: { attn: Mat; tokens: string[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="border-collapse text-[10px]">
        <thead>
          <tr>
            <td />
            {tokens.map((t, j) => (
              <td key={j} className="max-w-[52px] truncate px-0.5 text-center text-slate-500" title={t}>
                {t.replace(/Ġ/g, "␣")}
              </td>
            ))}
          </tr>
        </thead>
        <tbody>
          {attn.map((row, i) => (
            <tr key={i}>
              <td className="max-w-[52px] truncate pr-1 text-right text-slate-500" title={tokens[i]}>
                {tokens[i].replace(/Ġ/g, "␣")}
              </td>
              {row.map((v, j) => {
                const masked = j > i;
                return (
                  <td
                    key={j}
                    className="h-[26px] w-[26px] border border-white/5 text-center tabular-nums"
                    style={
                      masked
                        ? {
                            background:
                              "repeating-linear-gradient(45deg, rgba(148,163,184,0.12) 0 3px, transparent 3px 6px)",
                          }
                        : { background: `rgba(56,189,248,${0.08 + v * 0.85})`, color: v > 0.35 ? "#fff" : "#94a3b8" }
                    }
                    title={masked ? "запрещено маской" : `${fmt(v, 3)}`}
                  >
                    {masked ? "✕" : fmt(v, 2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1 text-[11px] text-slate-500">
        Клетка ✕ — будущее, токен туда смотреть не может. Вес строки — 100%.
      </p>
    </div>
  );
}

function Shell({
  title,
  formula,
  input,
  operation,
  output,
  next,
  children,
}: {
  title: string;
  formula: string;
  input: ReactNode;
  operation: ReactNode;
  output: ReactNode;
  next: string;
  children?: ReactNode;
}) {
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-[15px] font-bold text-white">{title}</h3>
        <span className="rounded-lg border border-cyan-400/40 bg-cyan-400/10 px-2 py-0.5 font-mono text-[12px] text-cyan-200">
          {formula}
        </span>
      </div>
      <Block name="Вход" tone="#94a3b8">{input}</Block>
      <Block name="Операция" tone="#a5b4fc">{operation}</Block>
      {children}
      <Block name="Выход" tone="#6ee7b7">{output}</Block>
      <p className="text-[12px] text-slate-500">Дальше: {next}</p>
    </div>
  );
}

function Block({ name, tone, children }: { name: string; tone: string; children: ReactNode }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
      <div className="mb-1 text-[10px] font-semibold uppercase tracking-[0.14em]" style={{ color: tone }}>
        {name}
      </div>
      <div className="text-[13px] leading-relaxed text-slate-200">{children}</div>
    </div>
  );
}

/* ------------------------------------------------------------ the lab ----- */
export function TransformerLab({
  net,
  text,
  step,
  onStep,
  onClose,
  corpus,
  splits,
  history,
  cfg,
  onCfg,
  onTrain,
  onReset,
  onCorpus,
  onRetrain,
  inline = false,
}: {
  net: GPTNet;
  text: string;
  step: number;
  onStep: (i: number) => void;
  onClose: () => void;
  corpus: string[];
  splits: SplitData;
  history: HistoryPoint[];
  cfg: GPTConfig;
  onCfg: (c: GPTConfig) => void;
  onTrain: (epochs: number) => void;
  onReset: () => void;
  onCorpus: (texts: string[]) => void;
  onRetrain: (vocabSize: number) => void;
  /** Render as a separate page instead of an informational overlay. */
  inline?: boolean;
}) {
  const [tab, setTab] = useState<"steps" | "tests">("steps");
  const [epochs, setEpochs] = useState(10);
  const [draft, setDraft] = useState(corpus.join("\n"));
  const [results, setResults] = useState<TestResult[] | null>(null);
  const [mode, setMode] = useState<"greedy" | "sample">("greedy");
  const [temp, setTemp] = useState(1);
  const [gen, setGen] = useState<{ ids: number[]; steps: { id: number; prob: number }[] } | null>(null);

  const trace: GPTTrace = useMemo(() => net.trace(text), [net, text, net.steps]);
  const preview = useMemo(() => previewUpdate(net, text), [net, text, net.steps]);
  const dist = useMemo(() => net.nextDistribution(text), [net, text, net.steps]);
  const top = useMemo(() => net.topCandidates(dist.probs, 5), [net, dist]);
  const last = trace.layers[trace.layers.length - 1];
  const T = trace.ids.length;
  const D = net.cfg.dModel;

  const evals = useMemo(
    () => ({
      train: net.evaluate(splits.train),
      val: net.evaluate(splits.val),
      test: net.evaluate(splits.test),
    }),
    [net, splits, net.steps],
  );

  const runTests = () => setResults(runTestsInner());

  return (
    <div
      className={inline ? "min-h-screen bg-[#070d19]" : "fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-2 md:p-5"}
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => !inline && e.target === e.currentTarget && onClose()}
    >
      <div
        role={inline ? undefined : "dialog"}
        aria-label="Лаборатория Transformer"
        className={inline ? "flex min-h-screen w-full flex-col bg-[#0a1020]" : "flex max-h-full w-full max-w-[1280px] flex-col overflow-hidden rounded-2xl border border-cyan-400/30 bg-[#0a1020] shadow-2xl"}
      >
        <div className="flex flex-wrap items-center gap-2 border-b border-white/10 px-4 py-3">
          <div className="mr-auto min-w-0">
            <h2 className="text-[15px] font-bold text-white">Transformer · пошаговая лаборатория</h2>
            <p className="truncate text-[12px] text-slate-400">
              Все числа — настоящий прямой и обратный проход этой модели
            </p>
          </div>
          {(["steps", "tests"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`rounded-lg border px-3 py-1.5 text-[12px] font-semibold ${
                tab === t ? "border-cyan-400 bg-cyan-500/20 text-cyan-100" : "border-white/10 bg-white/5 text-slate-300"
              }`}
            >
              {t === "steps" ? "Пошаговый разбор" : "Тесты"}
            </button>
          ))}
          <button
            className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-[12px] text-slate-300"
            onClick={onClose}
            aria-label={inline ? "Вернуться к схеме" : "Закрыть"}
          >
            {inline ? "← К схеме" : "✕"}
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto lg:flex lg:overflow-hidden">
          {/* steps list */}
          <nav className="shrink-0 border-b border-white/10 p-2 lg:w-[210px] lg:overflow-y-auto lg:border-b-0 lg:border-r">
            <ol className="flex flex-wrap gap-1 lg:flex-col">
              {GPT_STEPS.map((s, i) => (
                <li key={s.title}>
                  <button
                    onClick={() => onStep(i)}
                    className={`flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[12px] ${
                      step === i ? "bg-cyan-500/20 text-white" : "text-slate-400 hover:bg-white/5"
                    }`}
                  >
                    <span className="w-5 shrink-0 text-right font-mono text-[11px] text-slate-500">{i + 1}</span>
                    <span className="min-w-0 truncate">{s.short}</span>
                  </button>
                </li>
              ))}
            </ol>
          </nav>

          {/* step content */}
          <section className="min-w-0 flex-1 p-4 lg:overflow-y-auto">
            {tab === "tests" ? (
              <TestsView results={results} onRun={runTests} />
            ) : (
              <StepContent
                step={step}
                text={text}
                trace={trace}
                net={net}
                preview={preview}
                top={top}
                dist={dist}
                mode={mode}
                setMode={setMode}
                temp={temp}
                setTemp={setTemp}
                gen={gen}
                setGen={setGen}
                last={last}
                T={T}
                D={D}
              />
            )}
          </section>

          {/* training */}
          <aside className="shrink-0 border-t border-white/10 p-4 lg:w-[340px] lg:overflow-y-auto lg:border-l lg:border-t-0">
            <Training
              net={net}
              corpus={corpus}
              splits={splits}
              history={history}
              evals={evals}
              cfg={cfg}
              onCfg={onCfg}
              epochs={epochs}
              setEpochs={setEpochs}
              onTrain={onTrain}
              onReset={onReset}
              draft={draft}
              setDraft={setDraft}
              onCorpus={onCorpus}
              onRetrain={onRetrain}
            />
          </aside>
        </div>
      </div>
    </div>
  );
}

function runTestsInner(): TestResult[] {
  // imported lazily to keep the lab bundle small until the user asks for tests
  return runTests();
}

/* -------------------------------------------------------- step content ---- */
function StepContent(props: {
  step: number;
  text: string;
  trace: GPTTrace;
  net: GPTNet;
  preview: ReturnType<typeof previewUpdate>;
  top: { id: number; token: string; prob: number }[];
  dist: { probs: Vec; logits: Vec; ids: number[] };
  mode: "greedy" | "sample";
  setMode: (m: "greedy" | "sample") => void;
  temp: number;
  setTemp: (t: number) => void;
  gen: { ids: number[]; steps: { id: number; prob: number }[] } | null;
  setGen: (g: { ids: number[]; steps: { id: number; prob: number }[] } | null) => void;
  last: GPTTrace["layers"][number];
  T: number;
  D: number;
}) {
  const { step, text, trace, net, preview, top, dist, mode, setMode, temp, setTemp, gen, setGen, last, T, D } = props;
  const show = (s: string) => s.replace(/Ġ/g, "␣");
  const lastRow = trace.probs.length - 1;
  const target = trace.targets[lastRow];

  switch (step) {
    case 0:
      return (
        <Shell
          title="1 · Ввод текста"
          formula="текст"
          input={<>«{trace.tokens.join("").replace(/Ġ/g, " ")}» — {trace.tokens.length} токенов после токенизации</>}
          operation={<Rich text="Текст добавляется в начало <bos> и в конец <eos>: модель учится и начинать, и заканчивать фразы." />}
          output={<><div>Полная обучающая последовательность: [{trace.sequence.join(", ")}]</div><div>Вход forward без целевого EOS: [{trace.ids.join(", ")}]</div></>}
          next="токенизация BPE"
        />
      );
    case 1:
      return (
        <Shell
          title="2 · Токенизация (BPE)"
          formula="текст → токены"
          input={<>«{trace.tokens.join("").replace(/Ġ/g, " ")}»</>}
          operation={
            <Rich text="Словарь выучен только на train по самым частым парам символов. Одно слово может стать несколькими токенами, каждый известный токен всегда получает один и тот же ID." />
          }
          output={<>{trace.tokens.length} токенов, словарь из {net.bpe.vocabSize} токенов</>}
          next="присвоение ID"
        >
          <div className="flex flex-wrap gap-1.5">
            {trace.tokens.map((t, i) => (
              <span key={i} className="rounded-md bg-purple-400/20 px-2 py-1 font-mono text-[12px] text-purple-100">
                {show(t)}
              </span>
            ))}
          </div>
        </Shell>
      );
    case 2:
      return (
        <Shell
          title="3 · Присвоение ID"
          formula="токен → id"
          input="Токены с шага 2"
          operation={<Rich text="ID — это номер строки в таблице эмбеддингов. Одинаковый токен всегда получает один и тот же ID, потому что словарь фиксирован." />}
          output={
            <div className="flex flex-wrap gap-1.5">
              {trace.tokens.map((t, i) => (
                <span key={i} className="rounded-md bg-white/5 px-2 py-1 font-mono text-[12px]">
                  {show(t)} <span className="text-purple-300">→ {trace.ids[i]}</span>
                </span>
              ))}
            </div>
          }
          next="эмбеддинги"
        />
      );
    case 3:
      return (
        <Shell
          title="4 · Embeddings"
          formula="E[id]"
          input="ID токенов"
          operation={
            <Rich text="Каждый ID обращается к строке обучаемой матрицы E. Вектор не генерируется из букв слова — это строка таблицы, и она обучается вместе с сетью." />
          }
        output={<>Матрица {T}×{D}: {T} векторов размерности {D}</>}
        next="позиционная информация"
        >
          <MatView m={trace.embeddings} rows={T} cols={D} rowLabel={(i) => show(trace.tokens[i])} colLabel={(j) => `d${j + 1}`} />
        </Shell>
      );
    case 4: {
      const repeated = trace.tokens.some((t, i) => trace.tokens.indexOf(t) !== i);
      return (
        <Shell
          title="5 · Позиционная информация"
          formula="x = E[id] + P[pos]"
          input="Векторы эмбеддингов"
          operation={
            <Rich text="К каждому вектору прибавляется обучаемый вектор абсолютной позиции. Causal-маска отдельно зависит от порядка, а эти векторы дают модели явную информацию о позиции каждого токена." />
          }
        output={<>Входные векторы Transformer, {T}×{D}</>}
        next="вычисление Q, K, V"
        >
          <MatView m={trace.positions} rows={T} cols={D} rowLabel={(i) => `поз. ${i + 1}`} colLabel={(j) => `d${j + 1}`} />
          <p className="mt-2 text-[12px] text-slate-400">
            {repeated
              ? "Один и тот же токен в разных позициях даёт разные входные векторы — смотрите строки x0 ниже."
              : "В этой фразе нет повторяющихся токенов. Введите фразу с повтором, например «кот кот кот», чтобы увидеть разницу."}
          </p>
          <MatView m={trace.x0} rows={T} cols={D} rowLabel={(i) => show(trace.tokens[i])} colLabel={(j) => `d${j + 1}`} />
        </Shell>
      );
    }
    case 5:
      return (
        <Shell
          title="6 · Вычисление Q, K, V"
          formula="Q = X·Wq, K = X·Wk, V = X·Wv"
          input="Входные векторы X"
          operation={
            <Rich text="Три обучаемые матрицы превращают каждый вектор в запрос, ключ и значение. Запрос ищет, ключ описывает токен, значение — то, что токен отдаёт другим." />
          }
        output={<>Три матрицы {T}×{D} для каждого слоя</>}
        next="self-attention"
        >
          <div className="grid gap-3 md:grid-cols-3">
            <div>
              <div className="mb-1 text-[11px] text-slate-400">Q (запросы)</div>
              <MatView m={last.Q} rows={T} cols={D} />
            </div>
            <div>
              <div className="mb-1 text-[11px] text-slate-400">K (ключи)</div>
              <MatView m={last.K} rows={T} cols={D} />
            </div>
            <div>
              <div className="mb-1 text-[11px] text-slate-400">V (значения)</div>
              <MatView m={last.V} rows={T} cols={D} />
            </div>
          </div>
        </Shell>
      );
    case 6:
      return (
        <Shell
          title="7 · Self-Attention"
          formula="softmax(mask(QKᵀ/√dₖ))"
          input="Матрицы Q и K"
          operation={
            <Rich text="Каждый токен сравнивает свой запрос с ключами прошлых и текущего токенов. Causal-маска уже заменила запрещённые будущие оценки на −∞; softmax превращает оставшиеся оценки в веса с суммой 100% в обычной строке." />
          }
        output={<>Веса внимания: каждый токен знает, на какие предыдущие он смотрит</>}
        next="causal masking"
        >
          <div className="mb-1 text-[11px] text-slate-400">Оценки QKᵀ/√dₖ после маски, голова 1 (−∞ — запрещено)</div>
          <MatView m={last.scoresMasked[0]} rows={T} cols={T} rowLabel={(i) => show(trace.tokens[i])} colLabel={(j) => show(trace.tokens[j])} />
          <div className="mb-1 mt-3 text-[11px] text-slate-400">Веса внимания после softmax, голова 1</div>
          <AttnHeat attn={last.attn[0]} tokens={trace.tokens} />
        </Shell>
      );
    case 7:
      return (
        <Shell
          title="8 · Causal Masking"
          formula="j > i → −∞"
          input="Матрица оценок"
          operation={
            <Rich text="Токен не должен знать будущее: оценки для будущих токенов заменяются на −∞ и после softmax становятся ровно нулём. Поэтому модель может предсказывать следующий токен, не подсматривая в ответ." />
          }
        output={<>Маска применена: внимание только назад во времени</>}
        next="multi-head attention"
        >
          <AttnHeat attn={last.attn[0]} tokens={trace.tokens} />
          <p className="mt-1 text-[12px] text-slate-400">
            Верхний треугольник — запрещённые клетки. Проверка в тестах: замена будущих токенов не
            меняет логиты первых позиций (разница ровно 0).
          </p>
        </Shell>
      );
    case 8:
      return (
        <Shell
          title="9 · Multi-Head Attention"
          formula="concat(heads) · Wo"
          input={`Веса внимания ${net.cfg.nHeads} голов`}
          operation={
            <Rich text="У каждой головы свои матрицы Wq, Wk, Wv, поэтому головы ищут разные связи. Результаты склеиваются и проходят через выходную матрицу Wo." />
          }
        output={<>Выход внимания, {T}×{D}</>}
        next="feed forward"
        >
          <div className="grid gap-3 md:grid-cols-2">
            {last.attn.map((a, h) => (
              <div key={h}>
                <div className="mb-1 text-[11px] text-slate-400">Голова {h + 1}</div>
                <AttnHeat attn={a} tokens={trace.tokens} />
              </div>
            ))}
          </div>
          <div className="mb-1 mt-3 text-[11px] text-slate-400">Склеенные выходы голов</div>
          <MatView m={last.attnConcat} rows={T} cols={D} />
        </Shell>
      );
    case 9:
      return (
        <Shell
          title="10 · Feed Forward Network"
          formula="Linear → GELU → Linear"
          input="Выход после остаточной связи"
          operation={
            <Rich text="Каждый токен обрабатывается отдельно: сначала расширяется в скрытый слой, нелинейность GELU, затем возвращается обратно. Это место, где модель хранит большую часть знаний." />
          }
        output={<>Выход FFN, {T}×{D}</>}
        next="остаточные связи"
        >
          <div className="mb-1 text-[11px] text-slate-400">Скрытый слой после GELU, {net.cfg.dFF} чисел на токен</div>
          <MatView m={last.ffHidden} rows={T} cols={net.cfg.dFF} rowLabel={(i) => show(trace.tokens[i])} />
          <div className="mb-1 mt-3 text-[11px] text-slate-400">Выход FFN</div>
          <MatView m={last.ffOut} rows={T} cols={D} rowLabel={(i) => show(trace.tokens[i])} />
        </Shell>
      );
    case 10:
      return (
        <Shell
          title="11 · Residual Connections"
          formula="x + Attention(x)"
          input="Исходный сигнал и результат блока"
          operation={
            <Rich text="Результат блока прибавляется к исходному сигналу, а не заменяет его. Так градиент может течь напрямую через сеть, и глубокие модели обучаются." />
          }
        output={<>Сигнал сохранён и обогащён</>}
        next="layer normalization"
        >
          <p className="text-[12px] text-slate-400">
            После внимания: <Num v={last.afterRes1[0][0]} /> — это x + Attention(x) для первого
            числа первого токена. После FFN: <Num v={last.out[0][0]} /> — это x + FFN(x).
          </p>
          <MatView m={last.afterRes1} rows={T} cols={D} rowLabel={(i) => show(trace.tokens[i])} />
        </Shell>
      );
    case 11: {
      const row = last.ln2Normalized[0];
      const mean = row.reduce((a, b) => a + b, 0) / row.length;
      const variance = row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
      return (
        <Shell
          title="12 · Layer Normalization"
          formula="(x − mean)/√var · γ + β"
          input="Векторы перед нормализацией"
          operation={
            <Rich text="Сначала каждый вектор приводится к среднему 0 и дисперсии 1. Затем обучаемые γ и β масштабируют и сдвигают его; поэтому свойства 0/1 относятся только к результату до аффинного преобразования." />
          }
        output={<>Нормализованные и аффинно преобразованные векторы</>}
        next="logits"
        >
          <p className="text-[12px] text-slate-400">
            Для первого токена до γ и β: среднее <Num v={mean} />, дисперсия <Num v={variance} />
            . После аффинного преобразования среднее и дисперсия могут быть другими.
          </p>
          <MatView m={last.ln2Out} rows={T} cols={D} rowLabel={(i) => show(trace.tokens[i])} />
        </Shell>
      );
    }
    case 12:
      return (
        <Shell
          title="13 · Logits"
          formula="logits = h · Eᵀ"
          input="Последний вектор h"
          operation={
            <Rich text="Вектор последнего токена сравнивается со всеми строками таблицы эмбеддингов: получается одно число на каждый токен словаря. Выходной слой связан с эмбеддингами, отдельных весов у него нет." />
          }
        output={<>Логиты для всех токенов словаря</>}
        next="softmax"
        >
          <div className="space-y-1">
            {top.map((c) => (
              <div key={c.id} className="flex items-center gap-2 text-[12px]">
                <span className="w-40 truncate font-mono text-slate-200">{show(c.token)}</span>
                <span className="tabular-nums text-slate-400">{fmt(dist.logits[c.id], 3)}</span>
              </div>
            ))}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">Показаны 5 наибольших из {net.bpe.vocabSize} чисел.</p>
        </Shell>
      );
    case 13:
      return (
        <Shell
          title="14 · Softmax"
          formula="pᵢ = e^zᵢ / Σe^z"
          input="Логиты"
          operation={<Rich text="Softmax превращает сырые числа в вероятности: каждое от 0 до 1, сумма ровно 100%." />}
        output={<>Распределение вероятностей</>}
        next="предсказание следующего токена"
        >
          <div className="space-y-1">
            {top.map((c) => (
              <div key={c.id} className="flex items-center gap-2 text-[12px]">
                <span className="w-40 truncate font-mono text-slate-200">{show(c.token)}</span>
                <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10">
                  <span className="block h-full rounded-full bg-cyan-400" style={{ width: `${c.prob * 100}%` }} />
                </span>
                <span className="w-14 text-right tabular-nums">{(c.prob * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Сумма всех {net.bpe.vocabSize} вероятностей: {dist.probs.reduce((a, b) => a + b, 0).toFixed(6)}
          </p>
        </Shell>
      );
    case 14: {
      const greedy = top[0];
      return (
        <Shell
          title="15 · Предсказание следующего токена"
          formula="argmax p или выборка"
          input="Распределение вероятностей"
          operation={
            <Rich text="Жадный режим всегда берёт токен с наибольшей вероятностью. Случайный режим выбирает по распределению: температура ниже 1 делает выбор осторожнее, выше 1 — смелее." />
          }
          output={<>Следующий токен и его вероятность</>}
          next="loss"
        >
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => setMode("greedy")}
              className={`rounded-lg border px-3 py-1.5 text-[12px] ${mode === "greedy" ? "border-cyan-400 bg-cyan-500/20 text-cyan-100" : "border-white/10 bg-white/5 text-slate-300"}`}
            >
              Жадный (argmax)
            </button>
            <button
              onClick={() => setMode("sample")}
              className={`rounded-lg border px-3 py-1.5 text-[12px] ${mode === "sample" ? "border-cyan-400 bg-cyan-500/20 text-cyan-100" : "border-white/10 bg-white/5 text-slate-300"}`}
            >
              Случайный (sample)
            </button>
            {mode === "sample" && (
              <label className="flex items-center gap-2 text-[12px] text-slate-300">
                температура
                <input type="range" min={0.3} max={2} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} className="w-24" />
                {temp.toFixed(1)}
              </label>
            )}
            <button
              onClick={() => setGen(net.generate(text, 10, mode, temp, 5))}
              className="rounded-lg bg-cyan-500 px-3 py-1.5 text-[12px] font-semibold text-white"
            >
              Продолжить на 10 токенов
            </button>
          </div>
          <p className="mt-2 text-[13px]">
            Жадный выбор сейчас: <b className="text-white">{show(greedy.token)}</b> ({(greedy.prob * 100).toFixed(1)}%)
          </p>
          {gen && (
            <p className="mt-1 break-words text-[13px] text-slate-200">
              «{net.decode(gen.ids)}»
            </p>
          )}
        </Shell>
      );
    }
    case 15: {
      const p = target === undefined ? NaN : trace.probs[lastRow][target] ?? 0;
      const perPos = trace.targets.map((t, i) => -Math.log(Math.max(1e-12, trace.probs[i][t] ?? 1e-12)));
      const lastLoss = perPos[lastRow] ?? NaN;
      return (
        <Shell
          title="16 · Loss"
          formula="L = −ln p(правильный токен)"
          input="Вероятности и правильные следующие токены"
          operation={
            <Rich text="Для каждой позиции считается cross-entropy. Обучение минимизирует среднее по позициям фразы; одно последнее значение не равно среднему loss всей фразы." />
          }
        output={<>Средняя ошибка по всем позициям фразы</>}
        next="backpropagation"
        >
          <p className="font-mono text-[14px] tabular-nums text-orange-200">
            Последняя позиция: L = −ln({fmt(p)}) = {fmt(lastLoss)}
          </p>
          <p className="mt-1 font-mono text-[13px] tabular-nums text-orange-100">
            Средний loss: {fmt(trace.loss)}
          </p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {perPos.map((l, i) => (
              <span key={i} className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[11px] tabular-nums">
                поз. {i + 1}: {fmt(l, 2)}
              </span>
            ))}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">Среднее по {perPos.length} позициям фразы.</p>
        </Shell>
      );
    }
    case 16: {
      const norms = gradNorms(preview.grads);
      return (
        <Shell
          title="17 · Backpropagation"
          formula="∇W = ∂L/∂W"
          input="Ошибка loss"
          operation={
            <Rich text="Ошибка течёт назад через все блоки: выходной слой, FFN, внимание, нормализации и эмбеддинги. Для каждого параметра считается градиент. Правильность проверена численными градиентами в тестах." />
          }
        output={<>Градиенты всех параметров, а не только выходного слоя</>}
        next="обновление весов"
        >
          <div className="grid gap-1.5 sm:grid-cols-2">
            {Object.entries(norms).map(([name, v]) => (
              <div key={name} className="flex items-center justify-between gap-2 rounded bg-white/5 px-2 py-1 text-[12px]">
                <span className="text-slate-300">{name}</span>
                <span className="font-mono tabular-nums text-rose-200">{fmt(v, 3)}</span>
              </div>
            ))}
          </div>
        </Shell>
      );
    }
    case 17:
      return (
        <Shell
          title="18 · Обновление весов (Adam)"
          formula="θ ← θ − lr · m̂/(√v̂ + ε)"
          input="Градиенты"
          operation={
            <Rich text="Adam сдвигает каждый параметр против его градиента и учитывает историю градиентов. Ниже — что реально изменится после одного шага на этой фразе (предпросмотр, модель не тронута)." />
          }
        output={<>Новые параметры, затем следующий текст корпуса</>}
        next="следующая эпоха"
        >
          <div className="grid gap-1.5 sm:grid-cols-2">
            {Object.entries(preview.deltas).map(([name, v]) => (
              <div key={name} className="flex items-center justify-between gap-2 rounded bg-white/5 px-2 py-1 text-[12px]">
                <span className="text-slate-300">{name}</span>
                <span className="font-mono tabular-nums text-teal-200">±{fmt(v, 4)}</span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-[12px] text-slate-300">
            Loss до шага: <Num v={preview.loss} /> → после шага: <Num v={preview.lossAfter} />
          </p>
        </Shell>
      );
    default:
      return null;
  }
}

/* ------------------------------------------------------------- training --- */
function Training(props: {
  net: GPTNet;
  corpus: string[];
  splits: SplitData;
  history: HistoryPoint[];
  evals: { train: { loss: number; accuracy: number }; val: { loss: number; accuracy: number }; test: { loss: number; accuracy: number } };
  cfg: GPTConfig;
  onCfg: (c: GPTConfig) => void;
  epochs: number;
  setEpochs: (n: number) => void;
  onTrain: (epochs: number) => void;
  onReset: () => void;
  draft: string;
  setDraft: (s: string) => void;
  onCorpus: (texts: string[]) => void;
  onRetrain: (vocabSize: number) => void;
}) {
  const { net, splits, history, evals, cfg, onCfg, epochs, setEpochs, onTrain, onReset, draft, setDraft, onCorpus, onRetrain } = props;
  const [vocab, setVocab] = useState(net.bpe.vocabSize);
  const finiteLosses = history.flatMap((h) => [h.train, h.val, h.test]).filter(Number.isFinite);
  const maxLoss = Math.max(0.5, ...finiteLosses);
  const pts = (key: "train" | "val" | "test") =>
    history
      .map((h, i) => ({ h, i }))
      .filter(({ h }) => Number.isFinite(h[key]))
      .map(({ h, i }) => `${(i / Math.max(1, history.length - 1)) * 300},${34 - (h[key] / maxLoss) * 30}`)
      .join(" ");

  const sel = (label: string, value: number, options: number[], apply: (v: number) => void) => (
    <label className="flex items-center justify-between gap-2 text-[12px] text-slate-300">
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => apply(Number(e.target.value))}
        className="rounded border border-white/10 bg-white/5 px-1.5 py-1 text-[12px] text-white"
      >
        {options.map((o) => (
          <option key={o} value={o}>{o}</option>
        ))}
      </select>
    </label>
  );

  return (
    <div className="space-y-4">
      <section>
        <h4 className="text-[12px] font-bold uppercase tracking-wide text-slate-300">Обучение</h4>
        <div className="mt-2 flex items-center gap-2">
          <input
            type="number"
            min={1}
            max={200}
            value={epochs}
            onChange={(e) => setEpochs(Number(e.target.value))}
            className="w-20 rounded border border-white/10 bg-white/5 px-2 py-1.5 text-[12px] text-white"
            aria-label="Эпохи"
          />
          <span className="text-[12px] text-slate-400">эпох</span>
          <button onClick={() => onTrain(epochs)} className="rounded-lg bg-emerald-500 px-3 py-1.5 text-[12px] font-semibold text-white">
            Обучить
          </button>
          <button onClick={onReset} className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-[12px] text-slate-300">
            Сбросить веса
          </button>
        </div>
        <div className="mt-2 grid grid-cols-3 gap-1.5 text-center text-[11px]">
          {(["train", "val", "test"] as const).map((k) => (
            <div key={k} className="rounded bg-white/5 px-1 py-1.5">
              <div className="uppercase tracking-wide text-slate-500">{k === "train" ? "train" : k === "val" ? "val" : "test"}</div>
              <div className="font-mono tabular-nums text-slate-100">{Number.isFinite(evals[k].loss) ? fmt(evals[k].loss, 3) : "—"}</div>
              <div className="font-mono tabular-nums text-slate-400">{Number.isFinite(evals[k].accuracy) ? `${(evals[k].accuracy * 100).toFixed(0)}%` : "—"}</div>
            </div>
          ))}
        </div>
        {history.length > 1 && (
          <svg viewBox="0 0 300 38" className="mt-2 w-full">
            <polyline points={pts("train")} fill="none" stroke="#34d399" strokeWidth={1.5} />
            <polyline points={pts("val")} fill="none" stroke="#fbbf24" strokeWidth={1.5} />
            <polyline points={pts("test")} fill="none" stroke="#f87171" strokeWidth={1.5} />
          </svg>
        )}
        <p className="text-[11px] text-slate-500">
          <span className="text-emerald-300">— train</span> · <span className="text-amber-300">— val</span> ·{" "}
          <span className="text-rose-300">— test</span>. Тест никогда не обновляет веса.
        </p>
      </section>

      <section>
        <h4 className="text-[12px] font-bold uppercase tracking-wide text-slate-300">Архитектура</h4>
        <div className="mt-2 space-y-1.5">
          {sel("Размерность d_model", cfg.dModel, [8, 16, 24, 32], (v) => onCfg({ ...cfg, dModel: v, nHeads: Math.min(cfg.nHeads, v) }))}
          {sel("Головы внимания", cfg.nHeads, [1, 2, 4].filter((h) => cfg.dModel % h === 0), (v) => onCfg({ ...cfg, nHeads: v }))}
          {sel("Слоёв Transformer", cfg.nLayers, [1, 2], (v) => onCfg({ ...cfg, nLayers: v }))}
          {sel("Скрытый слой FFN", cfg.dFF, [16, 32, 64], (v) => onCfg({ ...cfg, dFF: v }))}
          {sel("Длина контекста", cfg.maxLen, [8, 12, 16, 24], (v) => onCfg({ ...cfg, maxLen: v }))}
          <label className="flex items-center justify-between gap-2 text-[12px] text-slate-300">
            Скорость обучения
            <span className="flex items-center gap-2">
              <input type="range" min={0.001} max={0.05} step={0.001} value={cfg.lr} onChange={(e) => onCfg({ ...cfg, lr: Number(e.target.value) })} className="w-24" />
              <span className="w-12 text-right font-mono tabular-nums">{cfg.lr.toFixed(3)}</span>
            </span>
          </label>
          <label className="flex items-center justify-between gap-2 text-[12px] text-slate-300">
            Размер словаря BPE
            <span className="flex items-center gap-2">
              <input type="number" min={32} max={256} step={16} aria-label="Размер словаря BPE" value={vocab} onChange={(e) => setVocab(Number(e.target.value))} className="w-20 rounded border border-white/10 bg-white/5 px-2 py-1 text-[12px] text-white" />
              <button onClick={() => onRetrain(vocab)} className="rounded border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-slate-300">
                Переучить BPE
              </button>
            </span>
          </label>
        </div>
        <p className="mt-1 text-[11px] text-slate-500">
          Структурные изменения пересоздают веса с тем же seed; изменение только скорости обучения сохраняет веса и историю. Сейчас: словарь {net.bpe.vocabSize}, параметров {countParams(net)}.
        </p>
      </section>

      <section>
        <h4 className="text-[12px] font-bold uppercase tracking-wide text-slate-300">Корпус</h4>
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          rows={6}
          className="mt-2 w-full resize-y rounded-xl border border-white/10 bg-white/5 px-2.5 py-2 font-mono text-[11px] leading-relaxed text-slate-200"
          aria-label="Тексты корпуса"
        />
        <div className="mt-1.5 flex items-center gap-2">
          <button
            onClick={() => onCorpus(draft.split("\n").map((s) => s.trim()).filter(Boolean))}
            className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-[12px] text-slate-200"
          >
            Применить корпус
          </button>
          <span className="text-[11px] text-slate-500">
            train {splits.train.length} · val {splits.val.length} · test {splits.test.length}
          </span>
        </div>
        <p className="mt-1 text-[11px] text-slate-500">
          Одна фраза на строку. Повторы убираются, деление детерминировано seed. BPE учится только на train; val/test не влияют на словарь и веса.
        </p>
      </section>
    </div>
  );
}

function countParams(net: GPTNet): number {
  const p = net.params;
  const n = (m: Mat | Vec) => (Array.isArray(m[0]) ? (m as Mat).flat().length : (m as Vec).length);
  let total = n(p.E) + n(p.P) + n(p.lnfg) + n(p.lnfb);
  for (const l of p.layers) {
    total += n(l.ln1g) + n(l.ln1b) + n(l.Wq) + n(l.bq) + n(l.Wk) + n(l.bk) + n(l.Wv) + n(l.bv) + n(l.Wo) + n(l.bo);
    total += n(l.ln2g) + n(l.ln2b) + n(l.W1) + n(l.b1) + n(l.W2) + n(l.b2);
  }
  return total;
}

/* ---------------------------------------------------------------- tests --- */
function TestsView({ results, onRun }: { results: TestResult[] | null; onRun: () => void }) {
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-[15px] font-bold text-white">Автоматические тесты</h3>
        <button onClick={onRun} className="rounded-lg bg-cyan-500 px-3 py-1.5 text-[12px] font-semibold text-white">
          Запустить тесты
        </button>
        {results && (
          <span className="text-[12px] text-slate-300">
            {results.filter((r) => r.ok).length}/{results.length} пройдено
          </span>
        )}
      </div>
      <p className="mt-1 text-[12px] text-slate-400">
        Включая проверку градиентов численными производными и проверку causal-маски.
      </p>
      {results && (
        <ul className="mt-3 space-y-1.5">
          {results.map((r) => (
            <li key={r.name} className="rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2">
              <div className={`text-[13px] font-semibold ${r.ok ? "text-emerald-300" : "text-rose-300"}`}>
                {r.ok ? "✓" : "✗"} {r.name}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-400">{r.detail}</div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
