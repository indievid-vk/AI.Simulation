import type { ReactNode } from "react";
import { STAGES } from "../data/stages";
import type { SpacePoint, Trace, Token } from "../sim/engine";
import { fmt, fmtVec } from "../sim/math";
import { Rich } from "./Terms";
import { SpacePlot } from "./SpacePlot";

export function Inspector({
  id,
  trace,
  after,
  applied,
  revealed,
  spacePoints,
  onOpenNeuron,
  onClose,
  onPrev,
  onNext,
}: {
  id: number;
  trace: Trace | null;
  after: Trace | null;
  applied: boolean;
  revealed: boolean;
  spacePoints: SpacePoint[];
  onOpenNeuron: () => void;
  onClose: () => void;
  onPrev: () => void;
  onNext: () => void;
}) {
  const stage = STAGES.find((s) => s.id === id)!;
  return (
    <div className="pointer-events-auto flex min-h-0 max-h-[42rem] w-[min(calc(100vw-1.5rem),390px)] flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#0a1020]/88 shadow-2xl backdrop-blur-xl">
      <div
        className="relative px-4 py-3"
        style={{
          background: `linear-gradient(120deg, ${stage.color}33, transparent 70%)`,
          borderBottom: `1px solid ${stage.color}44`,
        }}
      >
        <div className="flex items-start gap-3">
          <div
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm font-bold text-white shadow-lg"
            style={{ background: stage.color, boxShadow: `0 0 22px ${stage.color}66` }}
          >
            {stage.id}
          </div>
          <div className="min-w-0">
            <h2 className="truncate text-base font-bold uppercase tracking-wide text-white">
              {stage.title}
            </h2>
            <p className="truncate text-xs font-medium" style={{ color: stage.accent }}>
              {stage.subtitle}
            </p>
          </div>
          <button
            onClick={onClose}
            className="ml-auto rounded-lg border border-white/10 px-2 py-1 text-xs text-slate-400 transition hover:bg-white/10 hover:text-white"
            aria-label="Закрыть"
          >
            ✕
          </button>
        </div>
        <div
          className="mt-2.5 inline-block rounded-lg border px-2.5 py-1 font-mono text-[13px]"
          style={{ borderColor: `${stage.color}66`, color: stage.accent, background: `${stage.color}18` }}
        >
          {stage.formula}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-3 text-sm leading-relaxed text-slate-300">
        <p>
          <Rich text={stage.body} color={stage.accent} />
        </p>
        {trace ? (
          <LiveBody
            id={id}
            tr={trace}
            after={after}
            applied={applied}
            revealed={revealed}
            spacePoints={spacePoints}
            onOpenNeuron={onOpenNeuron}
            color={stage.color}
          />
        ) : (
          <div className="mt-3 rounded-xl border border-dashed border-white/10 px-3 py-2 text-[12px] text-slate-500">
            Задайте фразу слева и нажмите «Прогнать» — здесь появятся живые числа именно вашего примера.
          </div>
        )}
        <ul className="mt-3 space-y-1.5">
          {stage.bullets.map((b) => (
            <li key={b} className="flex gap-2 text-[13px] text-slate-400">
              <span style={{ color: stage.color }}>▸</span>
              <span>
                <Rich text={b} color={stage.accent} />
              </span>
            </li>
          ))}
        </ul>
      </div>

      <div className="flex items-center gap-2 border-t border-white/10 px-3 py-2.5">
        <button
          onClick={onPrev}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          ← Назад
        </button>
        <button
          onClick={onNext}
          className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-white/10"
        >
          Далее →
        </button>
        <span className="ml-auto text-[10px] text-slate-500">1–8 · ← →</span>
      </div>
    </div>
  );
}

function LiveBody({
  id,
  tr,
  after,
  applied,
  revealed,
  spacePoints,
  onOpenNeuron,
  color,
}: {
  id: number;
  tr: Trace;
  after: Trace | null;
  applied: boolean;
  revealed: boolean;
  spacePoints: SpacePoint[];
  onOpenNeuron: () => void;
  color: string;
}) {
  switch (id) {
    case 1:
      return <DatasetLive tr={tr} color={color} revealed={revealed} />;
    case 2:
      return <TokensLive tr={tr} color={color} />;
    case 3:
      return <EmbedLive tr={tr} color={color} spacePoints={spacePoints} />;
    case 4:
      return <ForwardLive tr={tr} after={after} color={color} onOpenNeuron={onOpenNeuron} />;
    case 5:
      return <LossLive tr={tr} color={color} />;
    case 6:
      return <GradLive tr={tr} color={color} />;
    case 7:
      return <OptLive tr={tr} after={after} applied={applied} color={color} />;
    case 8:
      return <CkptLive tr={after ?? tr} color={color} />;
    default:
      return null;
  }
}

function Panel({
  title,
  children,
  color,
}: {
  title: string;
  children: ReactNode;
  color: string;
}) {
  return (
    <div className="mt-3 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5">
      <div
        className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em]"
        style={{ color }}
      >
        {title}
      </div>
      {children}
    </div>
  );
}

function DatasetLive({
  tr,
  color,
  revealed,
}: {
  tr: Trace;
  color: string;
  revealed: boolean;
}) {
  return (
    <Panel title="Живой пример пары (X, y)" color={color}>
      <div className="break-words text-[13px] text-slate-200">
        <span className="text-slate-500">X = </span>«{tr.phrase}»
      </div>

      {revealed ? (
        <div className="mt-1.5 break-words text-[13px] text-slate-200">
          <span className="text-slate-500">y = </span>
          <span className="text-emerald-300">{tr.label}</span>
          <span className="ml-2 font-mono text-[11px] text-slate-400">
            one-hot {fmtVec(tr.oneHot, tr.oneHot.length, 0)}
          </span>
        </div>
      ) : (
        <div className="mt-1.5 rounded-xl border border-amber-400/30 bg-amber-400/10 px-2.5 py-2">
          <div className="flex items-center gap-2">
            <span className="text-base">✉️🔒</span>
            <div className="min-w-0">
              <div className="text-[11px] font-bold uppercase tracking-wide text-amber-300">
                Метка запечатана
              </div>
              <div className="text-[10px] leading-snug text-amber-200/80">
                y хранится в датасете, но в сеть не входит. Конверт откроется в блоке 5 — Loss.
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="mt-2 text-[11px] leading-relaxed text-slate-500">
        Метка идёт в обход модели — напрямую в Loss. Сеть видит только X и обязана угадать y,
        иначе она просто «списала бы» правильный ответ.
      </div>
      <div className="mt-2 flex flex-wrap gap-1">
        {tr.tokens.map((t) => (
          <Chip key={t.id + t.text} text={t.text} />
        ))}
      </div>
    </Panel>
  );
}

function TokensLive({ tr, color }: { tr: Trace; color: string }) {
  return (
    <Panel title="Фраза → последовательность id" color={color}>
      <div className="flex flex-wrap items-center gap-1.5">
        {tr.tokens.map((t, i) => (
          <span key={t.id + i} className="flex items-center gap-1.5">
            <span className="rounded-lg bg-purple-400/15 px-2 py-1 font-mono text-[12px] text-purple-100">
              {t.text}
            </span>
            <span className="text-[10px] text-slate-500">→ #{t.id}</span>
            {i < tr.tokens.length - 1 && <span className="text-slate-600">·</span>}
          </span>
        ))}
      </div>
      <div className="mt-2 rounded-lg bg-black/25 px-2 py-1.5 font-mono text-[11px] text-purple-200">
        ids = [{tr.tokens.map((t) => t.id).join(", ")}]
      </div>
      <div className="mt-1.5 text-[11px] text-slate-500">
        Каждый токен — номер в словаре модели. Слова сами по себе сети непонятны — дальше id
        заменятся векторами.
      </div>
    </Panel>
  );
}

function EmbedLive({
  tr,
  color,
  spacePoints,
}: {
  tr: Trace;
  color: string;
  spacePoints: SpacePoint[];
}) {
  return (
    <Panel title="id → векторы ℝ⁸ → пространство" color={color}>
      {spacePoints.length > 0 && <SpacePlot points={spacePoints} />}
      <div className="space-y-1.5">
        {tr.tokens.map((t) => (
          <TokenRow key={t.id + t.text} t={t} />
        ))}
      </div>
      <div className="mt-2 rounded-lg bg-black/25 px-2 py-1.5 font-mono text-[11px] text-sky-200">
        mean-pool {fmtVec(tr.pooled)}
      </div>
      <div className="mt-1.5 text-[11px] text-slate-500">
        Каждый id — строка таблицы эмбеддингов E. Векторы усредняются в один вход сети.
        Внутри 3D-блока каждая точка — фраза из датасета, белая — ваша.
      </div>
    </Panel>
  );
}

function TokenRow({ t }: { t: Token }) {
  return (
    <div className="flex items-center gap-2 rounded-lg bg-black/20 px-2 py-1">
      <Chip text={t.text} />
      <span className="font-mono text-[10px] text-violet-300">#{t.id}</span>
      {t.oov && (
        <span className="rounded bg-amber-400/15 px-1 text-[9px] uppercase tracking-wide text-amber-300">
          new
        </span>
      )}
      <span className="ml-auto truncate font-mono text-[10px] text-slate-400">
        {fmtVec(t.embedding)}
      </span>
    </div>
  );
}

function ForwardLive({
  tr,
  after,
  color,
  onOpenNeuron,
}: {
  tr: Trace;
  after: Trace | null;
  color: string;
  onOpenNeuron: () => void;
}) {
  const src = after ?? tr;
  const firing = src.hidden.filter((v) => v > 0).length;
  return (
    <Panel title="Догадка модели после softmax" color={color}>
      <button
        onClick={onOpenNeuron}
        className="mb-2.5 w-full rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 text-[13px] font-semibold text-cyan-50 transition hover:bg-cyan-500/35"
      >
        Показать нейроны, веса и сдвиги
      </button>
      <div className="space-y-1.5">
        {src.classes.map((c, i) => (
          <ProbBar key={c} label={c} value={src.probs[i]} win={i === src.predIndex} />
        ))}
      </div>
      <div className="mt-2 text-[12px] text-slate-400">
        Из {src.hidden.length} скрытых нейронов сработали {firing}, остальные выдали 0.
      </div>
      <div className="mt-1 text-[12px]">
        Предсказание: <b className="text-white">{src.classes[src.predIndex]}</b>. Верно ли оно, станет видно на шаге 5.
      </div>
    </Panel>
  );
}

function ProbBar({ label, value, win }: { label: string; value: number; win: boolean }) {
  return (
    <div>
      <div className="mb-0.5 flex items-center justify-between text-[11px]">
        <span className={win ? "font-semibold text-white" : "text-slate-400"}>
          {win ? "▸ " : ""}
          {label}
        </span>
        <span className="font-mono tabular-nums text-slate-300">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
        <div
          className="h-full rounded-full transition-[width] duration-700"
          style={{ width: `${Math.max(1.5, value * 100)}%`, background: win ? "#38bdf8" : "#64748b" }}
        />
      </div>
    </div>
  );
}

function LossLive({ tr, color }: { tr: Trace; color: string }) {
  const p = tr.probs[tr.trueIndex] ?? 0;
  return (
    <Panel title="Cross-entropy на вашем примере" color={color}>
      {/* метка раскрывается именно здесь */}
      <div className="mb-2 rounded-xl border border-emerald-400/30 bg-emerald-400/10 px-2.5 py-2">
        <div className="flex items-center gap-2">
          <span className="text-base">🔓</span>
          <div className="min-w-0">
            <div className="text-[11px] font-bold uppercase tracking-wide text-emerald-300">
              Метка раскрыта · y = {tr.label}
            </div>
            <div className="font-mono text-[10px] text-emerald-200/80">
              one-hot {fmtVec(tr.oneHot, tr.oneHot.length, 0)}
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <MiniCard
          head="модель предсказала"
          value={tr.classes[tr.predIndex]}
          sub={`${(tr.probs[tr.predIndex] * 100).toFixed(1)}%`}
          tone="cyan"
        />
        <MiniCard
          head="правильный ответ y"
          value={tr.label}
          sub={`${(p * 100).toFixed(1)}% сети дала y`}
          tone="emerald"
        />
      </div>

      <div className="mt-2 font-mono text-[18px] text-orange-200">
        L = −ln({fmt(p, 3)}) = {fmt(tr.loss)}
      </div>
      <div className="mt-1 text-[12px] text-slate-400">
        Если бы модель была уверена в правильном классе (p→1), loss стремился бы к 0.
      </div>
      <div className="mt-2 h-2 overflow-hidden rounded-full bg-white/10">
        <div
          className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-orange-400"
          style={{ width: `${Math.min(100, (tr.loss / 2.5) * 100)}%` }}
        />
      </div>
    </Panel>
  );
}

function MiniCard({
  head,
  value,
  sub,
  tone,
}: {
  head: string;
  value: string;
  sub: string;
  tone: "cyan" | "emerald";
}) {
  const c = tone === "cyan" ? "#22d3ee" : "#34d399";
  return (
    <div
      className="rounded-lg border px-2 py-1.5"
      style={{ borderColor: `${c}44`, background: `${c}12` }}
    >
      <div className="text-[9px] uppercase tracking-wide" style={{ color: `${c}cc` }}>
        {head}
      </div>
      <div className="truncate text-[13px] font-bold text-slate-100">{value}</div>
      <div className="font-mono text-[10px] text-slate-400">{sub}</div>
    </div>
  );
}

function GradLive({ tr, color }: { tr: Trace; color: string }) {
  return (
    <Panel title="Вклад весов в ошибку" color={color}>
      <div className="grid grid-cols-3 gap-2 text-center">
        <G n="‖∇W₂‖" v={fmt(tr.gradW2)} />
        <G n="‖∇W₁‖" v={fmt(tr.gradW1)} />
        <G n="‖∇E‖" v={fmt(tr.gradE)} />
      </div>
      <div className="mt-2 text-[11px] text-slate-500">
        dL/dz₂ = p − y = {fmtVec(tr.dz2, tr.dz2.length, 2)}. Это сигнал ошибки: он течёт назад по
        цепному правилу и говорит, какие веса увеличить, а какие уменьшить.
      </div>
    </Panel>
  );
}

function G({ n, v }: { n: string; v: string }) {
  return (
    <div className="rounded-lg bg-black/25 px-1 py-1.5">
      <div className="text-[9px] uppercase tracking-wide text-slate-500">{n}</div>
      <div className="font-mono text-[13px] text-rose-200">{v}</div>
    </div>
  );
}

function OptLive({
  tr,
  after,
  applied,
  color,
}: {
  tr: Trace;
  after: Trace | null;
  applied: boolean;
  color: string;
}) {
  const before = tr.probs[tr.trueIndex];
  const now = after?.probs[tr.trueIndex] ?? before;
  return (
    <Panel title="Шаг градиентного спуска" color={color}>
      <div className="font-mono text-[13px] text-teal-200">W ← W − {fmt(tr.lr, 2)} · ∇W</div>
      <div className="mt-2 text-[12px] text-slate-300">
        p(y) до шага: <b>{(before * 100).toFixed(1)}%</b>
        {applied && after && (
          <>
            {"  →  "}
            после: <b className="text-emerald-300">{(now * 100).toFixed(1)}%</b>
          </>
        )}
      </div>
      <div className="mt-1 text-[11px] text-slate-500">
        {applied
          ? "Веса уже сдвинуты против градиента. Посмотрите, как выросла вероятность правильного класса."
          : "На этом шаге симулятор применит SGD. Нажмите «Шаг» или дождитесь автопрогона."}
      </div>
    </Panel>
  );
}

function CkptLive({ tr, color }: { tr: Trace; color: string }) {
  return (
    <Panel title="Инференс без обучения" color={color}>
      <div className="text-[13px] text-slate-200">
        {tr.correct ? "Модель отвечает верно." : "Модель пока ошибается — нужно больше эпох."}
      </div>
      <div className="mt-1 font-mono text-[12px] text-slate-400">
        pred = {tr.classes[tr.predIndex]} ({(tr.probs[tr.predIndex] * 100).toFixed(1)}%) · y = {tr.label}
      </div>
      <div className="mt-2 text-[11px] text-slate-500">
        Dropout выключен, градиенты не считаются. Веса заморожены — это режим работы готовой модели.
      </div>
    </Panel>
  );
}

function Chip({ text }: { text: string }) {
  return (
    <span className="inline-flex items-center rounded-md bg-indigo-400/15 px-1.5 py-0.5 font-mono text-[11px] text-indigo-100">
      {text}
    </span>
  );
}
