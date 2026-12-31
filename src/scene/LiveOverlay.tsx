import { Fragment, useRef, type ReactNode } from "react";
import * as THREE from "three";
import { Html } from "@react-three/drei";
import { GPT_STAGES, STAGES } from "../data/stages";
import type { Trace } from "../sim/engine";
import type { GPTTrace } from "../sim/transformer";
import { fmt } from "../sim/math";
import { blockPos, CHECKPOINT_POS } from "./layout";

/** Top edge of the number badge above every block (see StageBlock). */
const BADGE_TOP = 4.24;
const GAP = 8;

/** A tall card would cover the block number, so long class lists show the leaders only. */
const rowLimit = (classes: number) => (classes > 4 ? 3 : 4);

/** Words that fit into about two rows of the card; the full list is in the step card. */
function fittingTokens<T extends { text: string }>(tokens: T[]) {
  let width = 0;
  const fit = tokens.filter((t) => (width += t.text.length * 8.5 + 50) <= 640);
  return fit.length ? fit : tokens.slice(0, 1);
}

/** Free strip between the side panels of the page, in pixels. */
function freeStrip(width: number) {
  const box = (side: string) =>
    document.querySelector(`[data-column="${side}"]`)?.getBoundingClientRect();
  const left = box("left");
  const right = box("right");
  return [left?.width ? left.right : 0, right?.width ? right.left : width];
}

const HIDDEN = { text: "🔒 метка скрыта", color: "#fde68a" };
const OPEN = { text: "🔓 метка открыта", color: "#6ee7b7" };

const point = new THREE.Vector3();
const percent = (p: number) => `${Math.round(p * 100)}%`;
const signed = (v: number) => (v > 0 ? `+${fmt(v, 2)}` : fmt(v, 2));

/**
 * One card format for all steps. The width is set explicitly (w-max): the
 * container that drei creates has zero width, so without it the text collapses
 * into a one-word column. Below 1120px there is no room between the side panels,
 * and the step card on the right shows the same numbers.
 */
function SceneCard({
  step,
  title,
  status,
  gpt = false,
  children,
}: {
  step: number;
  title: string;
  status?: { text: string; color: string };
  gpt?: boolean;
  children: ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const stage = (gpt ? GPT_STAGES : STAGES)[step];
  const [x, , z] = step === 7 ? CHECKPOINT_POS : blockPos(step);

  // The card stands on top of the badge and grows upwards. Its measured size keeps
  // it inside the screen and on whole pixels, otherwise the text gets blurry.
  const place = (
    el: THREE.Object3D,
    camera: THREE.Camera,
    size: { width: number; height: number },
  ) => {
    // In the overview the blocks stand close together: lift the card a little
    // higher so that it does not touch the number of the next block.
    const distance = point.setFromMatrixPosition(el.matrixWorld).distanceTo(camera.position);
    const gap = THREE.MathUtils.clamp(distance - 2, GAP, 24);
    point.project(camera);
    const w = box.current?.offsetWidth ?? 0;
    const h = box.current?.offsetHeight ?? 0;
    const center = (0.5 + point.x / 2) * size.width - w / 2;
    const top = (0.5 - point.y / 2) * size.height - h - gap;
    // In a narrow window move aside from the panels, but stay above the same block.
    const [from, to] = freeStrip(size.width);
    const aside = Math.max(from + GAP, Math.min(center, to - GAP - w));
    const left = Math.abs(aside - center) < w / 3 ? aside : center;
    return [Math.round(left), Math.round(Math.max(GAP, top))];
  };

  return (
    <Html
      position={[x, BADGE_TOP, z + 0.35]}
      calculatePosition={place}
      style={{ pointerEvents: "none" }}
    >
      <div
        ref={box}
        data-scene-card={stage.id}
        className="hidden w-max max-w-[300px] rounded-xl border bg-[#0a1020]/95 px-3.5 py-2.5 text-[14px] leading-snug text-slate-100 shadow-xl min-[1120px]:block min-[1280px]:max-w-[400px]"
        style={{ borderColor: `${stage.color}aa` }}
      >
        <div className="mb-1.5 flex items-baseline justify-between gap-4 whitespace-nowrap">
          <span className="text-[13px] font-semibold" style={{ color: stage.accent }}>
            {title}
          </span>
          {status && (
            <span className="text-[12px]" style={{ color: status.color }}>
              {status.text}
            </span>
          )}
        </div>
        {children}
      </div>
    </Html>
  );
}

/** Small caption with a value under it. */
function Cell({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="whitespace-nowrap text-[12px] text-slate-300">{name}</div>
      <div className="font-semibold tabular-nums">{children}</div>
    </div>
  );
}

/** "Class 38%": a long class name is shortened, the number always stays. */
function Named({ name, value }: { name: string; value: string }) {
  return (
    <span className="flex min-w-0 gap-1.5">
      <span className="max-w-[150px] truncate">{name}</span>
      <span className="tabular-nums">{value}</span>
    </span>
  );
}

export function LiveOverlay({
  trace,
  after,
  activeStep,
  applied,
  gpt,
  gptTrace,
  tokenOf,
}: {
  trace: Trace | null;
  after: Trace | null;
  activeStep: number | null;
  applied: boolean;
  gpt: boolean;
  gptTrace: GPTTrace | null;
  tokenOf: (id: number) => string;
}) {
  if (gpt) {
    return gptTrace && activeStep !== null ? (
      <GptCard step={activeStep} tr={gptTrace} tokenOf={tokenOf} />
    ) : null;
  }
  if (!trace || activeStep === null) return null;
  const tr = applied && after ? after : trace;
  const answer = <Named name={tr.classes[tr.predIndex]} value={percent(tr.probs[tr.predIndex])} />;
  const limit = rowLimit(tr.classes.length);

  switch (activeStep) {
    case 0:
      return (
        <SceneCard key={0} step={0} title="Фраза на входе" status={HIDDEN}>
          <p className="line-clamp-3 break-words text-[15px]">«{tr.phrase}»</p>
        </SceneCard>
      );

    case 1: {
      const shown = fittingTokens(tr.tokens);
      return (
        <SceneCard key={1} step={1} title="Слова и их номера" status={HIDDEN}>
          <div className="flex flex-wrap items-center gap-1.5">
            {shown.map((t, i) => (
              <span key={i} className="whitespace-nowrap rounded-md bg-purple-400/20 px-2 py-0.5">
                {t.text} <span className="tabular-nums text-purple-200">#{t.id}</span>
              </span>
            ))}
            {shown.length < tr.tokens.length && (
              <span className="text-[12px] text-slate-300">и ещё {tr.tokens.length - shown.length}</span>
            )}
          </div>
        </SceneCard>
      );
    }

    case 2:
      return (
        <SceneCard key={2} step={2} title="Вектор фразы" status={HIDDEN}>
          <div className="grid grid-cols-4 gap-x-4 gap-y-0.5 tabular-nums">
            {tr.pooled.map((v, i) => (
              <span key={i} className="flex items-baseline justify-between gap-1.5 whitespace-nowrap">
                <span className="text-[12px] text-violet-300">x{i + 1}</span>
                {fmt(v, 2)}
              </span>
            ))}
          </div>
          <p className="mt-1 text-[12px] text-slate-300">
            {tr.tokens.length === 1
              ? "вектор единственного токена"
              : `среднее векторов ${tr.tokens.length} токенов`}
          </p>
        </SceneCard>
      );

    case 3: {
      const rows = tr.classes
        .map((name, i) => ({ name, p: tr.probs[i], win: i === tr.predIndex }))
        .sort((a, b) => (tr.classes.length > limit ? b.p - a.p : 0));
      return (
        <SceneCard key={3} step={3} title="Ответ сети" status={HIDDEN}>
          <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-3 gap-y-0.5">
            {rows.slice(0, limit).map((r) => (
              <Fragment key={r.name}>
                <span
                  className={`max-w-[120px] truncate ${r.win ? "font-semibold text-white" : "text-slate-300"}`}
                >
                  {r.name}
                </span>
                <span className="h-1.5 min-w-[110px] overflow-hidden rounded-full bg-white/15">
                  <span
                    className="block h-full rounded-full"
                    style={{ width: `${r.p * 100}%`, background: r.win ? "#22d3ee" : "#94a3b8" }}
                  />
                </span>
                <span className={`text-right tabular-nums ${r.win ? "font-semibold" : "text-slate-300"}`}>
                  {percent(r.p)}
                </span>
              </Fragment>
            ))}
          </div>
          {rows.length > limit && (
            <p className="mt-1 text-[12px] text-slate-300">и ещё классов: {rows.length - limit}</p>
          )}
        </SceneCard>
      );
    }

    case 4: {
      const p = tr.probs[tr.trueIndex] ?? 0;
      return (
        <SceneCard key={4} step={4} title="Сравнение" status={OPEN}>
          <div className="grid grid-cols-2 gap-4">
            <Cell name="сеть ответила">
              <span className="text-cyan-200">{answer}</span>
            </Cell>
            <Cell name="верный ответ">
              <span className="text-emerald-300">
                <Named name={tr.label} value={percent(p)} />
              </span>
            </Cell>
          </div>
          <p className="mt-1.5 whitespace-nowrap text-[15px] tabular-nums text-orange-100">
            L = −ln({fmt(p)}) = <b>{fmt(tr.loss)}</b>
          </p>
        </SceneCard>
      );
    }

    case 5: {
      const errors = tr.classes
        .map((name, i) => ({ name, d: tr.dz2[i] }))
        .sort((a, b) => (tr.classes.length > limit ? Math.abs(b.d) - Math.abs(a.d) : 0))
        .slice(0, limit);
      return (
        <SceneCard key={5} step={5} title="Размер градиентов">
          <div className="flex justify-between gap-4">
            <Cell name="выходной слой">{fmt(tr.gradW2)}</Cell>
            <Cell name="скрытый слой">{fmt(tr.gradW1)}</Cell>
            <Cell name="векторы слов">{fmt(tr.gradE)}</Cell>
          </div>
          <div className="mt-1.5 text-[12px] text-slate-300">ошибка по классам, p − y</div>
          <div className="flex flex-wrap gap-x-4 tabular-nums">
            {errors.map((e) => (
              <span key={e.name} className="flex gap-1.5">
                <span className="max-w-[110px] truncate">{e.name}</span>
                <b className="text-rose-200">{signed(e.d)}</b>
              </span>
            ))}
          </div>
        </SceneCard>
      );
    }

    case 6:
      return (
        <SceneCard
          key={6}
          step={6}
          title="Шаг обучения"
          status={
            applied
              ? { text: "✓ веса обновлены", color: "#6ee7b7" }
              : { text: "веса не менялись", color: "#cbd5e1" }
          }
        >
          <p className="whitespace-nowrap text-[15px] tabular-nums">W ← W − {fmt(tr.lr, 2)} · ∇W</p>
          <p className="mt-0.5 whitespace-nowrap text-[12px] text-slate-300">
            новый вес = старый − {fmt(tr.lr, 2)} × градиент
          </p>
        </SceneCard>
      );

    case 7:
      return (
        <SceneCard
          key={7}
          step={7}
          title="Ответ готовой сети"
          status={
            tr.correct
              ? { text: "✓ верно", color: "#6ee7b7" }
              : { text: "✗ неверно", color: "#fda4af" }
          }
        >
          <div className="text-[15px] font-semibold">{answer}</div>
          {!tr.correct && (
            <p className="mt-0.5 text-[12px] text-slate-300">верный ответ: {tr.label}</p>
          )}
        </SceneCard>
      );

    default:
      return null;
  }
}

/* ------------------------------------------------------- GPT cards ------ */
/** Same card format as the classifier, but with numbers from the real Transformer. */
function GptCard({ step, tr, tokenOf }: { step: number; tr: GPTTrace; tokenOf: (id: number) => string }) {
  const last = tr.probs.length - 1;
  const probs = tr.probs[last];
  const top = probs
    .map((p, id) => ({ id, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 3);
  const show = (t: string) => t.replace(/Ġ/g, "␣");

  switch (step) {
    case 0:
      return (
        <SceneCard step={0} gpt title="Текст на входе" status={HIDDEN}>
          <p className="line-clamp-3 break-words text-[15px]">«{tr.tokens.join("").replace(/Ġ/g, " ")}»</p>
        </SceneCard>
      );
    case 1:
      return (
        <SceneCard step={1} gpt title="BPE-токены" status={HIDDEN}>
          <div className="flex flex-wrap items-center gap-1.5">
            {tr.tokens.slice(0, 8).map((t, i) => (
              <span key={i} className="whitespace-nowrap rounded-md bg-purple-400/20 px-2 py-0.5">
                {show(t)} <span className="tabular-nums text-purple-200">#{tr.ids[i]}</span>
              </span>
            ))}
            {tr.tokens.length > 8 && <span className="text-[12px] text-slate-300">и ещё {tr.tokens.length - 8}</span>}
          </div>
        </SceneCard>
      );
    case 2: {
      const row = tr.x0[last];
      return (
        <SceneCard step={2} gpt title="Вектор последнего токена" status={HIDDEN}>
          <div className="grid grid-cols-4 gap-x-4 gap-y-0.5 tabular-nums">
            {row.slice(0, 8).map((v, i) => (
              <span key={i} className="flex items-baseline justify-between gap-1.5 whitespace-nowrap">
                <span className="text-[12px] text-violet-300">x{i + 1}</span>
                {fmt(v, 2)}
              </span>
            ))}
          </div>
          <p className="mt-1 text-[12px] text-slate-300">эмбеддинг + позиция, {row.length} чисел</p>
        </SceneCard>
      );
    }
    case 3: {
      const attn = tr.layers[tr.layers.length - 1].attn[0][last];
      let best = 0;
      for (let j = 1; j < attn.length; j++) if (attn[j] > attn[best]) best = j;
      return (
        <SceneCard step={3} gpt title="Внимание последнего токена" status={HIDDEN}>
          <p className="whitespace-nowrap text-[14px]">
            смотрит на <b className="text-white">{show(tr.tokens[best])}</b>
          </p>
          <p className="mt-0.5 whitespace-nowrap text-[12px] tabular-nums text-slate-300">
            вес {fmt(attn[best], 2)} из 100%
          </p>
        </SceneCard>
      );
    }
    case 4:
      return (
        <SceneCard step={4} gpt title="Логиты (сырые оценки)" status={HIDDEN}>
          <div className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-0.5">
            {top.map((c) => (
              <Fragment key={c.id}>
                <span className="max-w-[220px] truncate font-mono text-slate-200">{show(tokenOf(c.id))}</span>
                <span className="text-right tabular-nums">{fmt(tr.logits[last][c.id], 2)}</span>
              </Fragment>
            ))}
          </div>
        </SceneCard>
      );
    case 5: {
      const target = tr.targets[last];
      const p = target === undefined ? NaN : tr.probs[last][target] ?? 0;
      const lastLoss = -Math.log(Math.max(1e-12, p));
      return (
        <SceneCard step={5} gpt title="Сравнение" status={OPEN}>
          <p className="whitespace-nowrap text-[13px] tabular-nums text-orange-100">
            Последняя позиция: −ln({fmt(p)}) = {fmt(lastLoss)}
          </p>
          <p className="mt-0.5 whitespace-nowrap text-[12px] tabular-nums text-orange-100">
            Средний loss по фразе: <b>{fmt(tr.loss)}</b>
          </p>
        </SceneCard>
      );
    }
    case 6:
      return (
        <SceneCard step={6} gpt title="Градиенты">
          <p className="whitespace-nowrap text-[12px] text-slate-300">считаются для всех блоков сети</p>
        </SceneCard>
      );
    case 7:
      return (
        <SceneCard step={7} gpt title="Шаг Adam">
          <p className="whitespace-nowrap text-[12px] text-slate-300">обновление с учётом истории градиентов Adam</p>
        </SceneCard>
      );
    default:
      return null;
  }
}
