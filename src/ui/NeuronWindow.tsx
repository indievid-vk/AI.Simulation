import { useEffect, useRef, useState } from "react";
import type { TinyNet } from "../sim/engine";
import { affine, argmax, relu, softmax, type Mat, type Vec } from "../sim/math";
import { Rich } from "./Terms";

const POS = "#38bdf8";
const NEG = "#fb7185";
const BIAS = "#fbbf24";

type Pick = { layer: 1 | 2; i: number };
type Weights = { W1: Mat; b1: Vec; W2: Mat; b2: Vec };
/** Temporary values the user tries with the sliders; the network is not changed. */
type Trial = { w: Vec; b: number };

/** Two decimals, explicit minus, never "−0.00". */
function n2(v: number, sign = false) {
  const s = Math.abs(v).toFixed(2);
  if (Number(s) === 0) return "0.00";
  return v < 0 ? `−${s}` : sign ? `+${s}` : s;
}

const copy = (net: TinyNet): Weights => ({
  W1: net.W1.map((r) => r.slice()),
  b1: net.b1.slice(),
  W2: net.W2.map((r) => r.slice()),
  b2: net.b2.slice(),
});

function run(w: Weights, x: Vec) {
  const z1 = affine(w.W1, x, w.b1);
  const a1 = relu(z1);
  const z2 = affine(w.W2, a1, w.b2);
  return { z1, a1, z2, p: softmax(z2) };
}

/* ------------------------------------------------------------- geometry -- */
const W = 640;
const H = 520;
const COL = { x: 62, h: 285, o: 490 };
const rowY = (i: number, n: number, gap: number) => H / 2 + 12 + (i - (n - 1) / 2) * gap;

export function NeuronWindow({
  net,
  x,
  phrase,
  onClose,
  onTrain,
}: {
  net: TinyNet;
  x: Vec;
  phrase: string;
  onClose: () => void;
  onTrain: () => void;
}) {
  const real = copy(net);
  const base = run(real, x);
  const classes = net.classes;

  const [pick, setPick] = useState<Pick>(() => ({ layer: 1, i: argmax(base.a1) }));
  const [trial, setTrial] = useState<Trial | null>(null);
  const [before, setBefore] = useState<Weights | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);

  /* weights that are shown: real ones, or real ones with the trial neuron */
  const shown = copy(net);
  if (trial) {
    (pick.layer === 1 ? shown.W1 : shown.W2)[pick.i] = trial.w;
    (pick.layer === 1 ? shown.b1 : shown.b2)[pick.i] = trial.b;
  }
  const out = run(shown, x);

  const isHidden = pick.layer === 1;
  const inputs = isHidden ? x : out.a1;
  const w = (isHidden ? shown.W1 : shown.W2)[pick.i];
  const b = (isHidden ? shown.b1 : shown.b2)[pick.i];
  const z = (isHidden ? out.z1 : out.z2)[pick.i];
  const sum = z - b;
  const w0 = before && !trial ? (isHidden ? before.W1 : before.W2)[pick.i] : null;
  const b0 = before && !trial ? (isHidden ? before.b1 : before.b2)[pick.i] : null;

  const name = (p: Pick) => (p.layer === 1 ? `h${p.i + 1}` : classes[p.i]);
  const inName = (i: number) => (isHidden ? `x${i + 1}` : `h${i + 1}`);

  const choose = (p: Pick) => {
    setPick(p);
    setTrial(null);
    setHover(null);
  };
  const order: Pick[] = [
    ...real.b1.map((_, i) => ({ layer: 1 as const, i })),
    ...real.b2.map((_, i) => ({ layer: 2 as const, i })),
  ];
  const at = order.findIndex((p) => p.layer === pick.layer && p.i === pick.i);
  const go = (d: number) => choose(order[(at + d + order.length) % order.length]);

  const tweak = (fn: (t: Trial) => void) => {
    const t: Trial = { w: w.slice(), b };
    fn(t);
    setTrial(t);
  };

  const train = () => {
    setTrial(null);
    setBefore(copy(net));
    onTrain();
  };

  const realRow = isHidden ? real.W1[pick.i] : real.W2[pick.i];
  const realB = isHidden ? real.b1[pick.i] : real.b2[pick.i];
  const range = Math.max(2, Math.ceil(Math.max(Math.abs(realB), ...realRow.map(Math.abs)) + 0.5));
  const total = real.W1.length * (x.length + 1) + real.W2.length * (real.W1.length + 1);

  /* positions on the map */
  const xy = (layer: 0 | 1 | 2, i: number): [number, number] =>
    layer === 0
      ? [COL.x, rowY(i, x.length, 52)]
      : layer === 1
        ? [COL.h, rowY(i, real.W1.length, 38)]
        : [COL.o, rowY(i, classes.length, Math.min(110, 400 / classes.length))];

  const maxW = Math.max(...real.W1.flat().map(Math.abs), ...real.W2.flat().map(Math.abs));
  const maxA = Math.max(1e-6, ...out.a1);

  const wire = (layer: 1 | 2, i: number, j: number, value: number) => {
    const mine = pick.layer === layer && pick.i === i;
    const [x1, y1] = xy(layer === 1 ? 0 : 1, j);
    const [x2, y2] = xy(layer, i);
    const strong = mine && hover === j;
    return (
      <line
        key={`${layer}-${i}-${j}`}
        x1={x1}
        y1={y1}
        x2={x2}
        y2={y2}
        stroke={mine ? (value >= 0 ? POS : NEG) : "#64748b"}
        strokeWidth={mine ? 1.2 + (Math.abs(value) / maxW) * 5 + (strong ? 2 : 0) : 0.7}
        strokeOpacity={mine ? (hover === null || strong ? 0.95 : 0.35) : 0.16}
      />
    );
  };
  const wires = (mine: boolean) =>
    ([1, 2] as const).flatMap((layer) =>
      (layer === 1 ? shown.W1 : shown.W2).flatMap((row, i) =>
        (pick.layer === layer && pick.i === i) === mine ? row.map((v, j) => wire(layer, i, j, v)) : [],
      ),
    );

  const node = (layer: 1 | 2, i: number) => {
    const [cx, cy] = xy(layer, i);
    const on = pick.layer === layer && pick.i === i;
    const level = layer === 1 ? out.a1[i] / maxA : out.p[i];
    const bias = (layer === 1 ? shown.b1 : shown.b2)[i];
    const r = layer === 1 ? 15 : 24;
    const label = name({ layer, i });
    return (
      <g
        key={`${layer}-${i}`}
        role="button"
        tabIndex={0}
        aria-label={`Нейрон ${label}`}
        aria-pressed={on}
        className="cursor-pointer outline-none"
        onClick={() => choose({ layer, i })}
        onKeyDown={(e) => e.key === "Enter" && choose({ layer, i })}
      >
        {on && <circle cx={cx} cy={cy} r={r + 6} fill="none" stroke="#fff" strokeWidth={2.5} />}
        <circle cx={cx} cy={cy} r={r} fill="#0b1a2c" stroke="#22d3ee" strokeWidth={1.5} />
        <circle cx={cx} cy={cy} r={r} fill="#0891b2" fillOpacity={Math.max(0, level) * 0.95} />
        <text x={cx} y={cy + 4} textAnchor="middle" fontSize={layer === 1 ? 12 : 13} fontWeight={700} fill="#fff">
          {layer === 1 ? label : `${Math.round(out.p[i] * 100)}%`}
        </text>
        {layer === 2 && (
          <text x={cx + 34} y={cy - 3} fontSize={14} fontWeight={700} fill="#e2e8f0">
            {label.length > 12 ? `${label.slice(0, 11)}…` : label}
          </text>
        )}
        <g transform={`translate(${cx + (layer === 1 ? 20 : 34)} ${cy + (layer === 1 ? -9 : 4)})`}>
          <rect width={layer === 1 ? 50 : 58} height={18} rx={4} fill="#1f1a08" stroke={BIAS} strokeWidth={on ? 2 : 0.8} />
          <text x={layer === 1 ? 25 : 29} y={13} textAnchor="middle" fontSize={11} fontWeight={600} fill={BIAS}>
            {`b ${n2(bias)}`}
          </text>
        </g>
      </g>
    );
  };

  const btn =
    "rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-[12px] font-semibold text-slate-200 transition hover:bg-white/10";

  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-2 md:p-5"
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        ref={box}
        tabIndex={-1}
        role="dialog"
        aria-label="Устройство нейрона"
        onKeyDown={(e) => {
          if (e.key === "Escape") onClose();
          e.stopPropagation();
        }}
        className="flex max-h-full w-full max-w-[1200px] flex-col overflow-hidden rounded-2xl border border-cyan-400/30 bg-[#0a1020] shadow-2xl outline-none"
      >
        <div className="flex flex-wrap items-center gap-2 border-b border-white/10 px-4 py-3">
          <div className="mr-auto min-w-0">
            <h2 className="text-[15px] font-bold text-white">Шаг 4. Устройство нейрона</h2>
            <p className="text-[12px] text-slate-400">
              Числа настоящие, для фразы «{phrase}»
            </p>
          </div>
          <button className={btn} onClick={train}>Обучить 1 эпоху</button>
          <button className={btn} onClick={onClose} aria-label="Закрыть">✕</button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto lg:flex lg:overflow-hidden">
          {/* ---------------------------------------------- network map ---- */}
          <section className="min-w-0 p-3 lg:flex-1 lg:overflow-y-auto">
            <p className="px-1 text-[13px] leading-relaxed text-slate-300">
              <b className="text-white">Нейрон — это кружок.</b> Он умножает каждый вход на свой{" "}
              <b style={{ color: POS }}>вес</b>, складывает и прибавляет свой{" "}
              <b style={{ color: BIAS }}>сдвиг</b>. Нажмите на любой кружок, чтобы увидеть расчёт.
            </p>
            <div className="overflow-x-auto">
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[540px] select-none lg:max-h-[58vh]">
                {(
                  [
                    [COL.x, "Входы", "числа, не нейроны"],
                    [COL.h, "Скрытый слой", `${real.W1.length} нейронов`],
                    [COL.o + 20, "Выходной слой", "нейрон на каждый класс"],
                  ] as const
                ).map(([cx, t, s]) => (
                  <g key={t} textAnchor="middle">
                    <text x={cx} y={16} fontSize={13} fontWeight={700} fill="#e2e8f0">{t}</text>
                    <text x={cx} y={32} fontSize={11} fill="#94a3b8">{s}</text>
                  </g>
                ))}
                {wires(false)}
                {wires(true)}
                {x.map((v, i) => {
                  const [cx, cy] = xy(0, i);
                  return (
                    <g key={i}>
                      <rect x={cx - 38} y={cy - 13} width={76} height={26} rx={4} fill="#131c30" stroke="#64748b" />
                      <text x={cx} y={cy + 4} textAnchor="middle" fontSize={12} fill="#cbd5e1">
                        {`x${i + 1}  ${n2(v)}`}
                      </text>
                    </g>
                  );
                })}
                {real.b1.map((_, i) => node(1, i))}
                {real.b2.map((_, i) => node(2, i))}
                {/* weight values sit on the wires of the chosen neuron */}
                {w.map((v, j) => {
                  const [x1, y1] = xy(isHidden ? 0 : 1, j);
                  const [x2, y2] = xy(pick.layer, pick.i);
                  const t = isHidden ? 0.33 : 0.5;
                  const px = x1 + (x2 - x1) * t;
                  const py = y1 + (y2 - y1) * t;
                  return (
                    <g key={j} pointerEvents="none">
                      <rect x={px - 20} y={py - 8} width={40} height={16} rx={3} fill="#0a1020" fillOpacity={0.92} />
                      <text x={px} y={py + 4} textAnchor="middle" fontSize={11.5} fontWeight={700} fill={v >= 0 ? POS : NEG}>
                        {n2(v, true)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
            <p className="px-1 pb-2 text-[12px] text-slate-400 sm:hidden">Схему можно листать вправо, там выходной слой.</p>
            <ul className="flex flex-wrap gap-x-4 gap-y-1.5 px-1 text-[12px] text-slate-300">
              <li className="flex items-center gap-1.5">
                <span className="h-3.5 w-5 rounded-sm border border-slate-500 bg-[#131c30]" /> вход
              </li>
              <li className="flex items-center gap-1.5">
                <span className="h-3.5 w-3.5 rounded-full border border-cyan-400 bg-cyan-700" /> нейрон, ярче = сильнее сигнал
              </li>
              <li className="flex items-center gap-1.5">
                <span className="h-1 w-5" style={{ background: POS }} /> вес больше нуля
              </li>
              <li className="flex items-center gap-1.5">
                <span className="h-1 w-5" style={{ background: NEG }} /> вес меньше нуля
              </li>
              <li className="flex items-center gap-1.5">
                <span className="rounded-sm border px-1 text-[10px]" style={{ borderColor: BIAS, color: BIAS }}>b</span> сдвиг
              </li>
            </ul>
            <p className="px-1 pt-2 text-[12px] leading-relaxed text-slate-400">
              Вес принадлежит тому нейрону, в который входит линия. Весов и сдвигов в этих двух слоях {total}, их и
              настраивает обучение.
            </p>
          </section>

          {/* ---------------------------------------------- one neuron ----- */}
          <section className="border-t border-white/10 p-4 lg:w-[440px] lg:shrink-0 lg:overflow-y-auto lg:border-l lg:border-t-0">
            <div className="flex items-center gap-2">
              <div className="mr-auto min-w-0">
                <h3 className="truncate text-[16px] font-bold text-white">Нейрон {isHidden ? name(pick) : `«${name(pick)}»`}</h3>
                <p className="text-[12px] text-slate-400">
                  {w.length} весов + 1 сдвиг = {w.length + 1} настраиваемых чисел
                </p>
              </div>
              <button className={btn} onClick={() => go(-1)} aria-label="Предыдущий нейрон">←</button>
              <button className={btn} onClick={() => go(1)} aria-label="Следующий нейрон">→</button>
            </div>

            <table className="mt-3 w-full border-collapse text-[13px] tabular-nums">
              <thead>
                <tr className="text-left text-[12px] text-slate-400">
                  <th className="pb-1 font-medium">Вход</th>
                  <th className="pb-1 font-medium" colSpan={2}>× вес (можно двигать)</th>
                  <th className="pb-1 text-right font-medium">= вклад</th>
                </tr>
              </thead>
              <tbody>
                {w.map((v, j) => (
                  <tr
                    key={j}
                    onMouseEnter={() => setHover(j)}
                    onMouseLeave={() => setHover(null)}
                    className={hover === j ? "bg-white/10" : ""}
                  >
                    <td className="whitespace-nowrap py-[3px] pr-2 text-slate-300">
                      <span className="inline-block w-7 text-slate-500">{inName(j)}</span>
                      {n2(inputs[j])}
                    </td>
                    <td className="w-full py-[3px]">
                      <input
                        type="range"
                        aria-label={`Вес для входа ${inName(j)}`}
                        min={-range}
                        max={range}
                        step={0.01}
                        value={v}
                        onChange={(e) => tweak((t) => (t.w[j] = Number(e.target.value)))}
                        className="block w-full min-w-0"
                      />
                    </td>
                    <td className="whitespace-nowrap py-[3px] pl-2 text-right font-semibold" style={{ color: v >= 0 ? POS : NEG }}>
                      {n2(v, true)}
                      {w0 && <Was v={w0[j]} />}
                    </td>
                    <td className="whitespace-nowrap py-[3px] pl-3 text-right text-slate-200">{n2(v * inputs[j], true)}</td>
                  </tr>
                ))}
                <tr className="border-t border-white/15 text-slate-200">
                  <td colSpan={3} className="py-1.5">Сумма вкладов</td>
                  <td className="py-1.5 text-right font-semibold">{n2(sum, true)}</td>
                </tr>
                <tr style={{ background: `${BIAS}1a` }}>
                  <td className="whitespace-nowrap py-1.5 pl-1.5 pr-2 font-semibold" style={{ color: BIAS }}>+ сдвиг</td>
                  <td className="w-full py-1.5">
                    <input
                      type="range"
                      aria-label="Сдвиг"
                      min={-range}
                      max={range}
                      step={0.01}
                      value={b}
                      onChange={(e) => tweak((t) => (t.b = Number(e.target.value)))}
                      className="range-bias block w-full min-w-0"
                    />
                  </td>
                  <td className="whitespace-nowrap py-1.5 pl-2 text-right">{b0 !== null && <Was v={b0} />}</td>
                  <td className="whitespace-nowrap py-1.5 pl-3 pr-1.5 text-right font-bold" style={{ color: BIAS }}>{n2(b, true)}</td>
                </tr>
                <tr className="border-t border-white/15 text-white">
                  <td colSpan={3} className="py-1.5 font-semibold">Итог z</td>
                  <td className="py-1.5 text-right font-bold">{n2(z, true)}</td>
                </tr>
              </tbody>
            </table>

            <div className="mt-1 rounded-xl bg-cyan-400/10 px-3 py-2.5 text-[13px] leading-relaxed text-slate-200">
              {isHidden ? (
                <>
                  <Rich text="ReLU:" />{" "}
                  {z > 0 ? (
                    <>z больше нуля, нейрон пропускает его дальше. <b className="text-white">Выход {n2(z)}</b></>
                  ) : (
                    <>z не больше нуля, нейрон молчит. <b className="text-white">Выход 0</b></>
                  )}
                </>
              ) : (
                <>
                  <Rich text="Softmax" /> сравнивает z всех классов и переводит в проценты.{" "}
                  <b className="text-white">«{name(pick)}»: {Math.round(out.p[pick.i] * 100)}%</b>
                </>
              )}
            </div>

            <p className="mt-2 text-[13px] leading-relaxed text-slate-300">
              <b style={{ color: BIAS }}>Зачем сдвиг.</b> {biasText(isHidden, sum, b, z)}
            </p>

            <div className="mt-3 border-t border-white/10 pt-3">
              <div className="flex min-h-[32px] items-center justify-between gap-2 text-[12px]">
                <span className={trial ? "text-amber-200" : "text-slate-400"}>
                  {trial ? "Проба: веса самой сети не изменены" : "Ответ всей сети"}
                </span>
                {trial && <button className={btn} onClick={() => setTrial(null)}>Вернуть как было</button>}
              </div>
              {classes.map((c, i) => (
                <div key={c} className="mt-1 flex items-center gap-2 text-[13px]">
                  <span className="w-24 truncate text-slate-300">{c}</span>
                  <span className="h-2 flex-1 overflow-hidden rounded-full bg-white/10">
                    <span className="block h-full rounded-full bg-cyan-400" style={{ width: `${out.p[i] * 100}%` }} />
                  </span>
                  <span className="w-24 whitespace-nowrap text-right tabular-nums text-slate-200">
                    {trial && <span className="text-slate-500">{Math.round(base.p[i] * 100)}% → </span>}
                    {Math.round(out.p[i] * 100)}%
                  </span>
                </div>
              ))}
              <p className="mt-2 text-[12px] text-slate-500">Числа округлены до сотых, поэтому сумма может отличаться на 0.01.</p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

/** Value before the last training epoch. */
function Was({ v }: { v: number }) {
  return <span className="block text-[11px] font-normal leading-tight text-slate-500">было {n2(v, true)}</span>;
}

function biasText(hidden: boolean, sum: number, b: number, z: number) {
  if (Math.abs(b) < 0.005) {
    return "Это добавка, которая не зависит от входов. Сейчас она равна нулю: до обучения все сдвиги нулевые. Подвиньте жёлтый ползунок или обучите сеть.";
  }
  if (!hidden) {
    return `Это добавка, которая не зависит от входов. Она ${b > 0 ? "поднимает" : "опускает"} оценку этого класса для любой фразы.`;
  }
  if (sum <= 0 && z > 0) return `Без него итог был бы ${n2(sum)} и нейрон молчал бы. Сдвиг его включил.`;
  if (sum > 0 && z <= 0) return `Без него итог был бы ${n2(sum)} и нейрон сработал бы. Сдвиг его выключил.`;
  return `Это добавка, которая не зависит от входов. Она делает нейрон ${b > 0 ? "более" : "менее"} чувствительным: без неё итог был бы ${n2(sum)}.`;
}
