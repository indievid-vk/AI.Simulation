import { useEffect, useRef, useState } from "react";
import type { SpacePoint } from "../sim/engine";
import { fmt } from "../sim/math";

const PALETTE = ["#f472b6", "#38bdf8", "#fbbf24", "#34d399", "#a78bfa", "#fb7185", "#22d3ee"];
const W = 640;
const H = 460;

type P3 = [number, number, number];

/** Smoothly moves points to their new coordinates and spins the view. */
function useAnimated(points: SpacePoint[], spin: boolean, setYaw: (f: (y: number) => number) => void) {
  const pos = useRef(new Map<string, P3>());
  const target = useRef(points);
  target.current = points;
  const spinRef = useRef(spin);
  spinRef.current = spin;
  const [, tick] = useState(0);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      let moving = false;
      for (const p of target.current) {
        const goal: P3 = [p.x, p.y, p.z];
        const cur = pos.current.get(p.id) ?? goal;
        const next = cur.map((v, i) => v + (goal[i] - v) * 0.08) as P3;
        if (Math.abs(goal[0] - cur[0]) + Math.abs(goal[1] - cur[1]) + Math.abs(goal[2] - cur[2]) > 0.002) moving = true;
        pos.current.set(p.id, next);
      }
      if (spinRef.current) setYaw((y) => y + 0.003);
      else if (moving) tick((n) => n + 1);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [setYaw]);

  return (p: SpacePoint): P3 => pos.current.get(p.id) ?? [p.x, p.y, p.z];
}

export function SpaceWindow({
  points,
  classes,
  onClose,
  onTrain,
  embedded = false,
}: {
  points: SpacePoint[];
  classes: string[];
  onClose: () => void;
  onTrain: () => void;
  embedded?: boolean;
}) {
  const [view, setView] = useState<"space" | "dims">("space");
  const [yaw, setYaw] = useState(0.6);
  const [pitch, setPitch] = useState(0.35);
  const [spin, setSpin] = useState(true);
  const [picked, setPicked] = useState<string | null>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const at = useAnimated(points, spin && view === "space", setYaw);

  const color = (label: string) => PALETTE[Math.max(0, classes.indexOf(label)) % PALETTE.length];
  /** the current phrase is white: its label stays hidden until step 5 */
  const tint = (p: SpacePoint) => (p.highlight ? "#ffffff" : color(p.label));
  const sel = points.find((p) => p.id === picked) ?? points.find((p) => p.highlight) ?? points[0];
  const num = (p: SpacePoint) => (p.extra ? "★" : String(points.indexOf(p) + 1));

  const project = ([x, y, z]: P3) => {
    const x1 = x * Math.cos(yaw) - z * Math.sin(yaw);
    const z1 = x * Math.sin(yaw) + z * Math.cos(yaw);
    const y2 = y * Math.cos(pitch) - z1 * Math.sin(pitch);
    const z2 = y * Math.sin(pitch) + z1 * Math.cos(pitch);
    const k = 3.6 / (3.6 + z2);
    return { sx: W / 2 + x1 * 155 * k, sy: H / 2 - y2 * 155 * k, k, depth: z2 };
  };

  const dist = (a: SpacePoint, b: SpacePoint) => Math.hypot(...a.vec.map((v, i) => v - b.vec[i]));
  const neighbours = sel
    ? points.filter((p) => p !== sel).map((p) => ({ p, d: dist(sel, p) })).sort((a, b) => a.d - b.d).slice(0, 3)
    : [];

  const corners: P3[] = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) corners.push([x, y, z]);
  const edges = corners.flatMap((a, i) =>
    corners.slice(i + 1).filter((b) => a.filter((v, k) => v !== b[k]).length === 1).map((b) => [a, b] as const),
  );
  const axes: [P3, P3, string][] = [
    [[-1.15, 0, 0], [1.15, 0, 0], "PC1"],
    [[0, -1.15, 0], [0, 1.15, 0], "PC2"],
    [[0, 0, -1.15], [0, 0, 1.15], "PC3"],
  ];

  const dimMax = Math.max(1e-6, ...points.flatMap((p) => p.vec.map(Math.abs)));
  const dimX = (i: number) => 40 + (i * (W - 70)) / 7;
  const dimY = (v: number) => H / 2 - (v / dimMax) * (H / 2 - 36);

  const btn = (on: boolean) =>
    `rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${on ? "border-violet-400 bg-violet-500/25 text-violet-100" : "border-white/10 bg-white/5 text-slate-300 hover:bg-white/10"}`;

  return (
    <div
      className={embedded
        ? "pointer-events-auto flex min-h-0 w-full flex-col"
        : "fixed inset-0 z-40 flex items-center justify-center bg-black/55 p-2 md:p-6"}
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => {
        if (!embedded && e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role={embedded ? "region" : "dialog"}
        aria-label="Пространство векторов"
        className={embedded
          ? "flex min-h-0 max-h-[42rem] w-full flex-col overflow-hidden rounded-2xl border border-violet-400/30 bg-[#0a1020]/97 shadow-2xl lg:max-h-full"
          : "flex max-h-full w-full max-w-[1040px] flex-col overflow-hidden rounded-2xl border border-violet-400/30 bg-[#0a1020]/97 shadow-2xl"}
      >
        <div className="flex flex-wrap items-center gap-2 border-b border-white/10 px-3 py-2.5">
          <div className="mr-auto">
            <div className="text-[13px] font-bold uppercase tracking-wide text-white">Шаг 3 · Пространство векторов</div>
            <div className="text-[10px] text-slate-400">каждая точка — фраза, превращённая в вектор из 8 чисел</div>
          </div>
          <button className={btn(view === "space")} onClick={() => setView("space")}>3D-пространство</button>
          <button className={btn(view === "dims")} onClick={() => setView("dims")}>Все 8 измерений</button>
          <button className={btn(false)} onClick={onTrain}>+10 эпох обучения</button>
          <button className={btn(false)} onClick={onClose} aria-label="Закрыть">✕</button>
        </div>

        <div className={embedded
          ? "flex min-h-0 flex-1 flex-col overflow-y-auto"
          : "flex min-h-0 flex-1 flex-col overflow-y-auto md:flex-row"}>
          <div className="min-w-0 flex-1 p-2">
            {view === "space" ? (
              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full touch-none select-none cursor-grab active:cursor-grabbing"
                onPointerDown={(e) => {
                  drag.current = { x: e.clientX, y: e.clientY };
                  setSpin(false);
                }}
                onPointerMove={(e) => {
                  if (!drag.current || e.buttons === 0) return;
                  const dx = e.clientX - drag.current.x;
                  const dy = e.clientY - drag.current.y;
                  drag.current = { x: e.clientX, y: e.clientY };
                  setYaw((v) => v + dx * 0.008);
                  setPitch((v) => Math.max(-1.4, Math.min(1.4, v + dy * 0.008)));
                }}
                onPointerUp={() => (drag.current = null)}
              >
                {edges.map(([a, b], i) => {
                  const p = project(a);
                  const q = project(b);
                  return <line key={i} x1={p.sx} y1={p.sy} x2={q.sx} y2={q.sy} stroke="#2b4a7a" strokeOpacity={0.6} />;
                })}
                {axes.map(([a, b, name]) => {
                  const p = project(a);
                  const q = project(b);
                  return (
                    <g key={name}>
                      <line x1={p.sx} y1={p.sy} x2={q.sx} y2={q.sy} stroke="#6b93c9" strokeDasharray="4 4" />
                      <text x={q.sx + 4} y={q.sy - 4} fill="#93b4e0" fontSize={11}>{name}</text>
                    </g>
                  );
                })}
                {sel && neighbours.map(({ p }) => {
                  const a = project(at(sel));
                  const b = project(at(p));
                  return <line key={p.id} x1={a.sx} y1={a.sy} x2={b.sx} y2={b.sy} stroke="#fff" strokeOpacity={0.4} />;
                })}
                {points
                  .map((p) => ({ p, q: project(at(p)) }))
                  .sort((a, b) => b.q.depth - a.q.depth)
                  .map(({ p, q }) => (
                    <g key={p.id} className="cursor-pointer" onClick={() => setPicked(p.id)}>
                      {(p === sel || p.highlight) && (
                        <circle cx={q.sx} cy={q.sy} r={16 * q.k} fill="none" stroke={tint(p)} strokeWidth={2} />
                      )}
                      <circle cx={q.sx} cy={q.sy} r={10 * q.k} fill={tint(p)} />
                      <text x={q.sx} y={q.sy + 3.5} textAnchor="middle" fontSize={10 * q.k} fontWeight={700} fill="#0a1020">{num(p)}</text>
                      {p.highlight && (
                        <text x={q.sx} y={q.sy - 21} textAnchor="middle" fontSize={13} fontWeight={700} fill="#fff">ваша фраза</text>
                      )}
                      <title>{`«${p.text}»`}</title>
                    </g>
                  ))}
              </svg>
            ) : (
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
                <line x1={30} x2={W - 20} y1={H / 2} y2={H / 2} stroke="#475569" strokeDasharray="3 4" />
                {Array.from({ length: 8 }).map((_, i) => (
                  <g key={i}>
                    <line x1={dimX(i)} x2={dimX(i)} y1={28} y2={H - 28} stroke="#2b4a7a" />
                    <text x={dimX(i)} y={H - 10} textAnchor="middle" fontSize={12} fill="#93b4e0">d{i + 1}</text>
                  </g>
                ))}
                <text x={4} y={34} fontSize={10} fill="#64748b">+{dimMax.toFixed(1)}</text>
                <text x={4} y={H - 32} fontSize={10} fill="#64748b">−{dimMax.toFixed(1)}</text>
                {points.map((p) => (
                  <polyline
                    key={p.id}
                    className="cursor-pointer"
                    onClick={() => setPicked(p.id)}
                    points={p.vec.map((v, i) => `${dimX(i)},${dimY(v)}`).join(" ")}
                    fill="none"
                    stroke={p === sel ? "#fff" : tint(p)}
                    strokeWidth={p === sel ? 3.5 : 1.5}
                    strokeOpacity={p === sel ? 1 : 0.55}
                  >
                    <title>{`«${p.text}»`}</title>
                  </polyline>
                ))}
              </svg>
            )}
            <div className="flex flex-wrap items-center gap-2 px-1 text-[10px] text-slate-400">
              {classes.map((c) => (
                <span key={c} className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full" style={{ background: color(c) }} />
                  {c}
                </span>
              ))}
              {view === "space" && (
                <button className={`ml-auto ${btn(spin)}`} onClick={() => setSpin((s) => !s)}>
                  {spin ? "❚❚ вращение" : "▶ вращение"}
                </button>
              )}
            </div>
            <p className="px-1 pt-1.5 text-[11px] leading-snug text-slate-500">
              {view === "space"
                ? "Тяните мышью, чтобы повернуть, нажмите на точку, чтобы увидеть её координаты. Восемь измерений нарисовать нельзя, поэтому это проекция на три главные оси (PCA): расстояния здесь приближённые."
                : "Здесь ничего не отброшено: каждая линия — один вектор, каждая вертикаль — одно из 8 измерений. Похожие векторы идут похожими ломаными."}
              {" "}До обучения классы перемешаны; обучение постепенно разводит их по разным областям.
            </p>
          </div>

          <aside className={embedded
            ? "shrink-0 border-t border-white/10 p-3"
            : "shrink-0 border-t border-white/10 p-3 md:w-[300px] md:overflow-y-auto md:border-l md:border-t-0"}>
            {sel && (
              <div className="rounded-xl border border-white/10 bg-white/5 p-2.5">
                <div className="break-words text-[12px] text-white">«{sel.text}»</div>
                <div className="text-[11px] font-semibold" style={{ color: tint(sel) }}>
                  {sel.highlight
                    ? `ваша фраза${sel.extra ? ", нет в датасете" : ""} · 🔒 метка скрыта`
                    : sel.label}
                </div>
                <div className="mt-1.5 font-mono text-[11px] text-slate-300">
                  3D: PC1 {fmt(sel.x, 2)} · PC2 {fmt(sel.y, 2)} · PC3 {fmt(sel.z, 2)}
                </div>
                <div className="mt-1.5 grid grid-cols-4 gap-1">
                  {sel.vec.map((v, i) => (
                    <div key={i} className="rounded bg-black/30 py-0.5 text-center font-mono text-[10px] text-sky-200">
                      <div className="text-[8px] text-slate-500">d{i + 1}</div>
                      {fmt(v, 2)}
                    </div>
                  ))}
                </div>
                <div className="mt-2 text-[9px] uppercase tracking-wider text-slate-500">Ближайшие соседи (в 8D)</div>
                {neighbours.map(({ p, d }) => (
                  <button key={p.id} onClick={() => setPicked(p.id)} className="mt-0.5 flex w-full items-center gap-1.5 text-left text-[11px] text-slate-300 hover:text-white">
                    <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: tint(p) }} />
                    <span className="min-w-0 flex-1 truncate">{p.text}</span>
                    <span className="font-mono text-[10px] text-slate-500">{d.toFixed(2)}</span>
                  </button>
                ))}
              </div>
            )}
            <ol className="mt-2 space-y-0.5">
              {points.map((p) => (
                <li key={p.id}>
                  <button
                    onClick={() => setPicked(p.id)}
                    className={`flex w-full items-start gap-1.5 rounded-md px-1.5 py-1 text-left text-[11px] ${p === sel ? "bg-white/10 text-white" : "text-slate-400 hover:bg-white/5"}`}
                  >
                    <span className="w-4 shrink-0 text-right font-bold" style={{ color: tint(p) }}>{num(p)}</span>
                    <span className="min-w-0 break-words">{p.text}</span>
                  </button>
                </li>
              ))}
            </ol>
          </aside>
        </div>
      </div>
    </div>
  );
}
