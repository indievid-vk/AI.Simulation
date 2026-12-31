import { useMemo } from "react";
import type { SpacePoint } from "../sim/engine";

const PALETTE = ["#f472b6", "#38bdf8", "#fbbf24", "#34d399", "#a78bfa", "#fb7185", "#22d3ee"];

export function SpacePlot({ points }: { points: SpacePoint[] }) {
  const labels = useMemo(() => Array.from(new Set(points.map((p) => p.label))), [points]);
  const color = (l: string) => PALETTE[Math.max(0, labels.indexOf(l)) % PALETTE.length];

  const W = 320;
  const H = 190;
  const pad = 16;
  const toXY = (p: SpacePoint) => ({
    x: pad + ((p.x + 1) / 2) * (W - pad * 2),
    y: pad + ((1 - p.y) / 2) * (H - pad * 2),
  });

  return (
    <div className="mt-2 rounded-xl border border-white/10 bg-black/30 p-2">
      <div className="mb-1 flex items-center justify-between text-[9px] uppercase tracking-wider text-slate-500">
        <span>пространство векторов примеров</span>
        <span className="font-mono">PCA · проекция</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        <rect x={0} y={0} width={W} height={H} fill="transparent" />
        {[0.25, 0.5, 0.75].map((f) => (
          <g key={f}>
            <line x1={pad} y1={pad + f * (H - pad * 2)} x2={W - pad} y2={pad + f * (H - pad * 2)} stroke="rgba(148,163,184,0.12)" strokeWidth={0.7} />
            <line x1={pad + f * (W - pad * 2)} y1={pad} x2={pad + f * (W - pad * 2)} y2={H - pad} stroke="rgba(148,163,184,0.12)" strokeWidth={0.7} />
          </g>
        ))}
        <line x1={pad} y1={H / 2} x2={W - pad} y2={H / 2} stroke="rgba(148,163,184,0.3)" strokeWidth={0.8} />
        <line x1={W / 2} y1={pad} x2={W / 2} y2={H - pad} stroke="rgba(148,163,184,0.3)" strokeWidth={0.8} />

        {points.map((p, i) => {
          const { x, y } = toXY(p);
          return (
            <g key={p.id + i}>
              {p.highlight && (
                <circle cx={x} cy={y} r={9} fill="none" stroke="#fff" strokeWidth={1} opacity={0.7} />
              )}
              <circle
                cx={x}
                cy={y}
                r={p.highlight ? 5 : 3.2}
                fill={p.highlight ? "#ffffff" : color(p.label)}
                opacity={p.highlight ? 1 : 0.75}
              >
                <title>{p.highlight ? `«${p.text}»` : `«${p.text}» → ${p.label}`}</title>
              </circle>
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex flex-wrap gap-1">
        {labels.slice(0, 6).map((l) => (
          <span key={l} className="flex items-center gap-1 rounded bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-300">
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: color(l) }} />
            {l}
          </span>
        ))}
      </div>
      <div className="mt-1 text-[10px] leading-snug text-slate-500">
        Каждая точка — вектор одной фразы датасета, белая с кольцом — ваша. Точки показывают
        текущие векторы; сближение классов не гарантируется после каждого шага.
      </div>
    </div>
  );
}
