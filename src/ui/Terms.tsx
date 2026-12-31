import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { TERM_MAP, TERM_REGEX } from "../data/glossary";

interface TipState {
  key: string;
  x: number;
  y: number;
}

interface GlossaryApi {
  show: (key: string, x: number, y: number) => void;
  move: (x: number, y: number) => void;
  hide: () => void;
}

const Ctx = createContext<GlossaryApi>({
  show: () => {},
  move: () => {},
  hide: () => {},
});

export function useGlossary() {
  return useContext(Ctx);
}

export function GlossaryProvider({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<TipState | null>(null);

  const show = useCallback((key: string, x: number, y: number) => {
    setTip({ key, x, y });
  }, []);
  const move = useCallback((x: number, y: number) => {
    setTip((t) => (t ? { ...t, x, y } : t));
  }, []);
  const hide = useCallback(() => setTip(null), []);

  const api = useMemo(() => ({ show, move, hide }), [show, move, hide]);
  const def = tip ? TERM_MAP.get(tip.key.toLowerCase()) : null;

  const left = tip ? Math.min(Math.max(8, tip.x + 14), window.innerWidth - 288) : 0;
  const top = tip ? Math.min(Math.max(8, tip.y + 18), window.innerHeight - 170) : 0;

  return (
    <Ctx.Provider value={api}>
      {children}
      {def && tip && (
        <div
          className="pointer-events-none fixed z-[999] w-72 rounded-xl border border-indigo-300/30 bg-[#0b1226]/95 p-3 shadow-2xl backdrop-blur-xl"
          style={{ left, top }}
        >
          <div className="text-[11px] font-bold uppercase tracking-[0.14em] text-indigo-200">
            {def.title}
          </div>
          <div className="mt-1 text-[12px] leading-snug text-slate-300">{def.body}</div>
          <div className="mt-1.5 text-[9px] uppercase tracking-wider text-slate-600">
            глоссарий · простыми словами
          </div>
        </div>
      )}
    </Ctx.Provider>
  );
}

export function Term({
  termKey,
  children,
  color = "#a5b4fc",
}: {
  termKey: string;
  children: ReactNode;
  color?: string;
}) {
  const g = useGlossary();
  return (
    <span
      className="cursor-help underline decoration-dotted decoration-1 underline-offset-[3px] transition-colors hover:brightness-125"
      style={{ textDecorationColor: color, color: "inherit" }}
      onMouseEnter={(e) => g.show(termKey, e.clientX, e.clientY)}
      onMouseMove={(e) => g.move(e.clientX, e.clientY)}
      onMouseLeave={g.hide}
    >
      {children}
    </span>
  );
}

/** Splits text and wraps known glossary terms into hoverable links. */
export function Rich({ text, color }: { text: string; color?: string }) {
  const parts = useMemo(() => {
    const out: { str: string; term?: string }[] = [];
    let last = 0;
    const re = new RegExp(TERM_REGEX.source, "giu");
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
      if (m.index > last) out.push({ str: text.slice(last, m.index) });
      out.push({ str: m[0], term: m[1].toLowerCase() });
      last = m.index + m[0].length;
      if (re.lastIndex === m.index) re.lastIndex++;
    }
    if (last < text.length) out.push({ str: text.slice(last) });
    return out;
  }, [text]);

  return (
    <>
      {parts.map((p, i) =>
        p.term && TERM_MAP.has(p.term) ? (
          <Term key={i} termKey={p.term} color={color}>
            {p.str}
          </Term>
        ) : (
          <span key={i}>{p.str}</span>
        ),
      )}
    </>
  );
}
