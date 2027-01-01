import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { GPTNet } from "../sim/transformer";
import { asMatrix, parameterCount, parameterSpecs } from "../sim/parameters";
import { tokenLabel } from "../sim/flow";
import { MatrixTable } from "./MatrixTable";

function DialogShell({
  title,
  subtitle,
  onClose,
  children,
  wide = false,
}: {
  title: string;
  subtitle: string;
  onClose: () => void;
  children: ReactNode;
  wide?: boolean;
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#030712]/80 p-3 backdrop-blur-sm md:p-6"
      onMouseDown={(event) => event.target === event.currentTarget && onClose()}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={`flex max-h-[92vh] w-full flex-col overflow-hidden rounded-2xl border border-cyan-300/25 bg-[#0a1222] shadow-2xl ${wide ? "max-w-[1180px]" : "max-w-[1000px]"}`}
      >
        <header className="flex items-start gap-3 border-b border-white/10 px-4 py-3 md:px-5">
          <div className="min-w-0 flex-1">
            <h2 className="text-[15px] font-bold text-white">{title}</h2>
            <p className="mt-1 text-[12px] leading-relaxed text-slate-400">{subtitle}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Закрыть окно"
            className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-[13px] text-slate-300 transition hover:bg-white/10 hover:text-white"
          >
            ✕
          </button>
        </header>
        <div className="min-h-0 flex-1 overflow-auto p-4 md:p-5">{children}</div>
      </section>
    </div>
  );
}

export function EmbeddingMatrixWindow({
  net,
  version,
  currentIds,
  onClose,
}: {
  net: GPTNet;
  version: number;
  currentIds: number[];
  onClose: () => void;
}) {
  const [query, setQuery] = useState("");
  const rows = useMemo(() => {
    const byId = new Map<number, string>();
    net.bpe.vocab.forEach((id, token) => byId.set(id, token));
    const needle = query.trim().toLowerCase();
    return [...byId.entries()]
      .sort((a, b) => a[0] - b[0])
      .filter(([, token]) => !needle || token.toLowerCase().includes(needle))
      .map(([id, token]) => ({ id, token, values: net.params.E[id] }));
  }, [net, version, query]);
  const current = new Set(currentIds);

  return (
    <DialogShell
      title="Матрица эмбеддингов"
      subtitle={`E — обучаемая таблица ${net.params.E.length} × ${net.cfg.dModel}. Каждая строка соответствует ID токена; числа обновляются после обучения.`}
      onClose={onClose}
      wide
    >
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <label className="min-w-[220px] flex-1 text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">
          Поиск токена
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="например, кот или Ġсидит"
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-[13px] normal-case tracking-normal text-slate-100 outline-none placeholder:text-slate-600 focus:border-cyan-400/60"
            aria-label="Поиск токена в матрице"
          />
        </label>
        <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-[11px] text-slate-400">
          <span className="text-slate-500">В вашей фразе:</span>{" "}
          <span className="font-mono text-cyan-200">{currentIds.join(", ") || "—"}</span>
        </div>
      </div>
      <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
        <span>Найдено строк: <b className="text-slate-300">{rows.length}</b></span>
        <span className="text-rose-300">− значения отрицательные</span>
        <span className="text-cyan-300">+ значения положительные</span>
      </div>
      <div className="max-h-[52vh] overflow-auto rounded-xl border border-white/10">
        <table className="border-collapse font-mono text-[10px] tabular-nums">
          <thead className="sticky top-0 z-10 bg-[#111a2e]">
            <tr>
              <th className="sticky left-0 z-20 bg-[#111a2e] px-3 py-2 text-left font-sans text-[10px] text-slate-500">токен / ID</th>
              {Array.from({ length: net.cfg.dModel }, (_, column) => (
                <th key={column} className="min-w-[58px] px-2 py-2 text-right font-normal text-slate-500">d{column + 1}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(({ id, token, values }) => (
              <tr key={id} className={`border-t border-white/5 ${current.has(id) ? "bg-cyan-400/10" : ""}`}>
                <th className="sticky left-0 z-[5] max-w-[190px] truncate bg-[#0d1628] px-3 py-1.5 text-left font-sans text-[10px] font-normal text-slate-400" title={token}>
                  <span className={current.has(id) ? "text-cyan-200" : ""}>{tokenLabel(token)}</span>
                  <span className="ml-2 text-slate-600">#{id}</span>
                </th>
                {values.map((value, column) => (
                  <td key={column} className="px-2 py-1.5 text-right text-slate-300" title={`${tokenLabel(token)} · d${column + 1} = ${value}`}>
                    {value.toFixed(3)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && <div className="p-8 text-center text-[13px] text-slate-500">Такого токена в словаре нет</div>}
      </div>
      <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
        Подсвечены ID токенов текущей фразы. Модель учится предсказывать следующий токен.
      </p>
    </DialogShell>
  );
}

export function NeuronParametersWindow({
  net,
  version,
  onClose,
}: {
  net: GPTNet;
  version: number;
  onClose: () => void;
}) {
  const [layer, setLayer] = useState(0);
  const [selected, setSelected] = useState("Wq");
  const specs = useMemo(() => parameterSpecs(net, layer), [net, version, layer]);
  const spec = specs.find((item) => item.id === selected) ?? specs[0];
  const matrix = spec ? asMatrix(spec.value) : [];

  return (
    <DialogShell
      title="Параметры нейронов Transformer"
      subtitle={`Живые веса и смещения модели · всего ${parameterCount(net).toLocaleString("ru-RU")} параметров. FFN — часть Transformer.`}
      onClose={onClose}
      wide
    >
      <div className="mb-4 grid gap-3 sm:grid-cols-2">
        {net.cfg.nLayers > 1 && (
          <label className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">
            Слой Transformer
            <select
              value={layer}
              onChange={(event) => setLayer(Number(event.target.value))}
              className="mt-1.5 w-full rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-[13px] normal-case tracking-normal text-white"
              aria-label="Слой Transformer"
            >
              {Array.from({ length: net.cfg.nLayers }, (_, index) => <option key={index} value={index}>Слой {index + 1}</option>)}
            </select>
          </label>
        )}
        <label className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500 sm:col-span-2">
          Матрица или вектор параметров
          <select
            value={spec?.id ?? ""}
            onChange={(event) => setSelected(event.target.value)}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-[13px] normal-case tracking-normal text-white"
            aria-label="Параметр нейрона"
          >
            {specs.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
        </label>
      </div>
      {spec ? (
        <>
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <span className="rounded-lg border border-cyan-400/30 bg-cyan-400/10 px-2.5 py-1 font-mono text-[11px] text-cyan-200">{spec.id}</span>
            <span className="text-[12px] text-slate-300">{matrix.length} × {matrix[0]?.length ?? 0}</span>
            <span className="text-[11px] text-slate-500">{spec.description}</span>
          </div>
          <div className="max-h-[52vh] overflow-auto rounded-xl border border-white/10">
            <MatrixTable matrix={matrix} heat ariaLabel={spec.label} />
          </div>
        </>
      ) : (
        <p className="text-[13px] text-slate-500">Для этого слоя параметры не найдены.</p>
      )}
    </DialogShell>
  );
}
