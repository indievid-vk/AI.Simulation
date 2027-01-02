import { fmt } from "../sim/math";
import type { Mat } from "../sim/math";

export function MatrixTable({
  matrix,
  rowLabels,
  columnLabels,
  heat = false,
  maxRows,
  maxColumns,
  ariaLabel = "Числовая матрица",
  selectedRow,
  selectedColumn,
  onSelectRow,
  onSelectColumn,
}: {
  matrix: Mat;
  rowLabels?: string[];
  columnLabels?: string[];
  heat?: boolean;
  maxRows?: number;
  maxColumns?: number;
  ariaLabel?: string;
  selectedRow?: number;
  selectedColumn?: number;
  onSelectRow?: (index: number) => void;
  onSelectColumn?: (index: number) => void;
}) {
  const rows = maxRows === undefined ? matrix.length : Math.min(maxRows, matrix.length);
  const columns = maxColumns === undefined
    ? matrix[0]?.length ?? 0
    : Math.min(maxColumns, matrix[0]?.length ?? 0);
  const values = matrix.flatMap((row) => row.slice(0, columns)).map(Math.abs);
  const max = Math.max(0.000001, ...values);

  return (
    <div className="overflow-auto rounded-lg border border-white/10" aria-label={ariaLabel}>
      <table className="border-collapse font-mono text-[10px] tabular-nums">
        <thead className="sticky top-0 z-10 bg-[#111a2e]">
          <tr>
            {rowLabels && <th className="sticky left-0 z-20 bg-[#111a2e] px-2 py-1.5 text-left font-sans text-[10px] font-medium text-slate-500">токен</th>}
            {Array.from({ length: columns }, (_, column) => (
              <th key={column} className={`min-w-[54px] px-2 py-1.5 text-right font-normal ${selectedColumn === column ? "bg-violet-400/10 text-violet-100" : "text-slate-500"}`} data-matrix-column-selected={selectedColumn === column ? "true" : undefined}>
                {onSelectColumn ? <button type="button" data-matrix-column={column} onClick={() => onSelectColumn(column)} className="hover:text-violet-200">{columnLabels?.[column] ?? `d${column + 1}`}</button> : columnLabels?.[column] ?? `d${column + 1}`}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: rows }, (_, row) => (
            <tr key={row} className={`border-t border-white/5 ${selectedRow === row ? "bg-violet-400/10" : ""}`} data-matrix-row-selected={selectedRow === row ? "true" : undefined}>
              {rowLabels && (
                <th className={`sticky left-0 z-[5] max-w-[150px] truncate bg-[#0d1628] px-2 py-1.5 text-left font-sans text-[10px] font-normal ${selectedRow === row ? "text-violet-100" : "text-slate-400"}`} title={rowLabels[row]} data-matrix-row-selected={selectedRow === row ? "true" : undefined}>
                  {onSelectRow ? <button type="button" data-matrix-row={row} onClick={() => onSelectRow(row)} className="hover:text-violet-200">{rowLabels[row]}</button> : rowLabels[row]}
                </th>
              )}
              {Array.from({ length: columns }, (_, column) => {
                const value = matrix[row]?.[column] ?? 0;
                const intensity = heat ? Math.min(0.72, Math.abs(value) / max * 0.72) : 0;
                return (
                  <td
                    key={column}
                    className={`px-2 py-1.5 text-right ${selectedColumn === column ? "text-violet-100 ring-1 ring-inset ring-violet-300/30" : "text-slate-300"}`}
                    data-matrix-cell-selected={selectedRow === row && selectedColumn === column ? "true" : undefined}
                    style={heat ? { background: value < 0 ? `rgba(251,113,133,${intensity})` : `rgba(56,189,248,${intensity})` } : undefined}
                    title={`${rowLabels?.[row] ?? `строка ${row + 1}`}, ${columnLabels?.[column] ?? `d${column + 1}`}: ${fmt(value, 5)}`}
                  >
                    {fmt(value, 3)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {rows < matrix.length && <div className="border-t border-white/10 px-3 py-2 text-[11px] text-slate-500">Показаны первые {rows} из {matrix.length} строк</div>}
      {columns < (matrix[0]?.length ?? 0) && <div className="border-t border-white/10 px-3 py-2 text-[11px] text-slate-500">Показаны первые {columns} из {matrix[0]?.length ?? 0} столбцов</div>}
    </div>
  );
}
