import { useMemo, useState, type ReactNode } from "react";
import type { Example } from "../sim/engine";
import { PRESETS, type Preset } from "../sim/presets";
import { Rich } from "./Terms";

export interface StudioProps {
  phrase: string;
  label: string;
  classes: string[];
  dataset: Example[];
  presetId: string;
  running: boolean;
  revealLabel: boolean;
  onPhrase: (v: string) => void;
  onLabel: (v: string) => void;
  onAddClass: (v: string) => void;
  onPreset: (p: Preset) => void;
  onAddExample: () => void;
  onRemoveExample: (id: string) => void;
  onPickExample: (ex: Example) => void;
  onRun: () => void;
  onTrain: () => void;
  collapsed: boolean;
  onToggle: () => void;
}

export function Studio(props: StudioProps) {
  const {
    phrase,
    label,
    classes,
    dataset,
    presetId,
    running,
    revealLabel,
    onPhrase,
    onLabel,
    onAddClass,
    onPreset,
    onAddExample,
    onRemoveExample,
    onPickExample,
    onRun,
    onTrain,
    collapsed,
    onToggle,
  } = props;

  const [newClass, setNewClass] = useState("");
  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];

  const counts = useMemo(() => {
    const m = new Map<string, number>();
    for (const c of classes) m.set(c, 0);
    for (const e of dataset) m.set(e.label, (m.get(e.label) ?? 0) + 1);
    return m;
  }, [classes, dataset]);

  const sealed = running && !revealLabel;
  const labelValid = classes.includes(label);

  return (
    <div className="pointer-events-auto flex min-h-0 max-h-[42rem] w-[min(calc(100vw-1.5rem),340px)] flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#0a1020]/88 shadow-2xl backdrop-blur-xl">
      <button
        onClick={onToggle}
        className="flex shrink-0 items-center gap-2 border-b border-white/10 px-3 py-2.5 text-left"
      >
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-500/30 text-sm">
          ⎙
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-[11px] font-bold uppercase tracking-[0.16em] text-slate-300">
            Студия примера
          </span>
          <span className="block truncate text-[10px] leading-tight text-slate-500">
            <Rich text={preset.hint} />
          </span>
        </span>
        <span className="shrink-0 text-xs text-slate-500">{collapsed ? "▸" : "▾"}</span>
      </button>

      {!collapsed && (
        <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
          {/* ---------------------------------------------- preset --------- */}
          <section>
            <SectionTitle>Учебный сценарий</SectionTitle>
            <div className="mt-1.5 flex flex-col gap-1">
              {PRESETS.map((p) => {
                const on = p.id === presetId;
                return (
                  <button
                    key={p.id}
                    onClick={() => onPreset(p)}
                    className="flex w-full items-center gap-2 rounded-lg border px-2 py-1.5 text-left transition"
                    style={{
                      borderColor: on ? "#818cf8" : "rgba(255,255,255,0.08)",
                      background: on ? "rgba(99,102,241,0.2)" : "rgba(255,255,255,0.03)",
                    }}
                  >
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ background: on ? "#818cf8" : "rgba(255,255,255,0.2)" }}
                    />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[12px] font-semibold text-slate-200">
                        {p.title}
                      </span>
                      <span className="block truncate text-[9px] leading-tight text-slate-500">
                        {p.classes.join(" · ")}
                      </span>
                    </span>
                    <span className="shrink-0 text-[9px] text-slate-500">{p.examples.length}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* ---------------------------------------------- phrase --------- */}
          <section>
            <SectionTitle>
              Фраза X <span className="text-slate-600">— вход модели</span>
            </SectionTitle>
            <textarea
              value={phrase}
              onChange={(e) => onPhrase(e.target.value)}
              rows={2}
              placeholder="Введите фразу…"
              className="mt-1.5 w-full resize-none rounded-xl border border-white/10 bg-white/5 px-2.5 py-2 text-[13px] leading-snug text-slate-100 outline-none ring-sky-400/40 placeholder:text-slate-600 focus:ring-2"
            />
            <div className="mt-1 flex items-center justify-between text-[9px] text-slate-500">
              <span>{phrase.trim().length} симв.</span>
              <span>≈ {phrase.trim().split(/\s+/).filter(Boolean).length} слов</span>
            </div>
          </section>

          {/* ---------------------------------------------- label ---------- */}
          <section>
            <SectionTitle>
              Правильный ответ y{" "}
              <span className="text-slate-600">— метка для Loss</span>
            </SectionTitle>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {classes.map((c) => {
                const on = c === label;
                return (
                  <button
                    key={c}
                    onClick={() => onLabel(c)}
                    title={c}
                    className="flex min-w-0 max-w-full items-center gap-1 rounded-full border px-2.5 py-1 transition"
                    style={{
                      borderColor: on ? "#34d399" : "rgba(255,255,255,0.1)",
                      background: on ? "rgba(52,211,153,0.18)" : "rgba(255,255,255,0.04)",
                      color: on ? "#a7f3d0" : "#cbd5e1",
                      boxShadow: on ? "0 0 16px rgba(52,211,153,0.25)" : "none",
                    }}
                  >
                    <span className="min-w-0 truncate text-[12px] font-semibold">{c}</span>
                    <span className="shrink-0 text-[10px] font-normal text-slate-500">
                      {counts.get(c) ?? 0}
                    </span>
                  </button>
                );
              })}
            </div>

            {!labelValid && (
              <p className="mt-1.5 text-[10px] text-amber-300">
                Выберите существующую метку: неизвестная метка не будет тихо заменена на класс 0.
              </p>
            )}

            <form
              className="mt-1.5 flex gap-1.5"
              onSubmit={(e) => {
                e.preventDefault();
                const v = newClass.trim();
                if (!v) return;
                onAddClass(v);
                setNewClass("");
              }}
            >
              <input
                value={newClass}
                onChange={(e) => setNewClass(e.target.value)}
                placeholder="новый класс…"
                className="min-w-0 flex-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[12px] text-slate-200 outline-none focus:border-indigo-400"
              />
              <button
                type="submit"
                className="shrink-0 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-slate-300 hover:bg-white/10"
              >
                + класс
              </button>
            </form>

            <div
              className="mt-1.5 flex items-start gap-1.5 rounded-lg border px-2 py-1.5 text-[10px] leading-tight"
              style={{
                borderColor: sealed ? "rgba(251,191,36,0.35)" : "rgba(52,211,153,0.3)",
                background: sealed ? "rgba(251,191,36,0.08)" : "rgba(52,211,153,0.07)",
                color: sealed ? "#fcd34d" : "#6ee7b7",
              }}
            >
              <span className="shrink-0">{sealed ? "🔒" : "🔓"}</span>
              <span>
                {sealed
                  ? "Метка запечатана. Модель угадывает вслепую — y откроется в блоке 5 (Loss)."
                  : "Метка доступна для сравнения: она видна только в Loss, но не сети."}
              </span>
            </div>
          </section>

          {/* ---------------------------------------------- actions -------- */}
          <section className="grid grid-cols-2 gap-1.5">
            <button
              onClick={onRun}
              disabled={!phrase.trim() || !labelValid || running}
              className="rounded-xl bg-gradient-to-r from-sky-500 to-indigo-500 px-2 py-2 text-[11px] font-bold uppercase tracking-wide text-white shadow-lg shadow-indigo-900/40 transition hover:brightness-110 active:scale-95 disabled:opacity-40"
            >
              Прогнать
            </button>
            <button
              onClick={onTrain}
              disabled={dataset.length === 0 || !labelValid || running}
              className="rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 px-2 py-2 text-[11px] font-bold uppercase tracking-wide text-white shadow-lg shadow-emerald-900/40 transition hover:brightness-110 active:scale-95 disabled:opacity-40"
            >
              Обучить
            </button>
            <button
              onClick={onAddExample}
              disabled={!phrase.trim() || !labelValid}
              className="col-span-2 rounded-xl border border-white/10 bg-white/5 px-2 py-1.5 text-[11px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
            >
              + добавить пару (X, y) в датасет
            </button>
          </section>

          {/* ---------------------------------------------- dataset -------- */}
          <section className="min-h-0">
            <SectionTitle>
              Датасет <span className="text-slate-600">· {dataset.length} пар</span>
            </SectionTitle>
            {dataset.length === 0 ? (
              <div className="mt-1.5 rounded-lg border border-dashed border-white/10 px-2 py-2 text-[11px] text-slate-500">
                Пусто. Введите фразу и нажмите «+ добавить пару».
              </div>
            ) : (
              <ul className="mt-1.5 space-y-1">
                {dataset.map((ex) => {
                  const active = ex.text === phrase && ex.label === label;
                  return (
                    <li
                      key={ex.id}
                      className="group flex items-start gap-1.5 rounded-lg border px-2 py-1.5 transition"
                      style={{
                        borderColor: active ? "rgba(129,140,248,0.5)" : "rgba(255,255,255,0.06)",
                        background: active ? "rgba(99,102,241,0.12)" : "rgba(255,255,255,0.03)",
                      }}
                    >
                      <button
                        onClick={() => onPickExample(ex)}
                        className="min-w-0 flex-1 text-left"
                        title={ex.text}
                      >
                        <span className="line-clamp-2 block break-words text-[12px] leading-snug text-slate-200">
                          «{ex.text}»
                        </span>
                        <span className="mt-0.5 block truncate text-[10px] text-emerald-300/80">
                          y = {ex.label}
                        </span>
                      </button>
                      <button
                        onClick={() => onRemoveExample(ex.id)}
                        className="shrink-0 rounded px-1 text-[11px] text-slate-600 transition hover:text-rose-300 md:opacity-0 md:group-hover:opacity-100"
                        aria-label="Удалить"
                      >
                        ✕
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

function SectionTitle({ children }: { children: ReactNode }) {
  return (
    <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
      {children}
    </div>
  );
}
