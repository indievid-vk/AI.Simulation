export type ModelType = "mlp" | "gpt";

interface ModelOption {
  id: ModelType;
  title: string;
  description: string;
  tag: string;
  selectedClass: string;
}

const MODELS: ModelOption[] = [
  {
    id: "mlp",
    title: "MLP-классификатор",
    description: "Отвечает на вопрос «к какому классу относится фраза?». Например: «кот» → животное.",
    tag: "Для классификации",
    selectedClass: "border-indigo-400/70 bg-indigo-500/15 shadow-indigo-950/30",
  },
  {
    id: "gpt",
    title: "Transformer",
    description: "Продолжает текст: предсказывает следующий токен после вашего начала фразы.",
    tag: "Для генерации текста",
    selectedClass: "border-cyan-400/70 bg-cyan-500/15 shadow-cyan-950/30",
  },
];

/** A labelled, keyboard-accessible choice between the two simulator models. */
export function ModelPicker({
  value,
  onChange,
}: {
  value: ModelType;
  onChange: (model: ModelType) => void;
}) {
  const current = MODELS.find((model) => model.id === value) ?? MODELS[0];

  return (
    <section
      aria-labelledby="model-picker-title"
      className="pointer-events-auto max-h-[38vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-white/10 bg-[#0a1020]/90 p-3 shadow-2xl backdrop-blur-xl"
    >
      <div className="mb-2 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2
            id="model-picker-title"
            className="text-[11px] font-bold uppercase tracking-[0.14em] text-slate-200"
          >
            Выберите тип модели
          </h2>
          <p className="mt-0.5 text-[10px] leading-snug text-slate-500">
            MLP выбирает класс фразы, а Transformer продолжает текст.
          </p>
        </div>
        <span className="rounded-full border border-white/10 bg-white/5 px-2 py-0.5 text-[10px] font-semibold text-slate-300">
          Сейчас: {current.title}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        {MODELS.map((model) => {
          const selected = model.id === value;
          return (
            <button
              key={model.id}
              type="button"
              aria-pressed={selected}
              data-model={model.id}
              onClick={() => onChange(model.id)}
              className={`min-w-0 rounded-xl border px-3 py-2 text-left transition focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300 ${
                selected
                  ? `${model.selectedClass} text-white`
                  : "border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/25 hover:bg-white/[0.06]"
              }`}
            >
              <span className="flex flex-wrap items-start justify-between gap-1">
                <span className="min-w-0 text-[12px] font-bold leading-tight">{model.title}</span>
                <span
                  className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-semibold ${
                    selected ? "bg-white/15 text-white" : "bg-white/5 text-slate-500"
                  }`}
                >
                  {selected ? "✓ Выбрано" : "Выбрать"}
                </span>
              </span>
              <span className="mt-1 block text-[10px] leading-snug text-slate-400">
                {model.description}
              </span>
              <span className="mt-1.5 block text-[9px] font-semibold uppercase tracking-wide text-slate-500">
                {model.tag}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
