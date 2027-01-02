export type FlowStageId =
  | "phrase"
  | "tokens"
  | "vectors"
  | "transformer"
  | "next"
  | "example"
  | "target"
  | "loss"
  | "backprop"
  | "adam";

export interface FlowStage {
  id: FlowStageId;
  number: string;
  title: string;
  subtitle: string;
  color: string;
  soft: string;
  description: string;
  formula: string;
}

/** The five visible steps of one text-generation pass. */
export const FLOW_STAGES: FlowStage[] = [
  {
    id: "phrase",
    number: "01",
    title: "Фраза",
    subtitle: "Ваш текст",
    color: "#67e8f9",
    soft: "rgba(34,211,238,.13)",
    description: "Введите начало фразы. Модель покажет вероятности кандидатов на следующий токен.",
    formula: "текст",
  },
  {
    id: "tokens",
    number: "02",
    title: "Токены",
    subtitle: "BPE → ID",
    color: "#c4b5fd",
    soft: "rgba(167,139,250,.13)",
    description: "BPE разбивает текст на части. Каждая часть получает номер строки в словаре модели.",
    formula: "текст → [id]",
  },
  {
    id: "vectors",
    number: "03",
    title: "Векторы",
    subtitle: "E[id] + P[pos]",
    color: "#a5b4fc",
    soft: "rgba(129,140,248,.14)",
    description: "Для каждого ID берётся строка матрицы эмбеддингов E. Позиционный вектор P добавляет порядок.",
    formula: "x = E[id] + P[pos]",
  },
  {
    id: "transformer",
    number: "04",
    title: "Transformer",
    subtitle: "Attention + FFN",
    color: "#5eead4",
    soft: "rgba(45,212,191,.13)",
    description: "Внутри одного блока attention учитывает предыдущие токены, а FFN преобразует их представления.",
    formula: "causal attention → FFN",
  },
  {
    id: "next",
    number: "05",
    title: "Следующий токен",
    subtitle: "Softmax",
    color: "#67e8f9",
    soft: "rgba(34,211,238,.13)",
    description: "Softmax превращает logits в вероятности. Можно взять самый вероятный токен или выбрать случайно.",
    formula: "logits → softmax",
  },
];

export const FLOW_STAGE_BY_ID = new Map(FLOW_STAGES.map((stage) => [stage.id, stage]));

/**
 * Training-only nodes are rendered beside the five forward blocks. The visible
 * training example and Target are deliberately not part of FLOW_STAGES: they
 * must never become a Transformer input for their own prediction.
 */
export const TRAINING_FLOW_STAGES: FlowStage[] = [
  {
    id: "example",
    number: "B0",
    title: "Обучающий пример",
    subtitle: "источник target",
    color: "#facc15",
    soft: "rgba(250,204,21,.13)",
    description: "Видимая фраза обучающего примера. Из неё отдельно извлекаются правильные следующие токены для Loss.",
    formula: "train example → sequence[t + 1]",
  },
  {
    id: "target",
    number: "B",
    title: "Target",
    subtitle: "правильный ответ",
    color: "#facc15",
    soft: "rgba(250,204,21,.13)",
    description: "Следующий токен обучающего примера передаётся отдельным маршрутом в Loss.",
    formula: "target = sequence[t + 1]",
  },
  {
    id: "loss",
    number: "L",
    title: "Loss",
    subtitle: "ошибка предсказания",
    color: "#4ade80",
    soft: "rgba(74,222,128,.13)",
    description: "Cross-entropy сравнивает prediction и target вне Transformer.",
    formula: "L = −ln p(target)",
  },
  {
    id: "backprop",
    number: "∇",
    title: "Backprop",
    subtitle: "вычисление градиентов",
    color: "#4ade80",
    soft: "rgba(74,222,128,.13)",
    description: "Обратный проход вычисляет, как параметры повлияли на ошибку.",
    formula: "∇θ = ∂L/∂θ",
  },
  {
    id: "adam",
    number: "θ",
    title: "Adam",
    subtitle: "обновление параметров",
    color: "#4ade80",
    soft: "rgba(74,222,128,.13)",
    description: "Adam применяет градиенты к весам только после явной команды пользователя.",
    formula: "θ ← θ − lr · m̂ / (√v̂ + ε)",
  },
];

/** Maps the six lesson steps to the block that should be active in the scene. */
export const TRAINING_STEP_STAGES: FlowStageId[] = [
  "next",
  "target",
  "loss",
  "backprop",
  "adam",
  "next",
];
