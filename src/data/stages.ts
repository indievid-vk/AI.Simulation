export type FlowStageId = "phrase" | "tokens" | "vectors" | "transformer" | "next";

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
