import type { GPTNet } from "./transformer";
import type { Mat, Vec } from "./math";

export type ParameterValue = Mat | Vec;

export interface ParameterSpec {
  id: string;
  label: string;
  description: string;
  value: ParameterValue;
}

export function asMatrix(value: ParameterValue): Mat {
  return Array.isArray(value[0]) ? (value as Mat) : (value as Vec).map((item) => [item]);
}

export function parameterCount(net: GPTNet): number {
  const size = (value: ParameterValue) =>
    Array.isArray(value[0]) ? (value as Mat).flat().length : (value as Vec).length;
  const params = net.params;
  let total = size(params.E) + size(params.P) + size(params.lnfg) + size(params.lnfb);
  for (const layer of params.layers) {
    total += size(layer.ln1g) + size(layer.ln1b);
    total += size(layer.Wq) + size(layer.bq) + size(layer.Wk) + size(layer.bk);
    total += size(layer.Wv) + size(layer.bv) + size(layer.Wo) + size(layer.bo);
    total += size(layer.ln2g) + size(layer.ln2b);
    total += size(layer.W1) + size(layer.b1) + size(layer.W2) + size(layer.b2);
  }
  return total;
}

/** All matrices are read directly from the live GPT parameters. */
export function parameterSpecs(net: GPTNet, layerIndex = 0): ParameterSpec[] {
  const layer = net.params.layers[layerIndex];
  if (!layer) return [];
  const specs: ParameterSpec[] = [
    {
      id: "E",
      label: "E · эмбеддинги токенов",
      description: "Строка для каждого ID словаря; также используется связанным выходным слоем.",
      value: net.params.E,
    },
    {
      id: "P",
      label: "P · позиции",
      description: "Обучаемые векторы абсолютной позиции, прибавляемые к эмбеддингам.",
      value: net.params.P,
    },
  ];
  const add = (id: string, label: string, description: string, value: ParameterValue) =>
    specs.push({ id, label, description, value });
  add("Wq", "Wq · запросы", "Линейный слой Q в multi-head self-attention.", layer.Wq);
  add("bq", "bq · сдвиг запросов", "Смещение нейронов запроса.", layer.bq);
  add("Wk", "Wk · ключи", "Линейный слой K для поиска токенов.", layer.Wk);
  add("bk", "bk · сдвиг ключей", "Смещение нейронов ключа.", layer.bk);
  add("Wv", "Wv · значения", "Линейный слой V, который передаёт информацию.", layer.Wv);
  add("bv", "bv · сдвиг значений", "Смещение нейронов значения.", layer.bv);
  add("Wo", "Wo · выход attention", "Проекция объединённых голов внимания.", layer.Wo);
  add("bo", "bo · сдвиг attention", "Смещение выходного слоя attention.", layer.bo);
  add("W1", "W1 · FFN вход", "Первый линейный слой feed-forward блока Transformer.", layer.W1);
  add("b1", "b1 · FFN вход", "Смещение первого FFN-слоя.", layer.b1);
  add("W2", "W2 · FFN выход", "Второй линейный слой feed-forward блока.", layer.W2);
  add("b2", "b2 · FFN выход", "Смещение второго FFN-слоя.", layer.b2);
  add("ln1g", "ln1g · нормализация", "Масштабирующие параметры LayerNorm перед attention.", layer.ln1g);
  add("ln1b", "ln1b · нормализация", "Сдвиг LayerNorm перед attention.", layer.ln1b);
  add("ln2g", "ln2g · нормализация", "Масштабирующие параметры LayerNorm перед FFN.", layer.ln2g);
  add("ln2b", "ln2b · нормализация", "Сдвиг LayerNorm перед FFN.", layer.ln2b);
  return specs;
}
