import { trainBpe, bpeEncode, bpeDecode, BOS, EOS, UNK } from "./bpe";
import {
  GPTNet,
  backward,
  forward,
  gradNorms,
  isStructuralGPTConfigChange,
  lossOf,
  previewUpdate,
  recentWindow,
  splitCorpus,
  DEFAULT_GPT,
  type GPTConfig,
} from "./transformer";
import { cloneParams, softmaxRows } from "./linalg";
import { TinyNet, exampleSpace, type Gradients } from "./engine";
import { fmt, zeros2, type Mat, type Vec } from "./math";

export interface TestResult {
  name: string;
  ok: boolean;
  detail: string;
}

const CORPUS = [
  "кот сидит на окне",
  "собака бежит по двору",
  "птица летит над крышей",
  "рыба плавает в реке",
  "кот пьёт молоко",
  "собака гавкает громко",
  "машина едет по дороге",
  "поезд стоит на станции",
  "кот спит на диване",
  "собака виляет хвостом",
  "птица поёт на дереве",
  "рыба ловится на удочку",
  "машина сигналит на светофоре",
  "поезд прибывает вовремя",
  "кот ловит мышь",
  "собака сторожит дом",
  "птица строит гнездо",
  "рыба плавает быстро",
  "машина везёт песок",
  "поезд везёт пассажиров",
];

function smallNet(seed = 7): GPTNet {
  const bpe = trainBpe(CORPUS, 96);
  const cfg: GPTConfig = { ...DEFAULT_GPT, dModel: 8, nHeads: 2, nLayers: 1, dFF: 16, maxLen: 12, seed };
  return new GPTNet(cfg, bpe);
}

function lossOfParams(net: GPTNet, text: string): number {
  const { ids, targets } = net.pairs(text);
  return lossOf(net.forward(ids), targets);
}

export function runTests(): TestResult[] {
  const out: TestResult[] = [];
  const check = (name: string, ok: boolean, detail: string) => out.push({ name, ok, detail });

  /* 1 · BPE: same token → same id, deterministic, unknown words split */
  {
    const a = trainBpe(CORPUS, 96);
    const b = trainBpe(CORPUS, 96);
    const same = [...a.vocab.entries()].every(([k, v]) => b.vocab.get(k) === v);
    const ids1 = bpeEncode(a, "котёнок мурлычет");
    const ids2 = bpeEncode(a, "котёнок мурлычет");
    const round = bpeDecode(a, ids1);
    const unknown = bpeEncode(a, "котёнок");
    const unknownOk = unknown.every((id) => a.vocab.has([...a.vocab.keys()][id]));
    check(
      "BPE: одинаковые токены — одинаковые ID, словарь детерминирован",
      same && JSON.stringify(ids1) === JSON.stringify(ids2) && unknownOk,
      `словарь ${a.vocabSize}, «котёнок» → ${unknown.length} токенов, обратно: «${round}»`,
    );
  }

  /* 2 · BPE: one word can be several tokens */
  {
    const bpe = trainBpe(CORPUS, 96);
    const ids = bpeEncode(bpe, "котёнок");
    check(
      "BPE: одно слово разбивается на несколько токенов",
      ids.length >= 2,
      `«котёнок» → ${ids.length} токенов`,
    );
  }

  const net = smallNet();
  const text = "кот сидит на окне";
  const trace = net.trace(text);

  /* 3 · position matters: permuting words changes the result */
  {
    const a = net.trace("кот сидит на окне");
    const b = net.trace("окне на сидит кот");
    const d = Math.abs(a.loss - b.loss) + Math.abs(a.probs[0][0] - b.probs[0][0]);
    check("Перестановка слов меняет результат", d > 1e-6, `Δloss+Δp = ${d.toFixed(4)}`);
  }

  /* 4 · same token, different position → different representation */
  {
    const ids = net.encode("кот кот кот");
    const cache = net.forward(ids);
    const rows = cache.layers[0].xOut;
    const d01 = Math.hypot(...rows[0].map((v, j) => v - rows[1][j]));
    const d02 = Math.hypot(...rows[0].map((v, j) => v - rows[2][j]));
    check(
      "Токен в разных позициях имеет разное представление",
      d01 > 1e-6 && d02 > 1e-6,
      `‖h(кот,поз.1)−h(кот,поз.2)‖ = ${d01.toFixed(3)}`,
    );
  }

  /* 5 · causal masking: future tokens do not affect earlier outputs */
  {
    const idsA = net.encode("кот сидит на окне");
    const idsB = net.encode("кот сидит на диване");
    const a = net.forward(idsA);
    const b = net.forward(idsB);
    let maxDiff = 0;
    for (let t = 0; t < 3; t++) {
      for (let j = 0; j < a.logits[t].length; j++) {
        maxDiff = Math.max(maxDiff, Math.abs(a.logits[t][j] - b.logits[t][j]));
      }
    }
    const attn = a.layers[0].attn[0];
    const futureZero = attn.every((row, i) => row.every((v, j) => (j > i ? v === 0 : true)));
    check(
      "Causal Masking: будущие токены не влияют на прошлые",
      maxDiff < 1e-9 && futureZero,
      `макс. разница логитов первых 3 позиций: ${maxDiff.toExponential(1)}`,
    );
  }

  /* 6 · changing Wq/Wk changes the attention weights, Wv changes the attention output */
  {
    const base = net.forward(net.encode(text)).layers[0];
    const weightsChanged: string[] = [];
    const outputChanged: string[] = [];
    for (const key of ["Wq", "Wk", "Wv"] as const) {
      const clone = cloneParams(net.params);
      clone.layers[0][key] = clone.layers[0][key].map((row: number[]) => row.map((v: number) => v * 1.5 + 0.1));
      const alt = forward(clone, net.cfg, net.encode(text)).layers[0];
      let dW = 0;
      for (let h = 0; h < base.attn.length; h++)
        for (let i = 0; i < base.attn[h].length; i++)
          for (let j = 0; j < base.attn[h].length; j++)
            dW = Math.max(dW, Math.abs(base.attn[h][i][j] - alt.attn[h][i][j]));
      let dO = 0;
      for (let i = 0; i < base.O.length; i++)
        for (let j = 0; j < base.O[i].length; j++) dO = Math.max(dO, Math.abs(base.O[i][j] - alt.O[i][j]));
      if (dW > 1e-6) weightsChanged.push(key);
      if (dO > 1e-6) outputChanged.push(key);
    }
    check(
      "Wq/Wk меняют веса внимания, Wq/Wk/Wv — его выход",
      weightsChanged.join() === "Wq,Wk" && outputChanged.join() === "Wq,Wk,Wv",
      `веса: ${weightsChanged.join(", ") || "нет"}; выход: ${outputChanged.join(", ") || "нет"}`,
    );
  }

  /* 7 · changing attention changes outputs */
  {
    const before = net.forward(net.encode(text)).logits;
    const clone = cloneParams(net.params);
    clone.layers[0].Wv = clone.layers[0].Wv.map((row) => row.map((v) => v * 2));
    const after = forward(clone, net.cfg, net.encode(text)).logits;
    let d = 0;
    for (let i = 0; i < before.length; i++)
      for (let j = 0; j < before[i].length; j++) d = Math.max(d, Math.abs(before[i][j] - after[i][j]));
    check("Изменение Attention меняет выходные представления", d > 1e-6, `Δlogits = ${d.toFixed(4)}`);
  }

  /* 8 · finite-difference gradient check */
  {
    const { ids, targets } = net.pairs(text);
    const cache = net.forward(ids);
    const { grads } = backward(net.params, net.cfg, cache, targets);
    const eps = 1e-5;
    type Acc = (p: typeof net.params) => Mat | Vec;
    const spots: [string, Acc, number, number][] = [
      ["E", (p) => p.E, 3, 2],
      ["P", (p) => p.P, 2, 1],
      ["Wq", (p) => p.layers[0].Wq, 1, 3],
      ["Wk", (p) => p.layers[0].Wk, 2, 0],
      ["Wv", (p) => p.layers[0].Wv, 0, 1],
      ["Wo", (p) => p.layers[0].Wo, 3, 2],
      ["W1", (p) => p.layers[0].W1, 2, 5],
      ["W2", (p) => p.layers[0].W2, 5, 1],
      ["ln1g", (p) => p.layers[0].ln1g, 0, 0],
      ["lnfg", (p) => p.lnfg, 0, 0],
    ];
    const at = (cell: Mat | Vec, i: number, j: number): number =>
      Array.isArray(cell[0]) ? (cell as Mat)[i][j] : (cell as Vec)[i];
    const set = (cell: Mat | Vec, i: number, j: number, v: number) => {
      if (Array.isArray(cell[0])) (cell as Mat)[i][j] = v;
      else (cell as Vec)[i] = v;
    };
    const rows: string[] = [];
    let worst = 0;
    for (const [name, get, i, j] of spots) {
      const analytic = at(get(grads), i, j);
      const orig = at(get(net.params), i, j);
      set(get(net.params), i, j, orig + eps);
      const plus = lossOfParams(net, text);
      set(get(net.params), i, j, orig - eps);
      const minus = lossOfParams(net, text);
      set(get(net.params), i, j, orig);
      const numeric = (plus - minus) / (2 * eps);
      const rel = Math.abs(numeric - analytic) / Math.max(1e-6, Math.abs(numeric) + Math.abs(analytic));
      worst = Math.max(worst, rel);
      rows.push(`${name}: ${rel.toExponential(1)}`);
    }
    check(
      "Градиенты совпадают с численными (конечные разности)",
      worst < 1e-3,
      `худшее относительное расхождение ${worst.toExponential(1)} · ${rows.join(", ")}`,
    );
  }

  /* 9 · backprop changes every trainable block */
  {
    const before = cloneParams(net.params);
    net.trainOn(text);
    const blocks: [string, Mat | Vec, Mat | Vec][] = [
      ["E", before.E, net.params.E],
      ["P", before.P, net.params.P],
      ["Wq", before.layers[0].Wq, net.params.layers[0].Wq],
      ["Wk", before.layers[0].Wk, net.params.layers[0].Wk],
      ["Wv", before.layers[0].Wv, net.params.layers[0].Wv],
      ["Wo", before.layers[0].Wo, net.params.layers[0].Wo],
      ["W1", before.layers[0].W1, net.params.layers[0].W1],
      ["W2", before.layers[0].W2, net.params.layers[0].W2],
      ["ln1g", before.layers[0].ln1g, net.params.layers[0].ln1g],
      ["lnfg", before.lnfg, net.params.lnfg],
    ];
    const changed = blocks.filter(([_, a, b]) => {
      const flat = (x: Mat | Vec) => (Array.isArray(x[0]) ? (x as Mat).flat() : (x as Vec));
      const fa = flat(a);
      const fb = flat(b);
      return fa.some((v, i) => Math.abs(v - fb[i]) > 1e-12);
    });
    check(
      "Backprop обновляет все обучаемые блоки",
      changed.length === blocks.length,
      `изменились ${changed.length}/${blocks.length}: ${changed.map(([n]) => n).join(", ")}`,
    );
  }

  /* 10 · loss decreases and the model learns next-token prediction */
  {
    const learner = smallNet(11);
    const split = splitCorpus(CORPUS, 3);
    const losses: number[] = [];
    for (let e = 0; e < 30; e++) losses.push(learner.trainEpoch(split.train));
    const first = losses.slice(0, 5).reduce((a, b) => a + b, 0) / 5;
    const last = losses.slice(-5).reduce((a, b) => a + b, 0) / 5;
    const ev = learner.evaluate(split.train);
    const chance = 1 / learner.bpe.vocabSize;
    check(
      "Loss уменьшается, модель учится предсказывать следующий токен",
      last < first && ev.accuracy > chance * 2,
      `loss ${first.toFixed(3)} → ${last.toFixed(3)}, точность ${(
        ev.accuracy * 100
      ).toFixed(1)}% при случайной ${(chance * 100).toFixed(1)}%`,
    );
  }

  /* 11 · test split never updates weights */
  {
    const guard = smallNet(5);
    const split = splitCorpus(CORPUS, 9);
    const before = JSON.stringify(guard.params);
    guard.evaluate(split.test);
    guard.evaluate(split.val);
    const untouched = JSON.stringify(guard.params) === before;
    guard.trainEpoch(split.train);
    const afterTrain = JSON.stringify(guard.params) !== before;
    check(
      "Проверочная и тестовая выборки не меняют веса",
      untouched && afterTrain,
      `оценка на test/val веса не тронула: ${untouched}, обучение на train тронуло: ${afterTrain}`,
    );
  }

  /* 12 · determinism: same seed → same weights */
  {
    const a = smallNet(42);
    const b = smallNet(42);
    for (let e = 0; e < 5; e++) {
      a.trainEpoch(CORPUS);
      b.trainEpoch(CORPUS);
    }
    const same = JSON.stringify(a.params) === JSON.stringify(b.params);
    const c = smallNet(43);
    for (let e = 0; e < 5; e++) c.trainEpoch(CORPUS);
    const different = JSON.stringify(a.params) !== JSON.stringify(c.params);
    check(
      "Одинаковый seed воспроизводит одинаковые веса",
      same && different,
      `seed 42 = seed 42: ${same}, seed 43 отличается: ${different}`,
    );
  }

  /* 13 · generation: greedy is deterministic, sampling stays in vocab */
  {
    const gen = smallNet(7);
    const g1 = gen.generate("кот сидит", 5, "greedy");
    const g2 = gen.generate("кот сидит", 5, "greedy");
    const s = gen.generate("кот сидит", 5, "sample", 1, 5);
    const inVocab = s.ids.every((id) => id >= 0 && id < gen.bpe.vocabSize);
    check(
      "Генерация: greedy детерминирован, выборка остаётся в словаре",
      JSON.stringify(g1.ids) === JSON.stringify(g2.ids) && inVocab,
      `greedy: «${gen.decode(g1.ids)}», sample: «${gen.decode(s.ids)}»`,
    );
  }

  /* 14 · trace numbers are real: loss recomputed from trace matches */
  {
    const t = net.trace(text);
    const { ids, targets } = net.pairs(text);
    const cache = net.forward(ids);
    const recomputed = lossOf(cache, targets);
    check(
      "Числа в трассировке соответствуют прямому вычислению",
      Math.abs(recomputed - t.loss) < 1e-9 && t.probs.length === ids.length,
      `loss из трассы ${t.loss.toFixed(6)}, пересчёт ${recomputed.toFixed(6)}`,
    );
  }

  /* 15 · BPE normalization and visible UNK */
  {
    const bpe = trainBpe(CORPUS, 96);
    const normalized = bpeEncode(bpe, "КОТ");
    const unknown = bpeEncode(bpe, "🚀");
    const unkId = bpe.vocab.get(UNK)!;
    check(
      "BPE: регистр нормализуется, UNK не теряется при декодировании",
      bpeDecode(bpe, normalized) === "кот" && unknown.includes(unkId) && bpeDecode(bpe, unknown).includes(UNK),
      `«КОТ» → «${bpeDecode(bpe, normalized)}», «🚀» → «${bpeDecode(bpe, unknown)}»`,
    );
  }

  /* 16 · inference prefix must not include EOS */
  {
    const inference = smallNet();
    const prefix = inference.encodePrefix("кот сидит");
    const distribution = inference.nextDistribution("кот сидит");
    const cache = inference.forward(prefix);
    const sameIds = JSON.stringify(prefix) === JSON.stringify(distribution.ids);
    let maxDiff = 0;
    const last = cache.probs.length - 1;
    for (let j = 0; j < cache.probs[last].length; j++) {
      maxDiff = Math.max(maxDiff, Math.abs(cache.probs[last][j] - distribution.probs[j]));
    }
    const eos = inference.bpe.vocab.get(EOS)!;
    const bos = inference.bpe.vocab.get(BOS)!;
    check(
      "Инференс: префикс не содержит EOS и совпадает с direct forward",
      sameIds && prefix[0] === bos && !prefix.includes(eos) && maxDiff < 1e-12,
      `ids ${distribution.ids.join(",")}, максимальная разница ${maxDiff.toExponential(1)}`,
    );
  }

  /* 17 · long context uses the recent window and direct forward is safe */
  {
    const longNet = new GPTNet(
      { ...DEFAULT_GPT, dModel: 8, nHeads: 2, nLayers: 1, dFF: 16, maxLen: 4, seed: 7 },
      trainBpe(CORPUS, 96),
    );
    const longText = "кот сидит на окне";
    const expectedPrefix = recentWindow(longNet.encodePrefix(longText), 4);
    const distribution = longNet.nextDistribution("кот сидит на окне");
    const over = longNet.forward(longNet.encode(longText));
    const expectedOver = recentWindow(longNet.encode(longText), 4);
    const finite = over.probs.every((row) => row.every((v) => Number.isFinite(v)));
    check(
      "Длинный контекст: используются последние токены, over-max forward не падает",
      JSON.stringify(distribution.ids) === JSON.stringify(expectedPrefix) &&
        JSON.stringify(over.ids) === JSON.stringify(expectedOver) && finite,
      `префикс [${distribution.ids.join(",")}], forward [${over.ids.join(",")}]`,
    );
  }

  /* 18 · extreme masks and logits remain exact */
  {
    const rows = softmaxRows([
      [0, -Infinity, -Infinity],
      [1000, 0, -Infinity],
      [Infinity, -Infinity, 1],
      [-Infinity, -Infinity, -Infinity],
    ]);
    const ok = rows[0][0] === 1 && rows[0][1] === 0 && rows[0][2] === 0 &&
      rows[1][2] === 0 && rows[2][0] === 1 && rows[2][1] === 0 &&
      rows[3].every((v) => v === 0) && rows.flat().every(Number.isFinite);
    check(
      "Softmax: extreme и masked logits не дают NaN или будущее внимание",
      ok,
      JSON.stringify(rows),
    );
  }

  /* 19 · TinyNet evaluation is read-only, including OOV input */
  {
    const tiny = new TinyNet(["a", "b"], 7);
    tiny.learn("кот");
    const before = tiny.snapshot();
    const result = tiny.evaluate([{ id: "oov", text: "совсем незнакомое", label: "a" }]);
    const encoded = tiny.encode("совсем незнакомое");
    check(
      "Eval не меняет веса, словарь и RNG; OOV использует UNK",
      before === tiny.snapshot() && result.n === 1 && encoded.every((t) => t.oov),
      `словарь ${tiny.invVocab.length}, n=${result.n}`,
    );
  }

  /* 20 · invalid labels and zero-gradient clipping */
  {
    const tiny = new TinyNet(["a", "b"], 7);
    let invalidRejected = false;
    try {
      tiny.forwardTrace("кот", "not-a-class");
    } catch {
      invalidRejected = true;
    }
    const zero: Gradients = {
      dW1: zeros2(tiny.W1.length, tiny.W1[0].length),
      db1: Array(tiny.b1.length).fill(0),
      dW2: zeros2(tiny.W2.length, tiny.W2[0].length),
      db2: Array(tiny.b2.length).fill(0),
      dE: new Map(),
    };
    // Force the old weight-clipping branch to be relevant: a zero gradient
    // must not rescale even these deliberately large weights.
    tiny.W1 = tiny.W1.map((row) => row.map(() => 2));
    const before = JSON.stringify([tiny.E, tiny.W1, tiny.b1, tiny.W2, tiny.b2]);
    const steps = tiny.steps;
    tiny.apply(zero);
    check(
      "Неверная метка отклоняется; zero gradient — настоящий no-op",
      invalidRejected && before === JSON.stringify([tiny.E, tiny.W1, tiny.b1, tiny.W2, tiny.b2]) && tiny.steps === steps,
      `invalidRejected=${invalidRejected}, steps=${tiny.steps}`,
    );
  }

  /* 21 · unknown current phrase remains in example space */
  {
    const tiny = new TinyNet(["a", "b"], 7);
    const current = tiny.forwardTrace("неизвестная фраза", "a");
    const points = exampleSpace(tiny, [], current);
    check(
      "3D-пространство не теряет фразу с OOV-токенами",
      points.length === 1 && points[0].extra,
      `точек ${points.length}, extra=${points[0]?.extra}`,
    );
  }

  /* 22 · TinyNet checkpoint resumes exactly */
  {
    const a = new TinyNet(["a", "b"], 7);
    a.trainOne("кот", "a");
    const raw = a.snapshot();
    const b = new TinyNet(["x"], 99);
    b.restore(raw);
    const restoredExactly = b.snapshot() === raw;
    a.trainOne("собака", "b");
    b.trainOne("собака", "b");
    check(
      "Чекпоинт TinyNet восстанавливает веса, vocab и RNG",
      restoredExactly && a.snapshot() === b.snapshot(),
      `restored=${restoredExactly}, steps ${a.steps}/${b.steps}`,
    );
  }

  /* 23 · GPT checkpoint resumes Adam and sampling RNG exactly */
  {
    const a = smallNet(7);
    a.trainOn("кот сидит");
    const raw = a.snapshot();
    const b = smallNet(99);
    b.bpe = trainBpe(["совсем другой корпус"], 32);
    b.restore(raw);
    const restoredExactly = b.snapshot() === raw;
    a.trainOn("собака бежит");
    b.trainOn("собака бежит");
    const sameParams = JSON.stringify(a.params) === JSON.stringify(b.params);
    const sameAdam = JSON.stringify(a.adam) === JSON.stringify(b.adam);
    const ga = a.generate("кот", 4, "sample");
    const gb = b.generate("кот", 4, "sample");
    check(
      "Чекпоинт GPT восстанавливает Adam и RNG продолжения",
      restoredExactly && sameParams && sameAdam && a.steps === b.steps && JSON.stringify(ga) === JSON.stringify(gb),
      `restored=${restoredExactly}, params=${sameParams}, adam=${sameAdam}, steps=${a.steps}/${b.steps}`,
    );
  }

  /* 24 · split has no duplicate leakage and empty metrics are honest */
  {
    const split = splitCorpus(["a", "a", "A", "b", "c", "d"], 3);
    const all = [...split.train, ...split.val, ...split.test];
    const noOverlap = new Set(all).size === all.length;
    const empty = splitCorpus([], 3);
    const emptyEval = smallNet().evaluate(empty.train);
    check(
      "Split исключает дубликаты; пустая выборка даёт NaN, не ноль",
      noOverlap && split.val.length > 0 && split.test.length > 0 &&
        empty.train.length === 0 && Number.isNaN(emptyEval.loss) && Number.isNaN(emptyEval.accuracy) && emptyEval.n === 0,
      `train/val/test ${split.train.length}/${split.val.length}/${split.test.length}, empty n=${emptyEval.n}`,
    );
  }

  /* 25 · diagnostics cover biases, norms and final normalization */
  {
    const diagnostic = smallNet();
    const pairs = diagnostic.pairs("кот сидит");
    const cache = diagnostic.forward(pairs.ids);
    const { grads } = backward(diagnostic.params, diagnostic.cfg, cache, pairs.targets);
    const norms = gradNorms(grads);
    const preview = previewUpdate(diagnostic, "кот сидит");
    const gradKeys = Object.keys(norms);
    const deltaKeys = Object.keys(preview.deltas);
    const gradComplete = ["Q,K,V · смещения", "выход внимания · смещение", "FFN · смещения", "нормы"]
      .every((part) => gradKeys.some((key) => key.includes(part)));
    const deltaComplete = ["Q,K,V · смещения", "выход внимания · смещение", "FFN · смещения", "нормы", "финальная нормализация"]
      .every((part) => deltaKeys.some((key) => key.includes(part)));
    check(
      "Диагностика включает смещения, нормы и финальную нормализацию",
      gradComplete && deltaComplete,
      `градиентных групп ${gradKeys.length}, delta-групп ${deltaKeys.length}`,
    );
  }

  /* 26 · lr-only changes and non-finite formatting */
  {
    const lrOnly = isStructuralGPTConfigChange(DEFAULT_GPT, { ...DEFAULT_GPT, lr: 0.02 });
    const shape = isStructuralGPTConfigChange(DEFAULT_GPT, { ...DEFAULT_GPT, dModel: 24 });
    check(
      "Изменение только lr не сбрасывает модель; NaN/∞ видимы",
      !lrOnly && shape && fmt(NaN) === "NaN" && fmt(Infinity) === "∞" && fmt(-Infinity) === "−∞",
      `lrOnly structural=${lrOnly}, shape structural=${shape}`,
    );
  }

  /* 27 · reported loss is the mean over positions, not the last position */
  {
    const meanTrace = net.trace(text);
    const perPosition = meanTrace.targets.map((target, i) =>
      -Math.log(Math.max(1e-12, meanTrace.probs[i][target] ?? 1e-12)),
    );
    const mean = perPosition.reduce((a, b) => a + b, 0) / perPosition.length;
    check(
      "Loss в trace — среднее по позициям, а не последняя позиция",
      perPosition.length > 0 && Math.abs(mean - meanTrace.loss) < 1e-9,
      `среднее ${mean.toFixed(6)}, trace ${meanTrace.loss.toFixed(6)}`,
    );
  }

  void trace;
  return out;
}
