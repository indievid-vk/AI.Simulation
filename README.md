# Transformer Studio: интерактивный учебный тренажёр

Учебный симулятор реального небольшого Transformer на русском языке. Проект не заменяет
вычислительную основу декоративной анимацией: BPE, forward, causal attention, backward,
Adam, generation и evaluation выполняются настоящим кодом модели.

## Публичный доступ

- Репозиторий: https://github.com/indievid-vk/AI.Simulation
- Онлайн-версия: https://indievid-vk.github.io/AI.Simulation/

Для публикации через GitHub Pages включите **Settings → Pages → Build and deployment →
Source → GitHub Actions**. Workflow `.github/workflows/deploy.yml` соберёт `dist` и опубликует
один автономный `index.html`.

## Запуск и проверка

```bash
npm install
npm run dev
npx tsc --noEmit
npm run build

# математические и учебные проверки в Node
./node_modules/.bin/esbuild scripts/run-tests.ts --bundle --platform=node --outfile=/tmp/tests.mjs
node /tmp/tests.mjs
```

Те же тесты доступны в интерфейсе: **Подробная лаборатория → Тесты → Запустить тесты**.

## Что теперь умеет тренажёр

Главный экран содержит четыре небольших режима, чтобы не перегружать начальный экран.
Входной текст можно изменить; токены, векторы, attention и predictions пересчитываются
живой моделью.

### 1. «Как нейросеть понимает текст?»

Шесть последовательных этапов для фразы **«кот сидит на окне»**:

1. исходный текст;
2. анимированная BPE-токенизация, ID и выбор токена;
3. реальные `E[id]`, `P[pos]` и их сумма `E + P`;
4. Q/K/V, causal mask, интерактивная тепловая карта и выбор attention head;
5. Transformer blocks: attention, residual connections, LayerNorm и FFN;
6. реальные вероятности следующего токена и generation.

У каждого этапа есть **Объяснить проще**, **Показать подробнее**, **Показать формулу**,
а также previous/next. Сначала идёт простое объяснение, затем научный термин и только
потом математика.

### 2. «Как нейросеть обучается?»

В режиме обучения схема показывает два независимых потока, которые встречаются
только в Loss:

```
A: текст → токенизация → векторы → Transformer → prediction ─┐
                                                             ├→ Loss → backpropagation → Adam
B: обучающая выборка → target → отдельный жёлтый маршрут ────┘
```

В режиме **«Использование модели»** остаётся только один голубой поток:

```
текст → токенизация → векторы → Transformer → предсказание
```

Loss, Backpropagation, Adam и правильный ответ в нём отсутствуют. Переключатель
перестраивает не только подписи, но и сам набор вычислений: в inference не вызывается
dаже training preview на клоне.

- Сначала forward получает только input IDs и формирует prediction.
- Target извлекается после prediction и хранится отдельно; он не попадает в inference-flow.
- Нажатие на жёлтый target показывает обучающий пример, полную content-последовательность,
  позицию target и exact input prefix, который использовался для его предсказания.
- Цвета потоков: голубой — вход и prediction, жёлтый — правильный ответ, зелёный —
  ошибка, градиенты и обновление параметров.
- Видимый учебный цикл использует content next-token пары без служебного `<eos>` в последней
  цели. Обычный API модели по-прежнему поддерживает полную последовательность с EOS.
- **Preview** выполняет один реальный Adam-шаг на клонированных параметрах и клонированном
  состоянии Adam; live-веса не изменяются.
- **Применить этот Adam-шаг** выполняет тот же update на live-модели через `trainPairs`.
- Можно показать градиенты по блокам, изменения весов, loss до/после и predictions до/после.
- Отдельная панель запускает несколько эпох только на train-corpus и показывает реальные
  train/val/test loss-графики.

### 3. «Обучение и использование модели»

Сравнительная таблица явно разделяет inference и training. Кнопки проверки запускают
реальный forward/generation или одно training-обновление и показывают фактические результаты:

- inference не вызывает target, loss, backward или Adam;
- inference не изменяет веса и training step counter;
- training изменяет веса и увеличивает счётчик шагов ровно на одно обновление.

### 4. Эксперимент «Запоминание и ограниченное обобщение»

Независимая маленькая модель обучается на следующих наборах (одна фраза на строку,
редактируются в интерфейсе):

- **train:** `кот ловит мышь`, `кот ловит рыбу`, `собака ловит мяч`, `собака ловит палку`;
- **holdout:** `кот ловит мяч`, `собака ловит мышь`;
- **novel:** `кот ловит палку`, `собака ловит рыбу`.

BPE обучается, а все обновления весов используют только train. Holdout и novel участвуют
только в read-only evaluation. Нормализованные дубликаты и overlap между наборами отклоняются.
Эксперимент использует согласованный content next-token objective во всех наборах.

Интерфейс показывает реальные loss и accuracy-графики по эпохам, показатели каждого набора,
отдельные target/top-1 predictions и осторожную интерпретацию без утверждений о
человеческом понимании.

## Углублённая 3D-схема

Существующая Five-block Three.js сцена сохранена и расширена:

- пять интерактивных блоков: текст, токены, векторы, Transformer, следующий токен;
- вращение через OrbitControls, колесо и плавные кнопки zoom +/−/сброс;
- воспроизведение/пауза, следующий и предыдущий шаг;
- выбор токена и attention head;
- реальные E/P/E+P, Q/K/V, causal attention, FFN, вероятности и норма градиента;
- переключатель «Обучение» / «Использование модели» перестраивает схему данных;
- отдельная интерактивная `DataFlowDiagram` показывает два потока при обучении и один при inference;
- predictions до/после обновления и реальные градиенты показываются отдельно.

Числа на 3D-подписях и в панели данных — реальные значения текущего forward. Визуальные
упрощения помечаются отдельно. На мобильном схема перестраивается вертикально, без
горизонтальной прокрутки страницы.

## Пометки достоверности чисел

В интерфейсе используются три явные метки:

- **Реальное вычисление модели** — значение получено текущим forward/backward/evaluation;
- **Учебное упрощение** — объяснение или интерпретация, а не новая метрика;
- **Условная иллюстрация** — например, формат вектора `[0.25, −0.41, 0.83, 0.12]`, который
  не выдаётся за результат модели.

## Архитектура и математика

```
текст → BPE-токены → ID → E[id] + P[pos] → [Transformer блок × N] → logits → softmax
```

Pre-norm блок:

```
x = x + MultiHeadAttention(LayerNorm(x))     # causal self-attention
x = x + FFN(LayerNorm(x))                    # Linear → GELU → Linear
h = LayerNorm(x)
logits = h · Eᵀ                              # связанный выходной слой
```

Реализованы:

- детерминированный BPE с нормализацией регистра и `ё`, маркером `Ġ` и видимым `<unk>`;
- обучаемые embedding и positional matrices;
- multi-head Q/K/V attention с causal mask;
- FFN, residual connections и LayerNorm;
- cross-entropy и token accuracy;
- analytic backpropagation для всех параметров;
- Adam с bias correction;
- greedy и sampled generation с temperature/top-k;
- checkpoint `snapshot()`/`restore()` с weights, BPE, Adam state и RNG.

По умолчанию основная модель: `d_model=16`, 2 heads, 1 layer, FFN 32, контекст 16,
словарь до 128 токенов, Adam, seed 7. Архитектура и corpus доступны в Detailed Lab.

## Результаты тестов: 31/31

Набор проходит в Node и в панели лаборатории. Помимо прежних проверок BPE, causal mask,
attention, численных градиентов, backprop, generation и checkpoint, добавлены проверки:

- content target отделён от prediction, а live-веса не меняются при capture;
- каждый target имеет exact source prefix и позицию в обучающем примере;
- Adam preview совпадает с реальным `trainPairs` update;
- inference/generation сохраняют веса и step counter;
- generalization experiment использует train-only BPE и read-only evaluation;
- символы holdout/novel, отсутствующие в train, не попадают в BPE;
- normalized overlap и duplicate phrases отклоняются.

## Результаты одного deterministic experiment

Команда эквивалентна UI: `seed=7`, `20` эпох, маленькая модель `d_model=8`, 2 heads,
1 layer, FFN 16, learning rate `0.02`. Accuracy считается по content-токенам.

| Набор | Фраз | Content-токенов | Loss | Accuracy |
|---|---:|---:|---:|---:|
| train | 4 | 12 | 0.481702 | 0.666667 |
| holdout | 2 | 6 | 2.250250 | 0.500000 |
| novel | 2 | 6 | 2.024682 | 0.500000 |

Train loss заметно ниже holdout/novel, а вероятности target на новых комбинациях низкие.
Это наблюдаемый признак запоминания отдельных связей в этом маленьком запуске; он не
dоказывает человеческое понимание и не является универсальным выводом о модели. UI
пересчитывает таблицу и объяснение после каждого нового запуска.

## Структура проекта

```
src/
  sim/
    math.ts          базовая линейная алгебра
    linalg.ts        матричные операции, LayerNorm, GELU, softmax
    bpe.ts           BPE-токенизация и декодирование
    transformer.ts   Transformer: forward, backprop, Adam, обучение, генерация
    flow.ts          target-free inference values для схем
    learning.ts      training snapshots и generalization experiment
    parameters.ts    живые параметры и их подсчёт
    corpus.ts        учебный корпус
    tests.ts         31 автоматическая проверка
  ui/
    LearningHome.tsx       главный экран и навигация режимов
    LearningJourney.tsx    пошаговый путь понимания текста
    TrainingJourney.tsx    два режима: training и inference
    DataFlowDiagram.tsx    два потока при обучении, один при использовании
    ModeComparison.tsx     inference/training сравнение и live checks
    GeneralizationExperiment.tsx
    SceneExplorer.tsx      данные и контролы 3D-схемы
    LearningUI.tsx         объяснения, badges и реальные графики
    TransformerLab.tsx     Detailed Lab и старые полные тензоры
    MatrixTable.tsx        числовые таблицы
  scene/
    TransformerScene.tsx   Five-block Three.js scene
    Flows.tsx              анимированные соединители
  three/
    textures.ts            подписи и текстуры для 3D-блоков
scripts/run-tests.ts     запуск тестов в Node
```

## Ограничения

- Это учебная модель с небольшим числом параметров, не полномасштабный GPT.
- GELU использует tanh-аппроксимацию, как в GPT-2.
- Обучение выполняется онлайн по одному тексту за шаг, без мини-батчей.
- На крошечном корпусе возможно переобученность; holdout/novel loss может расти — это
  честный результат, а не ошибка графика.
- После короткого обучения генерация может давать бессвязный текст.
- Эксперимент показывает только наблюдаемые результаты конкретного корпуса и запуска;
  он не доказывает понимание текста как человек.
