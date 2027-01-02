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

Те же математические тесты доступны в интерфейсе: **Подробная лаборатория → Тесты →
Запустить тесты**. Браузерные сценарии дополнительно проверяются в Playwright: стартовый
раздел и порядок, simultaneous text/3D, mobile/fullscreen, синхронный выбор токена,
оба training потока, preview/apply и отсутствие training-операций в inference.

## Пять разделов и начальный экран

Главный экран открывает **1. Обучение**. Порядок навигации фиксирован:

1. **Обучение** — реальный training cycle;
2. **Использование модели** — только forward/inference;
3. **Понимание текста** — текст → токены → векторы → Transformer → вероятности;
4. **Сравнение** — обучение и использование;
5. **Эксперимент — запоминание и обобщение** — train/holdout/novel.

Сквозная фраза по умолчанию: **«Кот сидит на окне»**. Регистр сохраняется в исходном
тексте и подписи, а BPE нормализует его так же, как и обучающий корпус. Входной текст
можно изменить; токены, ID, embeddings, positional vectors, attention и predictions
пересчитываются живой моделью.

### Общий layout

Во всех пяти учебных разделах на desktop explanation находится слева (37,5% ширины),
а интерактивная 3D-модель — справа (62,5%). Обе части видны одновременно; страница не
прокручивается вниз за моделью. Длинные данные и элементы управления имеют собственную
прокрутку левой панели.

На смартфоне Explanation и управление идут компактно, а 3D-сцена расположена сразу после
заголовка раздела, поэтому канвас доступен без долгого прокручивания. Кнопка fullscreen
открывает larger canvas; Escape или «К объяснению» возвращает к тому же шагу, выбранному
току и состоянию модели.

## 1. «Обучение»

В уроке сохранены два независимых потока, встречающиеся только в Loss:

```
A: текст → tokens → IDs → E[id] + P[pos] → Transformer → probabilities ─┐
                                                                         ├→ Loss → Backpropagation → Adam
B: видимый обучающий пример → target → отдельный жёлтый маршрут ──────────┘
```

- Голубой цвет — вход и prediction; жёлтый — обучающий пример и target; зелёный —
  error, gradients и Adam.
- В Three.js есть отдельный узел **«Обучающий пример»**. Жёлтый маршрут начинается
  от него, проходит через Target и встречается с prediction только в Loss. Target
  не добавляется во вход Transformer для собственного предсказания.
- Target provenance показывает исходную фразу, exact input prefix, позицию target,
  ID и реальную вероятность/loss для каждого target.
- **Простой уровень** показывает один next-token prediction, его target и Loss.
- **Полный уровень** показывает сдвинутую последовательность по всем целевым
  позициям: input prefix/IDs, separate target, p(target), Lₜ, средний Loss,
  реальные градиенты и параметры до/после Adam.
- `captureTrainingCycle`, `contentPairs`, `previewUpdatePairs`, `forward`,
  `backward` и `adamStep` остаются реальным вычислительным ядром.
- **Preview** выполняет один Adam-шаг на клонированных параметрах и клонированном
  состоянии Adam; live-параметры не изменяются.
- **«Применить Adam-шаг»** выполняет одно реальное обновление live-модели и показывает
  parameters до/после и predictions до/после. Улучшение каждой отдельной вероятности
  не гарантируется.
- Отдельная панель запускает несколько эпох только на train-corpus; val/test
  используются для read-only оценки.

## 2. «Использование модели»

Отдельный раздел содержит только один голубой forward-поток:

```
текст → токенизация → ID → E[id] + P[pos] → Transformer → probabilities
```

В нём нет target, Loss, Backpropagation, Adam и обновления весов. Causal mask
запрещает future tokens. Forward и generation не изменяют live-параметры или training
step counter. Переключатель training/inference внутри урока обучения по-прежнему
доступен только там, где обучение действительно разрешено.

## 3. «Понимание текста»

Шесть последовательных этапов для сквозной фразы:

1. исходный текст;
2. фактическая BPE-токенизация, ID и выбор токена;
3. реальные `E[id]`, `P[pos]` и их сумма `E + P`;
4. Q/K/V, causal mask и интерактивная тепловая карта attention;
5. Transformer: attention, residual connections, LayerNorm и FFN;
6. реальные вероятности следующего токена и generation.

Есть три уровня объяснения: **Объяснить проще**, **Показать подробнее** и
**Показать формулу**, а также previous/next. Переход шага обновляет объяснение,
выделение 3D-блока, камеру и анимацию. Два explanation-шага Transformer явно
сопоставлены с одним 3D-блоком; следующий токен открывает пятый блок.

### Сквозная синхронизация токена

Одна постоянная фиолетовая метка выбранного токена используется в:

- исходной фразе — слово можно нажать;
- кнопках токенов и их реальных ID;
- 3D-блоках токенов и матрице embedding rows;
- attention rows/columns;
- панели `E[id] → P[pos] → E+P` с реальными числами.

Клик по 3D-блоку открывает соответствующее объяснение. Условные числа помечены
отдельно как **Условная иллюстрация**; значения модели помечены как
**Реальное вычисление модели**.

## 4. «Сравнение»

Сравнительная таблица разделяет inference и training. Кнопки проверки запускают
реальный forward/generation или одно training-обновление и показывают фактические
результаты:

- inference не вызывает target, loss, backward или Adam;
- inference не изменяет веса и training step counter;
- training изменяет веса и увеличивает счётчик ровно на одно обновление.

3D-схема справа также переключается между одним inference-потоком и двумя
training-потоками с target provenance. Клик по 3D-блоку открывает объяснение
выбранного stage.

## 5. «Эксперимент — запоминание и обобщение»

Независимая маленькая модель обучается на редактируемых наборах (одна фраза на строку):

- **train:** `кот ловит мышь`, `кот ловит рыбу`, `собака ловит мяч`, `собака ловит палку`;
- **holdout:** `кот ловит мяч`, `собака ловит мышь`;
- **novel:** `кот ловит палку`, `собака ловит рыбу`.

BPE обучается, а все обновления весов используют только train. Holdout и novel
участвуют только в read-only evaluation. Нормализованные дубликаты и overlap между
наборами отклоняются. Интерфейс показывает реальные loss/accuracy-графики, отдельные
target/top-1 predictions и осторожную интерпретацию без утверждений о человеческом
понимании.

3D в этом разделе показывает живую модель и сквозную фразу из шапки; metrics эксперимента
вычисляются независимой моделью `result.net` и явно подписаны как separate run.

## Углублённая 3D-схема

Сохранена Five-block Three.js сцена и её анимации:

- пять forward-блоков: текст, токены, векторы, Transformer, следующий токен;
- в training добавлены «Обучающий пример», Target, Loss, Backprop и Adam;
- вращение через OrbitControls, колесо и кнопки zoom +/−/сброс;
- воспроизведение/пауза, предыдущий/следующий шаг;
- выбор токена и attention head;
- реальные E/P/E+P, Q/K/V, causal attention, FFN, вероятности и нормы градиента;
- отдельная интерактивная `DataFlowDiagram` с provenance;
- compact fullscreen без remount и потери текущего шага.

## Пометки достоверности чисел

- **Реальное вычисление модели** — значение получено текущим forward/backward/evaluation;
- **Учебное упрощение** — объяснение или интерпретация, а не новая метрика;
- **Условная иллюстрация** — например, формат вектора `[0.25, −0.41, 0.83, 0.12]`,
  который не выдаётся за результат модели.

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

Реализованы deterministic BPE с нормализацией регистра и `ё`, обучаемые embedding
и positional matrices, multi-head causal attention, FFN, residual connections,
LayerNorm, cross-entropy, analytic backpropagation, Adam с bias correction,
greedy/sampled generation и checkpoint `snapshot()`/`restore()`.

По умолчанию основная модель: `d_model=16`, 2 heads, 1 layer, FFN 32, контекст 16,
словарь до 128 токенов, Adam, seed 7. Архитектура и corpus доступны в Detailed Lab.

## Автоматические тесты

Набор `src/sim/tests.ts` содержит **31 проверку** и проходит в Node и панели лаборатории.
Помимо BPE, causal mask, attention, численных градиентов, backprop, generation и
checkpoint, проверяются:

- content target отделён от prediction, а live-веса не меняются при capture;
- каждый target имеет exact source prefix и позицию в обучающем примере;
- Adam preview совпадает с реальным `trainPairs` update;
- inference/generation сохраняют веса и step counter;
- generalization experiment использует train-only BPE и read-only evaluation;
- holdout/novel symbols не попадают в train-only BPE;
- normalized overlap и duplicate phrases отклоняются.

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
    tests.ts         31 автоматическая проверка
  ui/
    LearningHome.tsx       главный экран, порядок пяти режимов и общие state
    LessonWorkspace.tsx    общий explanation/3D layout
    TokenSyncBar.tsx       исходная фраза, ID, E/P/E+P и выбор токена
    StageExplanation.tsx   объяснение выбранного 3D-блока
    LearningJourney.tsx    пошаговый путь понимания текста/inference
    TrainingJourney.tsx    два уровня и реальный training cycle
    DataFlowDiagram.tsx    два потока при обучении, один при inference
    ModeComparison.tsx     inference/training сравнение и live checks
    GeneralizationExperiment.tsx
    SceneExplorer.tsx      данные и контролы 3D-схемы
    LearningUI.tsx         объяснения, badges и реальные графики
    MatrixTable.tsx        числовые таблицы с выбранными row/column
  scene/
    TransformerScene.tsx   Five-block Three.js scene и training flows
  three/
    textures.ts            подписи и текстуры для 3D-блоков
scripts/run-tests.ts     запуск тестов в Node
```

## Ограничения

- Это учебная модель с небольшим числом параметров, не полномасштабный GPT или ChatGPT.
- Attention — механическая операция взвешивания, а не буквальное понимание языка.
- GELU использует tanh-аппроксимацию, как в GPT-2.
- Обучение выполняется онлайн по одному тексту за шаг, без мини-батчей.
- На крошечном корпусе возможно переобученность; holdout/novel loss может расти — это
  честный результат, а не ошибка графика.
- После короткого обучения генерация может давать бессвязный текст.
- Эксперимент показывает только наблюдаемые результаты конкретного корпуса и запуска;
  он не доказывает понимание текста как человек.
