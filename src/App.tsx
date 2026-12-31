import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { NeuralScene } from "./scene/NeuralScene";
import { Stepper, Telemetry, MAX_EPOCHS_EXPORT } from "./ui/Overlay";
import { Studio } from "./ui/Studio";
import { Inspector } from "./ui/Inspector";
import { GptPipeline, Pipeline } from "./ui/Pipeline";
import { GptStudio } from "./ui/GptStudio";
import { GPT_STEPS, TransformerLab, type HistoryPoint } from "./ui/TransformerLab";
import { SpaceWindow } from "./ui/SpaceWindow";
import { NeuronWindow } from "./ui/NeuronWindow";
import { STAGES } from "./data/stages";
import { focusCheckpoint, focusFor, homeView, type Vec3 } from "./scene/layout";
import {
  TinyNet,
  exampleSpace,
  liveCaption,
  pca2,
  uid,
  type EmbedPoint,
  type Example,
  type SpacePoint,
  type Trace,
} from "./sim/engine";
import { DEFAULT_PRESET, type Preset } from "./sim/presets";
import { trainBpe } from "./sim/bpe";
import {
  DEFAULT_GPT,
  GPTNet,
  isStructuralGPTConfigChange,
  splitCorpus,
  type GPTConfig,
  type GPTTrace,
  type SplitData,
} from "./sim/transformer";
import { DEFAULT_CORPUS } from "./sim/corpus";
import { argmax, fmt } from "./sim/math";
import { GlossaryProvider, Rich } from "./ui/Terms";

type ViewKey = { pos: Vec3; target: Vec3; k: string };
type Mode = "run" | "train";
type AppMode = "mlp" | "gpt";

/** 3D block id → lab step (0..17) */
const BLOCK_TO_STEP: Record<number, number> = { 1: 0, 2: 1, 3: 3, 4: 6, 5: 12, 6: 15, 7: 16, 8: 17 };

const RUN_PATH = [0, 1, 2, 3, 4, 7];
const TRAIN_PATH = [0, 1, 2, 3, 4, 5, 6];
const CKPT_STEP = 7;
const INITIAL_GPT_SPLITS = splitCorpus(DEFAULT_CORPUS, DEFAULT_GPT.seed);

export default function App() {
  const netRef = useRef<TinyNet | null>(null);
  if (!netRef.current) {
    netRef.current = new TinyNet(DEFAULT_PRESET.classes, 7);
    // fill the vocabulary before the first render, so example vectors exist right away
    for (const ex of DEFAULT_PRESET.examples) netRef.current.learn(ex.text);
  }

  const [presetId, setPresetId] = useState(DEFAULT_PRESET.id);
  const [classes, setClasses] = useState<string[]>(DEFAULT_PRESET.classes);
  const [dataset, setDataset] = useState<Example[]>(() =>
    DEFAULT_PRESET.examples.map((e) => ({ ...e })),
  );
  const [phrase, setPhrase] = useState(DEFAULT_PRESET.seedPhrase);
  const [label, setLabel] = useState(DEFAULT_PRESET.seedLabel);

  const [selected, setSelected] = useState<number | null>(null);
  /** the big window of step 3 / 4 was closed by the user */
  const [windowClosed, setWindowClosed] = useState(false);
  const [hovered, setHovered] = useState<number | null>(null);
  const [running, setRunning] = useState(false);
  const [finished, setFinished] = useState(false);
  const [step, setStep] = useState(0);
  const [epoch, setEpoch] = useState(0);
  const [history, setHistory] = useState<number[]>([]);
  const [focus, setFocus] = useState<ViewKey>(() => ({ ...homeView(), k: "home" }));
  const [showHelp, setShowHelp] = useState(true);
  const [studioOpen, setStudioOpen] = useState(true);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [after, setAfter] = useState<Trace | null>(null);
  const [applied, setApplied] = useState(false);
  const [acc, setAcc] = useState(0);
  const [meanLoss, setMeanLoss] = useState(1.1);
  const [speed, setSpeed] = useState(1);
  const speedRef = useRef(1);
  speedRef.current = speed;

  /* ------------------------------------------------------- GPT mode ----- */
  const [appMode, setAppMode] = useState<AppMode>("mlp");
  const gptRef = useRef<GPTNet | null>(null);
  if (!gptRef.current) {
    // Learn the tokenizer only from train; val/test must not shape the vocabulary.
    gptRef.current = new GPTNet(DEFAULT_GPT, trainBpe(INITIAL_GPT_SPLITS.train, 128));
  }
  const [gptCfg, setGptCfg] = useState<GPTConfig>(DEFAULT_GPT);
  const [gptCorpus, setGptCorpus] = useState<string[]>(DEFAULT_CORPUS);
  const [gptSplits, setGptSplits] = useState<SplitData>(INITIAL_GPT_SPLITS);
  const [gptHistory, setGptHistory] = useState<HistoryPoint[]>([]);
  const [gptEpoch, setGptEpoch] = useState(0);
  const [gptText, setGptText] = useState("кот сидит на");
  const [gptStep, setGptStep] = useState(0);
  const [labOpen, setLabOpen] = useState(false);
  const [gptVersion, setGptVersion] = useState(0);
  const gptEpochRef = useRef(0);
  const gptSplitsRef = useRef(gptSplits);
  gptSplitsRef.current = gptSplits;

  const epochRef = useRef(0);
  const stepRef = useRef(0);
  const cursorRef = useRef(0);
  const pathRef = useRef<number[]>(RUN_PATH);
  const modeRef = useRef<Mode>("run");
  const exIndexRef = useRef(0);
  const down = useRef({ x: 0, y: 0 });
  const runningRef = useRef(false);
  const appliedRef = useRef(false);
  const traceRef = useRef<Trace | null>(null);
  const datasetRef = useRef(dataset);
  datasetRef.current = dataset;

  const lr = netRef.current.lr;

  const captions = useMemo(() => {
    const src = applied && after ? after : trace;
    const c: Record<number, string> = {};
    for (let i = 1; i <= 8; i++) c[i] = liveCaption(i, src);
    return c;
  }, [trace, after, applied]);

  /* ------------------------------------------------------- GPT derived -- */
  const gptNet = gptRef.current;
  const gptTrace: GPTTrace | null = useMemo(
    () => (appMode === "gpt" ? gptNet.trace(gptText) : null),
    [appMode, gptText, gptVersion, gptNet],
  );
  const gptCaptions = useMemo(() => {
    if (!gptTrace) return {};
    const last = gptTrace.probs.length - 1;
    const probs = gptTrace.probs[last];
    const topId = argmax(probs);
    const attn = gptTrace.layers[gptTrace.layers.length - 1].attn[0][last];
    let best = 0;
    for (let j = 1; j < attn.length; j++) if (attn[j] > attn[best]) best = j;
    const inv = new Map<number, string>();
    gptNet.bpe.vocab.forEach((id, s) => inv.set(id, s));
    const name = (id: number) => (inv.get(id) ?? "?").replace(/Ġ/g, "␣");
    return {
      1: `${gptCorpus.length} текстов`,
      2: `${gptTrace.tokens.length} токенов`,
      3: `x = [${gptTrace.x0[last].slice(0, 3).map((v) => fmt(v, 2)).join(", ")}, …]`,
      4: `смотрит на «${name(gptTrace.ids[best])}»`,
      5: `топ: ${name(topId)} ${(probs[topId] * 100).toFixed(0)}%`,
      6: `L = ${fmt(gptTrace.loss)}`,
      7: `‖∇‖ считается`,
      8: `шаг ${gptNet.steps}`,
    } as Record<number, string>;
  }, [gptTrace, gptVersion, gptNet, gptCorpus.length]);
  const tokenOf = useCallback(
    (id: number) => {
      const inv = new Map<number, string>();
      gptNet.bpe.vocab.forEach((v, s) => inv.set(v, s));
      return inv.get(id) ?? "?";
    },
    [gptNet, gptVersion],
  );
  const gptEvals = useMemo(
    () =>
      appMode === "gpt"
        ? {
            train: gptNet.evaluate(gptSplits.train),
            val: gptNet.evaluate(gptSplits.val),
            test: gptNet.evaluate(gptSplits.test),
          }
        : null,
    [appMode, gptVersion, gptNet, gptSplits],
  );

  const gptTrain = useCallback((epochs: number) => {
    const net = gptRef.current!;
    const splits = gptSplitsRef.current;
    for (let e = 0; e < epochs; e++) {
      net.trainEpoch(splits.train);
      gptEpochRef.current += 1;
      const point: HistoryPoint = {
        epoch: gptEpochRef.current,
        train: net.evaluate(splits.train).loss,
        val: net.evaluate(splits.val).loss,
        test: net.evaluate(splits.test).loss,
      };
      setGptHistory((h) => [...h, point]);
    }
    setGptEpoch(gptEpochRef.current);
    setGptVersion((v) => v + 1);
  }, []);

  const gptReset = useCallback(() => {
    gptRef.current!.reset();
    gptEpochRef.current = 0;
    setGptEpoch(0);
    setGptHistory([]);
    setGptVersion((v) => v + 1);
  }, []);

  const gptCfgChange = useCallback((c: GPTConfig) => {
    const net = gptRef.current!;
    const structural = isStructuralGPTConfigChange(net.cfg, c);
    net.cfg = { ...c };
    setGptCfg({ ...c });
    setGptVersion((v) => v + 1);
    if (!structural) {
      // Learning rate is an optimization hyperparameter, not a new model.
      // Keep parameters, Adam moments, epoch and history intact.
      return;
    }
    net.reset(c.seed);
    gptEpochRef.current = 0;
    setGptEpoch(0);
    setGptHistory([]);
  }, []);

  const gptCorpusChange = useCallback((texts: string[]) => {
    const net = gptRef.current!;
    const splits = splitCorpus(texts, net.cfg.seed);
    // Rebuild both the tokenizer and the model from the new training split.
    net.bpe = trainBpe(splits.train, net.bpe.vocabSize);
    net.reset();
    gptEpochRef.current = 0;
    setGptCorpus(texts);
    setGptSplits(splits);
    setGptEpoch(0);
    setGptHistory([]);
    setGptVersion((v) => v + 1);
  }, []);

  const gptRetrainBpe = useCallback(
    (vocabSize: number) => {
      const net = gptRef.current!;
      const splits = splitCorpus(gptCorpus, net.cfg.seed);
      net.bpe = trainBpe(splits.train, vocabSize);
      net.reset();
      setGptSplits(splits);
      gptEpochRef.current = 0;
      setGptEpoch(0);
      setGptHistory([]);
      setGptVersion((v) => v + 1);
    },
    [gptCorpus],
  );

  const embedPoints = useMemo<EmbedPoint[]>(() => {
    const net = netRef.current!;
    const pts = pca2(net.E);
    const activeIds = new Set(trace?.tokens.map((t) => t.id) ?? []);
    return net.invVocab.map((w, i) => ({
      word: w,
      x: pts[i]?.x ?? 0,
      y: pts[i]?.y ?? 0,
      active: activeIds.has(i),
    }));
    // trace/after/applied/epoch bump whenever weights or vocab change
  }, [trace, after, applied, epoch, classes]);

  /** 3-D PCA projection of the *example* vectors — shown on step 3. */
  // cheap to compute, and must follow every weight / vocabulary change
  const spacePoints: SpacePoint[] = exampleSpace(netRef.current, dataset, trace);

  const visitedList = useMemo(() => {
    if (finished) return [1, 2, 3, 4, 5, 6, 7, 8];
    if (!trace) return [];
    const path = pathRef.current;
    const seen = path.slice(0, cursorRef.current + 1).map((s) => s + 1);
    return Array.from(new Set(seen));
  }, [finished, trace, step, running]);

  const activeStep = useMemo(() => {
    if (running) return step;
    if (selected) return selected - 1;
    if (finished) return CKPT_STEP;
    return trace ? step : null;
  }, [running, step, finished, selected, trace]);

  const evalData = useCallback(() => {
    const net = netRef.current!;
    const r = net.evaluate(datasetRef.current);
    setAcc(r.acc);
    setMeanLoss(r.meanLoss);
    return r;
  }, []);

  const lookAt = useCallback((stageIndex: number) => {
    if (stageIndex === CKPT_STEP) {
      setFocus({ ...focusCheckpoint(), k: `cp-${Date.now()}` });
      setSelected(8);
    } else {
      setFocus({ ...focusFor(stageIndex), k: `s${stageIndex}-${Date.now()}` });
      setSelected(stageIndex + 1);
    }
  }, []);

  const makeTrace = useCallback(
    (text: string, y: string): Trace | null => {
      const net = netRef.current!;
      if (!net.classes.includes(y)) {
        traceRef.current = null;
        appliedRef.current = false;
        setTrace(null);
        setAfter(null);
        setApplied(false);
        return null;
      }
      const tr = net.forwardTrace(text, y);
      traceRef.current = tr;
      appliedRef.current = false;
      setTrace(tr);
      setAfter(null);
      setApplied(false);
      return tr;
    },
    [],
  );

  const applyUpdate = useCallback(() => {
    const net = netRef.current!;
    const tr = traceRef.current;
    if (!tr || appliedRef.current) return;
    net.apply(tr.grad);
    appliedRef.current = true;
    const nxt = net.forwardTrace(tr.phrase, tr.label);
    setAfter(nxt);
    setApplied(true);
    evalData();
  }, [evalData]);

  /* ---------------------------------------------- stepping machine ------ */
  const finishRun = useCallback(() => {
    setRunning(false);
    runningRef.current = false;
    setFinished(true);
    stepRef.current = CKPT_STEP;
    setStep(CKPT_STEP);
    lookAt(CKPT_STEP);
  }, [lookAt]);

  const nextTrainExample = useCallback(() => {
    const data = datasetRef.current.length
      ? datasetRef.current
      : [{ id: "cur", text: phrase, label }];
    let idx = exIndexRef.current + 1;
    let e = epochRef.current;
    if (idx >= data.length) {
      idx = 0;
      e += 1;
      epochRef.current = e;
      setEpoch(e);
      const r = netRef.current!.evaluate(data);
      if (Number.isFinite(r.meanLoss)) setHistory((h) => [...h, r.meanLoss]);
      setAcc(r.acc);
      setMeanLoss(r.meanLoss);
      if (e >= MAX_EPOCHS_EXPORT) {
        finishRun();
        return false;
      }
    }
    exIndexRef.current = idx;
    const ex = data[idx];
    setPhrase(ex.text);
    setLabel(ex.label);
    makeTrace(ex.text, ex.label);
    cursorRef.current = 0;
    stepRef.current = TRAIN_PATH[0];
    setStep(TRAIN_PATH[0]);
    lookAt(TRAIN_PATH[0]);
    return true;
  }, [phrase, label, makeTrace, lookAt, finishRun]);

  const advance = useCallback(() => {
    const path = pathRef.current;
    const cur = cursorRef.current;
    const stage = path[cur];

    if (modeRef.current === "train" && stage === 6 && !appliedRef.current) {
      applyUpdate();
    }

    const next = cur + 1;
    if (next >= path.length) {
      if (modeRef.current === "train") {
        nextTrainExample();
      } else {
        finishRun();
      }
      return;
    }
    cursorRef.current = next;
    const ns = path[next];
    stepRef.current = ns;
    setStep(ns);
    lookAt(ns);
    if (modeRef.current === "train" && ns === 6) {
      applyUpdate();
    }
  }, [applyUpdate, nextTrainExample, finishRun, lookAt]);

  const startWalk = useCallback(
    (mode: Mode) => {
      const net = netRef.current!;
      net.setClasses(classes);
      const text = phrase.trim();
      const y = label;
      if (!text || !net.classes.includes(y)) return;

      let data = datasetRef.current;
      if (mode === "train") {
        const exists = data.some((d) => d.text === text && d.label === y);
        if (!exists) {
          const extra: Example = { id: uid(), text, label: y };
          data = [...data, extra];
          datasetRef.current = data;
          setDataset(data);
        }
        const idx = data.findIndex((d) => d.text === text && d.label === y);
        exIndexRef.current = Math.max(0, idx);
        net.learn(text);
      }

      modeRef.current = mode;
      pathRef.current = mode === "train" ? TRAIN_PATH : RUN_PATH;
      cursorRef.current = 0;
      stepRef.current = 0;
      epochRef.current = epoch >= MAX_EPOCHS_EXPORT ? 0 : epoch;
      setEpoch(epochRef.current);
      runningRef.current = true;

      makeTrace(text, y);
      setStep(0);
      setFinished(false);
      setRunning(true);
      setShowHelp(false);
      lookAt(0);
      evalData();
      if (history.length === 0) {
        const initialLoss = net.evaluate(data).meanLoss;
        if (Number.isFinite(initialLoss)) setHistory([initialLoss]);
      }
    },
    [classes, phrase, label, epoch, makeTrace, lookAt, evalData, history.length],
  );

  const doStep = useCallback(() => {
    setRunning(false);
    runningRef.current = false;
    setFinished(false);
    if (!traceRef.current) {
      const text = phrase.trim();
      if (!text || !netRef.current!.classes.includes(label)) return;
      makeTrace(text, label);
      pathRef.current = RUN_PATH;
      modeRef.current = "run";
      cursorRef.current = 0;
      stepRef.current = 0;
      setStep(0);
      lookAt(0);
      return;
    }
    advance();
  }, [phrase, label, makeTrace, lookAt, advance]);

  const reset = useCallback(() => {
    const net = netRef.current!;
    net.reset(7);
    net.setClasses(classes);
    for (const ex of dataset) net.learn(ex.text);
    setRunning(false);
    runningRef.current = false;
    setFinished(false);
    setStep(0);
    setEpoch(0);
    epochRef.current = 0;
    cursorRef.current = 0;
    stepRef.current = 0;
    setHistory([]);
    traceRef.current = null;
    appliedRef.current = false;
    setTrace(null);
    setAfter(null);
    setApplied(false);
    evalData();
    setSelected(null);
    setFocus({ ...homeView(), k: `home-${Date.now()}` });
  }, [classes, dataset, evalData]);

  useEffect(() => {
    runningRef.current = running;
    if (!running) return;
    const interval = Math.round(1500 / speedRef.current);
    const id = window.setInterval(() => {
      if (runningRef.current) advance();
    }, interval);
    return () => window.clearInterval(id);
  }, [running, advance, speed]);

  useEffect(() => {
    const net = netRef.current!;
    for (const ex of DEFAULT_PRESET.examples) net.learn(ex.text);
    evalData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const id = window.setTimeout(() => setShowHelp(false), 12000);
    return () => window.clearTimeout(id);
  }, []);

  /* ------------------------------------------------------- interactions --- */
  const pick = useCallback(
    (id: number) => {
      if (appMode === "gpt") {
        setSelected(id);
        setGptStep(BLOCK_TO_STEP[id] ?? 0);
        setLabOpen(true);
        setShowHelp(false);
        setFocus(
          id === 8
            ? { ...focusCheckpoint(), k: `cp-${Date.now()}` }
            : { ...focusFor(id - 1), k: `s${id}-${Date.now()}` },
        );
        return;
      }
      // clicking the same step again reopens its window before it toggles the step off
      const turningOff = selected === id && !(windowClosed && (id === 3 || id === 4));
      setWindowClosed(false);
      setSelected(turningOff ? null : id);
      setRunning(false);
      runningRef.current = false;
      setShowHelp(false);
      if (turningOff) {
        setFocus({ ...homeView(), k: `home-${Date.now()}` });
      } else if (id === 8) {
        setFocus({ ...focusCheckpoint(), k: `cp-${Date.now()}` });
      } else {
        setFocus({ ...focusFor(id - 1), k: `s${id}-${Date.now()}` });
        setStep(id - 1);
      }
    },
    [selected, windowClosed, appMode],
  );

  const closeCard = useCallback(() => {
    setSelected(null);
    setFocus({ ...homeView(), k: `home-${Date.now()}` });
  }, []);

  const shift = useCallback(
    (dir: 1 | -1) => {
      const curId = selected ?? 1;
      const idx = STAGES.findIndex((s) => s.id === curId);
      const next = STAGES[(idx + dir + STAGES.length) % STAGES.length];
      pick(next.id);
    },
    [pick, selected],
  );

  const goHome = useCallback(() => {
    setSelected(null);
    setFocus({ ...homeView(), k: `home-${Date.now()}` });
  }, []);

  const onPreset = useCallback(
    (p: Preset) => {
      const net = netRef.current!;
      net.reset(7);
      net.setClasses(p.classes);
      for (const ex of p.examples) net.learn(ex.text);
      setPresetId(p.id);
      setClasses(p.classes);
      setDataset(p.examples.map((e) => ({ ...e })));
      setPhrase(p.seedPhrase);
      setLabel(p.seedLabel);
      traceRef.current = null;
      appliedRef.current = false;
      setTrace(null);
      setAfter(null);
      setApplied(false);
      setEpoch(0);
      epochRef.current = 0;
      setHistory([]);
      setFinished(false);
      setRunning(false);
      const r = net.evaluate(p.examples);
      setAcc(r.acc);
      setMeanLoss(r.meanLoss);
      setFocus({ ...homeView(), k: `home-${Date.now()}` });
      setSelected(null);
    },
    [],
  );

  const onAddClass = useCallback(
    (v: string) => {
      if (classes.includes(v)) {
        setLabel(v);
        return;
      }
      const next = [...classes, v];
      setClasses(next);
      netRef.current!.setClasses(next);
      setLabel(v);
    },
    [classes],
  );

  const onAddExample = useCallback(() => {
    const text = phrase.trim();
    if (!text || !classes.includes(label)) return;
    if (dataset.some((d) => d.text === text && d.label === label)) return;
    setDataset((d) => [...d, { id: uid(), text, label }]);
    netRef.current!.learn(text);
  }, [phrase, label, dataset, classes]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (appMode === "gpt") {
        if (e.key === "Escape") {
          setLabOpen(false);
          setSelected(null);
        } else if (e.key === "ArrowRight") setGptStep((s) => Math.min(17, s + 1));
        else if (e.key === "ArrowLeft") setGptStep((s) => Math.max(0, s - 1));
        else if (/^[1-8]$/.test(e.key)) pick(Number(e.key));
        else if (e.key.toLowerCase() === "h") goHome();
        return;
      }
      const el = e.target as HTMLElement | null;
      const typing =
        el &&
        (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
      if (typing) return;
      if (e.key === "Escape") setSelected(null);
      else if (e.key === "ArrowRight") shift(1);
      else if (e.key === "ArrowLeft") shift(-1);
      else if (e.key === " ") {
        e.preventDefault();
        if (running) {
          setRunning(false);
          runningRef.current = false;
        } else startWalk(dataset.length ? "train" : "run");
        setShowHelp(false);
      } else if (/^[1-8]$/.test(e.key)) pick(Number(e.key));
      else if (e.key.toLowerCase() === "h") goHome();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pick, shift, goHome, running, startWalk, dataset.length, appMode]);

  const displayLoss = trace ? (applied && after ? after.loss : trace.loss) : meanLoss;
  const displayAcc = acc;

  /** Метка скрыта от модели на шагах 1–4 (0–3) и раскрывается в блоке 5 (index 4 = Loss). */
  const revealLabel = activeStep === null || activeStep >= 4;

  /* big windows: open by themselves on steps 3 and 4, can be closed and reopened */
  useEffect(() => {
    setWindowClosed(false);
  }, [activeStep]);
  const spaceOpen = activeStep === 2 && selected === 3 && !windowClosed;
  // during autoplay a step lasts about a second, too short to study a neuron
  const neuronOpen = activeStep === 3 && selected === 4 && !running && !windowClosed;

  const openWindow = (id: 3 | 4) => {
    if (selected !== id || running) pick(id);
    else setWindowClosed(false);
  };

  const closeWindow = () => {
    setWindowClosed(true);
    setRunning(false);
    runningRef.current = false;
  };

  /* the neuron window needs an input vector: take the phrase from the studio */
  useEffect(() => {
    const text = phrase.trim();
    if (neuronOpen && text && trace?.phrase !== text) makeTrace(text, label);
  }, [neuronOpen, trace, phrase, label, makeTrace]);
  const shownTrace = applied && after ? after : trace;

  const trainEpochs = (n: number) => {
    setRunning(false);
    runningRef.current = false;
    const net = netRef.current!;
    for (let e = 0; e < n; e++) {
      for (const ex of datasetRef.current) net.trainOne(ex.text, ex.label);
    }
    epochRef.current += n;
    setEpoch(epochRef.current);
    const r = evalData();
    if (Number.isFinite(r.meanLoss)) setHistory((h) => [...h, r.meanLoss]);
    if (traceRef.current) makeTrace(traceRef.current.phrase, traceRef.current.label);
  };

  return (
    <GlossaryProvider>
    <div
      className="relative h-screen w-screen overflow-hidden bg-[#060a14] font-sans text-white antialiased"
      onPointerDown={(e) => {
        down.current = { x: e.clientX, y: e.clientY };
      }}
    >
      <div className="absolute inset-0 isolate z-0">
      <Canvas
        shadows
        dpr={[1, 2]}
        camera={{ position: homeView().pos, fov: 46, near: 0.1, far: 200 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        onPointerMissed={(e) => {
          const dx = (e as MouseEvent).clientX - down.current.x;
          const dy = (e as MouseEvent).clientY - down.current.y;
          if (Math.hypot(dx, dy) > 8) return;
          setSelected(null);
          setFocus({ ...homeView(), k: `home-${Date.now()}` });
        }}
      >
        <NeuralScene
          selected={selected}
          hovered={hovered}
          activeStep={activeStep}
          visited={appMode === "gpt" ? (selected ? [selected] : []) : visitedList}
          focus={focus}
          captions={appMode === "gpt" ? gptCaptions : captions}
          trace={appMode === "gpt" ? null : trace}
          after={after}
          applied={applied}
          embedPoints={embedPoints}
          spacePoints={spacePoints}
          classCount={appMode === "gpt" ? 3 : classes.length}
          gpt={appMode === "gpt"}
          gptTrace={gptTrace}
          tokenOf={tokenOf}
          onSelect={pick}
          onHover={setHovered}
        />
      </Canvas>
      </div>

      {/* ------------------------------------------------ top bar + panels */}
      <div className="pointer-events-none absolute inset-0 z-20 flex flex-col gap-2 p-3 md:p-5">
        <div className="flex min-h-0 flex-1 justify-between gap-3">
        {/* left column: title, then the studio takes what is left */}
        <div data-column="left" className={`min-h-0 min-w-0 flex-col items-start gap-2 ${selected !== null ? "hidden md:flex" : "flex"}`}>
          <div className="pointer-events-auto w-[min(calc(100vw-1.5rem),340px)] shrink-0 rounded-2xl border border-white/10 bg-[#0a1020]/85 px-3.5 py-2.5 shadow-2xl backdrop-blur-xl">
            <h1 className="text-[14px] font-extrabold uppercase leading-tight tracking-wide">
              <span className="bg-gradient-to-r from-sky-300 via-indigo-200 to-violet-300 bg-clip-text text-transparent">
                {appMode === "gpt" ? "Языковая модель · Transformer" : "Симулятор обучения нейросети"}
              </span>
            </h1>
            <p className="mt-0.5 text-[11px] leading-snug text-slate-400">
              <Rich
                text={
                  appMode === "gpt"
                    ? "Введите начало фразы, модель предскажет следующий токен. Наведите курсор на подчёркнутый термин, чтобы увидеть объяснение."
                    : "Задайте фразу и правильный ответ и проследите путь от токенов до обновления весов. Наведите курсор на подчёркнутый термин, чтобы увидеть объяснение."
                }
              />
            </p>
          </div>
          <div className={`min-h-0 min-w-0 flex-col ${selected !== null ? "hidden md:flex" : "flex"}`}>
            {appMode === "gpt" ? (
              <GptStudio
                net={gptNet}
                text={gptText}
                onText={setGptText}
                splits={gptSplits}
                epoch={gptEpoch}
                version={gptVersion}
                onTrain={gptTrain}
                onOpenLab={() => {
                  setLabOpen(true);
                  setGptStep(0);
                }}
              />
            ) : (
            <Studio
              phrase={phrase}
              label={label}
              classes={classes}
              dataset={dataset}
              presetId={presetId}
              running={running}
              revealLabel={revealLabel}
              onPhrase={setPhrase}
              onLabel={setLabel}
              onAddClass={onAddClass}
              onPreset={onPreset}
              onAddExample={onAddExample}
              onRemoveExample={(id) => setDataset((d) => d.filter((x) => x.id !== id))}
              onPickExample={(ex) => {
                setPhrase(ex.text);
                setLabel(ex.label);
                makeTrace(ex.text, ex.label);
              }}
              onRun={() => startWalk("run")}
              onTrain={() => startWalk("train")}
              collapsed={!studioOpen}
              onToggle={() => setStudioOpen((v) => !v)}
            />
            )}
          </div>
        </div>

        {/* right column: telemetry, then the step card */}
        <div data-column="right" className={`min-h-0 flex-col items-end gap-2 ${selected !== null ? "flex" : "hidden sm:flex"}`}>
          <div className="hidden shrink-0 sm:block">
            {appMode === "gpt" && gptEvals ? (
              <Telemetry
                epoch={gptEpoch}
                loss={gptEvals.train.loss}
                acc={gptEvals.train.accuracy}
                lr={gptCfg.lr}
                history={gptHistory.map((h) => h.train)}
                running={false}
              />
            ) : (
              <Telemetry
                epoch={epoch}
                loss={displayLoss}
                acc={displayAcc}
                lr={lr}
                history={history}
                running={running}
              />
            )}
          </div>
          <div className="flex min-h-0 min-w-0 flex-col">
            {appMode === "mlp" && selected !== null && (
              <Inspector
                id={selected}
                trace={trace}
                after={after}
                applied={applied}
                revealed={revealLabel}
                spacePoints={spacePoints}
                onOpenNeuron={() => openWindow(4)}
                onClose={closeCard}
                onPrev={() => shift(-1)}
                onNext={() => shift(1)}
              />
            )}
          </div>
        </div>
        </div>

      {/* bottom bar */}
      <div className="flex shrink-0 flex-col gap-2">
        {appMode === "gpt" && gptTrace ? (
          <GptPipeline
            text={gptText}
            tokens={gptTrace.tokens}
            ids={gptTrace.ids}
            top={gptNet.topCandidates(gptTrace.probs[gptTrace.probs.length - 1], 3)}
            stage={activeStep ?? -1}
          />
        ) : (
          trace && <Pipeline trace={applied && after ? after : trace} stage={activeStep ?? -1} />
        )}
        <div className="flex items-end justify-between gap-3">
          <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-2xl border border-white/10 bg-[#0a1020]/80 p-2 shadow-2xl backdrop-blur-xl">
            <div className="flex rounded-xl border border-white/10 bg-white/5 p-0.5">
              {(["mlp", "gpt"] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => {
                    setAppMode(m);
                    setSelected(null);
                    setLabOpen(false);
                    setShowHelp(true);
                  }}
                  className={`rounded-lg px-3 py-1.5 text-[11px] font-bold uppercase tracking-wide transition ${
                    appMode === m ? "bg-cyan-500 text-white" : "text-slate-400 hover:text-white"
                  }`}
                >
                  {m === "mlp" ? "Классификатор" : "Transformer"}
                </button>
              ))}
            </div>
            {appMode === "gpt" ? (
              <>
                <button
                  onClick={() => gptTrain(10)}
                  className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-bold uppercase tracking-wide text-white transition active:scale-95"
                  style={{ background: "linear-gradient(120deg,#059669,#0ea5e9)", boxShadow: "0 0 24px #05966955" }}
                >
                  ▶ Обучить 10 эпох
                </button>
                <button
                  onClick={() => {
                    setLabOpen(true);
                    setGptStep(0);
                  }}
                  className="rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/35 active:scale-95"
                >
                  Лаборатория Transformer
                </button>
                <button
                  onClick={gptReset}
                  className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
                >
                  Сброс весов
                </button>
              </>
            ) : (
            <>
            <button
              onClick={() => {
                if (running) {
                  setRunning(false);
                  runningRef.current = false;
                } else {
                  // counter is full: start counting again, keep the learned weights
                  if (epochRef.current >= MAX_EPOCHS_EXPORT) epochRef.current = 0;
                  startWalk("train");
                }
              }}
              className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-bold uppercase tracking-wide text-white transition active:scale-95"
              style={{
                background: running
                  ? "linear-gradient(120deg,#f43f5e,#fb7185)"
                  : "linear-gradient(120deg,#4f46e5,#0ea5e9)",
                boxShadow: running ? "0 0 24px #f43f5e55" : "0 0 24px #4f46e555",
              }}
            >
              {running ? "❚❚ Пауза" : "▶ Обучить"}
            </button>
            <button
              onClick={doStep}
              className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
            >
              Шаг
            </button>
            <button
              onClick={() => startWalk("run")}
              className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
            >
              Прогнать
            </button>
            <button
              onClick={reset}
              className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
            >
              Сброс весов
            </button>
            <button
              onClick={() => openWindow(3)}
              className="rounded-xl border border-violet-400/50 bg-violet-500/20 px-3 py-2 text-xs font-semibold text-violet-100 transition hover:bg-violet-500/35 active:scale-95"
            >
              ✦ Пространство векторов
            </button>
            <button
              onClick={() => openWindow(4)}
              className="rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/35 active:scale-95"
            >
              Устройство нейрона
            </button>
            </>
            )}
            <button
              onClick={goHome}
              className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
            >
              Обзор
            </button>
            <div className="mx-1 hidden h-7 w-px bg-white/10 sm:block" />
            <div className="flex items-center gap-2 px-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Темп
              </span>
              <input
                type="range"
                min={0.5}
                max={2.5}
                step={0.25}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="w-20 accent-sky-400"
                aria-label="Скорость этапов"
              />
              <span className="w-9 font-mono text-[10px] text-slate-300">×{speed}</span>
            </div>
          </div>

          <div className="hidden shrink-0 sm:block">
            <div className="pointer-events-auto rounded-2xl border border-white/10 bg-[#0a1020]/80 px-3 py-2 text-right shadow-2xl backdrop-blur-xl">
              <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
                Состояние
              </div>
              <div className="text-[13px] font-bold text-slate-100">
                {appMode === "gpt"
                  ? `Эпоха ${gptEpoch} · шагов ${gptNet.steps}`
                  : running
                    ? modeRef.current === "train"
                      ? "Обучение · веса обновляются"
                      : "Прямой проход"
                    : finished
                      ? "Чекпоинт · инференс"
                      : selected
                        ? "Осмотр этапа"
                        : trace
                          ? "Пример загружен"
                          : "Ожидание фразы"}
              </div>
              <div className="flex max-w-[300px] justify-end gap-1 text-[10px] text-slate-500">
                {appMode === "gpt" ? (
                  <>
                    <span className="min-w-0 truncate" title={gptText}>«{gptText}»</span>
                    <span className="shrink-0">· словарь {gptNet.bpe.vocabSize} · d={gptCfg.dModel}</span>
                  </>
                ) : trace ? (
                  <>
                    <span className="min-w-0 truncate" title={trace.phrase}>«{trace.phrase}»</span>
                    <span className="shrink-0">
                      → {revealLabel ? trace.label : "🔒"} · vocab {netRef.current.invVocab.length}
                    </span>
                  </>
                ) : (
                  "model.train() · toy net d=8 h=12"
                )}
              </div>
            </div>
          </div>
        </div>

        {appMode === "gpt" ? (
          <div className="pointer-events-auto flex items-stretch gap-1.5 overflow-x-auto rounded-2xl border border-white/10 bg-[#0a1020]/80 p-2 shadow-2xl backdrop-blur-xl">
            {GPT_STEPS.map((s, i) => (
              <button
                key={s.title}
                onClick={() => {
                  setGptStep(i);
                  setLabOpen(true);
                }}
                title={`${i + 1}. ${s.title}`}
                className="group relative flex min-w-[86px] flex-1 flex-col items-center gap-0.5 rounded-xl border px-1.5 py-1.5 transition-all duration-200"
                style={{
                  borderColor: gptStep === i ? "#22d3ee" : "rgba(255,255,255,0.08)",
                  background: gptStep === i ? "rgba(34,211,238,0.18)" : "rgba(255,255,255,0.03)",
                }}
              >
                <span className="flex w-full min-w-0 items-center justify-center gap-1">
                  <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-cyan-500 text-[9px] font-bold text-white">
                    {i + 1}
                  </span>
                  <span className="min-w-0 truncate text-[10px] font-semibold text-slate-200">{s.short}</span>
                </span>
              </button>
            ))}
          </div>
        ) : (
          <Stepper
            activeStep={activeStep}
            selected={selected}
            visited={visitedList}
            finished={finished}
            onPick={pick}
            onHover={setHovered}
          />
        )}
      </div>
      </div>

      {appMode === "gpt" && labOpen && (
        <TransformerLab
          net={gptNet}
          text={gptText}
          step={gptStep}
          onStep={setGptStep}
          onClose={() => setLabOpen(false)}
          corpus={gptCorpus}
          splits={gptSplits}
          history={gptHistory}
          cfg={gptCfg}
          onCfg={gptCfgChange}
          onTrain={gptTrain}
          onReset={gptReset}
          onCorpus={gptCorpusChange}
          onRetrain={gptRetrainBpe}
        />
      )}

      {appMode === "mlp" && spaceOpen && (
        <SpaceWindow
          points={spacePoints}
          classes={classes}
          onClose={closeWindow}
          onTrain={() => trainEpochs(10)}
        />
      )}

      {appMode === "mlp" && neuronOpen && shownTrace && (
        <NeuronWindow
          net={netRef.current}
          x={shownTrace.pooled}
          phrase={shownTrace.phrase}
          onClose={closeWindow}
          onTrain={() => trainEpochs(1)}
        />
      )}

      {showHelp && selected === null && (
        <div className="pointer-events-none absolute inset-x-0 bottom-[38%] z-10 flex justify-center px-4">
          <div className="rounded-2xl border border-white/10 bg-[#0a1020]/75 px-5 py-3 text-center shadow-2xl backdrop-blur-xl">
            <div className="text-[13px] font-semibold text-slate-200">
              {appMode === "gpt" ? "Введите начало фразы и нажмите «Лаборатория»" : "Задайте фразу в Студии и нажмите «Прогнать»"}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              {appMode === "gpt"
                ? "Каждый блок сцены покажет, что сеть делает с вашими словами"
                : "Каждый блок сцены покажет, что сеть делает с вашими словами"}
            </div>
          </div>
        </div>
      )}

    </div>
    </GlossaryProvider>
  );
}
