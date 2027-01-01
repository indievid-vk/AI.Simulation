import { useCallback, useRef, useState } from "react";
import { DEFAULT_CORPUS } from "./sim/corpus";
import { trainBpe } from "./sim/bpe";
import {
  DEFAULT_GPT,
  GPTNet,
  isStructuralGPTConfigChange,
  splitCorpus,
  type GPTConfig,
  type SplitData,
} from "./sim/transformer";
import { GlossaryProvider } from "./ui/Terms";
import { LearningHome } from "./ui/LearningHome";
import { TransformerLab, type HistoryPoint } from "./ui/TransformerLab";
import { contentPairs } from "./sim/learning";

const INITIAL_SPLITS = splitCorpus(DEFAULT_CORPUS, DEFAULT_GPT.seed);

export default function App() {
  const netRef = useRef<GPTNet | null>(null);
  if (!netRef.current) {
    // The tokenizer is learned only from train; validation and test texts stay out of it.
    netRef.current = new GPTNet(DEFAULT_GPT, trainBpe(INITIAL_SPLITS.train, 128));
  }
  const net = netRef.current;

  const [text, setText] = useState("кот сидит на окне");
  const [cfg, setCfg] = useState<GPTConfig>(DEFAULT_GPT);
  const [corpus, setCorpus] = useState<string[]>(DEFAULT_CORPUS);
  const [splits, setSplits] = useState<SplitData>(INITIAL_SPLITS);
  const [epoch, setEpoch] = useState(0);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [version, setVersion] = useState(0);
  const [labOpen, setLabOpen] = useState(false);
  const [step, setStep] = useState(0);
  const epochRef = useRef(0);
  const splitsRef = useRef(splits);
  splitsRef.current = splits;

  const train = useCallback((epochs: number) => {
    const count = Math.max(1, Math.floor(Number.isFinite(epochs) ? epochs : 1));
    const net = netRef.current!;
    const currentSplits = splitsRef.current;
    const points: HistoryPoint[] = [];
    for (let index = 0; index < count; index++) {
      net.trainEpoch(currentSplits.train);
      epochRef.current += 1;
      points.push({
        epoch: epochRef.current,
        train: net.evaluate(currentSplits.train).loss,
        val: net.evaluate(currentSplits.val).loss,
        test: net.evaluate(currentSplits.test).loss,
      });
    }
    setEpoch(epochRef.current);
    setHistory((current) => [...current, ...points]);
    setVersion((value) => value + 1);
  }, []);

  const trainContent = useCallback((text: string) => {
    const net = netRef.current!;
    const { ids, targets } = contentPairs(net, text);
    if (ids.length === 0 || targets.length === 0) return;
    net.trainPairs(ids, targets);
    setVersion((value) => value + 1);
  }, []);

  const reset = useCallback(() => {
    netRef.current!.reset();
    epochRef.current = 0;
    setEpoch(0);
    setHistory([]);
    setVersion((value) => value + 1);
  }, []);

  const changeCfg = useCallback((next: GPTConfig) => {
    const net = netRef.current!;
    const structural = isStructuralGPTConfigChange(net.cfg, next);
    net.cfg = { ...next };
    setCfg({ ...next });
    if (structural) {
      net.reset(next.seed);
      epochRef.current = 0;
      setEpoch(0);
      setHistory([]);
    }
    setVersion((value) => value + 1);
  }, []);

  const changeCorpus = useCallback((texts: string[]) => {
    const net = netRef.current!;
    const nextSplits = splitCorpus(texts, net.cfg.seed);
    net.bpe = trainBpe(nextSplits.train, net.bpe.vocabSize);
    net.reset();
    epochRef.current = 0;
    setCorpus(texts);
    setSplits(nextSplits);
    setEpoch(0);
    setHistory([]);
    setVersion((value) => value + 1);
  }, []);

  const retrainBpe = useCallback((vocabSize: number) => {
    const net = netRef.current!;
    const nextSplits = splitCorpus(corpus, net.cfg.seed);
    net.bpe = trainBpe(nextSplits.train, vocabSize);
    net.reset();
    epochRef.current = 0;
    setSplits(nextSplits);
    setEpoch(0);
    setHistory([]);
    setVersion((value) => value + 1);
  }, [corpus]);

  return (
    <GlossaryProvider>
      {labOpen ? (
        <div className="min-h-screen bg-[#070d19]">
          <TransformerLab
            inline
            net={net}
            text={text}
            step={step}
            onStep={setStep}
            onClose={() => setLabOpen(false)}
            corpus={corpus}
            splits={splits}
            history={history}
            cfg={cfg}
            onCfg={changeCfg}
            onTrain={train}
            onReset={reset}
            onCorpus={changeCorpus}
            onRetrain={retrainBpe}
          />
        </div>
      ) : (
        <LearningHome
          net={net}
          version={version}
          text={text}
          onText={setText}
          epoch={epoch}
          history={history}
          onTrain={train}
          onReset={reset}
          onTrainContent={trainContent}
          onOpenLab={() => setLabOpen(true)}
        />
      )}
    </GlossaryProvider>
  );
}
