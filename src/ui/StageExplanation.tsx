import { FLOW_STAGE_BY_ID, TRAINING_FLOW_STAGES, type FlowStageId } from "../data/stages";
import { ExplanationBody, ProvenanceBadge, type ExplanationLevel } from "./LearningUI";

/** Explanation opened by clicking a Three.js block in a non-training lesson. */
export function StageExplanation({
  stage,
  level,
  onClose,
}: {
  stage: FlowStageId;
  level: ExplanationLevel;
  onClose: () => void;
}) {
  const item = FLOW_STAGE_BY_ID.get(stage) ?? TRAINING_FLOW_STAGES.find((candidate) => candidate.id === stage);
  if (!item) return null;
  return (
    <div className="stage-explanation mt-3 rounded-xl border border-cyan-300/20 bg-cyan-400/[0.04] p-3" data-stage-explanation={stage}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-[11px] text-cyan-300">3D · {item.number}</span>
        <h3 className="text-[13px] font-bold text-white">{item.title}</h3>
        <ProvenanceBadge type="simplification" />
        <button type="button" onClick={onClose} className="ml-auto rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[10px] text-slate-300">Вернуться к разделу</button>
      </div>
      <ExplanationBody simple={item.description} detailed={`${item.subtitle}. Это объяснение именно выбранного 3D-блока; числа в соседней панели взяты из реального forward.`} technical={item.formula} level={level} />
    </div>
  );
}
