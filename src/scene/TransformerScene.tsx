import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Billboard, ContactShadows, Edges, Grid, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  FLOW_STAGES,
  TRAINING_FLOW_STAGES,
  TRAINING_STEP_STAGES,
  type FlowStage,
  type FlowStageId,
} from "../data/stages";
import { tokenLabel, type InferenceFlow } from "../sim/flow";
import type { TrainingCycleSnapshot } from "../sim/learning";
import type { GPTNet } from "../sim/transformer";
import { fmt } from "../sim/math";
import { FlowPath } from "./Flows";
import { makeBadgeTexture, makeNoteTexture, makeTitleTexture } from "../three/textures";
import { TOKEN_SELECT_COLOR } from "../tokenSelection";

type Vec3 = [number, number, number];

interface SceneCaptionOptions {
  training?: boolean;
  afterFlow?: InferenceFlow;
  trainingCycle?: TrainingCycleSnapshot | null;
  selectedToken?: number;
  head?: number;
  gradientNorm?: number;
}

function captionFor(stage: FlowStage, net: GPTNet, flow: InferenceFlow, options: SceneCaptionOptions = {}): string[] {
  const tokenIndex = Math.max(0, Math.min(options.selectedToken ?? 0, flow.tokens.length - 1));
  if (stage.id === "phrase") {
    return [`«${flow.text.trim() || "Введите фразу"}»`, options.training ? "A: вход · B: target → Loss" : "inference · только forward"];
  }
  if (stage.id === "tokens") {
    const token = flow.tokens[tokenIndex];
    return [`${tokenLabel(token)} · #${flow.ids[tokenIndex]}`, `выбран токен ${tokenIndex + 1} из ${flow.tokens.length}`];
  }
  if (stage.id === "vectors") {
    const e = flow.embeddings[tokenIndex]?.slice(0, 3).map((value) => fmt(value, 2)).join(" ") ?? "—";
    const p = flow.positions[tokenIndex]?.slice(0, 2).map((value) => fmt(value, 2)).join(" ") ?? "—";
    return [`E[id] ${e}`, `P[pos] ${p} · E+P`];
  }
  if (stage.id === "transformer") {
    const layer = flow.layers[flow.layers.length - 1];
    const q = layer?.Q[tokenIndex]?.[0] ?? 0;
    const k = layer?.K[tokenIndex]?.[0] ?? 0;
    const v = layer?.V[tokenIndex]?.[0] ?? 0;
    const lines = [`Q/K/V · голова ${(options.head ?? 0) + 1}`, `Q ${fmt(q, 2)} · K ${fmt(k, 2)} · V ${fmt(v, 2)}`];
    if (options.training) lines.push(`‖∇ Q,K,V‖ ${fmt(options.gradientNorm ?? 0, 3)}`);
    else lines.push(`attention · ${net.cfg.nHeads} голов · FFN ${net.cfg.dFF}`);
    return lines;
  }
  if (stage.id === "example") {
    return [`train: «${flow.text.trim() || "—"}»`, "источник target · отдельный жёлтый маршрут"];
  }
  if (stage.id === "target") {
    const cycle = options.trainingCycle;
    if (!cycle) return ["target", "правильный ответ → Loss"];
    return [
      `target: ${tokenLabel(cycle.target.token)} #${cycle.target.id}`,
      `p(target) ${(cycle.target.beforeProb * 100).toFixed(2)}% · L ${fmt(cycle.target.beforeLoss, 3)}`,
    ];
  }
  if (stage.id === "loss") {
    const cycle = options.trainingCycle;
    return cycle
      ? [`L = ${fmt(cycle.preview.loss, 4)}`, "CE(prediction, target) · вне Transformer"]
      : ["Loss", "ожидает prediction и target"];
  }
  if (stage.id === "backprop") {
    return [
      "∇θ = ∂L/∂θ",
      `‖∇ Q,K,V‖ ${fmt(options.gradientNorm ?? 0, 4)}`,
    ];
  }
  if (stage.id === "adam") {
    const cycle = options.trainingCycle;
    if (!cycle) return ["Adam", "обновление θ по команде"];
    const before = cycle.beforeParams.layers[0]?.Wq[0]?.[0];
    const after = cycle.afterParams.layers[0]?.Wq[0]?.[0];
    return [
      `Wq[0][0] ${fmt(before ?? NaN, 4)} → ${fmt(after ?? NaN, 4)}`,
      `Adam · live steps ${net.adam.step}`,
    ];
  }
  const best = flow.candidates[0];
  if (options.training && options.afterFlow) {
    const after = options.afterFlow.candidates[0];
    return [
      `до: ${best ? `${tokenLabel(best.token)} ${(best.prob * 100).toFixed(2)}%` : "—"}`,
      `после: ${after ? `${tokenLabel(after.token)} ${(after.prob * 100).toFixed(2)}%` : "—"}`,
    ];
  }
  return best ? [`${tokenLabel(best.token)} · ${(best.prob * 100).toFixed(1)}%`, `ID ${best.id} · real softmax`] : ["Введите фразу"];
}

function FlowGlyph({ stage, flow, selectedToken, onTokenSelect }: {
  stage: FlowStage;
  flow: InferenceFlow;
  selectedToken: number;
  onTokenSelect?: (index: number) => void;
}) {
  if (stage.id === "phrase") {
    return (
      <group position={[0, 1.5, 0.86]}>
        {[0.42, 0, -0.42].map((y, index) => (
          <mesh key={y} position={[0, y, 0]}>
            <boxGeometry args={[1.25 - index * 0.18, 0.16, 0.09]} />
            <meshBasicMaterial color={stage.color} transparent opacity={0.75 - index * 0.13} />
          </mesh>
        ))}
      </group>
    );
  }
  if (stage.id === "tokens") {
    const tokens = flow.tokens;
    const spacing = Math.min(0.43, 2.2 / Math.max(1, tokens.length - 1));
    return (
      <group position={[0, 1.5, 0.86]}>
        {tokens.map((token, index) => {
          const selected = index === selectedToken;
          return (
            <group
              key={`${token}-${index}`}
              position={[(index - (tokens.length - 1) / 2) * spacing, 0, 0]}
              scale={selected ? 1.16 : 1}
              onClick={(event) => {
                event.stopPropagation();
                onTokenSelect?.(index);
              }}
            >
              <mesh>
                <boxGeometry args={[0.32, 0.48, 0.12]} />
                <meshStandardMaterial
                  color={selected ? TOKEN_SELECT_COLOR : "#a78bfa"}
                  emissive={selected ? TOKEN_SELECT_COLOR : "#000000"}
                  emissiveIntensity={selected ? 0.55 : 0}
                  transparent
                  opacity={selected ? 1 : 0.72}
                  roughness={0.25}
                />
              </mesh>
              <Edges color={selected ? "#f5f3ff" : "#ddd6fe"} lineWidth={selected ? 2.5 : 1} />
            </group>
          );
        })}
      </group>
    );
  }
  if (stage.id === "vectors") {
    const rows = flow.embeddings;
    const max = Math.max(0.0001, ...rows.flatMap((row) => row.slice(0, 4).map(Math.abs)));
    const rowSpacing = Math.min(0.34, 2.4 / Math.max(1, rows.length - 1));
    return (
      <group position={[0, 1.5, 0.86]}>
        {rows.flatMap((row, rowIndex) => row.slice(0, 4).map((value, column) => {
          const selected = rowIndex === selectedToken;
          return (
            <mesh
              key={`${rowIndex}-${column}`}
              position={[(column - 1.5) * 0.34, ((rows.length - 1) / 2 - rowIndex) * rowSpacing, 0]}
            >
              <boxGeometry args={[0.25, 0.25, 0.08]} />
              <meshBasicMaterial
                color={selected ? TOKEN_SELECT_COLOR : value < 0 ? "#fb7185" : "#818cf8"}
                transparent
                opacity={selected ? 0.95 : 0.2 + Math.abs(value) / max * 0.7}
              />
              {selected && <Edges color="#f5f3ff" lineWidth={1.5} />}
            </mesh>
          );
        }))}
      </group>
    );
  }
  if (stage.id === "transformer") {
    return (
      <group position={[0, 1.5, 0.86]}>
        {[-0.65, 0, 0.65].map((x) =>
          [ -0.48, 0, 0.48 ].map((y) => (
            <mesh key={`${x}-${y}`} position={[x, y, 0]}>
              <sphereGeometry args={[0.12, 16, 16]} />
              <meshBasicMaterial color={stage.color} />
            </mesh>
          )),
        )}
        {[-0.65, 0, 0.65].map((x) => (
          <mesh key={x} position={[x, 0, -0.08]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.025, 0.025, 1.25, 8]} />
            <meshBasicMaterial color={stage.color} transparent opacity={0.45} />
          </mesh>
        ))}
      </group>
    );
  }
  if (stage.id === "example" || stage.id === "target" || stage.id === "loss" || stage.id === "backprop" || stage.id === "adam") {
    return (
      <group position={[0, 1.5, 0.86]}>
        <mesh>
          <boxGeometry args={[1.05, 1.05, 0.22]} />
          <meshStandardMaterial color={stage.color} transparent opacity={0.58} roughness={0.25} />
        </mesh>
        <Edges color={stage.color} lineWidth={2} />
      </group>
    );
  }
  return (
    <group position={[0, 1.5, 0.86]}>
      <mesh>
        <sphereGeometry args={[0.43, 32, 32]} />
        <meshStandardMaterial color="#67e8f9" emissive="#0891b2" emissiveIntensity={0.45} roughness={0.25} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.58, 0.68, 40]} />
        <meshBasicMaterial color="#67e8f9" transparent opacity={0.65} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

function FlowBlock({
  stage,
  index,
  position,
  selected,
  flow,
  net,
  onSelect,
  captionOptions,
  paused = false,
  selectedToken,
  onTokenSelect,
}: {
  stage: FlowStage;
  index: number;
  position: Vec3;
  selected: boolean;
  flow: InferenceFlow;
  net: GPTNet;
  onSelect: (id: FlowStageId) => void;
  captionOptions: SceneCaptionOptions;
  paused?: boolean;
  selectedToken: number;
  onTokenSelect?: (index: number) => void;
}) {
  const group = useRef<THREE.Group>(null);
  const shell = useRef<THREE.Mesh>(null);
  const [hovered, setHovered] = useState(false);
  const caption = captionFor(stage, net, flow, captionOptions);
  const captionKey = caption.join("|");
  const title = useMemo(() => makeTitleTexture(stage.title, stage.subtitle, stage.color), [stage]);
  const badge = useMemo(() => makeBadgeTexture(index + 1, stage.color), [index, stage.color]);
  const note = useMemo(() => makeNoteTexture(caption, stage.color, 640), [captionKey, stage.color]);
  const noteAspect = note.image.width / note.image.height;

  useFrame(({ clock }) => {
    if (!group.current) return;
    const target = selected ? 1.08 : hovered ? 1.04 : 1;
    const scale = THREE.MathUtils.lerp(group.current.scale.x, target, 0.09);
    group.current.scale.setScalar(scale);
    group.current.position.y = paused ? 0 : Math.sin(clock.elapsedTime * 0.8 + index * 1.4) * 0.045;
    if (shell.current) {
      const material = shell.current.material as THREE.MeshStandardMaterial;
      material.opacity = THREE.MathUtils.lerp(material.opacity, selected ? 0.34 : hovered ? 0.27 : 0.17, 0.08);
    }
  });

  return (
    <group position={position}>
      <mesh position={[0, 0.05, 0]} receiveShadow>
        <cylinderGeometry args={[1.42, 1.55, 0.12, 40]} />
        <meshStandardMaterial color="#0f1729" roughness={0.7} metalness={0.2} />
      </mesh>
      <mesh position={[0, 0.12, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[1.22, 1.36, 48]} />
        <meshBasicMaterial color={stage.color} transparent opacity={selected ? 0.95 : 0.42} side={THREE.DoubleSide} />
      </mesh>
      <group
        ref={group}
        onPointerOver={(event) => { event.stopPropagation(); setHovered(true); }}
        onPointerOut={() => setHovered(false)}
        onClick={(event) => { event.stopPropagation(); onSelect(stage.id); }}
      >
        <mesh ref={shell} position={[0, 1.4, 0]} castShadow>
          <boxGeometry args={[2.5, 2.6, 1.5]} />
          <meshStandardMaterial
            color={stage.color}
            transparent
            opacity={0.17}
            roughness={0.12}
            metalness={0.55}
            depthWrite={false}
            side={THREE.DoubleSide}
          />
          <Edges color={selected ? stage.color : `#8291b5`} lineWidth={selected ? 2.5 : 1.4} transparent opacity={0.85} />
        </mesh>
        <mesh position={[0, 1.4, -0.25]} raycast={() => null}>
          <boxGeometry args={[2.15, 2.25, 0.1]} />
          <meshBasicMaterial color={stage.color} transparent opacity={0.1} />
        </mesh>
        <FlowGlyph stage={stage} flow={flow} selectedToken={selectedToken} onTokenSelect={onTokenSelect} />
        <pointLight position={[0, 1.5, 0.8]} color={stage.color} distance={5} intensity={selected ? 2.4 : 0.8} />
        <Billboard position={[0, 0.32, 1.0]}>
          <mesh raycast={() => null} renderOrder={3}>
            <planeGeometry args={[2.3, 2.3 / noteAspect]} />
            <meshBasicMaterial map={note} transparent depthWrite={false} />
          </mesh>
        </Billboard>
      </group>
      <Billboard position={[0, 3.55, 0.25]}>
        <mesh raycast={() => null} renderOrder={4}>
          <planeGeometry args={[3.3, 0.825]} />
          <meshBasicMaterial map={title} transparent depthWrite={false} />
        </mesh>
      </Billboard>
      <Billboard position={[0, 4.18, 0.25]}>
        <mesh raycast={() => null} renderOrder={4}>
          <planeGeometry args={[0.5, 0.5]} />
          <meshBasicMaterial map={badge} transparent depthWrite={false} />
        </mesh>
      </Billboard>
    </group>
  );
}

function CameraRig({ compact, zoom, training }: { compact: boolean; zoom: number; training: boolean }) {
  const controls = useRef<OrbitControlsImpl | null>(null);
  const { camera, size } = useThree();
  // A fullscreen phone canvas is much taller than the inline compact canvas.
  // Use the extra height for a closer, more readable default camera.
  const expanded = compact && size.height > 450;
  const baseDistance = useRef(20);
  const desiredDistance = useRef(20);
  const controlsTarget: Vec3 = training
    ? compact ? expanded ? [0, -6, 0] : [0, -7, 0] : [0, -2, 0]
    : compact ? [0, 2, 0] : [0, 1.4, 0];
  const target = useRef<Vec3>(controlsTarget);
  const layout = useRef("");
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;

  useEffect(() => {
    const aspect = size.width / Math.max(1, size.height);
    const base = Math.hypot(4.6, 10);
    const distance = training
      ? compact ? expanded ? 42 : 50 : Math.max(base * 1.2, 23)
      : compact ? 26 : Math.max(base, 12.8 / (Math.tan((42 * Math.PI) / 360) * aspect));
    baseDistance.current = distance;
    desiredDistance.current = distance / zoomRef.current;
    const nextTarget = controlsTarget;
    target.current = nextTarget;
    const key = `${compact}-${training}-${size.width}-${size.height}`;
    if (layout.current !== key) {
      layout.current = key;
      const scale = distance / base;
      const position: Vec3 = compact
        ? training ? [0, nextTarget[1] + 3, desiredDistance.current] : [0, 3, desiredDistance.current]
        : [0, nextTarget[1] + 4.6 * scale, 10 * scale / zoomRef.current];
      camera.position.set(...position);
      camera.lookAt(...nextTarget);
    }
    if (controls.current) {
      controls.current.target.set(...nextTarget);
      controls.current.update();
    }
  }, [compact, camera, size.width, size.height, training]);

  useEffect(() => { desiredDistance.current = baseDistance.current / zoom; }, [zoom]);

  useFrame(() => {
    const goal = new THREE.Vector3(...target.current);
    const offset = camera.position.clone().sub(goal);
    const currentDistance = offset.length();
    const nextDistance = THREE.MathUtils.lerp(currentDistance, desiredDistance.current, 0.12);
    if (Math.abs(nextDistance - currentDistance) > 0.001) {
      offset.setLength(nextDistance);
      camera.position.copy(goal).add(offset);
    }
    if (controls.current) {
      controls.current.target.copy(goal);
      controls.current.update();
    }
  });

  return (
    <OrbitControls
      ref={controls}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      enablePan={false}
      minDistance={4}
      maxDistance={60}
      maxPolarAngle={Math.PI / 2.08}
      minPolarAngle={0.18}
      target={controlsTarget}
    />
  );
}

function SceneContent({ flow, net, selected, onSelect, captionOptions, paused, zoom, training, selectedToken, onTokenSelect }: {
  flow: InferenceFlow;
  net: GPTNet;
  selected: FlowStageId;
  onSelect: (id: FlowStageId) => void;
  captionOptions: SceneCaptionOptions;
  paused: boolean;
  zoom: number;
  training: boolean;
  selectedToken: number;
  onTokenSelect?: (index: number) => void;
}) {
  const { size } = useThree();
  const compact = size.width < 640;
  const positions = useMemo<Vec3[]>(() => compact ? [
    [-2.5, 6, 0], [2.5, 6, 0], [-2.5, 0, 0], [2.5, 0, 0], [0, -6, 0],
  ] : [
    [-8.2, 0, 0.8], [-4.1, 0, 0], [0, 0, -0.8], [4.1, 0, 0], [8.2, 0, 0.8],
  ], [compact]);
  const connectors = useMemo<Vec3[][]>(() => positions.slice(0, -1).map((from, index) => {
    const to = positions[index + 1];
    if (compact) {
      return [
        [from[0], from[1] + 1.4, from[2] + 0.8],
        [(from[0] + to[0]) / 2 + 0.45, (from[1] + to[1]) / 2 + 1.8, (from[2] + to[2]) / 2 + 0.8],
        [to[0], to[1] + 1.4, to[2] + 0.8],
      ];
    }
    return [
      [from[0] + 1.25, from[1] + 1.5, from[2] + 0.2],
      [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2 + 2.0, (from[2] + to[2]) / 2 + 0.45],
      [to[0] - 1.25, to[1] + 1.5, to[2] + 0.2],
    ];
  }), [positions, compact]);

  const trainingPositions = useMemo<Partial<Record<FlowStageId, Vec3>>>(() => compact ? {
    example: [0, -10, 0],
    target: [-2.5, -14, 0],
    loss: [2.5, -14, 0],
    backprop: [-2.5, -18, 0],
    adam: [2.5, -18, 0],
  } : {
    example: [-10, -5.5, 0.8],
    target: [-5, -5.5, 0.8],
    loss: [0, -5.5, 0.8],
    backprop: [5, -5.5, 0.8],
    adam: [10, -5.5, 0.8],
  }, [compact]);
  const pointFor = (id: FlowStageId): Vec3 => trainingPositions[id] ?? [0, 0, 0];
  const path = (from: Vec3, to: Vec3, lift = 0): Vec3[] => [
    from,
    [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2 + lift, (from[2] + to[2]) / 2 + 0.5],
    to,
  ];
  const predictionActive = selected === "next" || selected === "loss";
  const exampleActive = selected === "example";
  const targetActive = selected === "target" || selected === "loss" || exampleActive;
  const lossActive = selected === "loss" || selected === "backprop";
  const adamActive = selected === "backprop" || selected === "adam";

  return (
    <>
      <color attach="background" args={["#070d19"]} />
      <fogExp2 attach="fog" args={["#070d19", 0.018]} />
      <ambientLight intensity={0.55} />
      <hemisphereLight args={["#7aa2ff", "#0b1020", 0.55]} />
      <directionalLight position={[10, 16, 12]} intensity={1.15} color="#dbeafe" castShadow />
      <directionalLight position={[-12, 8, -8]} intensity={0.35} color="#818cf8" />
      <pointLight position={[0, 7, 12]} intensity={0.9} color="#38bdf8" distance={40} />
      {!compact && !training && (
        <>
          <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
            <planeGeometry args={[80, 80]} />
            <meshStandardMaterial color="#080d1a" roughness={0.85} metalness={0.15} />
          </mesh>
          <Grid position={[0, 0.01, 0]} args={[60, 60]} cellSize={1} cellThickness={0.6} cellColor="#101b31" sectionSize={5} sectionThickness={1.1} sectionColor="#172554" fadeDistance={45} fadeStrength={1.8} infiniteGrid />
          <ContactShadows position={[0, 0.03, 0]} opacity={0.55} scale={42} blur={2.6} far={7} resolution={512} color="#000814" />
        </>
      )}
      {connectors.map((points, index) => (
        <group key={index} data-scene-forward-connector={index + 1}>
          {/* Forward is always cyan. The yellow target path is rendered
              separately below and meets the prediction only at Loss. */}
          <FlowPath points={points} color="#67e8f9" count={8} speed={0.22} active={selected === FLOW_STAGES[index + 1].id} paused={paused} />
        </group>
      ))}
      {FLOW_STAGES.map((stage, index) => (
        <FlowBlock key={stage.id} stage={stage} index={index} position={positions[index]} selected={selected === stage.id} flow={flow} net={net} onSelect={onSelect} captionOptions={captionOptions} paused={paused} selectedToken={selectedToken} onTokenSelect={onTokenSelect} />
      ))}
      {training && <>
        <group data-scene-training-flow>
          <FlowPath points={path(positions[4], pointFor("loss"), -1)} color="#67e8f9" count={7} speed={0.2} active={predictionActive} dimmed={!predictionActive} paused={paused} />
          <FlowPath points={path(pointFor("example"), pointFor("target"), 0.5)} color="#facc15" count={5} speed={0.18} active={exampleActive} dimmed={!exampleActive} paused={paused} />
          <FlowPath points={path(pointFor("target"), pointFor("loss"), 0.5)} color="#facc15" count={6} speed={0.18} active={targetActive} dimmed={!targetActive} paused={paused} />
          <FlowPath points={path(pointFor("loss"), pointFor("backprop"), 0.5)} color="#4ade80" count={6} speed={0.2} reverse active={lossActive} dimmed={!lossActive} paused={paused} />
          <FlowPath points={path(pointFor("backprop"), pointFor("adam"), 0.5)} color="#4ade80" count={6} speed={0.2} reverse active={adamActive} dimmed={!adamActive} paused={paused} />
        </group>
        {TRAINING_FLOW_STAGES.map((stage, index) => (
          <FlowBlock key={stage.id} stage={stage} index={index + FLOW_STAGES.length} position={pointFor(stage.id)} selected={selected === stage.id} flow={flow} net={net} onSelect={onSelect} captionOptions={captionOptions} paused={paused} selectedToken={selectedToken} onTokenSelect={onTokenSelect} />
        ))}
      </>}
      <CameraRig compact={compact} zoom={zoom} training={training} />
    </>
  );
}

export function TransformerScene({
  flow,
  net,
  selected,
  onSelect,
  onStageSelect,
  afterFlow,
  training = false,
  selectedToken = 0,
  onTokenSelect,
  head = 0,
  gradientNorm = 0,
  trainingCycle = null,
  step,
  onStep,
  playing,
  onPlaying,
  paused,
  compact = false,
}: {
  flow: InferenceFlow;
  net: GPTNet;
  selected?: FlowStageId;
  onSelect?: (id: FlowStageId) => void;
  onStageSelect?: (id: FlowStageId) => void;
  afterFlow?: InferenceFlow;
  training?: boolean;
  selectedToken?: number;
  onTokenSelect?: (index: number) => void;
  head?: number;
  gradientNorm?: number;
  trainingCycle?: TrainingCycleSnapshot | null;
  step?: number;
  onStep?: (step: number) => void;
  playing?: boolean;
  onPlaying?: (playing: boolean) => void;
  paused?: boolean;
  compact?: boolean;
}) {
  const [internalPlaying, setInternalPlaying] = useState(false);
  const [zoom, setZoom] = useState(1);
  const isPlaying = playing ?? internalPlaying;
  const stepCount = training ? TRAINING_STEP_STAGES.length : FLOW_STAGES.length;
  const currentStep = Math.max(0, Math.min(stepCount - 1, step ?? 0));
  const selectedId = selected ?? (training
    ? TRAINING_STEP_STAGES[currentStep]
    : FLOW_STAGES[currentStep].id);
  const selectedIndex = training
    ? currentStep
    : Math.max(0, FLOW_STAGES.findIndex((stage) => stage.id === selectedId));
  const controlStep = training ? currentStep : selectedIndex;
  const animationPaused = paused ?? (playing === undefined ? false : !isPlaying);

  const selectIndex = (index: number) => {
    const next = Math.max(0, Math.min(stepCount - 1, index));
    if (training) {
      if (onStep) onStep(next);
      else onSelect?.(TRAINING_STEP_STAGES[next]);
      return;
    }
    if (onStep) onStep(next);
    else onSelect?.(FLOW_STAGES[next].id);
  };
  const selectStage = (id: FlowStageId) => {
    if (onStageSelect) {
      onStageSelect(id);
      return;
    }
    onSelect?.(id);
    if (training) {
      const nextStep = id === "target" ? 1 : id === "loss" ? 2 : id === "backprop" ? 3 : id === "adam" ? 4 : 0;
      if (onStep) onStep(nextStep);
      return;
    }
    const index = FLOW_STAGES.findIndex((stage) => stage.id === id);
    if (onStep) onStep(index);
  };
  const setPlaying = (value: boolean) => {
    if (onPlaying) onPlaying(value);
    else setInternalPlaying(value);
  };

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      if (training) selectIndex((currentStep + 1) % stepCount);
      else selectIndex((selectedIndex + 1) % FLOW_STAGES.length);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [isPlaying, selectedIndex, currentStep, training, stepCount, onStep, onSelect]);

  return (
    <div className={`relative scene-canvas w-full overflow-hidden rounded-xl border border-white/10 bg-[#070d19] ${compact ? "h-[clamp(240px,37vh,400px)] lg:h-auto lg:min-h-0 lg:flex-1" : "h-[360px] md:h-[410px]"}`} data-transformer-scene data-scene-step={controlStep + 1} data-scene-training-step={training ? currentStep + 1 : undefined} data-scene-playing={isPlaying} data-scene-training={training} data-scene-flow={training ? "training-two-streams" : "inference-single-stream"} data-scene-stage={selectedId} data-scene-selected-token={selectedToken} data-scene-selected-token-id={flow.ids[selectedToken]} data-token-selection-color={TOKEN_SELECT_COLOR}>
      <Canvas shadows dpr={[1, 1.5]} camera={{ position: [0, 9.5, 19], fov: 42 }} gl={{ antialias: true }}>
        <SceneContent flow={flow} net={net} selected={selectedId} onSelect={selectStage} captionOptions={{ training, afterFlow, trainingCycle, selectedToken, head, gradientNorm }} paused={animationPaused} zoom={zoom} training={training} selectedToken={selectedToken} onTokenSelect={onTokenSelect} />
      </Canvas>
      <div className="pointer-events-none absolute right-3 top-3 hidden rounded-lg border border-white/10 bg-[#070d19]/80 px-2.5 py-1.5 text-[10px] backdrop-blur-sm md:block" data-scene-flow-legend>
        {training ? <span><b className="text-cyan-200">A · вход</b><span className="mx-1 text-slate-500">+</span><b className="text-yellow-200">B · target → Loss</b></span> : <span className="text-cyan-200">только forward · один поток</span>}
      </div>
      <div className="pointer-events-none absolute left-3 top-3 hidden rounded-lg border border-white/10 bg-[#070d19]/75 px-2.5 py-1.5 text-[10px] text-slate-400 backdrop-blur-sm md:block">
        3D · перетащите для вращения · колесо — масштаб
      </div>
      <div className="absolute inset-x-2 bottom-2 flex flex-wrap items-center gap-1 rounded-lg border border-white/10 bg-[#070d19]/85 p-1.5 backdrop-blur-sm">
        <button type="button" aria-label="Назад по шагам 3D" onClick={() => selectIndex(controlStep - 1)} disabled={controlStep === 0} className="rounded-md bg-white/5 px-2 py-1 text-[11px] text-slate-200 disabled:opacity-30">←</button>
        <button type="button" aria-label={isPlaying ? "Пауза анимации" : "Запустить шаги"} onClick={() => setPlaying(!isPlaying)} className="rounded-md bg-cyan-400/20 px-2 py-1 text-[11px] text-cyan-100">{isPlaying ? "⏸" : "▶"}</button>
        <button type="button" aria-label="Вперёд по шагам 3D" onClick={() => selectIndex(controlStep + 1)} disabled={controlStep === stepCount - 1} className="rounded-md bg-white/5 px-2 py-1 text-[11px] text-slate-200 disabled:opacity-30">→</button>
        <span className="px-1 font-mono text-[10px] text-slate-400">{controlStep + 1}/{stepCount}</span>
        <div className="ml-auto flex items-center gap-1">
          <button type="button" aria-label="Приблизить 3D" onClick={() => setZoom((value) => Math.min(2, value + 0.15))} className="rounded-md bg-white/5 px-2 py-1 text-[12px] text-slate-200">+</button>
          <button type="button" aria-label="Отдалить 3D" onClick={() => setZoom((value) => Math.max(0.65, value - 0.15))} className="rounded-md bg-white/5 px-2 py-1 text-[12px] text-slate-200">−</button>
          <button type="button" aria-label="Сбросить zoom 3D" onClick={() => setZoom(1)} className="rounded-md bg-white/5 px-2 py-1 text-[9px] text-slate-400">zoom</button>
        </div>
      </div>
    </div>
  );
}
