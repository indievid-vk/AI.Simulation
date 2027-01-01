import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, ContactShadows, Grid, useCursor, Billboard } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { GPT_STAGES, STAGES, TRAIN_STAGES, type Stage } from "../data/stages";
import { StageBlock } from "./StageBlock";
import { FlowPath } from "./Flows";
import { LiveOverlay } from "./LiveOverlay";
import type { EmbedPoint, SpacePoint, Trace } from "../sim/engine";
import type { GPTTrace } from "../sim/transformer";
import {
  blockPos,
  blockRotY,
  CHECKPOINT_POS,
  CONNECTOR_COLORS,
  homeView,
  type Vec3,
} from "./layout";
import { makeGlowTexture, makeNoteTexture } from "../three/textures";

/* --------------------------------------------------------- camera rig ---- */
function CameraRig({
  focusKey,
  controls,
}: {
  focusKey: { pos: Vec3; target: Vec3; k: string };
  controls: React.RefObject<OrbitControlsImpl | null>;
}) {
  const { camera, size } = useThree();
  const start = useRef({ pos: new THREE.Vector3(), target: new THREE.Vector3() });
  const t = useRef(1);
  const first = useRef(true);
  const view = focusKey.k.startsWith("home")
    ? homeView(size.width / Math.max(1, size.height))
    : focusKey;

  useEffect(() => {
    const c = controls.current;
    if (first.current) {
      first.current = false;
      camera.position.set(...view.pos);
      start.current.target.set(...view.target);
      if (c) {
        c.target.set(...view.target);
        c.update();
      }
      t.current = 1;
      return;
    }
    start.current.pos.copy(camera.position);
    start.current.target.copy(c?.target ?? new THREE.Vector3());
    t.current = 0;
  }, [focusKey, camera, controls, size.width, size.height]);

  useFrame((_, dt) => {
    if (t.current >= 1) return;
    t.current = Math.min(1, t.current + dt / 1.15);
    const e = t.current < 0.5 ? 2 * t.current * t.current : 1 - Math.pow(-2 * t.current + 2, 2) / 2;
    const dp = new THREE.Vector3(...view.pos);
    const dt2 = new THREE.Vector3(...view.target);
    camera.position.lerpVectors(start.current.pos, dp, e);
    if (controls.current) {
      controls.current.target.lerpVectors(start.current.target, dt2, e);
      controls.current.update();
    }
  });
  return null;
}

/* --------------------------------------------------------- atmosphere ---- */
function DustField() {
  const pts = useRef<THREE.Points>(null);
  const geo = useMemo(() => {
    const n = 420;
    const arr = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      arr[i * 3] = (Math.random() - 0.5) * 60;
      arr[i * 3 + 1] = Math.random() * 22;
      arr[i * 3 + 2] = (Math.random() - 0.5) * 60;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    return g;
  }, []);

  useFrame(({ clock }) => {
    if (!pts.current) return;
    const t = clock.elapsedTime;
    const pos = pts.current.geometry.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const y = (pos.getY(i) + 0.012 * (1 + (i % 3))) % 22;
      pos.setY(i, y);
      pos.setX(i, pos.getX(i) + Math.sin(t * 0.25 + i) * 0.0016);
    }
    pos.needsUpdate = true;
  });

  return (
    <points ref={pts} geometry={geo}>
      <pointsMaterial
        size={0.08}
        color="#93c5fd"
        transparent
        opacity={0.5}
        depthWrite={false}
        blending={THREE.AdditiveBlending}
        sizeAttenuation
      />
    </points>
  );
}

function BackdropGlow({
  position,
  color,
  scale,
}: {
  position: Vec3;
  color: string;
  scale: number;
}) {
  const tex = useMemo(() => makeGlowTexture(), []);
  return (
    <mesh position={position} raycast={() => null}>
      <planeGeometry args={[scale, scale]} />
      <meshBasicMaterial
        map={tex}
        color={color}
        transparent
        opacity={0.28}
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </mesh>
  );
}

/* ------------------------------------------------------------ connectors -- */
function Connectors({ activeStep, dimmed, gpt }: { activeStep: number | null; dimmed: boolean; gpt: boolean }) {
  const P = (i: number) => blockPos(i);
  const loopNoteTex = useMemo(
    () => makeNoteTexture(["следующий батч", "веса уже обновлены"], CONNECTOR_COLORS.loop, 560),
    [],
  );

  const forwardSegs = useMemo(() => {
    const segs: Vec3[][] = [];
    for (let i = 0; i < 6; i++) {
      const a = P(i);
      const b = P(i + 1);
      const mid: Vec3 = [(a[0] + b[0]) / 2, 1.85, (a[2] + b[2]) / 2 + 0.35];
      segs.push([
        [a[0] + 1.45, 1.65, a[2] + 0.1],
        mid,
        [b[0] - 1.45, 1.65, b[2] + 0.1],
      ]);
    }
    return segs;
  }, []);

  const back1 = useMemo<Vec3[]>(
    () => [
      [P(6)[0] - 0.4, 3.5, P(6)[2] + 1.1],
      [(P(6)[0] + P(5)[0]) / 2, 5.4, (P(6)[2] + P(5)[2]) / 2 + 1.4],
      [P(5)[0] + 0.4, 3.5, P(5)[2] + 1.1],
    ],
    [],
  );

  const back2 = useMemo<Vec3[]>(
    () => [
      [P(5)[0] - 0.4, 3.5, P(5)[2] + 1.1],
      [(P(5)[0] + P(4)[0]) / 2, 5.4, (P(5)[2] + P(4)[2]) / 2 + 1.4],
      [P(4)[0] + 0.4, 3.5, P(4)[2] + 1.1],
    ],
    [],
  );

  // the target tokens bypass the model and go straight to the loss
  const labelArc = useMemo<Vec3[]>(
    () => {
      const loss = gpt ? P(5) : P(4);
      return [
        [P(0)[0] + 0.4, 3.2, P(0)[2] + 0.4],
        [P(0)[0] - 1.6, 7.4, P(0)[2] - 1.2],
        [1.2, 8.8, -3.6],
        [loss[0] - 0.2, 6.6, loss[2] - 1.2],
        [loss[0], 3.4, loss[2] + 0.2],
      ];
    },
    [gpt],
  );

  const loopArc = useMemo<Vec3[]>(
    () => {
      // in GPT mode the loop starts at the optimizer block behind the scene
      const from: Vec3 = gpt ? [CHECKPOINT_POS[0], 1.0, CHECKPOINT_POS[2] + 2.4] : [P(6)[0] + 0.6, 1.0, P(6)[2] + 2.4];
      return [
        from,
        [9.2, 0.42, 6.4],
        [0, 0.32, 8.0],
        [-9.2, 0.42, 6.4],
        [P(0)[0] - 0.6, 1.0, P(0)[2] + 2.4],
      ];
    },
    [gpt],
  );

  const cpArc = useMemo<Vec3[]>(
    () => [
      [P(6)[0] - 1.2, 3.4, P(6)[2] - 0.6],
      [9.6, 7.0, -4.8],
      [4.2, 6.6, -8.8],
      [1.6, 3.2, CHECKPOINT_POS[2] + 0.8],
    ],
    [],
  );

  return (
    <group>
      {forwardSegs.map((pts, i) => (
        <FlowPath
          key={`f${i}`}
          points={pts}
          color={CONNECTOR_COLORS.forward}
          count={12}
          speed={0.2}
          active={activeStep === i}
          dimmed={dimmed}
        />
      ))}
      <FlowPath
        points={back1}
        color={CONNECTOR_COLORS.backprop}
        count={10}
        speed={0.2}
        reverse
        active={activeStep === 5 || activeStep === 6}
        dimmed={dimmed}
        pulse
      />
      <FlowPath
        points={back2}
        color={CONNECTOR_COLORS.backprop}
        count={10}
        speed={0.2}
        reverse
        active={activeStep === 5}
        dimmed={dimmed}
        pulse
      />
      <FlowPath
        points={labelArc}
        color={CONNECTOR_COLORS.label}
        count={12}
        speed={0.16}
        dashed
        active={activeStep === 4}
        dimmed={dimmed}
      />
      <FlowPath
        points={loopArc}
        color={CONNECTOR_COLORS.loop}
        count={26}
        speed={0.1}
        dashed
        radius={0.026}
        active={activeStep === 6}
        dimmed={dimmed}
      />
      {!gpt && (
      <FlowPath
        points={cpArc}
        color={CONNECTOR_COLORS.checkpoint}
        count={12}
        speed={0.14}
        dashed
        active={activeStep === 7}
        dimmed={dimmed}
      />
      )}

      {/* annotation: the loop restarts with a NEW batch, weights already updated */}
      <Billboard position={[0, 1.35, 8.0]}>
        <mesh raycast={() => null} renderOrder={5}>
          <planeGeometry args={[2.6, (2.6 * 180) / 560]} />
          <meshBasicMaterial
            map={loopNoteTex}
            transparent
            opacity={dimmed ? 0.3 : 0.95}
            depthWrite={false}
          />
        </mesh>
      </Billboard>
    </group>
  );
}

/* ---------------------------------------------------------------- scene --- */
export interface NeuralSceneProps {
  selected: number | null;
  hovered: number | null;
  activeStep: number | null;
  visited: number[];
  focus: { pos: Vec3; target: Vec3; k: string };
  captions: Record<number, string>;
  trace: Trace | null;
  after: Trace | null;
  applied: boolean;
  embedPoints: EmbedPoint[];
  spacePoints: SpacePoint[];
  classCount: number;
  gpt: boolean;
  gptTrace: GPTTrace | null;
  tokenOf: (id: number) => string;
  onSelect: (id: number) => void;
  onHover: (id: number | null) => void;
}

export function NeuralScene({
  selected,
  hovered,
  activeStep,
  visited,
  focus,
  captions,
  trace,
  after,
  applied,
  embedPoints,
  spacePoints,
  classCount,
  gpt,
  gptTrace,
  tokenOf,
  onSelect,
  onHover,
}: NeuralSceneProps) {
  const trainStages: Stage[] = gpt ? GPT_STAGES.slice(0, 7) : TRAIN_STAGES;
  const lastStage: Stage = gpt ? GPT_STAGES[7] : STAGES[7];
  const controls = useRef<OrbitControlsImpl | null>(null);
  const [idle, setIdle] = useState(true);
  useCursor(hovered !== null);

  // Keep every stage readable while an inspector is open.
  const dimmed = false;

  return (
    <>
      <color attach="background" args={["#060a14"]} />
      <fogExp2 attach="fog" args={["#060a14", 0.016]} />

      {/* ---------------- soft lighting ---------------- */}
      <ambientLight intensity={0.5} />
      <hemisphereLight args={["#7aa2ff", "#0b1020", 0.55]} />
      <directionalLight
        position={[10, 16, 12]}
        intensity={1.15}
        color="#dbeafe"
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={1}
        shadow-camera-far={60}
        shadow-camera-left={-22}
        shadow-camera-right={22}
        shadow-camera-top={22}
        shadow-camera-bottom={-22}
        shadow-bias={-0.0006}
        shadow-radius={6}
      />
      <directionalLight position={[-12, 8, -8]} intensity={0.35} color="#818cf8" />
      <pointLight position={[0, 7, 12]} intensity={0.9} color="#38bdf8" distance={40} />
      <pointLight position={[-14, 4, 6]} intensity={0.7} color="#a855f7" distance={30} />
      <pointLight position={[14, 4, 4]} intensity={0.6} color="#2dd4bf" distance={30} />

      {/* ---------------- environment ---------------- */}
      <BackdropGlow position={[-16, 8, -20]} color="#4338ca" scale={34} />
      <BackdropGlow position={[18, 9, -22]} color="#0e7490" scale={38} />
      <BackdropGlow position={[0, 3, -34]} color="#7c3aed" scale={46} />
      <DustField />

      {/* ---------------- floor ---------------- */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
        <planeGeometry args={[120, 120]} />
        <meshStandardMaterial color="#080d1a" roughness={0.85} metalness={0.15} />
      </mesh>
      <Grid
        position={[0, 0.01, 0]}
        args={[70, 70]}
        cellSize={1}
        cellThickness={0.6}
        cellColor="#16233d"
        sectionSize={5}
        sectionThickness={1.1}
        sectionColor="#1e40af"
        fadeDistance={62}
        fadeStrength={1.4}
        infiniteGrid
        followCamera={false}
      />
      <ContactShadows
        position={[0, 0.03, 0]}
        opacity={0.6}
        scale={48}
        blur={2.6}
        far={7}
        resolution={1024}
        color="#000814"
      />

      <Connectors activeStep={activeStep} dimmed={dimmed} gpt={gpt} />

      {/* ---------------- training stage blocks ---------------- */}
      {trainStages.map((s, i) => (
        <StageBlock
          key={s.id}
          stage={s}
          position={blockPos(i)}
          rotationY={blockRotY(i)}
          selected={selected === s.id}
          active={activeStep === i}
          hovered={hovered === s.id}
          dimmed={dimmed && selected !== s.id}
          visited={visited.includes(s.id)}
          liveCaption={captions[s.id]}
          embedPoints={!gpt && s.glyph === "embeddings" ? embedPoints : undefined}
          spacePoints={!gpt && s.glyph === "embeddings" ? spacePoints : undefined}
          classCount={classCount}
          onSelect={onSelect}
          onHover={onHover}
        />
      ))}

      {/* ---------------- checkpoint ---------------- */}
      <StageBlock
        stage={lastStage}
        position={CHECKPOINT_POS}
        rotationY={0.15}
        selected={selected === 8}
        active={activeStep === 7}
        hovered={hovered === 8}
        dimmed={dimmed && selected !== 8}
        visited={visited.includes(8)}
        liveCaption={captions[8]}
        onSelect={onSelect}
        onHover={onHover}
      />

      <LiveOverlay trace={trace} after={after} activeStep={activeStep} applied={applied} gpt={gpt} gptTrace={gptTrace} tokenOf={tokenOf} />

      <OrbitControls
        ref={controls}
        makeDefault
        enablePan
        enableDamping
        dampingFactor={0.07}
        minDistance={6}
        maxDistance={48}
        maxPolarAngle={Math.PI / 2.06}
        minPolarAngle={0.15}
        autoRotate={idle && selected === null && activeStep === null}
        autoRotateSpeed={0.32}
        onStart={() => setIdle(false)}
      />
      <CameraRig focusKey={focus} controls={controls} />
    </>
  );
}
