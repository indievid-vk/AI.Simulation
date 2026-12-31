import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Edges, Billboard } from "@react-three/drei";
import type { Stage } from "../data/stages";
import type { EmbedPoint, SpacePoint } from "../sim/engine";
import { makeBadgeTexture, makeTitleTexture, makeNoteTexture } from "../three/textures";
import { StageGlyph } from "./Glyphs";

export interface StageBlockProps {
  stage: Stage;
  position: [number, number, number];
  rotationY?: number;
  selected: boolean;
  active: boolean;
  hovered: boolean;
  dimmed: boolean;
  visited: boolean;
  liveCaption?: string;
  embedPoints?: EmbedPoint[];
  spacePoints?: SpacePoint[];
  classCount?: number;
  onSelect: (id: number) => void;
  onHover: (id: number | null) => void;
}

const W = 2.5;
const H = 2.6;
const D = 1.5;
/** the note picture is 640 x 110 */
const NOTE: [number, number] = [2.3, (2.3 * 110) / 640];

export function StageBlock({
  stage,
  position,
  rotationY = 0,
  selected,
  active,
  hovered,
  dimmed,
  visited,
  liveCaption,
  embedPoints,
  spacePoints,
  classCount,
  onSelect,
  onHover,
}: StageBlockProps) {
  const group = useRef<THREE.Group>(null);
  const shell = useRef<THREE.Mesh>(null);
  const ring = useRef<THREE.Mesh>(null);
  const light = useRef<THREE.PointLight>(null);

  const badge = useMemo(() => makeBadgeTexture(stage.id, stage.color), [stage]);
  const title = useMemo(
    () => makeTitleTexture(stage.title, stage.subtitle, stage.accent),
    [stage],
  );
  const note = useMemo(
    () => makeNoteTexture([liveCaption || stage.formula], stage.accent, 640),
    [stage, liveCaption],
  );

  const baseScale = selected ? 1.1 : hovered ? 1.05 : 1;

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (!group.current) return;
    const target = baseScale;
    const s = THREE.MathUtils.lerp(group.current.scale.x, target, 0.08);
    group.current.scale.setScalar(s);
    group.current.position.y = Math.sin(t * 0.85 + stage.id * 1.7) * 0.05;

    if (shell.current) {
      const m = shell.current.material as THREE.MeshStandardMaterial;
      const goal = dimmed ? 0.08 : selected ? 0.34 : active ? 0.3 : 0.16;
      m.opacity = THREE.MathUtils.lerp(m.opacity, goal, 0.08);
    }
    if (ring.current) {
      const m = ring.current.material as THREE.MeshBasicMaterial;
      m.opacity = THREE.MathUtils.lerp(
        m.opacity,
        active || selected ? 0.95 : dimmed ? 0.15 : 0.45,
        0.08,
      );
      ring.current.rotation.z = t * 0.4;
      const rs = 1 + Math.sin(t * 2.2) * 0.02;
      ring.current.scale.setScalar(rs);
    }
    if (light.current) {
      const goal = active ? 3.2 : selected ? 2.4 : dimmed ? 0.4 : 1.0;
      light.current.intensity = THREE.MathUtils.lerp(light.current.intensity, goal, 0.08);
    }
  });

  return (
    <group position={position} rotation={[0, rotationY, 0]}>
      {/* pedestal */}
      <mesh position={[0, 0.05, 0]} receiveShadow>
        <cylinderGeometry args={[1.5, 1.62, 0.12, 40]} />
        <meshStandardMaterial color="#0f1729" roughness={0.7} metalness={0.2} />
      </mesh>
      <mesh ref={ring} position={[0, 0.115, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[1.28, 1.42, 48]} />
        <meshBasicMaterial
          color={stage.color}
          transparent
          opacity={0.5}
          side={THREE.DoubleSide}
        />
      </mesh>

      <group
        ref={group}
        onPointerOver={(e) => {
          e.stopPropagation();
          onHover(stage.id);
        }}
        onPointerOut={() => onHover(null)}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(stage.id);
        }}
      >
        {/* glass shell */}
        <mesh ref={shell} position={[0, H / 2 + 0.1, 0]} castShadow>
          <boxGeometry args={[W, H, D]} />
          <meshStandardMaterial
            color={stage.color}
            transparent
            opacity={0.18}
            roughness={0.12}
            metalness={0.55}
            depthWrite={false}
            side={THREE.DoubleSide}
          />
          <Edges
            scale={1.001}
            threshold={15}
            lineWidth={selected || active ? 2.6 : 1.6}
            color={selected || active ? stage.accent : stage.color}
            transparent
            opacity={dimmed ? 0.22 : 0.85}
            depthWrite={false}
          />
        </mesh>

        {/* inner core glow */}
        <mesh position={[0, H / 2 + 0.1, -0.2]} raycast={() => null}>
          <boxGeometry args={[W - 0.35, H - 0.5, 0.12]} />
          <meshBasicMaterial color={stage.color} transparent opacity={dimmed ? 0.05 : 0.14} />
        </mesh>

        {/* glyph */}
        <group
          position={[0, H / 2 + 0.28, 0.15]}
          visible={!dimmed || selected}
        >
          <StageGlyph
            kind={stage.glyph}
            color={stage.color}
            active={active || selected}
            points={embedPoints}
            spacePoints={spacePoints}
            classCount={classCount}
          />
        </group>

        <pointLight
          ref={light}
          position={[0, H / 2 + 0.1, 0.6]}
          color={stage.color}
          distance={5}
          intensity={1}
        />

        {/* formula plaque on the front */}
        <Billboard position={[0, 0.42, D / 2 + 0.35]}>
          <mesh raycast={() => null} renderOrder={3}>
            <planeGeometry args={NOTE} />
            <meshBasicMaterial
              map={note}
              transparent
              opacity={dimmed ? 0.35 : 1}
              depthWrite={false}
            />
          </mesh>
        </Billboard>
      </group>

      {/* floating title above the block */}
      <Billboard position={[0, H + 0.78, 0.35]}>
        <group>
          <mesh raycast={() => null} renderOrder={4}>
            <planeGeometry args={[3.3, 0.82]} />
            <meshBasicMaterial
              map={title}
              transparent
              opacity={dimmed ? 0.3 : 1}
              depthWrite={false}
            />
          </mesh>
          <mesh position={[0, 0.56, 0]} raycast={() => null} renderOrder={4}>
            <planeGeometry args={[0.58, 0.58]} />
            <meshBasicMaterial
              map={badge}
              transparent
              opacity={dimmed ? 0.3 : 1}
              depthWrite={false}
            />
          </mesh>
        </group>
      </Billboard>

      {visited && !active && !selected && (
        <mesh position={[0, H - 0.35, D / 2 + 0.1]} raycast={() => null}>
          <circleGeometry args={[0.1, 16]} />
          <meshBasicMaterial color="#4ade80" transparent opacity={0.9} depthWrite={false} />
        </mesh>
      )}
    </group>
  );
}
