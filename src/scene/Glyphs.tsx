import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import type { EmbedPoint, SpacePoint } from "../sim/engine";
import { EMBED_DIM, HIDDEN } from "../sim/engine";
import { VectorSpace } from "./VectorSpace";



/* ---------------------------------------------------------------- dataset */
function DatasetGlyph({ color, active }: { color: string; active: boolean }) {
  const g = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    if (!g.current) return;
    const t = clock.elapsedTime;
    g.current.rotation.y = Math.sin(t * 0.4) * 0.25;
  });
  const items = useMemo(
    () =>
      [
        { p: [-0.5, 0.35, 0.25], s: 0.42 },
        { p: [0.5, 0.3, -0.2], s: 0.36 },
        { p: [-0.35, -0.4, -0.25], s: 0.34 },
        { p: [0.42, -0.45, 0.3], s: 0.3 },
      ] as const,
    [],
  );
  return (
    <group ref={g}>
      {items.map((it, i) => (
        <group key={i} position={it.p as unknown as THREE.Vector3Tuple}>
          <mesh>
            <boxGeometry args={[it.s, it.s, it.s]} />
            <meshStandardMaterial
              color={i % 2 === 0 ? color : "#dbeafe"}
              roughness={0.35}
              metalness={0.1}
              emissive={color}
              emissiveIntensity={active ? 0.5 : 0.12}
            />
          </mesh>
          <mesh position={[0, it.s / 2 + 0.12, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[it.s * 0.34, it.s * 0.44, 20]} />
            <meshBasicMaterial color="#fbbf24" transparent opacity={0.9} />
          </mesh>
        </group>
      ))}
      {/* link chain between them */}
      <mesh rotation={[0, 0.4, 0]}>
        <torusGeometry args={[0.72, 0.035, 10, 40, Math.PI * 1.2]} />
        <meshStandardMaterial color="#fbbf24" emissive="#fbbf24" emissiveIntensity={0.6} />
      </mesh>
    </group>
  );
}

/* ----------------------------------------------------------------- tokens */
function TokensGlyph({ color, active }: { color: string; active: boolean }) {
  const g = useRef<THREE.Group>(null);
  const scan = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (g.current) {
      g.current.rotation.y = Math.sin(t * 0.5) * 0.18;
      g.current.children.forEach((c, i) => {
        const p = (t * 0.6 + i * 0.22) % 1;
        const mesh = c as THREE.Mesh;
        mesh.position.y = 0.15 + Math.abs(Math.sin(p * Math.PI)) * 0.28;
        mesh.scale.setScalar(0.8 + Math.sin(p * Math.PI) * 0.35);
      });
    }
    if (scan.current) {
      const p = (t * 0.45) % 1;
      scan.current.position.x = -1 + p * 2;
      const m = scan.current.material as THREE.MeshBasicMaterial;
      m.opacity = active ? 0.5 : 0.22;
    }
  });
  return (
    <group>
      <group ref={g}>
        {[0, 1, 2].map((i) => (
          <mesh key={i} position={[(i - 1) * 0.52, 0.2, 0]}>
            <boxGeometry args={[0.3, 0.3, 0.3]} />
            <meshStandardMaterial
              color={color}
              emissive={color}
              emissiveIntensity={active ? 0.7 : 0.3}
              roughness={0.3}
            />
          </mesh>
        ))}
      </group>
      {/* scanner plane slicing words into tokens */}
      <mesh ref={scan} position={[0, 0.2, 0.25]}>
        <planeGeometry args={[0.03, 1.1]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.3} depthWrite={false} />
      </mesh>
      <mesh position={[0, -0.42, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.55, 0.6, 32]} />
        <meshBasicMaterial color={color} transparent opacity={0.5} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

/* ------------------------------------------------------------- embeddings */
function EmbeddingsGlyph({
  color,
  active,
  points,
  spacePoints,
}: {
  color: string;
  active: boolean;
  points?: EmbedPoint[];
  spacePoints?: SpacePoint[];
}) {
  /* When example-space points are supplied we render a volumetric 3-D plot
     of the example vectors instead of the flat vocabulary plate. */
  const volumetric = Boolean(spacePoints && spacePoints.length > 0);

  const g = useRef<THREE.Group>(null);
  const ptsRef = useRef<THREE.Group>(null);

  const gridGeo = useMemo(() => {
    const pts: number[] = [];
    const w = 1.05;
    const h = 0.62;
    const step = 0.21;
    for (let x = -w; x <= w + 1e-6; x += step) pts.push(x, -h, 0, x, h, 0);
    for (let y = -h; y <= h + 1e-6; y += step) pts.push(-w, y, 0, w, y, 0);
    return new THREE.BufferGeometry().setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(pts), 3),
    );
  }, []);

  const axesGeo = useMemo(() => {
    const w = 1.05;
    const h = 0.62;
    const pts = [-w, 0, 0, w, 0, 0, 0, -h, 0, 0, h, 0];
    return new THREE.BufferGeometry().setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(pts), 3),
    );
  }, []);

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (g.current) {
      g.current.rotation.y = Math.sin(t * 0.4) * 0.22;
      g.current.rotation.x = Math.cos(t * 0.32) * 0.08;
    }
    if (ptsRef.current) {
      ptsRef.current.children.forEach((c, i) => {
        const activePt = (points?.[i]?.active ?? false);
        const s = activePt
          ? 1 + 0.35 * Math.sin(t * 3.2 + i)
          : active
            ? 1 + 0.08 * Math.sin(t * 2 + i)
            : 1;
        c.scale.setScalar(Math.max(0.6, s));
      });
    }
  });

  const shown = (points ?? []).slice(0, 64);

  if (volumetric) {
    return (
      <group position={[0, 0.15, 0]}>
        <VectorSpace points={spacePoints!} radius={0.6} labels={active} />
      </group>
    );
  }

  return (
    <group ref={g}>
      {/* hologram plate */}
      <mesh position={[0, 0.1, -0.02]} raycast={() => null}>
        <planeGeometry args={[2.2, 1.34]} />
        <meshBasicMaterial
          color="#0b1830"
          transparent
          opacity={0.62}
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <lineSegments geometry={gridGeo}>
        <lineBasicMaterial color={color} transparent opacity={0.22} />
      </lineSegments>
      <lineSegments geometry={axesGeo}>
        <lineBasicMaterial color={color} transparent opacity={0.7} />
      </lineSegments>

      <group ref={ptsRef} position={[0, 0.1, 0.03]}>
        {shown.map((p, i) => (
          <mesh key={p.word + i} position={[p.x * 0.98, p.y * 0.56, 0.02]}>
            <sphereGeometry args={[p.active ? 0.05 : 0.028, 10, 10]} />
            <meshBasicMaterial
              color={p.active ? "#ffffff" : color}
              transparent
              opacity={p.active ? 1 : 0.55}
            />
          </mesh>
        ))}
      </group>

      {active &&
        shown
        .filter((p) => p.active)
        .slice(0, 6)
        .map((p, i) => (
          <Html
            key={p.word + i}
            position={[p.x * 0.98, p.y * 0.56 + 0.2, 0.05]}
            center
            sprite
            style={{ pointerEvents: "none" }}
          >
            <div
              className="w-max rounded-md px-2 py-0.5 text-[12px] font-semibold text-white"
              style={{ background: `${color}cc`, border: `1px solid ${color}` }}
            >
              {p.word}
            </div>
          </Html>
        ))}

    </group>
  );
}

/* ---------------------------------------------------------------- forward */
function ForwardGlyph({
  color,
  active,
  classCount,
}: {
  color: string;
  active: boolean;
  classCount: number;
}) {
  // same shape as the real network: inputs, hidden neurons, one neuron per class
  const layers = useMemo(() => [EMBED_DIM, HIDDEN, classCount], [classCount]);
  const spacing = 0.85;
  const nodes = useRef<THREE.InstancedMesh>(null);
  const lines = useRef<THREE.LineSegments>(null);
  const pulse = useRef<THREE.Points>(null);

  const nodePos = useMemo(() => {
    const arr: THREE.Vector3[] = [];
    layers.forEach((n, li) => {
      for (let i = 0; i < n; i++) {
        arr.push(
          new THREE.Vector3(
            (li - (layers.length - 1) / 2) * spacing,
            (i - (n - 1) / 2) * Math.min(0.36, 1.7 / n),
            0,
          ),
        );
      }
    });
    return arr;
  }, [layers, spacing]);

  const segments = useMemo(() => {
    const pts: number[] = [];
    let idx = 0;
    const offsets: number[] = [];
    layers.forEach((n) => {
      offsets.push(idx);
      idx += n;
    });
    for (let l = 0; l < layers.length - 1; l++) {
      for (let i = 0; i < layers[l]; i++) {
        for (let j = 0; j < layers[l + 1]; j++) {
          const a = nodePos[offsets[l] + i];
          const b = nodePos[offsets[l + 1] + j];
          pts.push(a.x, a.y, a.z, b.x, b.y, b.z);
        }
      }
    }
    return new Float32Array(pts);
  }, [layers, nodePos]);

  const PULSES = 3;

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (nodes.current) {
      const m = nodes.current.material as THREE.MeshBasicMaterial;
      m.opacity = active ? 1 : 0.75;
      nodePos.forEach((p, i) => {
        const s = 0.9 + 0.35 * Math.sin(t * 3 - i * 0.6) * (active ? 1 : 0.4);
        dummy.position.set(p.x, p.y, p.z);
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        nodes.current!.setMatrixAt(i, dummy.matrix);
      });
      nodes.current.instanceMatrix.needsUpdate = true;
    }
    if (lines.current) {
      const m = lines.current.material as THREE.LineBasicMaterial;
      m.opacity = active ? 0.45 : 0.2;
    }
    if (pulse.current) {
      const pos = pulse.current.geometry.attributes.position as THREE.BufferAttribute;
      const speed = active ? 0.55 : 0.22;
      for (let k = 0; k < PULSES; k++) {
        const phase = (t * speed + k / PULSES) % 1;
        const li = Math.min(layers.length - 1, Math.floor(phase * layers.length));
        const base = layerStart(layers, li);
        const jitter = (k * 7 + Math.floor(t * 2.5)) % layers[li];
        const p = nodePos[base + jitter];
        pos.setXYZ(k, p.x, p.y, 0.14);
      }
      pos.needsUpdate = true;
    }
  });

  return (
    <group>
      <lineSegments ref={lines}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[segments, 3]} />
        </bufferGeometry>
        <lineBasicMaterial color={color} transparent opacity={0.25} />
      </lineSegments>
      <instancedMesh ref={nodes} args={[undefined, undefined, nodePos.length]}>
        <sphereGeometry args={[0.06, 14, 14]} />
        <meshBasicMaterial color={color} transparent opacity={0.9} />
      </instancedMesh>
      <points ref={pulse}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[new Float32Array(PULSES * 3), 3]} />
        </bufferGeometry>
        <pointsMaterial color="#ffffff" size={0.13} transparent opacity={0.9} sizeAttenuation />
      </points>
    </group>
  );
}

function layerStart(layers: number[], li: number) {
  let s = 0;
  for (let i = 0; i < li; i++) s += layers[i];
  return s;
}

const dummy = new THREE.Object3D();

/* ------------------------------------------------------------------- loss */
/** Logits: a bar chart over the vocabulary, the winner highlighted. */
function LogitsGlyph({ color, active }: { color: string; active: boolean }) {
  const bars = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (!bars.current) return;
    bars.current.children.forEach((c, i) => {
      const v = 0.25 + 0.75 * Math.abs(Math.sin(t * (active ? 1.8 : 0.7) + i * 1.3));
      c.scale.y = v;
      c.position.y = -0.5 + v / 2;
    });
  });
  return (
    <group ref={bars}>
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <mesh key={i} position={[-0.55 + i * 0.22, -0.5, 0]}>
          <boxGeometry args={[0.14, 1, 0.14]} />
          <meshStandardMaterial
            color={i === 2 ? "#ffffff" : color}
            emissive={i === 2 ? "#ffffff" : color}
            emissiveIntensity={i === 2 ? 0.9 : 0.45}
            transparent
            opacity={0.9}
          />
        </mesh>
      ))}
    </group>
  );
}

function LossGlyph({ color, active }: { color: string; active: boolean }) {
  const bar = useRef<THREE.Mesh>(null);
  const dial = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    const v = active ? 0.35 + 0.15 * Math.sin(t * 1.4) : 0.55 + 0.05 * Math.sin(t * 0.8);
    if (bar.current) {
      bar.current.scale.y = v;
      bar.current.position.y = -0.45 + (v * 1.0) / 2;
    }
    if (dial.current) {
      dial.current.rotation.z = THREE.MathUtils.lerp(
        dial.current.rotation.z,
        -1.1 + v * 2.2,
        0.05,
      );
    }
  });
  return (
    <group>
      {/* gauge arc */}
      <mesh rotation={[0, 0, 0]}>
        <torusGeometry args={[0.62, 0.05, 10, 32, Math.PI]} />
        <meshStandardMaterial color="#334155" roughness={0.6} />
      </mesh>
      <group ref={dial} position={[0, -0.05, 0]}>
        <mesh position={[0, 0.32, 0.02]}>
          <boxGeometry args={[0.05, 0.66, 0.05]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.9} />
        </mesh>
      </group>
      <mesh position={[0, -0.05, 0.06]}>
        <cylinderGeometry args={[0.09, 0.09, 0.08, 16]} />
        <meshStandardMaterial color="#e2e8f0" />
      </mesh>
      {/* bar chart */}
      <mesh ref={bar} position={[0.75, -0.45, 0.1]}>
        <boxGeometry args={[0.22, 1.0, 0.22]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={active ? 0.8 : 0.35}
          transparent
          opacity={0.85}
        />
      </mesh>
    </group>
  );
}

/* --------------------------------------------------------------- backprop */
function BackpropGlyph({ color, active }: { color: string; active: boolean }) {
  const arrows = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (!arrows.current) return;
    arrows.current.children.forEach((c, i) => {
      const off = ((t * (active ? 0.8 : 0.35) + i * 0.33) % 1) * 2.0;
      c.position.x = 1.0 - off;
      c.position.y = -0.55 + off * 0.55;
      const m = (c as THREE.Mesh).material as THREE.MeshStandardMaterial;
      m.opacity = 0.25 + (1 - Math.abs(off - 1)) * 0.7;
    });
  });
  return (
    <group>
      <mesh position={[-0.9, -0.55, 0]} rotation={[0, 0, 0]}>
        <boxGeometry args={[0.42, 0.42, 0.42]} />
        <meshStandardMaterial color="#475569" roughness={0.5} />
      </mesh>
      <mesh position={[0.9, 0.45, 0]}>
        <octahedronGeometry args={[0.3, 0]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.7} />
      </mesh>
      <group ref={arrows}>
        {[0, 1, 2].map((i) => (
          <mesh key={i} rotation={[0, 0, Math.PI * 0.78]}>
            <coneGeometry args={[0.13, 0.42, 10]} />
            <meshStandardMaterial
              color={color}
              emissive={color}
              emissiveIntensity={0.8}
              transparent
            />
          </mesh>
        ))}
      </group>
    </group>
  );
}

/* -------------------------------------------------------------- optimizer */
function OptimizerGlyph({ color, active }: { color: string; active: boolean }) {
  const g1 = useRef<THREE.Mesh>(null);
  const g2 = useRef<THREE.Mesh>(null);
  const slider = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (g1.current) g1.current.rotation.z += (active ? 0.035 : 0.012);
    if (g2.current) g2.current.rotation.z -= (active ? 0.05 : 0.02);
    if (slider.current) {
      slider.current.position.x = -0.25 + 0.25 * Math.sin(t * (active ? 1.6 : 0.6));
    }
  });
  return (
    <group>
      <mesh ref={g1} position={[-0.35, 0.28, 0]}>
        <torusGeometry args={[0.34, 0.1, 8, 12]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.5} metalness={0.4} roughness={0.3} />
      </mesh>
      <mesh ref={g2} position={[0.42, 0.42, -0.05]}>
        <torusGeometry args={[0.22, 0.075, 8, 10]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.5} roughness={0.3} />
      </mesh>
      <mesh position={[-0.5, -0.45, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.035, 0.035, 1.7, 10]} />
        <meshStandardMaterial color="#64748b" />
      </mesh>
      <group ref={slider} position={[0, -0.45, 0]}>
        <mesh>
          <cylinderGeometry args={[0.14, 0.14, 0.16, 16]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.8} />
        </mesh>
      </group>
      <mesh position={[0.55, -0.45, 0]}>
        <boxGeometry args={[0.12, 0.24, 0.12]} />
        <meshStandardMaterial color="#f87171" emissive="#f87171" emissiveIntensity={0.6} />
      </mesh>
    </group>
  );
}

/* ------------------------------------------------------------- checkpoint */
function CheckpointGlyph({ color }: { color: string; active: boolean }) {
  const ring = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (ring.current) {
      ring.current.rotation.y = t * 0.5;
      ring.current.rotation.x = Math.PI / 2 + Math.sin(t * 0.6) * 0.2;
    }
  });
  return (
    <group>
      <mesh ref={ring}>
        <torusGeometry args={[0.5, 0.05, 12, 40]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.9} />
      </mesh>
      <mesh>
        <boxGeometry args={[0.34, 0.5, 0.34]} />
        <meshStandardMaterial color="#cbd5e1" metalness={0.5} roughness={0.25} />
      </mesh>
      <mesh position={[0, 0.12, 0.19]} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[0.12, 0.035, 8, 20, Math.PI]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.7} />
      </mesh>
    </group>
  );
}

export function StageGlyph({
  kind,
  color,
  active,
  points,
  spacePoints,
  classCount = 3,
}: {
  kind: string;
  color: string;
  active: boolean;
  points?: EmbedPoint[];
  spacePoints?: SpacePoint[];
  classCount?: number;
}) {
  switch (kind) {
    case "dataset":
      return <DatasetGlyph color={color} active={active} />;
    case "tokens":
      return <TokensGlyph color={color} active={active} />;
    case "embeddings":
      return (
        <EmbeddingsGlyph
          color={color}
          active={active}
          points={points}
          spacePoints={spacePoints}
        />
      );
    case "forward":
      return <ForwardGlyph key={classCount} color={color} active={active} classCount={classCount} />;
    case "logits":
      return <LogitsGlyph color={color} active={active} />;
    case "loss":
      return <LossGlyph color={color} active={active} />;
    case "backprop":
      return <BackpropGlyph color={color} active={active} />;
    case "optimizer":
      return <OptimizerGlyph color={color} active={active} />;
    default:
      return <CheckpointGlyph color={color} active={active} />;
  }
}
