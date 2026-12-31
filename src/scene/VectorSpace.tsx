import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import type { SpacePoint } from "../sim/engine";

const LABEL_COLORS: Record<string, string> = {};
const PALETTE = ["#f472b6", "#38bdf8", "#fbbf24", "#34d399", "#a78bfa", "#fb7185", "#22d3ee"];

function colorFor(label: string) {
  if (!LABEL_COLORS[label]) {
    LABEL_COLORS[label] = PALETTE[Object.keys(LABEL_COLORS).length % PALETTE.length];
  }
  return LABEL_COLORS[label];
}

/** Example vectors inside block 3: a small 3D PCA projection. */
export function VectorSpace({
  points,
  radius,
  labels,
}: {
  points: SpacePoint[];
  radius: number;
  /** drei keeps HTML labels on screen even when the parent is hidden, so ask explicitly */
  labels: boolean;
}) {
  const group = useRef<THREE.Group>(null);
  const ptsRef = useRef<THREE.Group>(null);

  const wire = useMemo(() => {
    const r = radius;
    const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
    const cube: THREE.Vector3[] = [];
    for (const a of [-r, r]) {
      for (const b of [-r, r]) {
        cube.push(v(-r, a, b), v(r, a, b), v(a, -r, b), v(a, r, b), v(a, b, -r), v(a, b, r));
      }
    }
    const axis = [v(-r, 0, 0), v(r, 0, 0), v(0, -r, 0), v(0, r, 0), v(0, 0, -r), v(0, 0, r)];
    return { cube, axis };
  }, [radius]);

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (group.current) {
      group.current.rotation.y = t * 0.12 + Math.sin(t * 0.3) * 0.1;
      group.current.rotation.x = Math.sin(t * 0.24) * 0.12;
    }
    if (ptsRef.current) {
      ptsRef.current.children.forEach((c, i) => {
        const p = points[i];
        const s = p?.highlight ? 1 + 0.35 * Math.sin(t * 3.4) : 1;
        c.scale.setScalar(Math.max(0.5, s));
      });
    }
  });

  const S = radius;
  const pos = (p: SpacePoint): [number, number, number] => [p.x * S, p.y * S * 0.85, p.z * S];
  const current = points.find((p) => p.highlight);
  const at = current && pos(current);

  return (
    <group ref={group}>
      {/* translucent volume */}
      <mesh raycast={() => null}>
        <boxGeometry args={[S * 2, S * 1.7, S * 2]} />
        <meshBasicMaterial color="#0b1830" transparent opacity={0.28} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <Line points={wire.cube} color="#2b4a7a" lineWidth={1} transparent opacity={0.55} segments />
      <Line points={wire.axis} color="#4b7bb5" lineWidth={1} transparent opacity={0.5} segments />

      {/* example points; the current phrase is white, its class stays secret until step 5 */}
      <group ref={ptsRef}>
        {points.map((p, i) => {
          const c = p.highlight ? "#ffffff" : colorFor(p.label);
          return (
            <mesh key={p.id + i} position={pos(p)}>
              <sphereGeometry args={[p.highlight ? 0.075 : 0.045, 12, 12]} />
              <meshStandardMaterial
                color={c}
                emissive={c}
                emissiveIntensity={p.highlight ? 0.9 : 0.55}
                roughness={0.3}
                metalness={0.2}
              />
            </mesh>
          );
        })}
      </group>

      {at && (
        <Line
          points={[new THREE.Vector3(...at), new THREE.Vector3(at[0], -S * 0.85, at[2])]}
          color="#ffffff"
          lineWidth={1}
          dashed
          dashSize={0.06}
          gapSize={0.05}
          transparent
          opacity={0.35}
        />
      )}

      {labels && at && (
        <Html position={[at[0], at[1] + 0.24, at[2]]} center style={{ pointerEvents: "none" }}>
          <div className="w-max rounded-md bg-[#0a1020]/90 px-2 py-0.5 text-[12px] font-semibold text-white">
            ваша фраза
          </div>
        </Html>
      )}
    </group>
  );
}
