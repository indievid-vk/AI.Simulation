import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Line } from "@react-three/drei";

const dummy = new THREE.Object3D();

export interface FlowPathProps {
  points: [number, number, number][];
  color: string;
  count?: number;
  speed?: number;
  reverse?: boolean;
  radius?: number;
  active?: boolean;
  dimmed?: boolean;
  dashed?: boolean;
  pulse?: boolean;
  paused?: boolean;
}

export function FlowPath({
  points,
  color,
  count = 14,
  speed = 0.14,
  reverse = false,
  radius = 0.032,
  active = false,
  dimmed = false,
  dashed = false,
  pulse = false,
  paused = false,
}: FlowPathProps) {
  const movers = useRef<THREE.InstancedMesh>(null);
  const tube = useRef<THREE.Mesh>(null);

  const curve = useMemo(
    () =>
      new THREE.CatmullRomCurve3(
        points.map((p) => new THREE.Vector3(p[0], p[1], p[2])),
        false,
        "catmullrom",
        0.4,
      ),
    [points],
  );

  const tubeGeom = useMemo(
    () =>
      new THREE.TubeGeometry(
        curve,
        Math.max(60, points.length * 22),
        radius,
        7,
        false,
      ),
    [curve, radius, points.length],
  );

  const linePoints = useMemo(
    () => curve.getPoints(Math.max(60, points.length * 22)),
    [curve, points.length],
  );

  useFrame(({ clock }) => {
    if (paused) return;
    const t = clock.elapsedTime;
    if (movers.current) {
      const n = count;
      for (let i = 0; i < n; i++) {
        let u = ((t * speed + i / n) % 1);
        if (reverse) u = 1 - u;
        const p = curve.getPoint(u);
        const jitter = Math.sin(t * 2 + i * 1.7) * 0.03;
        dummy.position.set(p.x, p.y + jitter, p.z);
        const s = (active ? 1.5 : 1) * (0.7 + 0.4 * Math.abs(Math.sin(t * 3 + i)));
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        movers.current.setMatrixAt(i, dummy.matrix);
      }
      movers.current.instanceMatrix.needsUpdate = true;
      const m = movers.current.material as THREE.MeshBasicMaterial;
      m.opacity = dimmed ? 0.25 : active ? 1 : 0.75;
    }
    if (tube.current) {
      const m = tube.current.material as THREE.MeshBasicMaterial;
      const goal = dimmed ? 0.1 : active ? 0.6 : pulse ? 0.45 : 0.28;
      m.opacity = THREE.MathUtils.lerp(m.opacity, goal, 0.06);
    }
  });

  return (
    <group>
      {dashed ? (
        <Line
          points={linePoints}
          color={color}
          lineWidth={active ? 3 : 1.8}
          dashed
          dashScale={3}
          dashSize={0.35}
          gapSize={0.3}
          transparent
          opacity={dimmed ? 0.25 : active ? 0.95 : 0.6}
        />
      ) : (
        <mesh ref={tube} geometry={tubeGeom} raycast={() => null}>
          <meshBasicMaterial
            color={color}
            transparent
            opacity={0.3}
            depthWrite={false}
            blending={THREE.AdditiveBlending}
          />
        </mesh>
      )}

      <instancedMesh ref={movers} args={[undefined, undefined, count]} raycast={() => null}>
        <sphereGeometry args={[radius * 2.6, 10, 10]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={0.85}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </instancedMesh>

    </group>
  );
}
