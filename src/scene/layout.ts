export type Vec3 = [number, number, number];

/** 7 training stages on a gentle arc, plus a checkpoint behind the scene. */
export const BLOCK_SPACING = 4.3;

export function blockPos(i: number): Vec3 {
  const x = (i - 3) * BLOCK_SPACING;
  const z = -1.9 * Math.pow(x / (BLOCK_SPACING * 3), 2);
  return [x, 0, z];
}

export const CHECKPOINT_POS: Vec3 = [0, 0, -9.8];

export function blockRotY(i: number) {
  const [x] = blockPos(i);
  return x * 0.02;
}

const CAMERA_HOME: Vec3 = [0, 12.5, 21.5];
const TARGET_HOME: Vec3 = [0, 1.8, -0.6];

export function focusFor(i: number): { pos: Vec3; target: Vec3 } {
  const [x, , z] = blockPos(i);
  return {
    pos: [x * 0.94, 5.2, z + 9.8],
    target: [x, 1.6, z],
  };
}

export function focusCheckpoint(): { pos: Vec3; target: Vec3 } {
  return { pos: [4.5, 5.6, 0.5], target: [0, 1.6, CHECKPOINT_POS[2]] };
}

export function homeView(): { pos: Vec3; target: Vec3 } {
  return { pos: CAMERA_HOME, target: TARGET_HOME };
}

export const CONNECTOR_COLORS = {
  forward: "#38bdf8",
  backprop: "#fb7185",
  label: "#c084fc",
  loop: "#2dd4bf",
  checkpoint: "#60a5fa",
};
