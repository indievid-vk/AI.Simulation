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
const HOME_FOV_RADIANS = (46 * Math.PI) / 180;
const HOME_MIN_WIDTH = 34;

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

export function homeView(aspect = 1.6): { pos: Vec3; target: Vec3 } {
  const safeAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : 1.6;
  const baseDistance = Math.hypot(
    CAMERA_HOME[0] - TARGET_HOME[0],
    CAMERA_HOME[1] - TARGET_HOME[1],
    CAMERA_HOME[2] - TARGET_HOME[2],
  );
  // Fit the complete row of blocks into narrower canvases as well.
  const horizontalHalfTangent = Math.tan(HOME_FOV_RADIANS / 2) * safeAspect;
  const distance = Math.max(baseDistance, HOME_MIN_WIDTH / (2 * horizontalHalfTangent));
  const scale = distance / baseDistance;
  const pos: Vec3 = [
    TARGET_HOME[0] + (CAMERA_HOME[0] - TARGET_HOME[0]) * scale,
    TARGET_HOME[1] + (CAMERA_HOME[1] - TARGET_HOME[1]) * scale,
    TARGET_HOME[2] + (CAMERA_HOME[2] - TARGET_HOME[2]) * scale,
  ];
  return { pos, target: TARGET_HOME };
}

export const CONNECTOR_COLORS = {
  forward: "#38bdf8",
  backprop: "#fb7185",
  label: "#c084fc",
  loop: "#2dd4bf",
  checkpoint: "#60a5fa",
};
