/**
 * Shared geometry, kinematics cost, and obstacle bound utilities for ATLAS-6R.
 * Pure ES module with no Node-only dependencies (browser + CLI compatible).
 */

export const JOINT_SPEED_LIMITS = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
export const COMMAND_OVERHEAD_S = 0.15;

export function dist3(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.hypot(dx, dy, dz);
}

export function distXY(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function jointDist(q1, q2) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = q1[i] - q2[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * Estimates joint-space motion duration using ATLAS-6R motor speed limits.
 */
export function estimateJointMoveTime(q1, q2, speedScale = 0.8) {
  let maxT = 0;
  for (let i = 0; i < 6; i++) {
    const t = Math.abs(q2[i] - q1[i]) / (JOINT_SPEED_LIMITS[i] * speedScale);
    if (t > maxT) maxT = t;
  }
  return COMMAND_OVERHEAD_S + maxT;
}

export function median(values) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

/**
 * Returns axis-aligned bounding box { minX, maxX, minY, maxY, minZ, maxZ }
 * for any obstacle (box or cylinder).
 */
export function getObstacleAABB(obs) {
  const [x, y, z] = obs.position;
  if (obs.type === 'cylinder') {
    const r = obs.radius ?? 0.05;
    const h = obs.height ?? 0.2;
    return {
      minX: x - r,
      maxX: x + r,
      minY: y - r,
      maxY: y + r,
      minZ: z - h / 2,
      maxZ: z + h / 2,
    };
  }
  const [sx, sy, sz] = obs.size ?? [0.1, 0.1, 0.1];
  return {
    minX: x - sx / 2,
    maxX: x + sx / 2,
    minY: y - sy / 2,
    maxY: y + sy / 2,
    minZ: z - sz / 2,
    maxZ: z + sz / 2,
  };
}

/**
 * Clamps a 3D point inside workspace bounds with a safety margin.
 */
export function clampToWorkspace(pos, workspace, margin = 0.05) {
  if (!workspace) return [...pos];
  return [
    clamp(pos[0], workspace.xMin + margin, workspace.xMax - margin),
    clamp(pos[1], workspace.yMin + margin, workspace.yMax - margin),
    clamp(pos[2], workspace.zMin + margin, workspace.zMax - margin),
  ];
}
