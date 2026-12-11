/**
 * Deterministic, layered collision-aware motion planner for ATLAS-6R.
 * Stage A: Direct path (all IK branches)
 * Stage B: Adaptive waypoint generation from obstacle bounds & workspace
 * Stage C: Bounded deterministic A* over feasible IK configurations
 * Stage D: Route simplification (shortcutting)
 */

import {
  clampToWorkspace,
  dist3,
  estimateJointMoveTime,
  getObstacleAABB,
  jointDist,
} from './geometry.js';

function poseKey(pos, yaw) {
  return `${pos[0].toFixed(3)},${pos[1].toFixed(3)},${pos[2].toFixed(3)},${(yaw ?? 0).toFixed(3)}`;
}

function jointsKey(q) {
  return q.map((v) => v.toFixed(4)).join(',');
}

export class MotionPlanner {
  constructor(tools, env) {
    this.tools = tools;
    this.env = env;
    this.ikCache = new Map();
    this.colCache = new Map();
    this.segCache = new Map();
  }

  /**
   * Must be called whenever the gripper's held-object state changes,
   * because swept collision geometry includes the carried object.
   */
  invalidateCache() {
    this.colCache.clear();
    this.segCache.clear();
  }

  solveIKCached(position, yaw = 0, seedJoints = null) {
    const key = poseKey(position, yaw);
    if (!this.ikCache.has(key)) {
      const targetPose = { position, yaw };
      const res = this.tools.solveIK(targetPose, seedJoints ? { seedJoints } : {});
      if (!res.ok) {
        this.ikCache.set(key, []);
      } else {
        const sols = res.data.allSolutions?.length
          ? res.data.allSolutions.map((s) => (Array.isArray(s) ? s : s.joints))
          : [res.data.joints];
        this.ikCache.set(key, sols);
      }
    }
    return this.ikCache.get(key);
  }

  checkPoseCollision(joints) {
    const key = jointsKey(joints);
    if (!this.colCache.has(key)) {
      const res = this.tools.checkCollision(joints);
      this.colCache.set(key, res.ok ? res.data : { colliding: true, minClearance: -1 });
    }
    return this.colCache.get(key);
  }

  checkSegmentCollision(fromJoints, toJoints) {
    const k1 = jointsKey(fromJoints);
    const k2 = jointsKey(toJoints);
    const key = k1 < k2 ? `${k1}|${k2}` : `${k2}|${k1}`;
    if (!this.segCache.has(key)) {
      const res = this.tools.checkCollision({ fromJoints, toJoints });
      this.segCache.set(key, res.ok ? res.data : { colliding: true, minClearance: -1 });
    }
    return this.segCache.get(key);
  }

  /**
   * Plans a collision-free joint-space path from startJoints to targetPose.
   * Returns { ok, jointsPath: number[][], tcpPath: number[][], stage: string }
   */
  planPath(startJoints, targetPose, { speedScale = 0.8, holdingObject = false } = {}) {
    const targetPos = targetPose.position;
    const targetYaw = targetPose.yaw ?? 0;

    const goalBranches = this.solveIKCached(targetPos, targetYaw, startJoints);
    if (goalBranches.length === 0) {
      return { ok: false, reason: 'UNREACHABLE_TARGET', jointsPath: [], tcpPath: [] };
    }

    // Filter goal branches that are statically collision-free
    const validGoals = goalBranches.filter((q) => !this.checkPoseCollision(q).colliding);
    if (validGoals.length === 0) {
      return { ok: false, reason: 'GOAL_IN_COLLISION', jointsPath: [], tcpPath: [] };
    }

    // Stage A: Direct path across all valid goal IK branches
    let bestDirect = null;
    let bestDirectCost = Infinity;
    for (const gq of validGoals) {
      const seg = this.checkSegmentCollision(startJoints, gq);
      if (!seg.colliding) {
        const cost = estimateJointMoveTime(startJoints, gq, speedScale);
        if (cost < bestDirectCost) {
          bestDirectCost = cost;
          bestDirect = gq;
        }
      }
    }
    if (bestDirect) {
      return {
        ok: true,
        jointsPath: [bestDirect],
        tcpPath: [targetPos],
        stage: 'direct',
      };
    }

    // Stage B: Adaptive waypoint generation from obstacles & workspace
    const startFk = this.tools.computeFK(startJoints);
    const startPos = startFk.ok
      ? (startFk.data.tcpPose?.position ?? startFk.data.tcpPosition ?? startFk.data.position ?? [0.38, 0, 0.6])
      : [0.38, 0, 0.6];
    const candidatePositions = this.generateAdaptiveWaypoints(
      startPos,
      targetPos,
      holdingObject
    );

    // Build nodes: 0 = start, 1..G = validGoals, G+1..N = intermediate IK configs
    const nodes = [{ joints: startJoints, pos: startPos, isGoal: false }];
    const goalIndices = [];
    for (const gq of validGoals) {
      goalIndices.push(nodes.length);
      nodes.push({ joints: gq, pos: targetPos, isGoal: true });
    }

    for (const pos of candidatePositions) {
      const branches = this.solveIKCached(pos, targetYaw, startJoints);
      for (const q of branches) {
        if (!this.checkPoseCollision(q).colliding) {
          nodes.push({ joints: q, pos, isGoal: false });
        }
      }
    }

    // Stage C: Bounded deterministic A* over feasible IK configurations
    const rawJointPath = this.runBoundedAStar(nodes, goalIndices, speedScale);
    if (!rawJointPath) {
      return { ok: false, reason: 'NO_COLLISION_FREE_PATH', jointsPath: [], tcpPath: [] };
    }

    // Stage D: Route simplification (shortcutting)
    const simplified = this.simplifyPath(rawJointPath);
    // Drop the starting configuration so jointsPath contains only target moves
    const moves = simplified.slice(1);
    const tcpPath = moves.map((q) => {
      const fk = this.tools.computeFK(q);
      return fk.ok
        ? (fk.data.tcpPose?.position ?? fk.data.tcpPosition ?? fk.data.position ?? targetPos)
        : targetPos;
    });

    return {
      ok: true,
      jointsPath: moves,
      tcpPath,
      stage: 'astar',
    };
  }

  generateAdaptiveWaypoints(startPos, targetPos, holdingObject) {
    const ws = this.env.workspace;
    const obstacles = this.env.obstacles ?? [];
    const clearance = holdingObject ? 0.16 : 0.12;
    const pts = [];

    const addPt = (p) => {
      pts.push(clampToWorkspace(p, ws, 0.06));
    };

    // Midpoint & elevated midpoints
    const midX = (startPos[0] + targetPos[0]) / 2;
    const midY = (startPos[1] + targetPos[1]) / 2;
    const baseZ = Math.max(startPos[2], targetPos[2]);

    for (const z of [baseZ + 0.15, baseZ + 0.3, 0.55, 0.7]) {
      addPt([midX, midY, z]);
    }

    // Obstacle-derived lateral & elevated detours
    for (const obs of obstacles) {
      const aabb = getObstacleAABB(obs);
      const cx = (aabb.minX + aabb.maxX) / 2;
      const cy = (aabb.minY + aabb.maxY) / 2;
      const topZ = aabb.maxZ + clearance;

      // Over-the-top candidate if within workspace Z
      if (!ws || topZ < ws.zMax - 0.08) {
        addPt([cx, cy, topZ]);
        addPt([midX, midY, topZ]);
      }

      // Lateral detours around obstacle AABB at multiple heights
      const heights = [
        Math.max(0.22, baseZ),
        0.38,
        0.54,
      ];
      for (const z of heights) {
        addPt([aabb.minX - clearance, cy, z]);
        addPt([aabb.maxX + clearance, cy, z]);
        addPt([cx, aabb.minY - clearance, z]);
        addPt([cx, aabb.maxY + clearance, z]);
        // Diagonal corners for tight corridors
        addPt([aabb.maxX + clearance, aabb.minY - clearance, z]);
        addPt([aabb.maxX + clearance, aabb.maxY + clearance, z]);
        addPt([aabb.minX - clearance, aabb.minY - clearance, z]);
        addPt([aabb.minX - clearance, aabb.maxY + clearance, z]);
      }
    }

    // Deduplicate quantized points deterministically
    const seen = new Set();
    const unique = [];
    for (const p of pts) {
      const k = `${p[0].toFixed(2)},${p[1].toFixed(2)},${p[2].toFixed(2)}`;
      if (!seen.has(k)) {
        seen.add(k);
        unique.push(p);
      }
    }
    return unique;
  }

  runBoundedAStar(nodes, goalIndices, speedScale) {
    const goalSet = new Set(goalIndices);
    const n = nodes.length;
    const gScore = new Float64Array(n).fill(Infinity);
    const fScore = new Float64Array(n).fill(Infinity);
    const cameFrom = new Int32Array(n).fill(-1);
    const closed = new Uint8Array(n);

    const heuristic = (idx) => {
      let minH = Infinity;
      for (const gi of goalIndices) {
        const h = estimateJointMoveTime(nodes[idx].joints, nodes[gi].joints, speedScale);
        if (h < minH) minH = h;
      }
      return minH;
    };

    gScore[0] = 0;
    fScore[0] = heuristic(0);
    const open = [0];
    let expansions = 0;
    const maxExpansions = 180;

    while (open.length > 0 && expansions < maxExpansions) {
      // Deterministic lowest fScore selection
      let bestOpenIdx = 0;
      for (let i = 1; i < open.length; i++) {
        if (fScore[open[i]] < fScore[open[bestOpenIdx]]) {
          bestOpenIdx = i;
        }
      }
      const current = open.splice(bestOpenIdx, 1)[0];
      if (goalSet.has(current)) {
        const path = [];
        let cur = current;
        while (cur !== -1) {
          path.push(nodes[cur].joints);
          cur = cameFrom[cur];
        }
        return path.reverse();
      }

      closed[current] = 1;
      expansions++;

      // Sort neighbors by Euclidean/joint proximity to check promising edges first
      const neighbors = [];
      for (let j = 0; j < n; j++) {
        if (closed[j] || j === current) continue;
        const d = dist3(nodes[current].pos, nodes[j].pos) + 0.1 * jointDist(nodes[current].joints, nodes[j].joints);
        neighbors.push({ j, d });
      }
      neighbors.sort((a, b) => a.d - b.d);

      for (const { j } of neighbors) {
        const seg = this.checkSegmentCollision(nodes[current].joints, nodes[j].joints);
        if (seg.colliding) continue;

        const clearancePenalty = seg.minClearance < 0.04 ? (0.04 - seg.minClearance) * 5.0 : 0;
        const stepCost =
          estimateJointMoveTime(nodes[current].joints, nodes[j].joints, speedScale) +
          clearancePenalty;
        const tentativeG = gScore[current] + stepCost;

        if (tentativeG < gScore[j]) {
          cameFrom[j] = current;
          gScore[j] = tentativeG;
          fScore[j] = tentativeG + heuristic(j);
          if (!open.includes(j)) {
            open.push(j);
          }
        }
      }
    }

    return null;
  }

  simplifyPath(jointsPath) {
    if (jointsPath.length <= 2) return jointsPath;
    const result = [jointsPath[0]];
    let i = 0;
    while (i < jointsPath.length - 1) {
      let farthest = i + 1;
      for (let j = jointsPath.length - 1; j > i + 1; j--) {
        const seg = this.checkSegmentCollision(jointsPath[i], jointsPath[j]);
        if (!seg.colliding) {
          farthest = j;
          break;
        }
      }
      result.push(jointsPath[farthest]);
      i = farthest;
    }
    return result;
  }
}
