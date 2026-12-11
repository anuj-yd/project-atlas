/**
 * PROJECT ATLAS — Level 1 Mission Controller
 *
 * Orchestrates environment discovery, collision-aware motion planning,
 * robust grasping with slip recovery, and safe placement on Processing Station B.
 * Pure ES module compatible with both browser dashboard and headless CLI.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */

import { MotionPlanner } from '../strategies/planner.js';
import {
  graspWithRecovery,
  moveSafelyToPose,
  observeObjectPose,
} from '../strategies/graspRecovery.js';

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetObjectId = env.destination?.targetObjectId ?? 'EM-01';
  const planner = new MotionPlanner(tools, env);

  // 1. Locate target object dynamically
  const objRes = observeObjectPose(tools, targetObjectId, 5);
  if (!objRes.ok) {
    return buildFailure(tools, env, context, 'OBJECT_NOT_FOUND', objRes.message);
  }
  const obj = objRes.data;
  const [ox, oy, oz] = obj.position;
  const objYaw = obj.yaw ?? 0;
  const objHeight = obj.size?.[2] ?? 0.08;

  // 2. Read destination platform dynamically
  const dest = env.destination;
  const [dx, dy] = dest.position;
  const surfaceZ = dest.surfaceZ ?? 0.04;
  // Release center of module just above surface (well within 45 mm limit)
  const releaseZ = surfaceZ + objHeight / 2 + 0.005;
  const destYaw = 0;

  const approachHeight = 0.14;

  // 3. Approach above EM-01
  const approachRes = moveSafelyToPose(
    tools,
    planner,
    { position: [ox, oy, oz + approachHeight], yaw: objYaw },
    { speedScale: 0.85, holdingObject: false }
  );
  if (!approachRes.ok) {
    return buildFailure(tools, env, context, approachRes.code, approachRes.message);
  }

  // 4. Descend, grasp, and recover from any transient slip
  const graspRes = graspWithRecovery(tools, planner, targetObjectId, { maxAttempts: 4 });
  if (!graspRes.ok) {
    return buildFailure(tools, env, context, graspRes.code, graspRes.message);
  }

  // 5. Lift EM-01 vertically before lateral transfer
  const liftRes = moveSafelyToPose(
    tools,
    planner,
    { position: [ox, oy, oz + approachHeight], yaw: objYaw },
    { speedScale: 0.65, holdingObject: true }
  );
  if (!liftRes.ok) {
    return buildFailure(tools, env, context, liftRes.code, liftRes.message);
  }

  // 6. Transfer to above Processing Station B
  const transferRes = moveSafelyToPose(
    tools,
    planner,
    { position: [dx, dy, releaseZ + approachHeight], yaw: destYaw },
    { speedScale: 0.85, holdingObject: true }
  );
  if (!transferRes.ok) {
    return buildFailure(tools, env, context, transferRes.code, transferRes.message);
  }

  // 7. Descend to safe release height
  const placeRes = moveSafelyToPose(
    tools,
    planner,
    { position: [dx, dy, releaseZ], yaw: destYaw },
    { speedScale: 0.45, holdingObject: true }
  );
  if (!placeRes.ok) {
    return buildFailure(tools, env, context, placeRes.code, placeRes.message);
  }

  // 8. Release object and invalidate collision cache
  const openRes = tools.openGripper();
  if (!openRes.ok) {
    return buildFailure(tools, env, context, openRes.code, openRes.message);
  }
  planner.invalidateCache();

  // 9. Retract slightly above destination
  const retractRes = moveSafelyToPose(
    tools,
    planner,
    { position: [dx, dy, releaseZ + 0.12], yaw: destYaw },
    { speedScale: 0.75, holdingObject: false }
  );
  if (!retractRes.ok) {
    return buildFailure(tools, env, context, retractRes.code, retractRes.message);
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-level1-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus,
  };
}

function buildFailure(tools, env, context, code, message) {
  return {
    controller: 'atlas-level1-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    error: { code, message },
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
