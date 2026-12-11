/**
 * Robust sensing, safe motion execution, and grasp/slip recovery for ATLAS-6R.
 */

import { median } from './geometry.js';

/**
 * Samples `getObjectPose(objectId)` multiple times and returns the median
 * position and yaw to mitigate bounded ±10 mm XY sensor noise without bias.
 */
export function observeObjectPose(tools, objectId, samples = 5) {
  const xs = [];
  const ys = [];
  const zs = [];
  const yaws = [];
  let lastData = null;

  for (let i = 0; i < samples; i++) {
    const res = tools.getObjectPose(objectId);
    if (!res.ok) {
      if (i === 0) return res;
      break;
    }
    lastData = res.data;
    xs.push(res.data.position[0]);
    ys.push(res.data.position[1]);
    zs.push(res.data.position[2]);
    yaws.push(res.data.yaw ?? 0);
  }

  return {
    ok: true,
    code: 'OK',
    data: {
      ...lastData,
      position: [median(xs), median(ys), median(zs)],
      yaw: median(yaws),
    },
  };
}

/**
 * Plans and executes a collision-free joint-space path to `targetPose`.
 * Replans once on unexpected movement failure within a bounded budget.
 */
export function moveSafelyToPose(
  tools,
  planner,
  targetPose,
  { speedScale = 0.8, holdingObject = false, maxReplans = 2 } = {}
) {
  for (let attempt = 0; attempt <= maxReplans; attempt++) {
    const startJoints = tools.getJointPositions().data;
    const plan = planner.planPath(startJoints, targetPose, {
      speedScale,
      holdingObject,
    });

    if (!plan.ok) {
      return { ok: false, code: plan.reason, message: `Planning failed: ${plan.reason}` };
    }

    if (plan.tcpPath.length > 0) {
      const startTcp = tools.getEndEffectorPose().data.position;
      tools.setPlannedPath([startTcp, ...plan.tcpPath]);
    }

    let failed = false;
    for (const q of plan.jointsPath) {
      const moveRes = tools.moveJoints(q, { speedScale });
      if (!moveRes.ok) {
        failed = true;
        if (attempt === maxReplans) {
          return moveRes;
        }
        break;
      }
    }

    if (!failed) {
      return { ok: true, code: 'OK', stage: plan.stage };
    }
  }

  return { ok: false, code: 'MOTION_FAILED', message: 'Exceeded replan budget' };
}

/**
 * Approaches, descends, grasps `objectId`, and recovers from transient
 * `GRIPPER_SLIP_FAULT` or `OBJECT_NOT_IN_RANGE` within a bounded retry budget.
 */
export function graspWithRecovery(tools, planner, objectId, { maxAttempts = 4 } = {}) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const poseRes = observeObjectPose(tools, objectId, 5);
    if (!poseRes.ok) {
      return poseRes;
    }
    const obj = poseRes.data;
    const [ox, oy, oz] = obj.position;
    const yaw = obj.yaw ?? 0;

    // Descend to grasp height (center of module)
    const graspPose = { position: [ox, oy, oz], yaw };
    const moveRes = moveSafelyToPose(tools, planner, graspPose, {
      speedScale: 0.45,
      holdingObject: false,
    });
    if (!moveRes.ok) {
      return moveRes;
    }

    const closeRes = tools.closeGripper();
    const gripper = tools.inspectGripper().data;

    if (closeRes.ok && gripper.holdingObjectId === objectId) {
      planner.invalidateCache();
      return { ok: true, code: 'OK', attempts: attempt, gripper };
    }

    // Recover from GRIPPER_SLIP_FAULT or OBJECT_NOT_IN_RANGE
    const openRes = tools.openGripper();
    if (!openRes.ok) {
      return openRes;
    }

    if (attempt < maxAttempts) {
      // Slightly retract above object before refreshing pose and retrying
      const retractPose = { position: [ox, oy, oz + 0.08], yaw };
      moveSafelyToPose(tools, planner, retractPose, {
        speedScale: 0.45,
        holdingObject: false,
      });
    }
  }

  return {
    ok: false,
    code: 'GRASP_FAILED',
    message: `Failed to grasp ${objectId} after ${maxAttempts} attempts`,
  };
}
