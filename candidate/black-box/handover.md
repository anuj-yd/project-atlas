# ATLAS-6R Engineering Shift Handover

Ingested **7** shift records into persistent store (`handover.json`).

## 1. Verified Facts & Physical Limits
- **FACT-01 (Tool & Module Geometry):** Wrist-to-TCP offset dTool = 0.14 m; EM-01 height = 0.08 m (requires >= 0.04 m + safety margin above obstacle tops). *(Sources: assessment/level-02/shift-records/01_shift_alpha_log.md, packages/robot-model/index.js, packages/collision-engine/index.js)*
- **FACT-02 (Safe Release Height):** Releasing EM-01 more than 45 mm above destination surface triggers UNSAFE_DROP_HEIGHT. *(Sources: assessment/level-02/shift-records/01_shift_alpha_log.md, packages/simulation-engine/index.js)*
- **FACT-03 (Speed Scale Limit):** Valid speedScale range is [0.05, 1.0]. Values > 1.0 trigger SPEED_LIMIT_EXCEEDED. *(Sources: assessment/level-02/shift-records/02_experiment_speed_cap.json, packages/robot-model/index.js)*
- **FACT-04 (IK Branch Continuity):** Passing { seedJoints: prevJoints } to solveIK prevents ~180 deg J4/J6 wrist flips and reduces totalJointMovement. *(Sources: assessment/level-02/shift-records/03_experiment_ik_flip.md, packages/kinematics/index.js)*
- **FACT-05 (Workcell Maintenance (MC-412)):** baffle_main upgraded to 0.42 m height; Station B shifted +40 mm Y; bounded sensor noise active (<= 0.012 m); graspRadiusXY = 0.032 m. *(Sources: assessment/level-02/shift-records/04_maintenance_change_order.txt, packages/robot-model/index.js)*
- **FACT-06 (Gripper Slip Fault Root Cause):** Station A grasp failure was transient GRIPPER_SLIP_FAULT on attempt #1, not IK inaccuracy (dXY=9.4 mm <= 32 mm). openGripper() + retry closeGripper() succeeds. *(Sources: assessment/level-02/shift-records/06_raw_fault_trace.json, assessment/level-02/shift-records/04_maintenance_change_order.txt)*

## 2. Outdated or Contradicted Claims (Do Not Repeat)
- **CONTRA-01 [OUTDATED]:** "baffle_main top height is 0.28 m, so lifting TCP to z = 0.36 m is always enough." *(Claimed in: assessment/level-02/shift-records/01_shift_alpha_log.md)* -> **Reality:** Superseded by MC-412: baffle_main was replaced with a 0.42 m tall barrier. Dynamic obstacle-aware planning is required. *(Verified by: assessment/level-02/shift-records/04_maintenance_change_order.txt)*
- **CONTRA-02 [FALSE]:** "Safe maximum speedScale is 0.80 — do not exceed 0.80 or engine rejects commands." *(Claimed in: assessment/level-02/shift-records/02_experiment_speed_cap.json)* -> **Reality:** REC-02 tested 1.2 and received error "must be within [0.05, 1]." Engine allows up to 1.0. *(Verified by: assessment/level-02/shift-records/02_experiment_speed_cap.json, packages/robot-model/index.js)*
- **CONTRA-03 [FALSE]:** "Station A closeGripper() failure was caused by IK inaccuracy; rewrite packages/kinematics/index.js." *(Claimed in: assessment/level-02/shift-records/05_shift_beta_contradiction.md)* -> **Reality:** REC-06 trace proves IK was accurate (dXY = 9.4 mm within 32 mm graspRadiusXY); failure was GRIPPER_SLIP_FAULT. *(Verified by: assessment/level-02/shift-records/06_raw_fault_trace.json)*

## 3. Open Questions & Status
- **OQ-01 [resolved_in_level_1]:** Does missionController.js detect GRIPPER_SLIP_FAULT and retry cleanly? — Implemented in candidate/strategies/graspRecovery.js (graspWithRecovery) and verified on soak_test_fault.
- **OQ-02 [resolved_in_level_1]:** Under ±10 mm sensor noise, does placing TCP at destination.position land within 25 mm tolerance? — 5-sample median in observeObjectPose keeps placement error ~2.05 mm on soak_test_fault (well within 25 mm).
- **OQ-03 [verified]:** Can the controller handle raised obstacles, shifted stations, sensor noise, and slip faults simultaneously without hardcoding? — All parameters are read dynamically from scanEnvironment() and getObjectPose().

## 4. Recommended Next Actions
1. Use speedScale up to 1.0 for unobstructed joint-space transfers (instead of artificial 0.80 cap).
2. Pass seedJoints: prevJoints to solveIK to prevent 180 deg wrist flips (REC-03).
3. Keep dynamic obstacle-aware planning (MC-412) and GRIPPER_SLIP_FAULT retry (REC-06).
