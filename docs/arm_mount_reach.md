# Is the cube out of reach at a 0.3 m arm mount?

[arm_mount_height.md](arm_mount_height.md) shows the WBC falling to 6/20 with the arm raised 0.3 m and says the cause was not investigated. This checks one candidate: the cube is simply out of the arm's reach.

Method: [reachlens](https://github.com/darshmenon/reachlens) maps where the UR3 can put the tool tip pointing straight down (IK only, no collisions, no base or platform geometry). The cube centre was read from the MuJoCo env (seeds 9000 to 9002, all within 1 cm) in the arm base frame: 0.49 to 0.51 m ahead, and 0.048, 0.148 and 0.248 m below the arm base for mounts of 0.1, 0.2 and 0.3 m. Tool length (flange to pinch) was set to 0.16 m, estimated from the model; 0.14 and 0.18 m give the same answer.

| Mount | Cube height vs arm base | Tool-down poses reachable on the slice | Furthest reachable point | Cube at (0.495, 0) |
|---|---|---|---|---|
| 0.1 m | -0.048 m | 1688 / 3721 | 0.551 m | reachable, manipulability 0.0217 |
| 0.2 m | -0.148 m | 1688 / 3721 | 0.551 m | reachable, manipulability 0.0215 |
| 0.3 m | -0.248 m | 1536 / 3721 | 0.526 m | reachable, manipulability 0.0175 |

**Result.** The cube point is reachable at all three mounts, so a plain reach limit does not explain 6/20 at 0.3 m. The 0.3 m cube is closer to the edge of the reachable disc (0.495 of 0.526 m, against 0.551 m before) and manipulability drops about 20%, so the margin is thinner but not gone.

**What this does not show.** It checks only the grasp point. It does not check the hover point 6 cm above, the path the arm takes to get there, or contact with the platform and chassis, which are the likelier causes. The cause of the 6/20 is still not established. A next step is the same check along the descent, with collisions on.

![UR3 tool-down reach at the 0.3 m mount](arm_reach_mount_0p3.png)

Data for the 0.3 m map: [arm_reach_mount_0p3.csv](arm_reach_mount_0p3.csv). The 0.1 m map is [arm_reach_mount_0p1.png](arm_reach_mount_0p1.png).

![Reachable volume and side cut](arm_reach_volume_3d.png)

The 3D figure stacks 14 reachlens slices (41 x 41 grid, z from -0.30 to 0.35 m, tool 0.16 m).

## What the failing runs do at 0.3 m

[arm_mount_0p3_diagnosis.txt](arm_mount_0p3_diagnosis.txt), made by [scripts/diag_mount_failures.py](../scripts/diag_mount_failures.py): WBC at `ARM_MOUNT_Z=0.3`, seeds 9000 to 9009, cube judged, tracking the controller stage, the closest pinch-to-cube distance and arm contacts with the chassis or the floor/platform.

- 4 of 10 seeds pass (9000, 9005, 9006, 9008); in the passing runs the pinch gets to 0.4 to 0.8 cm of the cube.
- All 6 failures (9001, 9002, 9003, 9004, 9007, 9009) reach the final `advance` stage and stop in phase 2, with the pinch stuck 1.8 to 2.2 cm from the cube (the grasp tolerance is 2 cm). They never grip.
- No failing run touches the chassis with the arm. Two seeds (9001, 9009) press the finger pads on the platform for several hundred steps.

So the arm gets there but does not converge the last 2 cm. That fits the reach map (cube near the outer edge, manipulability about 20% lower), but this is a fit, not a test: it was not checked by moving the cube inward or loosening the tolerance. Ten seeds, one run each.

## Loosening the grasp tolerance (overnight run)

Test of the guess above: the controller closes the gripper once the pinch is within `grasp_tol` of the cube (default 2 cm). WBC at `ARM_MOUNT_Z=0.3`, seeds 9000 to 9019, cube judged, only `grasp_tol` changed. Files: [experiments/mount_ablation/](experiments/mount_ablation/).

| `grasp_tol` | Seeds passed (0.3 m mount) |
|---|---|
| 2 cm (default) | 6 / 20 |
| 3 cm | 20 / 20 |
| 4 cm | 20 / 20 |

The 2 cm row reproduces the 6/20 in [arm_mount_height.md](arm_mount_height.md) on the same seeds. At 3 and 4 cm every seed passes, with the pinch closest to the cube at about 1.5 cm on average (0.7 cm in the six runs that pass at 2 cm).

**Reading.** The 0.3 m failures are the last 2 cm not converging before the gripper is allowed to close. The arm reaches the cube, as the reach map says, and does not need to be within 2 cm of its centre to grip it: a 3 cm gate is enough, and the cube-judged place still succeeds. This is one controller, one cube size and 20 seeds, MuJoCo only. Control at the default 0.1 m mount, `grasp_tol` 3 cm, same seeds: 20/20, the same as the default 2 cm, so on these seeds the looser gate costs nothing there. It was not tested on randomised starts or other physics, where a looser gate could matter.
