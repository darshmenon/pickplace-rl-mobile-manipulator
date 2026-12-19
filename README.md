<div align="center">

# ARES: UR3 Mobile Pick & Place

### WBC · Imitation · DAgger · TQC · MuJoCo · Gazebo

[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-orange)](https://gazebosim.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green)](https://python.org)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-sim-red)](https://mujoco.org/)
[![SB3-Contrib TQC](https://img.shields.io/badge/SB3--Contrib-TQC-purple)](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Write-ups: [Learned policies](https://robocloud-dashboard.vercel.app/learn/blog/learned-policies-mobile-manipulation) · [Whole-body control](https://robocloud-dashboard.vercel.app/learn/blog/whole-body-control-mobile-manipulators)

</div>

---

**A UR3 arm on a differential-drive base that picks a cube and places it, driven by a classical whole-body controller or by policies cloned from it.** One robot, one task, two simulators. You choose the parts:

| | Options |
|---|---|
| Controller | whole-body controller (WBC), TQC policy cloned from the WBC, the same policy after DAgger rounds |
| Simulator | MuJoCo (cloning, DAgger, scoring), Gazebo Harmonic (the WBC) |
| Task rule | default: resting cube on the platform (`--cube-success`); legacy soft metric: `--soft-success` (gripper after a lift) |
| Base in Gazebo | arm only, or `drive:=true` to drive up to the cube first |
| Cameras in Gazebo | none by default, or `ROBOT_CAMERAS=base`, `wrist` or `both` (RGB-D; set `ROBOT_CAMERAS_POINTS=1` for clouds) |

```bash
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py drive:=true        # Gazebo, classical controller
python3 -m pickplace_rl_mobile.failure_benchmark --clone <policy.zip> --seeds 200   # MuJoCo, cube-judged score (from src/pickplace_rl_mobile)
```

Install steps are in [Quick start](#quick-start).

<p align="center">
  <a href="./images/mujoco_pick_place.gif"><img src="./images/mujoco_pick_place.gif" width="49%" alt="Whole-body controller pick and place in MuJoCo"></a>
  <a href="./images/gazebo_pickplace.gif"><img src="./images/gazebo_pickplace.gif" width="49%" alt="Recorded Gazebo run of the whole-body controller attempting the pick and place"></a>
</p>
<p align="center"><b>MuJoCo</b> &nbsp;·&nbsp; <b>Gazebo</b></p>
<p align="center"><sub>Left: whole-body controller in MuJoCo (cube-judged place on the platform). Right: a recorded Gazebo run of the same controller. Real-pose pick success in Gazebo is not yet demonstrated as a multi-seed rate, see <a href="#gazebo">Gazebo</a>.</sub></p>

**The claim.** A hand-written whole-body controller is the reference, and everything else is measured against it: it places the cube on 400 of 400 seeds, and it carries the cube out through a 0.8 m doorway and back on 48 of 48. Policies cloned from it come close on the plain task (388 of 400 after DAgger) but fall behind once starts or physics are randomised (25 of 100 against 64 of 100). The open problem is fetching a glass without spilling it (5 of 16 seeds).

Everything here is simulation. The learned policies were trained and scored in MuJoCo only, and nothing has run on real hardware. Every number below names its seeds and its file, and the failures stay in the write-up.

---

### Room task clips

MuJoCo, seed 0. The camera watches from the hallway while the robot is out, then cuts to a follow camera once it is back inside.

| Clip | What happens | Result |
|---|---|---|
| [Doorway carry](docs/room_doorway_seed0_switch.mp4) | Cube out through the 0.8 m doorway, back in, placed | Works on 48 of 48 seeds (0 to 47) |
| [Glass to the table](docs/room_glass_seed4.gif) | Glass fetched from the counter outside, carried in (seed 4, a passing run) | 5 of 16 seeds pass ([Not done yet](#not-done-yet)) |


![Glass fetched through the doorway and placed on the table](docs/room_glass_seed4.gif)

<sub>Seed 4, a passing run, at 6x speed. 11 of 16 seeds still fail.</sub>


---

## Contents

| Group | Sections |
|---|---|
| **Start here** | [What works](#what-works) · [Not done yet](#not-done-yet) · [Surprises](#things-that-surprised-us) · [How it fits together](#how-it-fits-together) · [Quick start](#quick-start) |
| **MuJoCo results** | [WBC and imitation](#whole-body-controller-and-imitation) · [DAgger (soft)](#dagger-on-the-clone) · [Residual RL](#residual-rl-on-the-cloned-policy) · [Room and doorway](#room-and-doorway-carry-mujoco) |
| **Gazebo** | [Gazebo](#gazebo) (WBC, cameras, cloud → collision) · [Nav2 and MoveIt (WIP)](#nav2-and-moveit-in-gazebo-wip) |
| **How to run** | [Launch guide](#launch-guide) · [Checkpoints and monitoring](#checkpoints-and-monitoring) · [Troubleshooting](#troubleshooting-check-your-arm) |
| **Reference** | [RL system (earlier approach)](#rl-system-earlier-approach) · [Repository structure](#repository-structure) · [Additional docs](#additional-docs) · [Concepts](#concepts) · [Maintainer](#maintainer) |

---

## What Works

One table. Scored numbers name their seeds; how each number was measured (seeds, randomisation, metric, held out or not) is in [measurement conditions](docs/measurement_conditions.md). Status: **Validated** (scored on named seeds), **Partial** (runs, but no rate or only one case works), **Experimental** (no results).

| Part | Result | Status |
|---|---|---|
| **Cube-judged task** (default) | Clone 512/600 over seed blocks 5000, 6000, 7000 and 178/200 on 9000 to 9199. A longer BC fit then DAgger gets 188/200 on that block (paired 21 to 11, McNemar p 0.11, not significant). Earlier DAgger rounds made the clone worse. [Details](#cube-judged-task-default) | Validated |
| **DAgger, soft metric** | Soft success only, not cube placement: clone 363/400, DAgger 388/400 on seeds 8000 to 8399 (paired 36 to 11, p 0.0003). [Details](#dagger-on-the-clone) | Validated |
| **Close weighted DAgger, soft metric** | One round with extra close weight: 200/200, 200/200 and 196/200 over three training seeds (9000 to 9199) against 197/200 for DAgger. Failure-type gain, success counts tie. [Details](docs/failure_benchmark_dag4_s0_9000.md) | Validated |
| **Domain randomisation** | Seeds 9000 to 9099, after the randomised reset was fixed (it had overwritten the simulation state): WBC 64/100, DAgger 25/100, close weighted 19/100; two DAgger rounds run under randomisation 7/100 and 2/100 (the second skipped cubes beyond x 0.62 m, so unreachable labels were not the cause). The policies were never trained with randomisation, so their 0.97 to 1.0 scores above say nothing about wider starts or changed physics. [Details](docs/domain_rand_wbc_9000.txt) | Validated |
| **Room and doorway** (MuJoCo) | Cube out the 0.8 m doorway and back: 48/48 seeds. Glass to the table: 5/16. [Details](#room-and-doorway-carry-mujoco) | Doorway validated, glass partial |
| **Arm mount height** | WBC 20/20, 19/20 and 6/20 with the arm raised 0.1, 0.2 and 0.3 m (seeds 9000 to 9019; 97/100 at 0.2 m on 9000 to 9099). The cube stays within reach at all three, and a 3 cm grasp gate takes 0.3 m from 6/20 to 20/20. Policies not run at these heights. [Heights](docs/arm_mount_height.md), [reach](docs/arm_mount_reach.md) | Validated |
| **Gazebo, WBC** | Cube ended flat on the platform in 6 of 6 one-trial runs, and in one more in the walled room world (`pickplace_world_room.world`). No rate, and no learned policy transferred. [Details](#gazebo) | Partial |
| **Nav2 hand-over, force control** | Partly working: Nav2 hand-over to the WBC and the force-control prototype (`force_control.py`), with no scored result. | Partial |
| **VLA nodes, planners, residual RL, TQC in Gazebo** | VLA nodes (`vla_*_node.py`), `task_planner_node`, `object_memory_node`, `smart_pick_place`, MoveIt / MTC place and residual RL have no results. The one saved TQC evaluation in Gazebo (785k steps) has success 0.0. | Experimental |

<p align="center"><img src="docs/policy_vs_controller.png" alt="Success rates: the classical controller, DAgger, the behaviour clone and from-scratch PPO and TQC on seeds 8000 to 8399, and the controller and DAgger variants on 100 randomised seeds" width="90%"></p>

*Left: normal starts, seeds 8000 to 8399 (400 episodes). Right: randomised starts and physics, seeds 9000 to 9099 (100 episodes). Soft success flag, MuJoCo, one training seed per method, bars show 95% Wilson intervals. The controller also labels the training data.*

Experimental modules stay in the package and are installed, but nothing in the results above depends on them.

---

## Not done yet

- Carrying a glass to the table in the room reliably (5 of 16 seeds pass, it can still rotate in the gripper).
- Any learned policy in Gazebo, and anything on real hardware.
- Navigate-then-pick scored rate (gate script + MoveIt smoke exist; re-run after the wait_for_start auto-drive fix).
- Mobile pick level 1 (best 14 of 20 against a pass mark of 16).
- Policies robust to randomised starts and physics (the best scores 25/100 against 64/100 for the controller).

---

---

## Things That Surprised Us

- **A 1 cm gate decided a whole experiment.** Raising the arm 0.3 m dropped the controller to 6/20, and it looked like a reach problem. It was not: with the grasp gate at 3 cm instead of 2 cm, the same 20 seeds pass 20/20. [Details](docs/arm_mount_reach.md). Background: [a grasp gate is a tolerance](CONCEPTS.md#14-a-grasp-gate-is-a-tolerance), [reach maps and cliffs](CONCEPTS.md#15-reach-maps-and-cliffs)
- **A 3 cm stop error is a cliff, not a slope.** Stopping 2 cm past the park pose still picks 27 of 30. At 3 cm it is 2 of 30. Stopping 10 cm short is fine. [Chart](#how-far-off-the-base-can-stop). Background: [reach maps and cliffs](CONCEPTS.md#15-reach-maps-and-cliffs)
- **DAgger looked like a win until the cube was checked.** On the soft metric it removed the clone's lift failures (363/400 to 388/400). Judged on where the cube actually ended up, the gain disappears. [DAgger](#dagger-on-the-clone). Background: [behaviour cloning and DAgger](CONCEPTS.md#16-behaviour-cloning-and-dagger)
- **Randomisation exposes a big gap.** With the reset bug fixed, the controller scores 64/100 on randomised starts and physics, and the best policy 25/100, while the same policies score 0.97 to 1.0 without it. [Domain randomisation](#what-works). Background: [domain randomisation](CONCEPTS.md#9-domain-randomisation)

---

## How It Fits Together

A differential-drive base with a 6-DOF UR3 and a Robotiq 2F-85. The classical WBC is the baseline and the demonstrator. MuJoCo holds the TQC clones (behaviour cloning, DAgger, residual RL) and their scores in [What Works](#what-works). Gazebo has the WBC path so far. A Gazebo `train_rl.py` TQC run exists (`rl_models/evaluations.npz`, 785k steps) but scores success 0.0, so no Gazebo-trained policy is shown.

```mermaid
flowchart LR
    WBC["Whole-body controller<br/>classical baseline"] -- "demos and relabels" --> CLONE["TQC clone<br/>behaviour cloning"]
    CLONE --> DAG["DAgger rounds"]
    CLONE --> MJ["MuJoCo<br/>training and scoring"]
    DAG --> MJ
    WBC --> GZ["Gazebo Harmonic<br/>UR3 on a diff-drive base"]
    MJ -. "not transferred yet" .-> GZ
    GZ --> CAM["Optional base and wrist cameras"]
```

**Task stages:** pre-grasp (scripted) → approach → grasp → lift to 25 cm → transport → place and release.

<details>
<summary>Design notes (learning, verification, engineering)</summary>

**Learning**
- **No motion planning in the RL loop** — one TQC policy controls 6 arm joints, gripper and base together
- **Phase-based curriculum** — 5 phases, milestone bonuses (+100 to +1000), retreat penalised 3–4× harsher than approach
- **Residual RL on a frozen clone, honestly reported** — a capped, penalised residual on the WBC-cloned actor, resumable and scored on 50 held-out seeds. A gain over the clone (0.92) is not established

**Verification**
- **Ground-truth checks** — Gazebo picks are judged by the real cube pose, not the controller's estimate
- **Grasp verification** — object lift checked against the real Gazebo pose for up to 80 steps
- **Real Gazebo poses** — `ros_gz` dynamic_pose bridge, no fake randomisation

**Engineering**
- **Analytical FK** — UR3 DH parameters, zero TF latency
- **VecNormalize** — online normalisation of all 46 observation dims and the reward
- **Caster-aware pregrasp** — front caster stays clear of the bin wall as the arm reaches over it

</details>

---

## Quick Start

```bash
git clone https://github.com/darshmenon/pickplace-rl-mobile-manipulator.git
cd pickplace-rl-mobile-manipulator
source /opt/ros/humble/setup.bash
pip install stable-baselines3 sb3-contrib gymnasium tensorboard
colcon build --packages-select pickplace_rl_mobile --symlink-install
source install/setup.bash          # repeat the two source lines in every new terminal
```

Run the classical whole-body controller (the path that actually works):

```bash
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py drive:=true   # Gazebo
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.wbc_baseline --episodes 5             # MuJoCo, cube-judged
```

Score local MuJoCo clones with the modular harness (skips missing zips):

```bash
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.compare_methods --suite cube-smoke --seeds 5
```

Gazebo from-scratch TQC is not a working result (`rl_models/evaluations.npz` success 0.0). Do not point `full_system.launch.py` at `rl_models/best_model/best_model.zip` expecting a pick. MuJoCo clones need local demos and weights; score them with `failure_benchmark` or `compare_methods`. See [Launch guide](#launch-guide).

---

## Whole-Body Controller and Imitation

A classical WBC drives the arm and base together in MuJoCo, and acts as both baseline and demonstrator.

| Component | File | Role |
|-----------|------|------|
| WBC baseline | `wbc_baseline.py` | Damped least-squares over 6 arm joints + base speed and yaw rate (8 velocity variables; the policy's 9-D action adds the gripper), top-down grasp, pinch end-effector |
| Comparison | `compare_wbc_policy.py` / `compare_methods.py` | Same seeds and metrics for WBC and trained policies |
| Demo collection | `collect_demos.py` | Parallel WBC rollouts with action noise, successful episodes only |
| BC and DAgger | `bc_finetune.py` | Clone the WBC into a TQC actor, DAgger relabelling, optional TQC fine-tune |

```bash
python3 -m pickplace_rl_mobile.compare_wbc_policy --episodes 8
python3 -m pickplace_rl_mobile.collect_demos --episodes 160 --workers 16
python3 -m pickplace_rl_mobile.bc_finetune --demos demos/wbc_cube_v1.npz --bc-steps 16000
```

### Cube-judged task (default)

**Default success rule.** Target on the platform at (0.6, 0.18, 0.15). After the gripper opens within 8 cm of it, wait up to 15 steps for the cube to rest (under 2 mm of movement in a step). Count only if the gripper is still open, the cube is within 1 cm of its start height (still on the platform), within 10 cm of the target horizontally, and has moved at least 10 cm from its start. Soft-metric demos and policies (`--soft-success`) use an off-platform target and do not check the cube; pass `--soft-success` only when reproducing those tables.

| Policy (MuJoCo) | Seeds | Success |
|---|---|---|
| Whole-body controller | 100 to 119 | 20/20 |
| Policy cloned from the WBC (BC only) | 5000 to 5199 | 169/200 |
| | 6000 to 6199 | 173/200 |
| | 7000 to 7199 | 170/200 |
| | pooled | 512/600 (0.853) |
| Same clone, fresh block | 9000 to 9199 | 178/200 |
| Longer BC fit, then one DAgger round | 9000 to 9199 | 188/200 |

The controller left the cube 0.3 to 3.3 cm from the target. For the clone, 132 of 192 noisy demo episodes succeeded and were used, and 77 of its 88 failures got no further than the descend phase. On the 9000 block DAgger beats the clone 21 to 11 by seed (McNemar p 0.11, not significant at 0.05); earlier DAgger rounds on this task made the clone worse. One policy, one training seed, domain randomisation off, simulation only. Not comparable with the default-task tables below (different target and rule). Demos and weights are local files, not in the repository. Paired split: [docs/cube_dag_vs_clone_mcnemar.txt](docs/cube_dag_vs_clone_mcnemar.txt).

```bash
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.collect_demos --episodes 192 --workers 4 --out demos/wbc_cube_v1.npz
python3 -m pickplace_rl_mobile.bc_finetune --demos demos/wbc_cube_v1.npz --bc-steps 16000 --n-envs 1 --eval-seeds 20 --save-dir rl_models/mujoco_cube_v1
python3 -m pickplace_rl_mobile.failure_benchmark --clone rl_models/mujoco_cube_v1/tqc_bc.zip --stats-demos demos/wbc_cube_v1.npz --seed-start 5000 --seeds 200
```

### More WBC results

The legacy soft-metric smoke (WBC 20/20, clone 19/20) and the mobile pick task, **level 1, not reached** (best 14/20 at D = 0, pass mark 16), are in [docs/experiments.md](docs/experiments.md#mobile-pick-task-level-1-not-reached).

<details>
<summary>Show the level 1 failure chart</summary>

<p align="center"><img src="docs/level1_failures.png" width="100%" alt="Mobile pick level 1 to 1e: episodes per outcome at each base distance D, 20 episodes per bar"></p>
<p align="center"><sub>Mobile pick levels, 20 episodes per bar. Green is a cube in the bin, the rest are failure types. Settings: <a href="docs/experiments.md#mobile-pick-task-level-1-not-reached">docs/experiments.md</a>.</sub></p>

</details>

### How far off the base can stop

<p align="center"><img src="docs/base_offset_fine_forward_chart.png" width="80%" alt="WBC success against forward base offset: 30 of 30 at 0 and 1 cm, 27 of 30 at 2 cm, 2 of 30 at 3 cm, 0 of 30 from 4 to 10 cm"></p>
<p align="center"><sub>WBC, cube-judged, seeds 5000 to 5029. Success holds to 2 cm past the park pose and collapses at 3 cm, so a navigator must stop short, not long (stopping 10 or 20 cm short still scores 30/30). At +20 cm it returns to 15/30, which is not explained. <a href="docs/base_offset_fine_forward.md">Full table</a>.</sub></p>

### Arm mount height

<p align="center"><img src="docs/arm_reach_volume_3d.png" width="100%" alt="UR3 tool-down reachable volume in 3D and a side cut at y = 0, with the cube marked for 0.1, 0.2 and 0.3 m arm mounts"></p>
<p align="center"><sub>Left: tool-down reachable volume. Right: side cut at y = 0 with the cube at each mount height. The cube is inside the reachable region at all three, near its edge, so reach alone does not explain 6/20 at 0.3 m (<a href="docs/arm_mount_height.md">scores</a>). The failures stall with the pinch 1.8 to 2.2 cm from the cube, just outside the 2 cm grasp gate: a 3 cm gate takes the same 20 seeds from 6/20 to 20/20 and leaves the default mount at 20/20. IK only, no collisions, grasp point only, tool length estimated (<a href="docs/arm_mount_reach.md">details</a>).</sub></p>


<p align="center"><img src="docs/arm_reach_cutaway.gif" width="60%" alt="Rotating cutaway of the UR3 reachable volume with the cube marked for 0.1, 0.2 and 0.3 m mounts"></p>
<p align="center"><sub>Same volume, cut open at y = 0 and rotated. <a href="docs/arm_reach_volume.html">Interactive version</a> (download and open in a browser).</sub></p>


---

## DAgger on the Clone

On the legacy soft metric, one DAgger pass removes the clone's lift failures (13, 14 and 15 of 200 to 0 on seeds 5000 to 7199), but overall success stays within noise. Judged on the true cube pose the gain disappears, and DAgger lands farther from the target. On 400 fresh seeds (8000 to 8399, test fixed before the run) the clone scored 363/400 and DAgger 388/400 (McNemar p 0.0003). All tables, the cube-judged rerun and the fresh-seed checks: [docs/experiments.md](docs/experiments.md#dagger-on-the-clone).

---

## Residual RL on the Cloned Policy

A residual TQC policy on top of the clone collapsed after its actor was unfrozen. Some snapshots scored above the clone on 50 held-out seeds, but those were picked after scoring several snapshots on the same seeds, so a gain over the clone is not established. The clone stays the best policy and the residual is a negative result. Tables and runs: [docs/experiments.md](docs/experiments.md#residual-rl-on-the-cloned-policy).

---

## Room and Doorway Carry (MuJoCo)


[![Cube carried out through the doorway and back](docs/room_doorway.gif)](docs/room_doorway.gif)

<p align="center"><sub>Doorway stage (seed 0, 6x speed): pick the cube, drive out through the 0.8 m doorway, come back, then place. MuJoCo, arm meshes on.</sub></p>


`room_task.py` runs three stages in a 5 x 4 m room that matches `worlds/pickplace_world_room.world` (four walls, a 0.8 m doorway, furniture). The whole-body controller picks and places; the base drives the room on its own waypoints using the simulator's exact pose, not Nav2.

| Stage | State |
|---|---|
| Pick the cube and place it inside the room | passes |
| Pick, drive out through the doorway, come back, then place | passes on 48 of 48 seeds (0 to 47), no wall contact |
| Fetch a glass from a counter outside the doorway and stand it on the low table | passes on 5 of 16 seeds (0 to 15) |

<a href="docs/room_task_flow.svg"><img src="docs/room_task_flow.svg" alt="Room carry flow: drive to the counter, pick, tuck, carry through the doorway, dock, reach, release" width="100%"></a>

1. **Drive and pick.** The base turns toward the counter, drives to within 5 cm of the park pose, and the whole-body controller picks the glass.
2. **Tuck and carry.** The arm pulls the glass in to 0.24 m from the base, and the base follows waypoints out through the doorway and back inside.
3. **Dock, reach and release.** The base stops 0.44 m short of the low table, the arm reaches out and lowers the glass, then opens and lifts away. The glass is gripped 2.5 cm above its centre; seeds 4, 6, 11, 14 and 15 pass. The others tilt past 20 degrees, stall before lowering or lose the glass.
4. **Checks on every step.** Touching a wall fails the stage, and so does tilt over 20 degrees for three control ticks (liquid is not simulated). The doorway stage tucks and drives the same way with the cube.

<p align="center"><img src="docs/glass_tilt_sheet.png" width="100%" alt="Glass spill on seed 2: the tilt grows in the gripper from 8 to 25 degrees"></p>
<p align="center"><sub>Why the glass fails: on seed 2 the tilt grows in the gripper (8.2, 15.0, then 25.0 degrees, peak 32.9) and trips the 20 degree check.</sub></p>

<p align="center"><img src="docs/experiments/room_model/model_room_overview.png" width="45%" alt="The 5 x 4 m MuJoCo room with the doorway and furniture"></p>
<p align="center"><sub>The MuJoCo room built in code: four walls, the 0.8 m doorway on the left, furniture inside.</sub></p>

By default the arm uses collision capsules; `--record` turns on the UR3 link meshes (`arm_visuals`, visual only: no contacts, no mass). The Gazebo room is hand-written SDF copied from `pickplace_world.world`, and the MuJoCo room is built in code from the same sizes.

```bash
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.room_task                       # run the three stages
python3 -m pickplace_rl_mobile.room_task --record /tmp/videos  # also save one mp4 per stage
```

---

## Gazebo

`wbc_node` (launched with `wbc_pickplace.launch.py`) is meant to pick the cube, carry it and release it at the target; see the pick status below. It places the cube flat on the bin top next to the pick spot.

> **Scope note.** The Gazebo demos here are the classical whole-body controller (`wbc_node`), not a learned policy. The TQC, clone and DAgger policies were trained and evaluated in MuJoCo only; they have not been transferred to Gazebo, and nothing in this repo has run on real hardware.

- **Arm-only by default.** The stock wheels give no traction on this 63 kg robot (odometry drifts while the base stays put), so the node reaches with the arm alone (`fixed_base`) and the launch moves the cube to x = 0.5, inside arm reach.
- **`drive:=true` drives up to the cube first, then picks.** Traction and grasping conflict under Featherstone: 0.5 kg wheels grasp but cannot drive, 15 kg wheels drive but the grasp fails, and wheel friction of 300 does not help. So Gazebo's velocity-control plugin pushes the base (`mobile_ur3_vel.urdf`), and it stops within 2 mm of the pick spot, checked against the real poses. Details: [docs/gazebo_drive_traction.md](docs/gazebo_drive_traction.md).
- **Gazebo pick status.** Simulation only. In six one-trial runs (release3, default pads, cube at x = 0.6, target (0.5, 0.14), judged by the true cube pose) the cube ended flat on the platform 6 of 6 times, and the controller confirmed the place in 5 of 6. Distance from the target was 2.3 to 4.3 cm in the five confirmed runs and 8.2 cm in the sixth. Six runs is not a success rate, and the fixed-pad variant has not been re-run. Pad friction (mu 2.0) set in the URDFs once never reached the simulator (empty friction block in the converted SDF); it is now set on the finger links and checked in the converted SDF (`test/test_urdf_friction.py`). Earlier runs with the cube at x = 0.40 and 0.45 were invalid: the platform edge is at x = 0.41 and the cube ended on the floor.
- **Cameras (opt-in RGB-D).** `ROBOT_CAMERAS=base` (or `mast`), `wrist` or `both`. Base is a global mast-style mount on the chassis (~0.7 m, pitched at the bin), topic prefix still `base_cam` so MoveIt keeps the same cloud. D435-style `rgbd_camera` (424×240, native `*_depth_frame`). RealSense names: `/base_cam/color/image_raw`, `/base_cam/depth/image_rect_raw`, `/base_cam/depth/color/points`. Wrist has `disableFixedJointLumping`. `ROBOT_CAMERAS_POINTS=1` required for the cloud. Default launch has no cameras.
- **Point cloud → MoveIt.** Live octomap from `/base_cam/depth/color/points` when `move_group` is up (`sensors_3d.yaml`). Clustered boxes via `cloud_collision.launch.py` + `scripts/cloud_to_collision.py` (add `--rate 1.0` for a live 1 Hz ApplyPlanningScene). See [Nav2 and MoveIt](#nav2-and-moveit-in-gazebo-wip).

```bash
ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py
ros2 launch pickplace_rl_mobile cloud_collision.launch.py
python3 scripts/cloud_to_collision.py --shape box --dims 0.065 0.065 0.065
```
- **Recording.** A scene-only view is in `config/gui_clean.config` (`gz sim -g --gui-config`), and a side camera for verification is bridged as `/verify_cam`.

---

## Launch Guide

Working paths first; scaffolds and failed Gazebo TQC last.

### Whole-body controller in Gazebo

```bash
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py                    # arm-only pick
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py drive:=true        # drive up to the cube, then pick
```

### Gazebo only

```bash
ros2 launch pickplace_rl_mobile gazebo.launch.py                    # with GUI
ros2 launch pickplace_rl_mobile gazebo.launch.py headless:=true     # headless

# Warehouse-dressed world for demos and screenshots (same task objects and poses, slower to load, not for training)
ros2 launch pickplace_rl_mobile gazebo.launch.py world:=pickplace_world_warehouse.world
```

The warehouse world places the same `object_bin`, `target_zone`, `pickup_object` and camera inside a warehouse shell (AWS RoboMaker Small Warehouse models, vendored under `src/ur_gazebo/models/aws_robomaker_warehouse_*`). Training keeps the minimal `pickplace_world.world`: fewer meshes mean faster resets, and rewards and observations don't depend on scenery.

### Cameras and cloud → collision

```bash
ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py
ros2 launch pickplace_rl_mobile cloud_collision.launch.py
python3 scripts/cloud_to_collision.py --shape box --dims 0.065 0.065 0.065
```

Details and caveats: [Gazebo](#gazebo).

### RViz and URDF view

```bash
ros2 launch pickplace_rl_mobile display_launch.py
```

### Not working or not finished

Gazebo TQC training (the saved model scores success 0.0) and the full-system and VLA launch files (scaffolds) are documented in [docs/launch_extras.md](docs/launch_extras.md). Neither is a demo.

---

## Checkpoints and Monitoring

```bash
tensorboard --logdir ./rl_models/tensorboard        # open http://localhost:6006

ros2 topic echo /joint_states --once                # check live state
ros2 topic echo /odom --once
ros2 topic hz /arm_controller/joint_trajectory --window 5   # is the policy publishing arm commands?

pkill -f "gz sim|ros2 launch|parameter_bridge|train_rl"     # stop Gazebo/ROS if needed
```

- **Files.** Checkpoints save every 10k steps to `./rl_models/`. The best eval checkpoint is `./rl_models/best_model/best_model.zip` with stats in `best_vecnormalize.pkl`. Latest-run stats go to `./rl_models/vecnormalize.pkl` and replay data to `./rl_models/replay_buffer.pkl`; both are reused automatically on resume when compatible. Eval progress is in `./rl_models/evaluations.npz` (plot with `python3 scripts/plot_training.py`).
- **Trainer behaviour.** It auto-detects legacy 27-dim vs current 46-dim observations, restores VecNormalize and replay-buffer state on resume, and anneals the scripted approach/transport assist to zero over training (eval always runs with assist off, so best-model selection reflects the learned policy alone). `--policy-arch transformer` swaps the MLP head for a self-attention encoder over named observation groups; it needs a fresh model.
- **Concurrent runs** (e.g. `--policy-arch mlp` vs `transformer`) can share the machine if each gets disjoint `PICKPLACE_DOMAIN_BASE`, `PICKPLACE_TRAIN_PARTITION`, `PICKPLACE_EVAL_PARTITION`, `PICKPLACE_RUNTIME_ROOT` and its own `--save-dir`.

---

## Troubleshooting: Check Your Arm

If the arm does not move, [armdoc](https://github.com/darshmenon/armdoc) reads the running system and names a likely cause. It changes nothing.

```bash
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages ~/doctor-venv && source ~/doctor-venv/bin/activate
pip install armdoc
armdoc --once 10 --moveit      # drop --moveit if MoveIt is not running
```

This has not been run against this repository's Gazebo launch. A report with no errors does not prove the pick will succeed.

---

## Nav2 and MoveIt in Gazebo (WIP)

Work in progress. Nav2 (with slam_toolbox) drives the base, MoveIt's `move_group` runs next to it and builds collision geometry from the base camera's depth cloud, and the whole-body controller does the pick. They run together in one Gazebo scene and are viewed in one RViz, but they are not yet one task: MoveIt plans nothing here, and Nav2 does not hand over to the pick.

<p align="center"><a href="docs/nav_moveit_rviz_full.jpg"><img src="docs/nav_moveit_rviz_full.jpg" width="100%" alt="Full RViz window: base and wrist camera panels, the displays list, and the 3D arena view with costmap, lidar and octomap"></a></p>
<p align="center"><sub><b>The whole RViz window (<code>config/nav_map.rviz</code>).</b> Left: base and wrist camera feeds and the display list (SLAM map, global costmap, lidar, plan, robot, both cameras, MoveIt scene, depth cloud). Right: the arena in an orbit view you can rotate. Frame from the run in the table below, after the Nav2 drive-out. The two close-ups that follow are crops of this run.</sub></p>

<p align="center"><a href="docs/nav_moveit_pick.jpg"><img src="docs/nav_moveit_pick.jpg" width="100%" alt="RViz during the pick: base and wrist cameras on the left, the arena with costmap on the right"></a></p>
<p align="center"><sub><b>During the pick.</b> Left: the base camera sees the platform and the arm, and the wrist camera has the red cube between the fingers. Right: the robot at the platform in the arena, with the SLAM map, lidar scan and the inflated costmap around the bin. Crop of one RViz frame, from the run in the table below.</sub></p>

<p align="center"><a href="docs/nav_moveit_driveout.jpg"><img src="docs/nav_moveit_driveout.jpg" width="100%" alt="RViz after the Nav2 drive-out: the base near the far wall, with the octomap blocks on the wall and the bin"></a></p>
<p align="center"><sub><b>After the pick, a Nav2 goal has driven the base toward the far wall.</b> The coloured blocks (coloured by height) are MoveIt's octomap built from the base camera's depth cloud: the wall at the top right and the bin where the cube was placed. Same run, later frame.</sub></p>

| Part | What was checked | Not yet |
|---|---|---|
| Controllers | `arm_controller`, `gripper_controller`, `joint_state_broadcaster` all active | |
| Whole-body controller | In this one run it drove to the cube, picked, and logged `place complete` with the cube at (0.488, 0.126, 0.1325) | Not re-scored with the true-pose judge; one run, not a rate |
| Nav2 + slam_toolbox | Goals sent after the pick left the base about 0.15 to 0.2 m from the goal (odom (-1.44, 0.46) for goal (-1.5, 0.6); (-1.02, -1.13) for (-1.2, -1.0)) | No obstacle test, no doorway (the nav world has none), no hand-over to the pick |
| MoveIt `move_group` | Starts with the `arm` group; the planning scene holds an octomap built from `/base_cam/depth/color/points` (about 30 000 filtered points) | No plan or arm motion was requested through MoveIt |
| Base pose in MoveIt | Planar virtual joint `odom_base` (odom to `dummy_root`); after driving, the scene's base pose followed TF and the octomap stayed in the `odom` frame | |
| RViz | `config/nav_map.rviz`: orbit camera you can rotate, both camera feeds, depth cloud, MoveIt scene | Runs at 2 to 4 fps under software rendering |

```bash
export ROBOT_CAMERAS=both ROBOT_CAMERAS_POINTS=1
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py drive:=true headless:=true world:=pickplace_world_nav.world
ros2 launch pickplace_rl_mobile nav_map.launch.py                       # slam_toolbox + Nav2
ros2 launch moveit_config move_group.launch.py use_rviz:=false use_sim_time:=true
rviz2 -d src/pickplace_rl_mobile/config/nav_map.rviz --ros-args -p use_sim_time:=true   # start after move_group
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: -1.5, y: 0.6}, orientation: {w: 1.0}}}}"
```

**What changed to get MoveIt running** (settings and the OMPL adapter format are the ones from UR3_ROS2_PICK_AND_PLACE):
- `kinematics.yaml` keeps only the `arm` group, with KDL (`trac_ik` is not installed here); the gripper groups are joint lists, so a chain solver cannot load for them.
- The SRDF robot name now matches the URDF (`mobile_manipulator`), and the OMPL, Pilz and Stomp adapter lists are written as the single strings Humble expects.
- Collision geometry stays in the world. An earlier version placed hand-made boxes in the robot's own frame, so they drove along with the base; the `odom_base` virtual joint fixes that, and the hand-made boxes are gone, the octomap is the only source.
- `config/sensors_3d.yaml` turns the live octomap on (5 Hz, 5 cm cells).

**Open**
- **Octomap or clustered boxes.** In UR3_ROS2_PICK_AND_PLACE a live octomap around the grasped object made MTC abort the next trajectory, which is why the `get_planning_scene_server` route above leaves it off. Nothing here uses MTC yet, so the octomap is on; set `sensors: []` for a grasp if it shows up.
- **Navigate-then-pick.** `nav_wbc_pick_node` runs `PickTree` (approach → TF/odom arrival → `/wbc/start_pick` → wait `/wbc/status` → return). `wait_for_start:=true` selects `mobile_ur3_vel.urdf` and spawn `x=-0.8` but does **not** auto-drive (Nav2/PickTree owns the approach). With online slam, map≈world so default pick is map `0.0` (WBC park) and return is `-0.8`. `approach_mode:=odom` drives on `/cmd_vel` when Nav2 is too slow. Gate: `scripts/nav_wbc_pick_gate.sh` → `docs/nav_wbc_pick_gate.txt`. MoveIt plan smoke uses `/move_action`: `scripts/moveit_plan_smoke.py` → `docs/moveit_plan_smoke.txt`.
- **Speed.** The machine ran at a load of about 20 on 22 cores during this run, so the sim and the cloud ran at 3 to 7 Hz.

---

## RL System (earlier approach)

The first approach trained TQC policies from scratch (9-D action, 46-D observation, a 5-phase curriculum, scripted pre-grasp) and is kept for reference. The headline results above come from the classical controller and the policies cloned from it. The one TQC model trained in Gazebo scores success 0.0, so it is not a result. Algorithm, observation and action spaces, curriculum, tuning and the episode flow: [docs/rl_system.md](docs/rl_system.md).

---

## Repository Structure

```
pickplace-rl-mobile/
├── src/pickplace_rl_mobile/          # the ROS 2 package
│   ├── pickplace_rl_mobile/          # Python modules
│   │   ├── wbc_baseline.py, wbc_node.py          # whole-body controller (MuJoCo, Gazebo)
│   │   ├── pickplace_env_mujoco.py, ..._base.py # the MuJoCo environment
│   │   ├── room_task.py                          # room, doorway and glass stages
│   │   ├── bc_finetune.py, failure_benchmark.py  # clone, DAgger, scoring
│   │   ├── mobile_task.py, robot_cameras.py      # far cubes, RGB-D cameras
│   │   └── mujoco_assets/                        # UR3 and Robotiq models and meshes
│   ├── launch/  worlds/  urdf/  config/          # Gazebo, Nav2, MoveIt
│   ├── test/                                     # unit tests (run in CI)
│   └── rl_models/                                # checkpoints (not all tracked)
├── src/                              # supporting ROS packages (moveit_config, ur_description, ur_gazebo, ...)
├── scripts/                          # claimcheck.py, results_table.py, failure_sort.py, plot_training.py, gate scripts
├── docs/                             # write-ups and benchmark tables, results/ with fixed pass rules
│   └── experiments/                  # sweeps and diagnostics, grouped by topic
├── images/                           # README images and GIFs
└── CONCEPTS.md                       # background on TQC, shaping, kinematics
```

---

## Additional Docs

| Doc | Contents |
|---|---|
| [experiments.md](docs/experiments.md) | DAgger tables, residual RL runs, the soft-metric smoke and the level 1 mobile pick table |
| [arm_mount_height.md](docs/arm_mount_height.md) | WBC success with the arm raised 0.1, 0.2 and 0.3 m |
| [rl_compare.md](docs/rl_compare.md) | From-scratch PPO and TQC against the clone and DAgger |
| [failure_benchmark.md](docs/failure_benchmark.md) | Where the clone fails; the other `failure_benchmark_*.md` files are one per scored run |
| [base_offset_sweep.md](docs/base_offset_sweep.md), [param_sensitivity.md](docs/param_sensitivity.md) | How far off the base can stop, and which controller settings matter |
| [gazebo_drive_traction.md](docs/gazebo_drive_traction.md) | Driving the base in Gazebo without breaking the grasp |
| [rl_system.md](docs/rl_system.md) | The earlier TQC-from-scratch approach |
| [launch_extras.md](docs/launch_extras.md) | Gazebo TQC training and the VLA launches (not working demos) |
| [robot_architecture.md](docs/robot_architecture.md), [system_architecture_and_improvements.md](docs/system_architecture_and_improvements.md), [vla_concepts.md](docs/vla_concepts.md) | Robot and system descriptions (older notes) |
| [results/](docs/results/) | Result files and the pass rules fixed (and hashed) before the runs they judge |

---

## Concepts

See **[CONCEPTS.md](./CONCEPTS.md)** for deep-dives on TQC, phase curriculum, potential-based reward shaping, hierarchical control, position-delta control, DH forward kinematics, grasp verification, domain randomisation, VecNormalize, the replay buffer, grasp gates, reach maps and cliffs, and behaviour cloning with DAgger.

---

## Maintainer

**Darsh Menon** — [darshmenon02@gmail.com](mailto:darshmenon02@gmail.com) · GitHub: [@darshmenon](https://github.com/darshmenon)
