<div align="center">

# ARES: UR3 Mobile Pick & Place

### WBC · Imitation · DAgger · TQC · MuJoCo · Gazebo

[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-orange)](https://gazebosim.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green)](https://python.org)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-sim-red)](https://mujoco.org/)
[![SB3-Contrib TQC](https://img.shields.io/badge/SB3--Contrib-TQC-purple)](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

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
  <img src="./images/mujoco_pick_place.gif" width="49%" alt="Whole-body controller pick and place in MuJoCo">
  <img src="./images/gazebo_pickplace.gif" width="49%" alt="Recorded Gazebo run of the whole-body controller attempting the pick and place">
</p>
<p align="center"><b>MuJoCo</b> &nbsp;·&nbsp; <b>Gazebo</b></p>
<p align="center"><sub>Left: whole-body controller in MuJoCo (cube-judged place on the platform). Right: a recorded Gazebo run of the same controller. Real-pose pick success in Gazebo is not yet demonstrated as a multi-seed rate, see <a href="#gazebo">Gazebo</a>.</sub></p>

Everything here is simulation. The learned policies were trained and scored in MuJoCo only, and nothing has run on real hardware. Every number below names its seeds and its file, and the failures stay in the write-up.

---

## Contents

| Group | Sections |
|---|---|
| **Start here** | [What works](#what-works) · [How it fits together](#how-it-fits-together) · [Quick start](#quick-start) |
| **MuJoCo results** | [WBC and imitation](#whole-body-controller-and-imitation) · [DAgger (soft)](#dagger-on-the-clone) · [Residual RL](#residual-rl-on-the-cloned-policy) · [Room and doorway](#room-and-doorway-carry-mujoco) |
| **Gazebo** | [Gazebo](#gazebo) (WBC, cameras, cloud → collision) · [Nav2 and MoveIt (WIP)](#nav2-and-moveit-in-gazebo-wip) |
| **How to run** | [Launch guide](#launch-guide) · [Checkpoints and monitoring](#checkpoints-and-monitoring) · [Troubleshooting](#troubleshooting-check-your-arm) |
| **Reference** | [RL system](#rl-system) · [Architecture](#architecture) · [Concepts](#concepts) · [Maintainer](#maintainer) |

---

## What Works

| Part | State |
|---|---|
| **Cube judged task (default)** | The clone scores 512/600 over three 200-seed blocks (5000, 6000, 7000) and 178/200 on seeds 9000 to 9199. A longer BC fit then DAgger scores 188/200 on the same 9000 block (paired 21 to 11, McNemar p 0.11, not significant at 0.05). Earlier DAgger rounds on this task made the clone worse. [Cube-judged task](#cube-judged-task) |
| **Imitation and DAgger (soft metric)** | Soft success only: clone 363/400 on seeds 8000 to 8399, 388/400 after DAgger (paired 36 to 11, McNemar p 0.0003). Not cube placement. [DAgger section](#dagger-on-the-clone) |
| **Close weighted DAgger (soft metric)** | Soft success: one round with extra close weight: 200/200, 200/200 and 196/200 over three training seeds on seeds 9000 to 9199, against 197/200 for the DAgger policy. Failure-type gain, success counts tie. [docs/failure_benchmark_dag4_s0_9000.md](docs/failure_benchmark_dag4_s0_9000.md) |
| **Domain randomisation** | The randomised MuJoCo reset overwrote the simulation state until it was fixed (commit "Fix the randomised reset overwriting the simulation state"). With the fix, on seeds 9000 to 9099 the WBC scores 64/100, the DAgger policy 25/100 and the close weighted one 19/100. The policies were never trained with randomisation, so their 0.97 to 1.0 scores above say nothing about wider cube starts or changed physics. [docs/domain_rand_wbc_9000.txt](docs/domain_rand_wbc_9000.txt) |
| **Room and doorway** | In MuJoCo the WBC picks the cube in a walled room and carries it out through the doorway and back, one seed each. Carrying a glass to the table does not work yet. [Room and Doorway Carry](#room-and-doorway-carry-mujoco) |
| **Gazebo** | The WBC only. In six one-trial runs the cube ended flat on the platform in 6 of 6. No learned policy has been transferred. [Gazebo](#gazebo) |
| **TQC in Gazebo** | No result is shown: the one saved evaluation (785k steps) has success 0.0. |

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

The controller left the cube 0.3 to 3.3 cm from the target. For the clone, 132 of 192 noisy demo episodes succeeded and were used, and 77 of its 88 failures got no further than the descend phase. On the 9000 block, DAgger beats the clone 21 to 11 by seed (McNemar p 0.11, not significant at 0.05); earlier DAgger rounds on this task made the clone worse. This is one policy from one training seed, with domain randomisation off, simulation only. The numbers are not comparable with the default-task tables below: the target and the rule both differ. Demos and weights are local files and are not in the repository. Paired split: [docs/cube_dag_vs_clone_mcnemar.txt](docs/cube_dag_vs_clone_mcnemar.txt).

```bash
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.collect_demos --episodes 192 --workers 4 --out demos/wbc_cube_v1.npz
python3 -m pickplace_rl_mobile.bc_finetune --demos demos/wbc_cube_v1.npz --bc-steps 16000 --n-envs 1 --eval-seeds 20 --save-dir rl_models/mujoco_cube_v1
python3 -m pickplace_rl_mobile.failure_benchmark --clone rl_models/mujoco_cube_v1/tqc_bc.zip --stats-demos demos/wbc_cube_v1.npz --seed-start 5000 --seeds 200
```

### Soft-metric smoke (legacy)

MuJoCo soft success only (seeds 100–119, 400-step limit). Not cube placement.

| Controller | Success | Mean steps |
|------------|---------|------------|
| Whole-body controller | 20/20 | 117 |
| Policy cloned from the WBC (BC only) | 19/20 | 133 |

Demos for the soft path came from 192 noisy episodes (145 succeed, 23k transitions). The MuJoCo env resets to its initial state every episode.

### Mobile pick task (level 1, not reached)

`mobile_task --check level1` puts the platform, cube and bin at a distance D in front of the base and runs the whole-body controller from pick to bin, judged by the true cube pose (`in_bin`: flat on the bin floor, inside the walls). Each row is 20 episodes on seeds used once, with the pass rule (16 of 20 in the bin at D = 0) written and hashed before the run.

| Run | Change | D = 0 | D = 0.5 | D = 1.0 | D = 1.5 |
|---|---|---|---|---|---|
| level 1 | none | 9 | 12 | 4 | 0 |
| level 1b | release 5 mm above the floor instead of 17 mm | 14 | 13 | | |
| level 1c | base yaw pull (default release height) | 12 | 10 | | |
| level 1d | yaw pull, far cubes | | | 0 | 0 |
| level 1e | base weight 0.5 | 11 | 12 | | |
| level 1f | release 5 mm above the floor, yaw pull, base weight 0.5 together | 10 | 8 | | |
| level 1g | yaw pull, far cubes, base to cube distance cap raised from 1.5 m to 3.0 m | | | 9 | 16 |
| level 1h | level 1g plus release 5 mm above the floor | | | 9 | 11 |

No run reached 16 of 20, so the level is not passed. The best D = 0 result is level 1b, 14 of 20 (seeds 200 to 219). Its low release together with the yaw pull and lower base weight (level 1f) was worse, 10 of 20, so the changes do not add up.

`scripts/failure_sort.py` splits the misses into three groups:

- **Never picked, stalled:** 3 to 10 of 20 at D up to 0.5, 2 to 3 of 20 on far cubes. Cause not found.
- **Released, not flat:** 1 to 8 of 20 at D up to 0.5, 2 to 9 of 20 on far cubes. The cube leans on the bin wall (tilted 12 to 45 degrees in level 1g).
- **Far cubes ended early (level 1d):** the environment's own 1.5 m cap on the base to cube distance ends the episode with reward -500. With the cap raised to 3.0 m (`--max-obj-dist`) 18 of 20 runs picked at both distances and none ended early (level 1g, seeds 9000 to 9019: 9 of 20 in the bin at D = 1.0, which missed the rule of 16, and 16 of 20 at D = 1.5). Adding the low release (level 1h, seeds 9100 to 9119) did not help: 9 of 20 and 11 of 20.

The environment's success flag disagrees with the true-pose judge in about one run in ten, so the judge is the score. `scripts/failure_chart.py` draws the groups (`docs/level1_failures.png`). `scripts/results_table.py RUN_DIR ...` prints the in-bin, flag and picked counts per run straight from each `results.jsonl` and checks the rule file against its hash, and `scripts/rescore.py` re-scores one run against its rule. Simulation only; these are single-controller runs, not a success rate.

---

## DAgger on the Clone

These tables use the **legacy soft metric** (`--soft-success`): gripper near the off-platform target after a lift, not cube placement. Reproduce with `--soft-success` on `failure_benchmark` and matching soft-metric demos.

One DAgger pass on the clone (3 rounds, 32 rollouts each on fresh seeds, WBC relabelling, BC learning rate 2e-4, `bc_finetune.py --dagger-seed-start --dagger-lr`) removes the lift failures. The clone's failures were almost all at the lift phase (13 of 16 and 14 of 15); the DAgger policy has none, but fails more often at descend.

| Held-out seeds | Clone | DAgger round 2 | Lift failures |
|---|---|---|---|
| 5000 to 5199 | 184/200 | 194/200 | 13 to 0 |
| 6000 to 6199 | 185/200 | 191/200 | 14 to 0 |
| 7000 to 7199 | 183/200 | 192/200 | 15 to 0 |

Overall success is within noise (sign test p about 0.05 and 0.29), since it breaks seeds the clone solved. Round 2 was picked after scoring two rounds on the first seed set; the second set was not used to choose. Rounds dip and recover (0.97, 0.67, 0.93 on 30 seeds), so every round is saved. Failure tables: `docs/failure_benchmark.md` and `docs/failure_benchmark_dagger.md` (seeds 5000 to 5199, clone and DAgger), `docs/failure_benchmark_fresh_clone_6000.md` and `docs/failure_benchmark_fresh_dagger_6000.md` (6000 to 6199). The sign test p values (about 0.05 and 0.29) are exact McNemar tests recomputed from the failed seed lists in those files (0.0525 and 0.2863). The weights are in `src/pickplace_rl_mobile/rl_models/mujoco_dag2/tqc_dagger_2.zip`.

### Same runs judged on the cube

The default-task runs were repeated with the arm held still for 15 steps after success. The cube then counted as placed if it had stopped, lay within 10 cm of the target horizontally and had moved at least 10 cm. The target has nothing under it, so each of these cubes ended on the floor and the landing position includes the fall.

| Pooled over 600 seeds (5000, 6000 and 7000 sets) | Clone | DAgger round 2 |
|---|---|---|
| Success as counted above | 552 | 577 |
| Cube placed by the rule in this paragraph | 520 | 520 |
| Placed and within 3 cm | 476 | 273 |
| Placed and within 2 cm | 419 | 119 |

The DAgger gain does not appear when the cube is judged, and DAgger lands farther from the target (median of placed cubes about 3.0 cm against 1.2 cm). The rescoring script is not in the repository.

### Fresh-seed check (7000 to 7199)

Not used to pick round 2. MuJoCo only, simulation only, no hardware, and the policies have not been run in Gazebo. Both policies were scored with the same script on the same seeds:

```bash
cd src/pickplace_rl_mobile
python3 -m pickplace_rl_mobile.failure_benchmark --soft-success --clone rl_models/mujoco_ft_v3/tqc_bc.zip --seed-start 7000 --seeds 200
python3 -m pickplace_rl_mobile.failure_benchmark --soft-success --clone rl_models/mujoco_dag2/tqc_dagger_2.zip --seed-start 7000 --seeds 200
```

| | Clone (`mujoco_ft_v3/tqc_bc.zip`) | DAgger round 2 (`mujoco_dag2/tqc_dagger_2.zip`) |
|---|---|---|
| Success | 183/200 (0.915) | 192/200 (0.960) |
| Mean steps on success | 124 | 115 |
| Failures by furthest phase | 15 lift, 2 descend | 8 descend |
| Failed seeds | 7008, 7013, 7014, 7041, 7048, 7067, 7076, 7086, 7092, 7109, 7115, 7126, 7165, 7177, 7185, 7194, 7199 | 7008, 7023, 7025, 7061, 7064, 7092, 7123, 7180 |

Paired by seed, 15 seeds fail only for the clone, 6 only for DAgger, 2 for both and 177 for neither. McNemar exact test p = 0.078, Fisher exact test (unpaired) p = 0.097, so the gain on this set is not significant at 0.05. The lift failures going from 15 to 0 is the clearer effect, and DAgger trades them for descend failures. Per-run tables: `docs/failure_benchmark_fresh_clone_7000.md` and `docs/failure_benchmark_fresh_dagger_7000.md`. Training seeds were not varied, so this measures one trained policy per method on many evaluation seeds. The MuJoCo env used for the clone, DAgger and these evaluations runs with domain randomisation off and curriculum stage 0: the only variation between seeds is the cube start, 0.6 m +/- 3 cm in x and +/- 3 cm in y, so these scores say nothing about robustness to randomised size, friction, mass or noise. A headless check (`scripts/headless_check.py`, seeds 4000 to 4009) found that these runs' randomiser draws for friction, mass and gravity never reached the MuJoCo model, only the cube position varied. That is fixed (`pickplace_env_mujoco.py`, tests in `test_randomiser_physics.py`); a second check on seeds 4010 to 4019 shows body mass, friction and gravity changing across resets. The clone, DAgger and these evaluations were run before the fix, with the randomiser off. All 8 DAgger round 2 failures on 7000 to 7199 start the cube in the far corner of that range (x at least 0.612, |y| at least 0.018), and the same corner holds 5 of 6 and 7 of 9 failures on the other two sets (`scripts/seed_region_check.py`).

### Larger check on 400 seeds (8000 to 8399)

A second, larger comparison on 400 fresh seeds (8000 to 8399, seeds chosen and the test fixed in [docs/results/dag8000/RULE.md](docs/results/dag8000/RULE.md) before the run, not used for any choice): the clone succeeded on 363 of 400 (0.9075, 95 percent interval 0.875 to 0.932) and DAgger round 2 on 388 of 400 (0.970, 0.948 to 0.983). Paired by seed, 36 seeds fail only for the clone, 11 only for DAgger, 352 for both succeed and 1 fails for both; McNemar exact test p = 0.0003, below the 0.05 fixed in advance, so on this set DAgger is better. Same method as above (default task, the environment success flag, max 400 steps, deterministic policy), so it is the arm-only task scored by the environment flag and not a true-pose judgement; still one training seed and one trained policy per arm. Per-seed CSVs are next to the rule; per-run tables: `docs/failure_benchmark_fresh_clone_8000.md` and `docs/failure_benchmark_fresh_dagger_8000.md`.

---

## Residual RL on the Cloned Policy

Plain, BC-anchored and uncapped residual online fine-tuning collapsed the policy in every run:

| Fine-tuning run | Eval success |
|-----------------|--------------|
| Plain online TQC | 0.88 to 0.00 within a few thousand steps |
| Residual, scale 0.1, actor accidentally unfrozen | 0.12 at 5k steps, 0.00 after |
| Residual, scale 0.1, actor frozen for 50k steps | 1.00 while frozen, 0.00 within 5k steps of unfreezing |
| Residual, scale 0.02, penalty 5.0, frozen for 30k | 1.00 while frozen, then noisy (0.00 to 1.00) |
| Same, frozen for 60k | 0.87 while frozen, 0.00 right after unfreezing, 0.44 held-out at 100k |
| Same, frozen for 30k, actor lr 1e-5, one actor step per 4 | 0.90 right after unfreezing, then 0.07 to 0.83, 0.48 held-out at 100k |

Some snapshots scored above the clone on the same 50 held-out seeds (1.00 against 0.92 for a 75k-step snapshot of one run and a 40k-step snapshot of another), and others below it (final models of two later runs: 0.44 and 0.48). The higher ones were picked after scoring several snapshots on those seeds, so a gain over the clone is not established. The clone stays the best policy and the residual is reported as a negative result.

What the runs show: a longer critic warm-up made the collapse worse, and a slower actor only delayed it. Selecting checkpoints on a few evaluation seeds is misleading, so use at least 50 held-out seeds (`--seed-start`). Ideas not yet tried are a conservative critic and a pull of the residual toward zero.

---

## Room and Doorway Carry (MuJoCo)

![Cube carried out through the doorway and back](docs/room_doorway.gif)

<p align="center"><sub>Doorway stage: pick the cube, drive out through the 0.8 m doorway, come back, then place. Wide-angle MuJoCo recording with arm meshes on.</sub></p>

`room_task.py` runs three stages in a 5 x 4 m room that matches `worlds/pickplace_world_room.world` (four walls, a 0.8 m doorway, furniture). One seed per stage, whole-body controller, no Nav2: the base follows waypoints using the simulator's exact pose.

| Stage | State |
|---|---|
| Pick the cube and place it inside the room | passes |
| Pick, drive out through the doorway, come back, then place | passes, no wall contact |
| Fetch a glass from a counter outside the doorway and stand it on the low table | **not yet** (tips on place) |

<img src="docs/room_task_flow.svg" alt="Room carry flow: drive to the counter, pick, tuck, carry through the doorway, dock, reach, release" width="100%">

1. **Drive and pick.** The base turns toward the counter, drives to within 5 cm of the park pose, and the whole-body controller picks the glass.
2. **Tuck and carry.** The arm pulls the glass in to 0.24 m from the base, and the base follows waypoints out through the doorway and back inside. On the seeds tried, tilt stays about 7 to 10 degrees on the way.
3. **Dock, reach and release.** The base stops 0.44 m short of the low table, the arm reaches out and lowers the glass, then opens and lifts away. **This is where the glass tips** (peak tilt about 30 degrees), so the stage does not pass yet.
4. **Checks on every step.** Touching a wall fails the stage, and so does tilt over 20 degrees for three control ticks (liquid is not simulated). The cube stages use the same route without the tuck.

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
- **`drive:=true` drives up to the cube first, then picks.** Traction and grasping conflict under Featherstone: 0.5 kg wheels grasp but cannot drive, 15 kg wheels drive but the grasp fails, and wheel friction of 300 does not help. So the base is pushed by Gazebo's velocity-control plugin (`mobile_ur3_vel.urdf`) and stops within 2 mm of the pick spot, checked against the real base and cube poses. Details: [docs/gazebo_drive_traction.md](docs/gazebo_drive_traction.md).
- **Gazebo pick status.** Simulation only. In six one-trial runs (release3 runs, default pads, judged by the true cube pose, cube starting at x = 0.6, target (0.5, 0.14)), the cube ended flat on the platform in 6 of 6 and the controller confirmed the place in 5 of 6; the sixth ended flat but was not confirmed. Horizontal distance from the target was 2.3 to 4.3 cm in the five confirmed runs and 8.2 cm in the unconfirmed one. This is six runs, not a success rate, and the fixed-pad variant has not been re-run. Finger pad friction (mu 2.0) set in the URDFs once never reached the simulator because the converted SDF had an empty friction block; it is now set on the finger links and checked in the converted SDF (`test/test_urdf_friction.py`). Earlier reach runs with the cube moved to x = 0.40 and 0.45 were invalid, because the platform edge is at x = 0.41 and the cube ended on the floor.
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

### Gazebo TQC training (not a working result)

```bash
bash src/pickplace_rl_mobile/launch/run_rl_training.sh --resume-best --headless
```

| Flag | Effect |
|------|--------|
| `--resume-best` / `--resume-latest` / `--fresh` / `<checkpoint.zip>` | Which weights to start from |
| `--headless` | No Gazebo GUI (omit if `DISPLAY` works and you want to watch) |
| `--curriculum-stage N --timesteps N` | Train a specific curriculum stage |
| `--fast` | Sparser eval/checkpoint, 1 gradient step, for quick iteration |

Flags combine freely, e.g. `--resume-best --fast --headless`. Full list: `run_rl_training.sh --help`.

Trainer only (Gazebo already running in another terminal):

```bash
ros2 launch pickplace_rl_mobile rl_train.launch.py
ros2 launch pickplace_rl_mobile rl_train.launch.py load_model:=./rl_models/best_model/best_model.zip   # resume
```

### Full system and VLA (scaffolds)

```bash
ros2 launch pickplace_rl_mobile full_system.launch.py                       # broader inference/demo stack
ros2 launch pickplace_rl_mobile full_system.launch.py use_nav2:=true        # with Nav2 (draft)

# Gazebo TQC best_model.zip scores success 0.0; do not use it as a demo.
# MuJoCo clones are not transferred here yet.
ros2 launch pickplace_rl_mobile vla_full_pipeline.launch.py                 # VLA scaffold, no measured demo
```

---

## Checkpoints and Monitoring

```bash
tensorboard --logdir ./rl_models/tensorboard        # open http://localhost:6006

ros2 topic echo /joint_states --once                # check live state
ros2 topic echo /odom --once
ros2 topic hz /arm_controller/joint_trajectory --window 5   # is the policy publishing arm commands?

pkill -f "gz sim|ros2 launch|parameter_bridge|train_rl"     # stop Gazebo/ROS if needed
```

- **Files.** Checkpoints save every 10k steps to `./rl_models/`. The best eval checkpoint is `./rl_models/best_model/best_model.zip` with stats in `best_vecnormalize.pkl`. Latest-run stats go to `./rl_models/vecnormalize.pkl` and replay data to `./rl_models/replay_buffer.pkl`; both are reused automatically on resume when compatible. Eval progress is in `./rl_models/evaluations.npz` (plot with `python3 plot_training.py`).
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

<p align="center"><img src="docs/nav_moveit_rviz_full.jpg" width="100%" alt="Full RViz window: base and wrist camera panels, the displays list, and the 3D arena view with costmap, lidar and octomap"></p>
<p align="center"><sub><b>The whole RViz window (<code>config/nav_map.rviz</code>).</b> Left: base and wrist camera feeds and the display list (SLAM map, global costmap, lidar, plan, robot, both cameras, MoveIt scene, depth cloud). Right: the arena in an orbit view you can rotate. Frame from the run in the table below, after the Nav2 drive-out. The two close-ups that follow are crops of this run.</sub></p>

<p align="center"><img src="docs/nav_moveit_pick.jpg" width="100%" alt="RViz during the pick: base and wrist cameras on the left, the arena with costmap on the right"></p>
<p align="center"><sub><b>During the pick.</b> Left: the base camera sees the platform and the arm, and the wrist camera has the red cube between the fingers. Right: the robot at the platform in the arena, with the SLAM map, lidar scan and the inflated costmap around the bin. Crop of one RViz frame, from the run in the table below.</sub></p>

<p align="center"><img src="docs/nav_moveit_driveout.jpg" width="100%" alt="RViz after the Nav2 drive-out: the base near the far wall, with the octomap blocks on the wall and the bin"></p>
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
- **Navigate-then-pick (wired, not Gazebo-rated).** `nav_wbc_pick_node` runs `PickTree` (Nav2 → TF arrival in `map` → `/wbc/start_pick` → wait `/wbc/status` → return) on a MultiThreadedExecutor so Nav2 callbacks are not deadlocked. WBC stays off `/cmd_vel` until armed (so it does not cancel Nav2), then uses live odom with a parked base weight. Launch: `wait_for_start:=true` on `wbc_pickplace`, then `nav_wbc_pick.launch.py` (starts Nav2 + slam and, by default, `move_group`; pass `moveit:=false` to skip), then `/nav_wbc_pick/run`. Gazebo launch auto-sets `FASTRTPS_DEFAULT_PROFILES_FILE` to UDP-only (`config/fastdds_no_shm.xml`) and no longer bridges `/tf_static` (RSP owns it). Nav2 XY/yaw tol 0.05 m / 0.10 rad. Not yet scored end-to-end in Gazebo.
- **Speed.** The machine ran at a load of about 20 on 22 cores during this run, so the sim and the cloud ran at 3 to 7 Hz.

---

## RL System

### Algorithm: TQC (Truncated Quantile Critics)

Upgraded from SAC (best reward −328). TQC spreads the return estimate over several quantile networks and drops the top quantiles before Bellman updates, which suppresses Q-value overestimation and stabilises grasping.

The table gives what a new `train_rl.py` run uses (`config/algo_hparams.yaml`). Two other sets exist:

- The saved Gazebo checkpoints, including `rl_models/best_model/best_model.zip`, were saved with `batch_size` 512 and `buffer_size` 500,000 (same network and `gradient_steps`). Resuming one keeps those two.
- The MuJoCo results above (cloned policy, DAgger, residual RL) do not use this table: `bc_finetune.py` and `residual_finetune.py` use `[256, 256]` networks, `batch_size` 256 and 1 gradient step.

| Hyperparameter | Value | Why |
|---------------|-------|-----|
| Policy network | `[512, 512, 512]` | Deeper than the default for the 46-dim → 9-dim mapping |
| `gradient_steps` | 4 | Higher sample efficiency |
| `buffer_size` | 1,000,000 | Off-policy replay buffer |
| `batch_size` | 1024 | Stable gradients |
| `gamma` | 0.99 | Long-horizon discounting for the multi-phase task |
| `learning_starts` | 1,000 | Random exploration before the first update |
| `VecNormalize` | `clip_obs=10` | Online obs normalisation; the eval env uses frozen stats |
| `top_quantiles_to_drop` | 2 | Conservative Q-targets |

### Observation Space — 46 dimensions

| Field | Dim | Notes |
|-------|-----|-------|
| `joint_positions` | 6 | UR3 arm angles (rad) |
| `joint_velocities` | 6 | UR3 arm speeds (rad/s) |
| `finger_position` | 1 | 0 = open, ~0.8 = fully closed |
| `ee_pos` | 3 | EE XYZ in **world frame** via DH FK |
| `obj_pos` | 3 | Object XYZ from the Gazebo dynamic_pose bridge |
| `ee_to_obj` | 3 | Tracking vector from EE to object |
| `ee_to_target` | 3 | Vector from EE to placement target |
| `obj_to_target` | 3 | Vector from object to placement target |
| `obj_in_base` | 3 | Object position in the base frame |
| `gripper_error` | 1 | Error to the desired open/closed state |
| `object_grasped` | 1 | Binary, set by grasp verification |
| `current_phase` | 1 | Integer phase (1–5) |
| `base_pose` | 3 | Base x, y, heading θ from odometry |
| `prev_action` | 9 | Previous action, for temporal context |

All quantities share the **world frame**, so there are no mixed-frame distance bugs.

### Action Space — 9 dimensions (continuous, clipped to [−1, 1])

| Field | Dim | Notes |
|-------|-----|-------|
| `joint_deltas` | 6 | Position delta per arm joint, max ±0.25 rad/step, P-controlled to velocity |
| `gripper` | 1 | >0 closes at 0.5 rad/s, <0 opens |
| `base_linear` | 1 | Forward speed (×0.5 m/s), **zeroed in phases 1–3** |
| `base_angular` | 1 | Turn speed (×1.0 rad/s), **zeroed in phases 1–3** |

Position-delta control (not raw velocity) gives a stable zero-action baseline: the arm holds still when the policy outputs 0.

### 5-Phase Curriculum

| Phase | Goal | Reward signal | Transition |
|-------|------|---------------|------------|
| **1** | Lower EE to grasp height and close XY to the object | `Δdist × 100` approach / `× 300` retreat | `dist_z < 4 cm AND dist_xy < 6 cm` |
| **2** | Reach the object and close the gripper | `Δdist × 80 / × 320` + proximity/touch bonuses | Gripper > 0.7 AND dist < 4 cm |
| **3** | Lift the object to 25 cm | `Δheight × 100 / × 200` | EE height within 5 cm of 25 cm |
| **4** | Transport to the drop zone | `Δdist × 50` base + arm | EE within 15 cm of target XY |
| **5** | Lower and release | `Δdist × 50` | EE within 8 cm, gripper open |

**Milestone bonuses:** +100 (phases 1, 3, 4, 5), +1000 (grasp success at phase 2).

`CurriculumCallback` in `train_rl.py` drives stage transitions from `config/curriculum.yaml`. The default advances or reverts on fixed eval-reward thresholds. `--adaptive-curriculum` advances once eval reward plateaus (rolling improvement below `epsilon` over `window` evals), gated by a `floor_ratio` safety floor.

The per-step reward is potential-based shaping plus proximity/alignment bonuses and safety terminations (out-of-bounds, EE underground, runaway joint velocity). Full breakdown: **[CONCEPTS.md §4](./CONCEPTS.md#4-potential-based-reward-shaping)**, with constants in `pickplace_env.py::compute_reward()`.

### Hyperparameter Tuning

Per-algorithm hyperparameters live in `config/algo_hparams.yaml`, loaded by `agent_factory.hparams_for()`. Edit it to sweep values without touching `train_rl.py`; missing keys fall back to `agent_factory._DEFAULT_HPARAMS`. For automated search, `optimize_rl.py` runs an Optuna study with a median pruner:

```bash
ros2 run pickplace_rl_mobile optimize_rl --n-trials 20 --timesteps-per-trial 30000 \
  --algo tqc --curriculum-stage 1 --storage sqlite:///rl_models/optuna/study.db
```

A short trial can't reach the full 5-phase task, so treat the winning config (`rl_models/optuna/<study-name>_best_hparams.yaml`) as a starting point and verify it with a full `train_rl.py` run. `--storage` makes the study resumable.

---

## Architecture

```
Episode reset()
    ├── Randomise object XY ±4 cm (domain randomisation)
    ├── Scripted pre-grasp (P-controller, up to 300 steps):
    │       · Turn base to face the object
    │       · Drive forward only while chassis_x ≤ 0.16 m
    │         (keeps the 6 cm front caster clear of the bin back wall at x≈0.40 m)
    │       · Extend arm: pan=0, shoulder=-1.7, elbow=2.0, wrist_1=-1.0
    │       · Break when EE is within 30 cm XY of the object
    └── Hand off to RL at phase 1

RL step()  (~40 Hz)
    ├── Spin ROS node (joint_states, odom, dynamic_pose)
    ├── Compute DH FK → EE world position
    ├── Execute action (position-delta arm + gripper + base)
    ├── Compute phase reward + check transitions
    └── Return (obs, reward, terminated, truncated)
```

**FK pipeline:** UR3 DH parameters give the EE analytically. A 180° yaw on `base_link_inertia` flips the FK output (x→−x, y→−y) before the arm mount offset is added, giving the EE in the chassis frame, then the world frame via odometry.

---

## Concepts

See **[CONCEPTS.md](./CONCEPTS.md)** for deep-dives on TQC, phase curriculum, potential-based reward shaping, hierarchical control, position-delta control, DH forward kinematics, grasp verification, domain randomisation, VecNormalize and the replay buffer.

---

## Maintainer

**Darsh Menon** — [darshmenon02@gmail.com](mailto:darshmenon02@gmail.com) · GitHub: [@darshmenon](https://github.com/darshmenon)
