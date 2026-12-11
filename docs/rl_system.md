# RL system (earlier approach)

Moved out of the README. This is the first approach, TQC trained from scratch. The headline results now come from the classical controller and the policies cloned from it.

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

The per-step reward is potential-based shaping plus proximity/alignment bonuses and safety terminations (out-of-bounds, EE underground, runaway joint velocity). Full breakdown: **[CONCEPTS.md §4](../CONCEPTS.md#4-potential-based-reward-shaping)**, with constants in `pickplace_env.py::compute_reward()`.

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
