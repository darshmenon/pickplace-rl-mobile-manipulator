# Experiment write-ups

Moved out of the README to keep it short. The numbers are unchanged. `scripts/claimcheck.py` still checks the level table and the 400-seed paragraph in this file.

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

A second, larger comparison on 400 fresh seeds (8000 to 8399, seeds chosen and the test fixed in [docs/results/dag8000/RULE.md](results/dag8000/RULE.md) before the run, not used for any choice): the clone succeeded on 363 of 400 (0.9075, 95 percent interval 0.875 to 0.932) and DAgger round 2 on 388 of 400 (0.970, 0.948 to 0.983). Paired by seed, 36 seeds fail only for the clone, 11 only for DAgger, 352 for both succeed and 1 fails for both; McNemar exact test p = 0.0003, below the 0.05 fixed in advance, so on this set DAgger is better. Same method as above (default task, the environment success flag, max 400 steps, deterministic policy), so it is the arm-only task scored by the environment flag and not a true-pose judgement; still one training seed and one trained policy per arm. Per-seed CSVs are next to the rule; per-run tables: `docs/failure_benchmark_fresh_clone_8000.md` and `docs/failure_benchmark_fresh_dagger_8000.md`.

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
