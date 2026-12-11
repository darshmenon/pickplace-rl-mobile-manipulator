# From scratch PPO and TQC against the clone and DAgger

Status: run and scored (results below). The rule is fixed and hashed before any training (`rl_compare/RULE.md` next to the other run folders, sha256 fc4ea2da...).

- **Training:** `train_mujoco --whole-body --ee-site pinch --no-assist --curriculum-stage 1 --n-envs 4 --timesteps 150000`, once with `--algo ppo` and once with `--algo tqc`. One training seed each, randomiser off.
- **Scoring:** `scripts/eval_sb3.py` on the final model, seeds 8000 to 8399, the environment success flag, deterministic, max 400 steps. This is how the clone (363 of 400) and DAgger (388 of 400) were scored, so the counts can be paired by seed with `docs/results/dag8000/*.csv`.
- **Pass:** at least 363 of 400 is reported as matching the clone, anything lower as below it. A run that does not save its final model is reported as did not finish.
- **Reading it:** one training seed per algorithm, so it says nothing about PPO or TQC in general. Both numbers are flag-scored on the arm-only task, not true-pose scored.

Offline critic check (`scripts/critic_check.py`, residual run res8, 27,499 steps): the critic's mean estimate was 17.6 against a mean return of 2.7, in every third of the buffer (gap +10.9 to +17.2). The estimate includes TQC's entropy term, which the check does not separate out.

## Result (scored 2026-12-07 and 2026-12-08, rule hash unchanged)

| Policy | Success on seeds 8000 to 8399 | Furthest phase reached |
|---|---|---|
| PPO from scratch, 150k steps | 0 of 400 | phase 2 in 337, phase 3 in 63 |
| TQC from scratch, 150k steps | 0 of 400 | phase 1 in 384, phase 2 in 16 |
| Behaviour clone | 363 of 400 | |
| DAgger round 2 | 388 of 400 | |

Both are below the clone (95 percent interval for 0 of 400 is 0 to 0.01). TQC training was stopped by its time limit after the final model was saved, so only the scoring step was run separately. Neither result says anything about the algorithms with more steps or more training seeds.

## Curriculum revert test (2026-12-08, rule hash unchanged)

PPO, 600k steps, one training seed per arm, seeds 10000 to 10399. The only difference is `--no-revert`.

| Arm | Phase 3 or higher | Furthest phase (2 / 3 / 4 / 5) | Success |
|---|---|---|---|
| Default curriculum | 47 of 400 | 353 / 46 / 1 / 0 | 0 of 400 |
| No revert | 277 of 400 | 123 / 181 / 82 / 14 | 1 of 400 |

The rule (at least 100 more episodes at phase 3 or higher) passes. The default arm advanced to stage 2 and fell back twelve times; the no revert arm advanced to stages 2 and 3. It is progress through the phases, not a working policy.

## Long run without revert (2026-12-08, rule hash unchanged)

PPO, 3 million steps, `--no-revert`, one training seed, final model only, seeds 11000 to 11399: **0 of 400**, furthest phase 2 in 346, 3 in 49, 4 in 2, 5 in 3. The rule (at least 100 successes) fails.

The curriculum advanced to stages 2, 3 and 4. The eval reward was -172 at 500k steps and -1390 at 1M, and only recovered to -865 by 3M. Phase 3 or higher fell to 54 of 400, against 277 for the 600k no revert run (different seeds, one training seed each). A likely reading, not tested: with no way back, the policy is stranded on a stage it was not ready for, because stages advance on a single eval reward threshold.
