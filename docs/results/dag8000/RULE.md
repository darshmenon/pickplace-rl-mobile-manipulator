# DAgger round 2 vs clone on fresh seeds 8000 to 8399, written 2026-12-05 00:59:57 before any run
Load at writing: 2.15, 2.45, 3.14 (shared machine, runs are tagged with the load at start in queue.log).
Seed selection rule: the next block of 400 seeds above every block already used for scoring (5000-5199, 6000-6199, 7000-7199) and above the DAgger training seeds (5000 and a few dozen above it). Block fixed now: 8000 to 8399. No seed dropped, none added, no second try.
Method: failure_benchmark, same as README (default task, env success flag, max_steps 400, deterministic policy), clone rl_models/mujoco_ft_v3/tqc_bc.zip and DAgger round 2 rl_models/mujoco_dag2/tqc_dagger_2.zip, stats demos default, both on the same 400 seeds, one per-seed CSV each.
Test: McNemar exact, paired by seed, two sided, alpha 0.05. Also reported: both rates with Wilson 95 percent intervals and the paired split. Not part of the verdict: failures by phase.
Caveat written now: this is the env success flag, which disagreed with the true cube pose in 10 to 25 percent of released mobile runs, so the result is for the arm-only task as scored by the env, not a true-pose judgement.
Verdict wording fixed: p below 0.05 and DAgger higher = DAgger better on this set; p at or above 0.05 = no difference shown, whatever the rates.
