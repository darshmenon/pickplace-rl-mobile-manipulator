# How the headline numbers were measured

Every result is MuJoCo, 400 step limit, deterministic policy, one training seed per method. "Soft" is the environment success flag on the arm-only task. "Cube-judged" means the cube has to rest on the target platform. The two are not comparable: policies trained on the soft task score 0/200 on the cube-judged task.

| Result | Seeds | Randomisation | Metric | Held out? | Note |
|---|---|---|---|---|---|
| Controller 400/400, clone 363/400, DAgger-2 388/400 | 8000 to 8399 | off | soft | DAgger rounds used seeds 5000+ and 60000+, but DAgger round 2 was picked on 5000 to 5199, so 8000+ is the clean block | the controller labels the training data, so policies cannot beat it here |
| Clone 178/200, longer BC fit then DAgger 188/200, 195/200 and 191/200 (training seeds 0, 1, 2) | 9000 to 9199 | off | cube-judged | yes | seed 0 paired 21 to 11, McNemar p 0.11; seed 1 paired 22 to 5, p 0.002; seed 1 vs seed 0 10 to 3, p 0.09; seed 2 paired 20 to 7 vs clone, p 0.019; seeds do not differ from each other (p 0.34 to 0.63); three seeds, one task, same demos |
| Close weighted DAgger 200, 200, 196 of 200 vs DAgger-2 197/200 | 9000 to 9199 | off | soft | yes | three training seeds; counts tie, descend stalls 0/600 vs 3/200 |
| Failed cube DAgger rounds, 130/128/131 of 200 | 9000 to 9199 | off | cube-judged | yes | all failures descend stalls |
| Randomised: controller 64/100 (a later per-seed rerun of the same seeds counted 67/100; the failure lists nest: the three seeds 9001, 9022 and 9071 failed in the first run and pass in the rerun, nothing failed only in the rerun, so the first run had a setup difference and the cause is not known), DAgger-2 25/100, close weighted 19/100, DAgger under randomisation 7/100, 2/100 and 0/100 | 9000 to 9099 | on | soft | yes | after the `mj_setConst` reset fix; earlier 0/50 numbers are invalid |
| Mount height 0.1, 0.2, 0.3 m: controller 20/20, 19/20, 6/20 (97/100 at 0.2 m) | 9000 to 9019 (9000 to 9099) | off | soft | n/a, no training | only the controller was run |

Reading rules:
- A policy score is only meaningful against the controller on the same seeds.
- One training seed per method says nothing about the method in general.
- `rl_models/` result files are local and not tracked; the tracked copies are under `docs/`.

## Unreachable placements (added 2026-12-26)

Under domain randomisation about a fifth of the seeds start with the cube farther than 0.56 m from the base centre, which the arm cannot reach in this scene because the chassis starts at the platform edge (`docs/base_stays_put.md`, `docs/unreachable_placements.md`). Every randomised number above counts these seeds as failures. For the controller on held-out seeds 9100 to 9199 the cube judged pass rate is 51/100 over all seeds and 51/77 over reachable seeds only; the earlier randomised rows were not split this way.
