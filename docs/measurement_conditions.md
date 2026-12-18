# How the headline numbers were measured

Every result is MuJoCo, 400 step limit, deterministic policy, one training seed per method. "Soft" is the environment success flag on the arm-only task. "Cube-judged" means the cube has to rest on the target platform. The two are not comparable: policies trained on the soft task score 0/200 on the cube-judged task.

| Result | Seeds | Randomisation | Metric | Held out? | Note |
|---|---|---|---|---|---|
| Controller 400/400, clone 363/400, DAgger-2 388/400 | 8000 to 8399 | off | soft | DAgger rounds used seeds 5000+ and 60000+, but DAgger round 2 was picked on 5000 to 5199, so 8000+ is the clean block | the controller labels the training data, so policies cannot beat it here |
| Clone 178/200, longer BC fit then DAgger 188/200 | 9000 to 9199 | off | cube-judged | yes | paired 21 to 11, McNemar p 0.11, not significant |
| Close weighted DAgger 200, 200, 196 of 200 vs DAgger-2 197/200 | 9000 to 9199 | off | soft | yes | three training seeds; counts tie, descend stalls 0/600 vs 3/200 |
| Failed cube DAgger rounds, 130/128/131 of 200 | 9000 to 9199 | off | cube-judged | yes | all failures descend stalls |
| Randomised: controller 64/100, DAgger-2 25/100, close weighted 19/100, DAgger under randomisation 7/100 and 2/100 | 9000 to 9099 | on | soft | yes | after the `mj_setConst` reset fix; earlier 0/50 numbers are invalid |
| Mount height 0.1, 0.2, 0.3 m: controller 20/20, 19/20, 6/20 (97/100 at 0.2 m) | 9000 to 9019 (9000 to 9099) | off | soft | n/a, no training | only the controller was run |

Reading rules:
- A policy score is only meaningful against the controller on the same seeds.
- One training seed per method says nothing about the method in general.
- `rl_models/` result files are local and not tracked; the tracked copies are under `docs/`.
