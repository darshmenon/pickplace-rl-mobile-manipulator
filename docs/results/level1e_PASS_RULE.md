# Level 1e pass rule, written 2026-12-01 22:17:49 before any run of this change
Change (one): base_weight lowered from 2.0 to 0.5 (new --base-weight option, default unchanged), with yaw_pull=1.0 as in 1c/1d. Reason: the base speed trace (diag/base_speed_trace.out) shows hover never switching to advance, pinch about 4 cm from its target, base commanded 0.01 to 0.015 m/s and barely moving, under the heavy base weight. 0.5 is fixed now and not tuned.
Everything else as level 1c (default release height, bin, judge, max_steps 600, drive none).
Seeds: 500 to 519 only. Distances: D=0 (decides) and D=0.5 (supporting).
Pass: at D=0 at least 16 of 20 cubes flat inside the bin by true pose (in_bin, same definition as level 1).
Also reported, not part of the verdict: D=0.5 count, picked count, steps, base travel, env_success vs in_bin disagreements.
Fail if D=0 is under 16/20. No second try on seeds 500-519, no change of 0.5.
Run only through gate_run.sh (light); sim only.
