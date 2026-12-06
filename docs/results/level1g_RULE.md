# Far cube distance cap rule, written before any run
Question: is the early end of far-cube runs (D=1.0 and 1.5, level 1d: 0 of 20 flat in the bin at both) caused by the env's 1.5 m base to cube distance cap (pickplace_env_base.py, ends the episode with reward -500)?
Run: level 1 settings of the committed code, joint controller, yaw pull 1.0 (as level 1d), drive none, max_steps 600, the only change is --max-obj-dist 3.0 (cap raised from 1.5 to 3.0). D=1.0 and D=1.5, 20 episodes each, seeds 9000 to 9019 only, no second try.
Predictions fixed now (they can fail):
 P1: at D=1.5 fewer than 5 of 20 runs end before step 60 without a pick (level 1d: nearly all ended at about 26 steps).
 P2 (decides): at D=1.0, at least 16 of 20 cubes flat inside the bin by true pose (in_bin). A pass says the cap was the cause. A fail says the cap only hides a second cause and nothing is concluded about the controller.
 Also reported, not part of the verdict: in_bin, picked and arrived counts at both distances, early-end counts, the stall group counts.
Reported as counts out of 20. Run only through gate_run.sh (light), simulation only.
