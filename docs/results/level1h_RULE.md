# Level 1h rule, written before any run
Question: do the lower release height of level 1b and the raised distance cap of the far cap run (level 1g, D=1.0 9 of 20 in the bin, 9 of 20 released not flat, tilted 12 to 45 degrees) together get far cubes flat in the bin?
Run: level 1 settings of the committed code, joint controller, yaw pull 1.0, drive none, max_steps 600, --max-obj-dist 3.0 and --target-z 0.1375 (release 5 mm above the floor, as level 1b). D=1.0 and D=1.5, 20 episodes each, seeds 9100 to 9119 only, no second try. Values fixed, no tuning afterwards.
Pass (decides): at D=1.0, at least 16 of 20 cubes flat inside the bin by true pose (in_bin). A fail is reported as a fail.
Prediction fixed now, not part of the verdict: released-not-flat at D=1.0 is fewer than 9 of 20 (the level 1g count).
Also reported: in_bin, picked, stall and released-not-flat counts at both distances, the env flag against in_bin.
Run only through gate_run.sh (light), simulation only.
