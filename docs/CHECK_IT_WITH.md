# Check it with

Small read-only tools that were run on this repo's own files. The output below is real, from this repo.

## mjcf_doctor: the MuJoCo mobile manipulator

```bash
git clone https://github.com/darshmenon/mjcf_doctor.git
cd mjcf_doctor
python3 -m mjcf_doctor ../pickplace-rl-mobile-manipulator/src/pickplace_rl_mobile/pickplace_rl_mobile/mujoco_assets/mobile_ur3.xml
```

It needs the `mujoco` Python package (adjust the path to where you cloned this repo). Output:

```
INFO  [NO_FREE_BODY] no free-joint body
WARN  [INIT_PENETRATION] 4 contacts overlap by more than 5 mm at the initial pose (worst 11.5 mm between geom46 and geom50)  -> Bodies overlap at the initial pose, which pushes them apart violently on the first steps; move them apart.
```

Finding: the four overlapping contacts are the gripper's inner finger against its inner knuckle (left and right, 11.5 mm each, two contacts per side). That is probably the overlap of the Robotiq 2F-85 four-bar linkage, which is built to touch there, so it may be harmless. It is worth confirming that the model excludes or ignores these contacts, because mjcf_doctor cannot tell a linkage from a mistake.

## Not run, and why

| Tool | Why not |
|---|---|
| mobile_manip_doctor, armdoc, qos_lint, tf_audit | need the ROS 2 stack running (Gazebo, Nav2, MoveIt) or a saved dump of it |
| bag_diff | needs two recorded bags; none are stored in the repo |
| forcetrace | there is no force log in the repo |
| trajlens | the repo has no joint-angle trajectory files (the results CSVs are per-episode success tables) |
| graspdoc | the grip logs in `docs/experiments/benchmarks` are not in its trial-record format |
| reachlens | the repo already has its own reach maps (`docs/arm_reach_mount_0p3.csv`); reachlens downloads a model first, not tried |

An optional workflow, `.github/workflows/offline-checks.yml`, runs the model check by hand (manual trigger only).
