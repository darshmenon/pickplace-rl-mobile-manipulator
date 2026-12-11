# Launches that are not working demos

Moved out of the README launch guide.

### Gazebo TQC training (not a working result)

```bash
bash src/pickplace_rl_mobile/launch/run_rl_training.sh --resume-best --headless
```

| Flag | Effect |
|------|--------|
| `--resume-best` / `--resume-latest` / `--fresh` / `<checkpoint.zip>` | Which weights to start from |
| `--headless` | No Gazebo GUI (omit if `DISPLAY` works and you want to watch) |
| `--curriculum-stage N --timesteps N` | Train a specific curriculum stage |
| `--fast` | Sparser eval/checkpoint, 1 gradient step, for quick iteration |

Flags combine freely, e.g. `--resume-best --fast --headless`. Full list: `run_rl_training.sh --help`.

Trainer only (Gazebo already running in another terminal):

```bash
ros2 launch pickplace_rl_mobile rl_train.launch.py
ros2 launch pickplace_rl_mobile rl_train.launch.py load_model:=./rl_models/best_model/best_model.zip   # resume
```

### Full system and VLA (scaffolds)

```bash
ros2 launch pickplace_rl_mobile full_system.launch.py                       # broader inference/demo stack
ros2 launch pickplace_rl_mobile full_system.launch.py use_nav2:=true        # with Nav2 (draft)

# Gazebo TQC best_model.zip scores success 0.0; do not use it as a demo.
# MuJoCo clones are not transferred here yet.
ros2 launch pickplace_rl_mobile vla_full_pipeline.launch.py                 # VLA scaffold, no measured demo
```
