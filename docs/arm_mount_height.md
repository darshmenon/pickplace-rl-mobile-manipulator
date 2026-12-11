# Arm mount height, whole-body controller

The arm sits 0.1 m above the chassis by default. `ARM_MOUNT_Z` (environment variable, read in
`pickplace_env_base.py`) raises it, to see how much taller a base the controller tolerates.
Classical WBC, default task, `ee_site='pinch'`, seeds from 9000, one MuJoCo process each.

| Mount height | Seeds | Success |
|---|---|---|
| 0.1 m (default) | 9000 to 9019 | 20/20 |
| 0.2 m | 9000 to 9019 | 19/20 |
| 0.2 m | 9000 to 9099 | 97/100 |
| 0.3 m | 9000 to 9019 | 6/20 |

Up to 0.2 m the controller holds. At 0.3 m most episodes fail. The cause was not investigated, so
the table says nothing about reach against collision. The policies were not run at these heights.

```bash
ARM_MOUNT_Z=0.2 python3 -m pickplace_rl_mobile.wbc_baseline    # see wbc_baseline.py for options
```
