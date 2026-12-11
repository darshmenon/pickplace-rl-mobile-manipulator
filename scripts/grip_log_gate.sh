#!/bin/bash
# Gate for the pure-policy gripper log. Waits up to 6 h for a quiet machine, then runs
# scripts/grip_log.py once on the failed seeds of DAgger-2 and the clone (nice 19, one
# process, one job at a time). Does nothing if the gate never clears. Kills nothing.
cd /home/asimov/pickplace-rl-mobile/src/pickplace_rl_mobile || exit 1
export PYTHONPATH=/home/asimov/pickplace-rl-mobile/src/pickplace_rl_mobile:$PYTHONPATH
LOG=/home/asimov/pickplace-rl-mobile/docs/grip_log_gate.log
DAG=7008,7023,7025,7061,7064,7092,7123,7180
CLONE=7008,7013,7014,7041,7048,7067,7076,7086,7092,7109,7115,7126,7165,7177,7185,7194,7199
quiet() {
  local load mem
  load=$(cut -d' ' -f1 /proc/loadavg)
  mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  awk -v l="$load" 'BEGIN{exit !(l<8)}' || return 1
  [ "$mem" -ge 4000 ] || return 1
  pgrep -f 'gz sim|benchmark_|nav2_fault_inject|ros2 launch' >/dev/null && return 1
  return 0
}
end=$(( $(date +%s) + 21600 ))
echo "$(date) gate armed, window 6 h" >> "$LOG"
while [ "$(date +%s)" -lt "$end" ]; do
  if quiet; then
    sleep 60
    if quiet; then
      echo "$(date) gate clear, load $(cut -d' ' -f1-3 /proc/loadavg), starting" >> "$LOG"
      for job in "dagger2 rl_models/mujoco_dag2/tqc_dagger_2.zip $DAG" "clone rl_models/mujoco_ft_v3/tqc_bc.zip $CLONE"; do
        set -- $job
        OUT=/home/asimov/pickplace-rl-mobile/docs/grip_log_$1.json
        echo "$(date) cmd nice -n 19 python3 /home/asimov/pickplace-rl-mobile/scripts/grip_log.py --clone $2 --seeds $3 --out $OUT" >> "$LOG"
        timeout 1500 nice -n 19 python3 /home/asimov/pickplace-rl-mobile/scripts/grip_log.py --clone "$2" --seeds "$3" --out "$OUT" >> "$LOG" 2>&1
        echo "$(date) $1 exit $?" >> "$LOG"
      done
      echo "$(date) done" >> "$LOG"
      exit 0
    fi
  fi
  sleep 60
done
echo "$(date) gate never cleared, nothing run" >> "$LOG"
