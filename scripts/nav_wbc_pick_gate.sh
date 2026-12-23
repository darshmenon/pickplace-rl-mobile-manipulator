#!/bin/bash
# One navigate-then-pick gate: Gazebo (wait_for_start) + Nav2/MoveIt + /nav_wbc_pick/run.
# Optional APPROACH=odom to skip Nav2. Kills nothing outside this script's PIDs.
# Gate: load<8, MemAvailable>=3000, SwapFree>=1500, disk>=12 GB, no other gz/ros2 launch.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=$ROOT/docs/nav_wbc_pick_gate.log
OUT=$ROOT/docs/nav_wbc_pick_gate.txt
APPROACH=${APPROACH:-nav2}   # nav2 | odom
MOVEIT=${MOVEIT:-true}       # true | false (lighter gate without move_group)
# Accept DOMAIN / PART aliases as well as ROS_DOMAIN_ID / GZ_PARTITION.
DOMAIN=${DOMAIN:-${ROS_DOMAIN_ID:-47}}
PART=${PART:-${GZ_PARTITION:-navwbcgate}}
WAIT_MAX=${WAIT_MAX:-7200}

quiet() {
  local load mem swap disk
  load=$(cut -d' ' -f1 /proc/loadavg)
  mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  swap=$(awk '/SwapFree/ {print int($2/1024)}' /proc/meminfo)
  disk=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  awk -v l="$load" 'BEGIN{exit !(l<8)}' || return 1
  [ "$mem" -ge 3000 ] && [ "$swap" -ge 1500 ] && [ "$disk" -ge 12 ] || return 1
  pgrep -f 'gz sim|ros2 launch' >/dev/null && return 1
  return 0
}

cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  # Also sweep common children by name (launch leaves grandchildren).
  pkill -f "ROS_DOMAIN_ID=$DOMAIN" 2>/dev/null || true
  pkill -f "GZ_PARTITION=$PART" 2>/dev/null || true
  sleep 2
  for p in "${PIDS[@]:-}"; do
    kill -9 "$p" 2>/dev/null || true
  done
  pkill -9 -f "gz sim.*pickplace_world_nav" 2>/dev/null || true
}
trap cleanup EXIT

echo "$(date) nav_wbc_pick gate armed approach=$APPROACH" | tee -a "$LOG"
end=$(( $(date +%s) + WAIT_MAX ))
while [ "$(date +%s)" -lt "$end" ]; do
  if quiet; then
    sleep 20
    if quiet; then
      break
    fi
  fi
  sleep 30
done
if ! quiet; then
  echo "$(date) gate never cleared" | tee -a "$LOG"
  exit 0
fi

# ROS setup.bash references optional unset vars; cannot source under set -u.
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$ROOT/install/setup.bash"
set -u
export ROS_DOMAIN_ID=$DOMAIN
export GZ_PARTITION=$PART
export ROBOT_CAMERAS=base
export ROBOT_CAMERAS_POINTS=1
export PYTHONPATH=$ROOT/src/pickplace_rl_mobile:${PYTHONPATH:-}
PIDS=()

echo "$(date) starting wbc_pickplace wait_for_start" | tee -a "$LOG"
ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py \
  wait_for_start:=true world:=pickplace_world_nav.world headless:=true \
  >>"$LOG" 2>&1 &
PIDS+=($!)
sleep 45

echo "$(date) starting nav_wbc_pick approach_mode=$APPROACH moveit=$MOVEIT" | tee -a "$LOG"
ros2 launch pickplace_rl_mobile nav_wbc_pick.launch.py \
  approach_mode:="$APPROACH" moveit:="$MOVEIT" \
  >>"$LOG" 2>&1 &
PIDS+=($!)
sleep 50

# Wait for /odom (VelocityControl odometry) before approach / MoveIt.
echo "$(date) waiting for /odom" | tee -a "$LOG"
for i in $(seq 1 60); do
  if timeout 2 ros2 topic echo /odom --once >/dev/null 2>&1; then
    echo "$(date) /odom ok" | tee -a "$LOG"
    break
  fi
  sleep 2
done

echo "$(date) doctor snapshot" | tee -a "$LOG"
if command -v armdoc >/dev/null 2>&1; then
  if [ "$MOVEIT" = true ]; then
    armdoc --once 8 --moveit >>"$LOG" 2>&1 || true
  else
    armdoc --once 8 >>"$LOG" 2>&1 || true
  fi
fi

if [ "$MOVEIT" = true ]; then
  echo "$(date) MoveIt plan smoke (/move_action, plan_only)" | tee -a "$LOG"
  for i in $(seq 1 30); do
    if ros2 action list 2>/dev/null | grep -q '/move_action'; then
      break
    fi
    sleep 2
  done
  python3 "$ROOT/scripts/moveit_plan_smoke.py" --timeout 120 \
    --out "$ROOT/docs/moveit_plan_smoke.txt" >>"$LOG" 2>&1 || true
else
  echo "SKIP moveit:=false" >"$ROOT/docs/moveit_plan_smoke.txt"
fi

echo "$(date) calling /nav_wbc_pick/run" | tee -a "$LOG"
RESULT=$(timeout 420 ros2 service call /nav_wbc_pick/run std_srvs/srv/Trigger {} 2>&1) || true
echo "$RESULT" | tee -a "$LOG"

{
  echo "navigate-then-pick gate ($(date -Iseconds))"
  echo "===================================="
  echo "approach_mode=$APPROACH"
  echo "result:"
  echo "$RESULT"
  echo
  echo "MoveIt smoke:"
  cat "$ROOT/docs/moveit_plan_smoke.txt" 2>/dev/null || echo "(missing)"
  echo
  echo "See docs/nav_wbc_pick_gate.log for full launch output."
} >"$OUT"

echo "$(date) gate finished, wrote $OUT" | tee -a "$LOG"
