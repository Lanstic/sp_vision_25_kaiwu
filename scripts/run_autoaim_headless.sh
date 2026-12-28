#!/usr/bin/env bash
set -eo pipefail
CONFIG="${1:-configs/sentry_main.yaml}"
if [ $# -gt 0 ]; then shift; fi
EXTRA_ARGS=("$@")

cd "$(dirname "$0")/.."

source /opt/ros/humble/setup.bash
source /opt/intel/openvino_2024.6.0/setupvars.sh
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOCALHOST_ONLY=0
export MVCAM_SDK_PATH=/opt/MVS
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export MVCAM_GENICAM_CLPROTOCOL=/opt/MVS/lib/CLProtocol
export ALLUSERSPROFILE=/opt/MVS/MVFG
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:$PWD/io/hikrobot/lib/arm64:${LD_LIBRARY_PATH:-}"

python3 scripts/plotjuggler_ros2_bridge.py --host 127.0.0.1 --port 9870 --topic /autoaim/telemetry &
BRIDGE_PID=$!
trap 'kill $BRIDGE_PID 2>/dev/null || true' EXIT INT TERM

./build/auto_aim_debug_mpc "$CONFIG" --headless "${EXTRA_ARGS[@]}"
