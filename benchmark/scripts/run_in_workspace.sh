#!/bin/bash
# run_in_workspace.sh <workspace> <benchmark options...>
# Runs the benchmark against the package installed in that workspace. Builds it if needed.
set -e
workspace=$(realpath "$1"); shift
here=$(realpath "$(dirname "$0")/..")
source "$workspace/install/setup.bash"
build="$workspace/build/task_priority_benchmark"
if [ ! -x "$build/task_priority_benchmark" ] ||
  [ "$here/src/task_priority_benchmark.cpp" -nt "$build/task_priority_benchmark" ]
then
  cmake -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -Dtask_priority_kinematic_control_DIR="$(ros2 pkg prefix task_priority_kinematic_control)/share/task_priority_kinematic_control/cmake"
  cmake --build "$build"
fi
exec "$build/task_priority_benchmark" "$@"
