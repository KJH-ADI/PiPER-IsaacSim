#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../adi_robot_learning"
ROOT="$PWD"
mkdir -p "$ROOT"/.runtime/{tmp,kit-sim,kit-lab,warp}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$D/vendor:$ROOT:/opt/isaaclab/current/source/isaaclab_teleop"
for pkg in /opt/isaaclab/current/source/isaaclab*; do export PYTHONPATH="$pkg:$PYTHONPATH"; done
export TMPDIR="$ROOT/.runtime/tmp" WARP_CACHE_PATH="$ROOT/.runtime/warp" OMP_NUM_THREADS=2
export OMNI_KIT_DISABLE_TELEMETRY=1
suffix=sim
export PYTHONPYCACHEPREFIX="$ROOT/.runtime/pycache-$suffix" CUDA_CACHE_PATH="$ROOT/.runtime/cuda-$suffix" __GL_SHADER_DISK_CACHE_PATH="$ROOT/.runtime/gl-$suffix" XDG_CACHE_HOME="$ROOT/.runtime/cache-$suffix"
mkdir -p "$CUDA_CACHE_PATH" "$__GL_SHADER_DISK_CACHE_PATH" "$XDG_CACHE_HOME"
unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV PYTHONEXE
exec /opt/isaacsim/current/python.sh -B "$D/parallel_sim.py" "$@"
