#!/bin/bash
set -eu
cd -- "$(dirname -- "$(readlink -f "$0")")/src"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export QT_QPA_PLATFORM_PLUGIN_PATH=/opt/piper/venv/lib/python3.12/site-packages/PyQt5/Qt5/plugins/platforms
export QT_QPA_PLATFORM=xcb
exec /opt/isaacsim/current/python.sh -B "$PWD/combined.py" --monitor "$@"
