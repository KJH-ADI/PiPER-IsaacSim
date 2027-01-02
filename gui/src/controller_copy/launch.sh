#!/bin/bash
set -eu
cd -- "$(dirname -- "$(readlink -f "$0")")"
unset PYTHONHOME PYTHONPATH
exec /opt/piper/venv/bin/python -Bs shared_ui.py "$@"
