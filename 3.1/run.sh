#!/bin/sh
set -eu
cd "$(dirname "$0")"
app=../3.0/app
core=../4.0/app
export PYTHONPATH="$app:$core${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
exec "${TRACKING_PYTHON:-$app/.venv/bin/python}" server.py "$@"
