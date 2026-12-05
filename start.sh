#!/bin/sh
# Start WormLab. Arguments are passed on, e.g. ./start.sh --smoke-gui
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "请先运行 ./setup.sh。" >&2
    exit 1
fi
export PYTHONUTF8=1
exec ./.venv/bin/python -m wormlab "$@"
