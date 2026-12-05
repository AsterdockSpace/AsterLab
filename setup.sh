#!/bin/sh
# Create the Python environment and install the pinned dependencies. Needs Python 3.12 or newer and, this once, the network.
set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' 2>/dev/null; then
    echo "需要 Python 3.12 或更新版本；可用 PYTHON=/path/to/python3 ./setup.sh 指定解释器。" >&2
    exit 1
fi
"$PYTHON" -m venv .venv
./.venv/bin/python -m pip install -r requirements-lock.txt
echo "安装完成。运行 ./start.sh 启动。"
