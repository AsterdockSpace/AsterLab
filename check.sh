#!/bin/sh
# Run the offline acceptance and write outputs/acceptance_report.html
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "请先运行 ./setup.sh。" >&2
    exit 1
fi
export PYTHONUTF8=1
if ./.venv/bin/python -m wormlab --acceptance; then
    echo "离线验收通过。报告见 outputs/acceptance_report.html"
else
    echo "验收未通过。见 outputs 和上面的信息。" >&2
    exit 1
fi
