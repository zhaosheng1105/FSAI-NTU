#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=runs/jetson/venv/bin/python
if [[ ! -x "$python" ]]; then
    echo 'Run bash setup_jetson.sh first.' >&2
    exit 1
fi
exec "$python" -u scripts/zed2i_field_test.py "$@"
