#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 -m venv .venv
if [[ -x .venv/bin/python ]]; then
  project_python=.venv/bin/python
else
  project_python=.venv/Scripts/python.exe
fi
"$project_python" -m pip install -r requirements.txt
"$project_python" scripts/validate_foundation.py
echo 'Foundation ready. See README.md for OCR and speech prerequisites.'
