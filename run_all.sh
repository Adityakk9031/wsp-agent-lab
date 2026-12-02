#!/usr/bin/env bash
# Full WSP pipeline: train -> READ -> FIX -> WRITE -> results.md
# LLM: set LLM_BASE_URL + LLM_MODEL (+ LLM_API_KEY) for API mode, otherwise MANUAL mode
# (prompts are printed; answers are pasted or read from answers/<tag>.md).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
[ -x .venv/bin/python ] && PY=.venv/bin/python
mkdir -p out
echo "== train (the only step with gradients) =="; $PY train.py
echo "== READ ==";  $PY read.py
echo "== FIX ==";   $PY fix.py
echo "== WRITE =="; $PY write.py
echo "== results =="; $PY results.py
