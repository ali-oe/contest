#!/usr/bin/env bash
# Einmaliges Setup nach dem Klonen (braucht Python 3.8, wie auf dem SNOW-Cluster).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3.8}"
cd "$ROOT"
git submodule update --init --remote
"$PY" -m venv venv
source venv/bin/activate
pip install --upgrade pip
(cd pacman-contest && pip install -e . && pip install -r requirements.txt)
pip install -r requirements.txt
