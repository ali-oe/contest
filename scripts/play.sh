#!/usr/bin/env bash
# Usage: scripts/play.sh [extra capture.py args]
# Spielt my_team.py (rot) gegen baseline_team (blau). Beispiele:
#   scripts/play.sh                      # mit Grafik
#   scripts/play.sh -q                   # ohne Grafik, schnell
#   scripts/play.sh -l RANDOM -n 5 -q    # 5 Spiele auf zufälligen Layouts
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/venv/bin/activate"
cd "$ROOT/pacman-contest/src/contest"
python capture.py -r "$ROOT/my_team.py" -b baseline_team "$@"
