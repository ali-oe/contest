# Pacman Contest Agent (UPF AI 24304, 2026-27)

Capture-the-flag Pacman agent, built from the [aig-upf/pacman-agent](https://github.com/aig-upf/pacman-agent) template.
Assignment: [contest.pdf](contest.pdf). Final run: **4 December**, deadline **3 December 23:59**.

## Setup

```bash
PYTHON=/opt/anaconda3/envs/AI-Labas/bin/python scripts/setup.sh   # or any Python 3.8
```

This pulls the `pacman-contest` submodule, creates `venv/` and installs the framework.

## Run a match

```bash
scripts/play.sh            # my_team.py (red) vs baseline_team (blue), with graphics
scripts/play.sh -q         # no graphics
scripts/play.sh -l RANDOM -n 5 -q
```

Manually: `cd pacman-contest/src/contest && python capture.py -r ../../../my_team.py -b baseline_team`
(`python capture.py --help` lists all options; `--record --record-log` writes to `www/`).

## Where the code goes

All agent code lives in [my_team.py](my_team.py) (`create_team(...)` returns the two agents).
Agents inherit from `CaptureAgent` and override `choose_action(self, game_state)`.

Limits on the cluster: 1 s per move (3 warnings = loss, >3 s = loss), 15 s for `register_initial_state`.
Team details go in [TEAM.md](TEAM.md).
