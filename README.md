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

## How the agent works

All agent code is in [my_team.py](my_team.py); the weights are in [weights.json](weights.json).
Both agents are `SmartAgent`s. Each turn an agent:

1. **Tracks hidden enemies.** It keeps a belief over enemy positions and updates it with the noisy sonar distances (Markov model, L7).
2. **Decides its role** (`TeamKnowledge.decide_roles`). Normally one agent attacks and one defends. Both defend when we lead clearly, both attack when we are behind in the endgame, and the agent closest to an invader defends.
3. **Chooses a move.**
   - When a dangerous enemy is close and visible, it runs **alpha-beta** with iterative deepening (L5, L3).
   - Otherwise it does a **one-step lookahead** with `Q(s,a) = w · φ(s,a)` (linear function approximation, L9).
   - Attacker features use **A\*** to find a safe path home past ghosts (L4).

Limits on the cluster: 1 s per move (3 warnings = loss, >3 s = loss), 15 s for `register_initial_state`.
The agent uses at most `MOVE_TIME_BUDGET = 0.6` s per move.
