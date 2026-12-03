# Pacman Contest Agent (UPF AI 24304, 2026-27)

Capture-the-flag Pacman agent, built from the [aig-upf/pacman-agent](https://github.com/aig-upf/pacman-agent) template.
Assignment: [contest.pdf](contest.pdf). Final run: **4 December**, deadline **3 December 23:59**.

## Setup

```bash
PYTHON=python3.8 scripts/setup.sh   # any Python 3.8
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
Both agents are `SmartAgent`s that share one `TeamKnowledge` object. Each turn an agent:

1. **Tracks hidden enemies.** It keeps a belief over enemy positions and updates it with the noisy
   sonar distances (Markov movement model, L7). Food that disappears from our side pins an invader down.
2. **Decides its role** (`TeamKnowledge.decide_roles`). Normally one agent attacks and one defends.
   Both attack during the opening and when we are behind near the end; the attacker comes back to
   defend against two invaders or an invader carrying a lot of food.
3. **Chooses a move.**
   - When a dangerous enemy is close and visible, it runs **alpha-beta** with iterative deepening (L5, L3).
   - Otherwise it does a **one-step lookahead** with `Q(s,a) = w · φ(s,a)` (linear function approximation, L9).

Main ideas:

- **Safe attack.** A state is only dangerous if there is no way home (or to a capsule) that reaches
  every cell before every ghost (`safe_path_length`, A\*, L4). A ghost behind us is harmless, so the
  attacker keeps eating with a ghost on its heels and gets past ghosts that guard the middle line.
- **Crossing the line.** The attacker picks an entry far from the ghosts and close to food, and
  switches to another one if it makes no progress.
- **Territory defence.** Instead of running after a careful invader, defenders minimise what it can
  still reach first: our food, our capsules and its way home (`denial_value`). They guard a capsule an
  invader heads for and cut invaders off on their way home.
- **Two attackers split the food** so they do not follow each other.

Limits on the cluster: 1 s per move (3 warnings = loss, >3 s = loss), 15 s for `register_initial_state`.
The agent uses at most `MOVE_TIME_BUDGET = 0.5` s per move and lowers this budget by itself if the
machine turns out to be slow.

The weights can also be learned online with approximate Q-learning:
`python capture.py -r ../../../my_team.py -b baseline_team --redOpts learn=true,weights_file=w.json -n 10 -q`.
