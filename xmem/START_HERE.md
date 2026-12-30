# Start here

What is on this branch (`xmem/sim-v2`), and how to see it running.

## Get it

```bash
git clone -b xmem/sim-v2 https://github.com/revanthsenthil/GalaxeaManipSim.git
bash GalaxeaManipSim/xmem/setup.sh && cd GalaxeaManipSim
source .venv/bin/activate
python -m galaxea_sim.lab robots --build                       # once: gets and builds the added robots (about 120 MB, not in git)
python -m galaxea_sim.lab studio --scene xmem_kit              # then open http://localhost:8000
```

This repository is a fork of [kalieching/GalaxeaManipSim](https://github.com/kalieching/GalaxeaManipSim):

| branch | what it holds |
|---|---|
| `main` | Kalie's `main` |
| `kalieching/cube-bowl` | an exact copy of Kalie's `xmem/cube-bowl` at `b76c005`; nothing is added here |
| `xmem/sim-v2` | the X-Mem simulator, built on top of that copy |

Everything added since: `git diff kalieching/cube-bowl xmem/sim-v2` (in a fresh clone, put `origin/` before both names).

`setup.sh` also downloads the G0.5 weights (12 GB). Accept their license first, see step 1 of [README.md](README.md).

From your own computer, first `ssh -L 8000:localhost:8000 tars`. Ray tracing needs an RTX card with about 1.5 GB free. Otherwise add `--quality fast`.

## Try these

```bash
python -m galaxea_sim.lab rollout --scene cube_bowl --episodes 5                 # scripted planner, videos in runs/
python -m galaxea_sim.lab rollout --task tower_and_back --robot yam              # a long task made of small skills
python -m galaxea_sim.lab.drills --robot franka --only open_drawer turn_knob     # single skills
```

## What is where

| | code | guide |
|---|---|---|
| Simulator: scenes, objects, demos, rollouts, nine robots | `galaxea_sim/lab/` | [SIMULATOR.md](SIMULATOR.md) |
| Skills, chains, and which method works best | `library.py`, `drills.py`, `compose.py`, `compose_fit.py` | [SKILLS.md](SKILLS.md) |
| Real YAM and R1 Lite recordings in simulation, policy test | `real2sim/` | [REAL2SIM.md](REAL2SIM.md) |
| What a memory holds, and ways to look at it | `latent/` | [LATENTS.md](LATENTS.md) |

`KittingEnv` and the older collection script are unchanged.

## Know before you use the numbers

- The planner is told exact object positions, so skill rates measure motion, not seeing.
- The physics is not calibrated to a real robot, apart from the YAM's joint response and cameras.
- G0.5 without any training on this simulator puts the cube in the bowl in 3 of 30 tries on the YAM.
- Memory scores from before 2026-12-28 used tasks whose layout gave away some answers. LATENTS.md says what changed.
- Not in git: the built robots, recordings, trained memories, and the files fitted from the real YAM demos.
