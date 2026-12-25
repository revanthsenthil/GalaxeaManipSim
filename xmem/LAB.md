# The lab: a better simulator for X-Mem tasks

`galaxea_sim/lab` is a second environment next to `KittingEnv`. It uses the same robots, planner and G0.5 link, on
SAPIEN 3.0.3.

![The same kitting layout, before on top and after below](lab_before_after.webp)

`KittingEnv` and `collect_kitting.py` are unchanged.

## Set up

Follow step 1 of [README.md](README.md), with this branch (`xmem/sim-v2`) in the clone command. `setup.sh` installs what
the lab needs too. To run the tests, also `uv pip install pytest`. If you already have a `.venv` from the older branch,
run `setup.sh` again: SAPIEN goes from 3.0.0b1 to 3.0.3.

Ray tracing needs an NVIDIA RTX GPU.
Without one, use `--quality fast`.

## Open it in a browser

```bash
python -m galaxea_sim.lab studio --scene xmem_kit
```

Then open http://localhost:8000. From another computer, first run `ssh -L 8000:localhost:8000 tars`. The studio only
accepts connections from the machine it runs on.

- **Add an object:** pick it in the list, then click the table. Move and Remove are next to each object.
- **Your own object:** import a .glb, .obj, .stl or .ply file with its mass and height. Cups and bowls stay hollow.
- **Instruction:** type it and press Run. Several steps work: "put the red cube in slot A, then stack the blue cube on
  the green cube". An instruction it cannot match to the scene is refused with the reason.
- **Demos:** Play shows the recording. Re-run sends the recorded commands through the current physics.
- **Rollouts:** runs a batch, shuffling positions with one seed per episode. Results and videos appear below.

## From the command line

```bash
python -m galaxea_sim.lab rollout --scene cube_bowl --episodes 20              # scripted planner
python -m galaxea_sim.lab rollout --scene cube_bowl --episodes 20 --policy g05 # needs: bash xmem/up.sh --robot r1lite --server-only
python -m galaxea_sim.lab rollout --scene kitting:0:0 --robot r1pro            # any of the kitting layouts
python -m galaxea_sim.lab replay path/to/demo_*.h5                             # videos of old demos
python -m galaxea_sim.lab replay --check path/to/demo_*.h5                     # do they still end the same way?
python -m galaxea_sim.lab import-mesh mug.glb --height 0.1 --mass 0.3
python -m galaxea_sim.lab objects
python -m galaxea_sim.lab bench                                                # physics checks. --old for KittingEnv
python -m pytest tests/test_lab.py
```

Each batch gets a folder in `runs/`: `summary.json`, `episodes.csv`, and per episode `episode.h5`, `result.json` and
`video.mp4`. A crashed episode counts as a failure. `episode.h5` holds everything needed to play it back exactly.

## Scenes

A scene is a YAML file in `galaxea_sim/lab/scenes`. See `xmem_kit.yaml` for all the parts, including an order card that
is taken away during the episode, which is what makes the task need memory.

## What changed in the physics

| | KittingEnv | Lab |
|---|---|---|
| Control rate (meant to be 15 Hz) | 16.7 Hz | 15 Hz |
| Physics rate | 100 Hz | 480 Hz |
| Holding a 500 g cube for 6 s | dropped | slips 0.2 mm |
| Holding a 350 g cube gripped 12 mm off center | slips 7.9 mm | slips 0.2 mm |
| Fingers off center after closing on that kind of cube | 6 mm | 0.3 mm |
| Arm error following a moving target | 0.88 deg | 0.05 deg |

From `python -m galaxea_sim.lab bench`. The 500 g cube is also held at the old 14 N grip force. Stacking, falling and
sliding friction already matched the known answers and still do.

## Known limits

- **Not calibrated to the real robots.** The 40 N grip force, finger friction and most object masses are estimates.
  Measure them and set them in `physics.py` and `catalog.py` before trusting success rates as a prediction.
- Repeating a whole batch gives the same numbers. Repeating one episode in a simulator that has already run others gives
  the same start and planner choices, but contacts can differ slightly, and now and then the outcome.
- The scripted planner uses the true object positions. It checks that a task is possible, it is not a baseline.
- Only rigid objects.
- R1 Lite's cameras use its calibrated intrinsics. R1 Pro's use the values already in this repo.
