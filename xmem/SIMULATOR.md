# The X-Mem simulator

The code is in `galaxea_sim/lab`. It is a second environment next to `KittingEnv`. It uses the same planner and G0.5 link, on SAPIEN 3.0.3,
and adds seven robots to the R1 Lite and R1 Pro.

![The same kitting layout, before on top and after below](lab_before_after.webp)

`KittingEnv` and `collect_kitting.py` are unchanged. New here? Read [START_HERE.md](START_HERE.md).

## Set up

Follow step 1 of [README.md](README.md), with this branch (`xmem/sim-v2`) in the clone command. `setup.sh` installs what
the simulator needs too. To run the tests, also `uv pip install pytest`. If you already have a `.venv` from the older branch,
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
python -m galaxea_sim.lab robots                                               # list the robots
python -m pytest tests/test_lab.py tests/test_robots.py
```

Each batch gets a folder in `runs/`: `summary.json`, `episodes.csv`, and per episode `episode.h5`, `result.json` and
`video.mp4`. A crashed episode counts as a failure. `episode.h5` holds everything needed to play it back exactly.

**Long tasks from small skills:** `rollout --task tower_and_back --robot yam`. The skills, the method, the math and the measured rates are
in [SKILLS.md](SKILLS.md). **Real recordings in here:** [REAL2SIM.md](REAL2SIM.md). **What a model holds in mind meanwhile:** [LATENTS.md](LATENTS.md).

## Scenes

A scene is a YAML file in `galaxea_sim/lab/scenes`. See `xmem_kit.yaml` for all the parts, including an order card that
is taken away during the episode, which is what makes the task need memory.

## Robots

![All nine robots](lab_robots.webp)

| `--robot` | Robot | Kind | Name in G0.5 | Its own scene |
|---|---|---|---|---|
| `r1lite`, `r1pro` | Galaxea R1 Lite, R1 Pro | wheeled humanoid | `galaxea_r1lite`, `galaxea_r1pro` | `xmem_kit` |
| `franka` | Franka FR3, Robotiq gripper | one arm | `Droid_Franka` | `stack`: a three-cube tower |
| `widowx` | WidowX 250S | one arm | `Bridge` | `tidy`: loose things into a bin |
| `yam` | I2RT YAM pair | two arms | `bimanual_yam` | `pass_over`: one hand passes a baton to the other |
| `ur5` | UR5e pair, Robotiq grippers | two arms | `robomindv2_UR5` | `two_hand_carry`: both hands carry a beam |
| `galbot` | Galbot G1 | wheeled humanoid | `robocoin_galbot_g1` | `table_to_low`: drives, turns and crouches to a low stool |
| `agibot` | AgiBot G1 | wheeled humanoid | `robocoin_agibot_g1` | `low_to_table`: bends to a low stool, brings the can back |
| `tienkung` | TienKung 2.0 Pro | legged humanoid | `robomindv2_Tienkung_gripper` | `side_to_side`: turns at the waist and bends its knees |

The last seven are built on your computer from their makers' own files. Do this once (it downloads the models):

```bash
uv pip install -e ".[robots]"
python -m galaxea_sim.lab robots --build           # or name some: --build franka yam
python -m galaxea_sim.lab rollout --scene pass_over
python -m galaxea_sim.lab rollout --scene cube_bowl --robot agibot
```

In the studio, pick a robot next to the scene list.

**Actions.** Every robot takes left arm joints, left gripper, right arm joints, right gripper. A single arm is the right
arm. Robots with a moving body also take the body joints at the end: `env.body_joints(x=.., yaw=.., height=.., lean=..)`
makes them. Leave them out and the body holds still.

**What is not exact.** Check these before using a robot for more than a demonstration:

- Start poses are the average joint angles in G0.5's own data. Camera positions are estimates, except the R1 Lite's.
- `ur5`: G0.5's data does not say how the arms are mounted. Hanging from a beam is worked out from the average angles.
- `tienkung`: the maker's file ends at the wrist, so it has a Robotiq gripper on a short adapter. Its feet are held to the
  floor: it cannot step or fall. Three right-arm joints turn the other way in G0.5's data (`policy_sign`).
- Wheeled bases slide on rails. Wheels do not roll on the floor.
- Every gripper is driven as two parallel fingers with the simulator's 40 N limit. The linkage bars only follow along.
- An arm does not collide with its own body in the physics. The planner does avoid it.

**G0.5.** `franka` runs on the published `g05-droid` weights. With no extra training it put the red cube in
the basket in 2 of 10 layouts (`cube_bowl`, seeds 1-10, 24 s limit). It usually goes to the cube and misses the grasp.
Seeds 1-3 were also used to choose the camera settings, and one of the 2 successes is seed 3. The room camera is a guess:
two other placements and lenses got 0 of 9 on seeds 21-25 (a tenth run gave no result). The wrist view is sent
upside down because that brought the hand closer to the cube in 4 of 5 comparisons, which suggests the real camera is
mounted that way. The server handles one simulator at a time.

`yam` runs on the published `g05-base` weights. With no extra training it put the red cube in the basket in 2 of 10
layouts (`cube_bowl`, seeds 11-20, 40 s limit; 95% range 6-51%). Settings were chosen on seeds 1-4, which are not in that
score. It picked the cube up in 9 of the 10. Two failures left the cube standing on the basket's rim. On the wide scene, where the cube and the
basket can be anywhere in reach, it is 3 of 30 (`runs/g05_yam_wide`, seeds 1-30; 95% range 4-26%). The numbers depend on these choices:

- Settings: `g05-base` has the YAM scaling numbers but no published YAM settings. Joint order, cameras and scaling mode are
  copied from the R1 Lite's.
- Standing still: G0.5 often plans no motion from the start pose. The server draws up to 16 plans and takes the first that
  moves (`G05_PLANS`, 1 for the other robots). This is a workaround, not how G0.5 is meant to be run.
- Grip: in the YAM data the gripper command is the measured opening, so holding is commanded with almost no force, and the
  cube slipped out. While both fingers touch an object, the simulator closes 8 mm per finger further (`squeeze`).
- Speed: the data is 30 Hz and the simulator 15 Hz, so each step plays two of G0.5's actions.
- Start pose and cameras are matched by eye to public recordings of YAM pairs.

The other five can be connected to G0.5 too, but it does not do the task on any of them. All use `g05-base`: Galaxea lists
no tuned weights for them. Settings are inferred from the scaling numbers and copied from the Galaxea robots.

| Robot | Result | What it does |
|---|---|---|
| `ur5` | 0 of 10 (`cube_bowl`, seeds 11-20, 40 s; 95% range 0-28%) | reaches for the cube and closes in the wrong place |
| `galbot` | 0 of 2 at lifting a lone cube | comes within 6-9 cm (tried with open grippers at the start, which is not the setting now) |
| `tienkung` | 0 of 2 at lifting a lone cube | stays about 10 cm away |
| `widowx` | 0 of 2 at lifting a lone cube | stays about 18 cm away. It is given hand positions, not joint angles |
| `agibot` | 0 of 2 at lifting a lone cube | barely moves, with either of its two sets of scaling numbers |

Only the UR5 number is a score. The others are quick tries, and a wrong setting could still be part of the reason.

**YAM needs the flow head:** `discrete_action=false continuous_action=true predict_cot=false`, as `up.sh` sets. With the other head it writes the same
two action tokens over and over and takes 13 s or more per plan.

**Training G0.5.** `xmem/record_demos.py`, `demos_to_lerobot.py`, `yam_training.py` and `finetune.py`, in that order. A trial
on one A100 used 66 GB at batch 8 and 1.76 s a step. Repeating the same 4 batches took the loss from 3.4 to 0.005, which
shows that the pipeline works, not that the robot gets better.

```bash
bash xmem/up.sh --robot franka --server-only   # or yam, ur5, widowx, galbot, agibot, tienkung
python -m galaxea_sim.lab rollout --scene stack --policy g05
python -m galaxea_sim.lab rollout --scene cube_bowl --robot yam --policy g05 --episodes 10 --seed 11 --max-steps 600
```

**Licenses.** The built robots are not in this repository. Franka, WidowX, YAM, UR5e and Robotiq come from MuJoCo
Menagerie (Apache-2.0, BSD, MIT), Galbot is Apache-2.0, and AgiBot's meshes are CC BY-NC-SA 4.0 (**no commercial use**).
TienKung's repository states no license, so do not pass its files on.

## What changed in the physics

| | KittingEnv | X-Mem simulator |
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
