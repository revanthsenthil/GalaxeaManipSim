# Real recordings in simulation

A simulated copy of the lab's YAM table, fitted from the 10 human stacking demos. Code: `galaxea_sim/lab/real2sim/`.

```bash
python -m galaxea_sim.lab robots --build yam_real                                  # once
python -m galaxea_sim.lab.real2sim.replay  <folder> --what demos --film            # recorded commands, physics on
python -m galaxea_sim.lab.real2sim.replay  <folder> --what rollouts --jitter 10    # policy trials, blocks also moved by up to 5 mm
python -m galaxea_sim.lab.real2sim.policy  <folder> --starts new --view photo      # a policy server drives the arm (/act, 30 steps a plan)
```

`<folder>` holds `yam.npz`, `rollouts.npz` (states, commands), `yam_calib.json` (cameras, blocks), `drives.json` (joint response) and
`plate.npy` (photo of the empty table). They come from real recordings and are not in git. On TARS: `outputs/dev/r2s`, with the scripts that made them.

## What was measured (2026-12-28)

- **Replay:** 16 of 18 recordings end as they did on the robot: 9 of 10 demos, 7 of 8 policy trials. The two that do not are demo 0
  (closes about 1 cm off) and soft prompt 32, layout P3, try 2 (its joints follow worst, 0.04 rad).
- **Policy trained on real pictures only** (MolmoAct2, soft prompt 16): 58 trials, picked up 36, stacked 7. On 20 layouts not in the
  demos: 11 and 4. The real robot stacked in 3 of 8, over three trained versions, so the two are not comparable yet.
- **Pictures or policy?** Plans on simulated pictures end 0.9 cm further away (95% interval 0.5 to 1.4) than two plans on the same real
  pictures do from each other (3.7 cm). Most of it is just before the grasp.
- **Fit:** room camera 0.8 px, gripper camera 4 px (3 and 13 px on demos left out). Joints 0.004-0.017 rad on demos left out.

## Not done

- Friction, grip force and block weight are guesses, not tuned to the replays.
- R1 Lite: arm positions only, no physics. Its real fingers are longer than the model's.
- No evidence yet that scores here rank policies as the real robot does. That needs several policies with many trials each on both sides.
