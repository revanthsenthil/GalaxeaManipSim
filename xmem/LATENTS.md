# Latent explorer: what a model holds in mind while a robot works

One page for any robot, task and skill: the video next to the path of the model's hidden vector, with the skills and what can be
read out of the vector at each moment. Code: `galaxea_sim/lab/latent/`.

```bash
# 1. Record (lab environment). Either finished runs of any task made of skills ...
python -m galaxea_sim.lab rollout --task swap_and_back --robot ur5 --episodes 5 --out runs/mine
python -m galaxea_sim.lab.latent.record --runs runs/mine --out runs/latent-mine
#    ... or random memory tasks, for training and testing
python -m galaxea_sim.lab.latent.record --robot yam --seeds 0 50 --out runs/latent/yam

# 2. Hidden vectors (an environment with torch and torchvision, such as GalaxeaVLA's)
python galaxea_sim/lab/latent/encode.py resnet18 runs/latent
cd galaxea_sim/lab/latent && python memory.py <lab>/runs/latent --save                   # trains the memory layers
python memory.py <lab>/runs/latent-mine --apply <lab>/runs/latent                         # runs them on your own episodes

# 3. The page
python view.py <lab>/runs/latent --show <lab>/runs/latent-mine --out <lab>/runs/latent-page
cd <lab>/runs/latent-page && python -m http.server 8080 --bind 127.0.0.1                  # open http://localhost:8080
```

**Any model can be added.** Write one array per episode, `latent_<name>.npy`, a row per sample, next to its `facts.json`. The page
finds it. `xmem/g05_latents.py` does this for G0.5.

## The memory task

Two cubes stand on two of four places. The robot taps each 0 to 3 times, puts one on a mat, then brings it back. While the cube is
away, neither the number of taps nor its place can be seen, so a model that knows them has them in memory. The same seed is the
same task on every robot. Seeds that end in 4 or 9 are for testing only, those in 3 or 8 for choosing when to stop training.

## What the page shows

- **Map:** every dot is one moment. "What varies most" are the two main directions (PCA). "The colored question" are the two
  directions that best tell its answers apart. Both are fitted on training episodes, and the page shows other ones.
- **Readers:** one linear layer from the vector to each answer. If a linear reader finds it, the vector holds it in a simple form.
  If it does not, it may still be there in a more tangled form.
- **Do not judge by the map alone.** Two directions out of 64 or 2048 leave out most of the vector. The table is the evidence.

## Measured

600 episodes on five robots (Franka, WidowX, YAM, UR5, R1 Lite): 360 to train, 120 to choose when to stop, 120 to test. Share of
moments, from the first grasp on, at which a linear reader is right on tasks never trained on. Three training runs each for the memories.

| hidden vector | taps, red | taps, blue | object in play | where it started |
|---|---|---|---|---|
| always the most common answer | 28% | 20% | 56% | 28% |
| camera picture only (ResNet-18) | 32% | 25% | 86% | 55% |
| trained, without memory | 25-26% | 23-26% | 82-84% | 48-51% |
| fast weights | 35-36% | 42-43% | 74-76% | 86-92% |
| attention | 39-40% | 40-42% | 83-86% | 83-86% |
| GRU | 36-41% | 50-59% | 83-88% | **95-98%** |

- **All three memories keep the place.** The picture gets half of it, because the cube is at its place at the start and end of that stretch.
- **None counts well.** Counts are above chance for the blue cube, hardly for the red one.
- **More varied tasks came with the gain.** With 30 different training tasks no memory beat the picture clearly. With 240 it did, but dropout and a second training goal (naming the current skill) were added in the same step, so their shares are not separated.

**A robot left out of training.** Same training on four robots, tested on the fifth, one run each, "where it started":

| left out | test episodes | most common answer | picture | GRU | attention | fast weights |
|---|---|---|---|---|---|---|
| franka | 30 | 20% | 16% | 30% | 53% | 40% |
| widowx | 30 | 23% | 23% | 18% | 16% | 16% |
| yam | 20 | 30% | 31% | 30% | 40% | 30% |
| ur5 | 20 | 20% | 22% | 9% | 18% | 20% |
| r1lite | 20 | 15% | 8% | 25% | 0% | 0% |

The memory does not carry over: it is about at chance, apart from some signal on the Franka. Each robot also has its own camera view, so this
does not say whether the picture or the memory is what fails. Giving all robots the same camera would.

**G0.5** (YAM only, 58 episodes, 11 of them for testing, so wide intervals): from its middle layer "object in play" is right 93% of the time and "where it started"
50% (31 to 69). The picture alone gets 89% and 37% (21 to 53) on the same episodes, the GRU 79% (54 to 100). So G0.5 sees the current scene well and shows no
clear sign of holding the past, as expected without history.

## Twelve ways to build the memory, nine robots (2026-12-28)

`variants.py` trains them, `compare.py` builds the page. All robots now share one fixed camera. The input is `objects+touch`: cube and mat
positions from OWLv2 boxes, and the nearest fingertips relative to each of them. Share right on a robot left out of training, three runs each,
averaged over eight robots (R1 Pro is trained on and tested, but not averaged: its cubes stand elsewhere):

| memory | where it started | taps | current skill |
|---|---|---|---|
| adversarial (hide the robot) | 83% | 72% | 70% |
| **GRU** | 83% | 72% | 70% |
| hiding (hide an input) | 82% | 69% | 69% |
| attention | 81% | 73% | 58% |
| fast weights | 79% | 70% | 56% |
| keyframes | 72% | 56% | 52% |
| stems (own input layer per robot) | 68% | 69% | 67% |
| aligned | 49% | 44% | 68% |
| prototypes / world / actions (never see the answers) | 42 / 37 / 28% | 36 / 33 / 23% | 54 / 68 / 64% |
| no memory | 41% | 35% | 49% |
| always the usual answer | 17% | 24% | 11% |

- **Go for `objects+touch` with the GRU.** The first four are too close to rank. The input matters more: the same GRU, one run each, gets 84% with
  true positions, 77% with object positions only, 58% with raw hand positions, 42% with DINOv2+SigLIP and 40% with ResNet-18.
- **It fails on two robots.** Galbot 57% and TienKung 51% (GRU), and true positions do not help. Without `touch` they get 75% and 69% (one run).
  Their idle hands hover near the cubes, which is the likely reason, not a proven one. The input was not changed after seeing this.
- **Six episodes of the new robot do not help** (81% instead of 83% for the GRU, readers refitted only).
- **Longer tasks** with other skills mixed in, never trained on, on six known robots: 79% for the GRU, 95% on tasks of the trained kind.
- **π0.5, Qwen3-VL and SmolVLA cannot be ranked yet.** They were run on 50 tasks only, and with 50 tasks `objects+touch` does not learn to
  remember either (45%). A reader does tell the robot from their features 100% of the time.
- The input was designed while looking at Franka, UR5, WidowX and YAM. R1 Lite, AgiBot, Galbot and TienKung had no part in that.

## Limits

- The memory layers are X-Mem's attention and fast weights from the November history study, trained again here: the saved ones read three
  frames of one R1 Lite task. They are trained to answer the same questions the readers ask. This shows whether a layer *can* keep a
  fact over an episode, not that a robot policy would learn to keep it by itself.
- Nothing here acts: no robot is driven by these memories yet.
- G0.5 is served without history (its six history pictures are copies of the current one).
