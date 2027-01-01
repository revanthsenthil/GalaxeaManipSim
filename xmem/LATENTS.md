# Latent explorer: what a model holds in mind while a robot works

One page for any robot, task and skill: the video next to the path of the model's hidden vector, with the skills and what can be
read out of the vector at each moment. Code: `galaxea_sim/lab/latent/`.

```bash
# 1. Record (simulator environment). Either finished runs of any task made of skills ...
python -m galaxea_sim.lab rollout --task swap_and_back --robot ur5 --episodes 5 --out runs/mine
python -m galaxea_sim.lab.latent.record --runs runs/mine --out runs/latent-mine
#    ... or random memory tasks, for training and testing
python -m galaxea_sim.lab.latent.record --robot yam --seeds 0 50 --out runs/latent/yam

# 2. Hidden vectors (an environment with torch and torchvision, such as GalaxeaVLA's)
python galaxea_sim/lab/latent/encode.py resnet18 runs/latent
cd galaxea_sim/lab/latent && python memory.py <this repo>/runs/latent --save                   # trains the memory layers
python memory.py <this repo>/runs/latent-mine --apply <this repo>/runs/latent                         # runs them on your own episodes

# 3. The page
python view.py <this repo>/runs/latent --show <this repo>/runs/latent-mine --out <this repo>/runs/latent-page
cd <this repo>/runs/latent-page && python -m http.server 8080 --bind 127.0.0.1                  # open http://localhost:8080
```

**Any model can be added.** Write one array per episode, `latent_<name>.npy`, a row per sample, next to its `facts.json`. The page
finds it. `xmem/g05_latents.py` does this for G0.5.

## Correction, 2026-12-28: the recordings held a clue

The task and the small random shifts of the objects (up to 1 cm) were drawn from the same random stream. The shifts therefore told part of
the answers. From all nine shifts, a small nonlinear model on unseen seeds gets: red taps **99.5%** (usual answer 26%), where it started **50%**
(25%), blue taps 25% (26%), which cube was moved 50% (50%). The mat's shift to the side gives the red taps, its shift in depth the start.
`tasks.py` now draws from its own stream. `remember(seed, robot, old=True)` gives the tasks as they were recorded.

**The red-tap scores published before this date, and averages with them, were too high** (all memories except latent actions). `scramble.py` gives every recorded episode new,
unrelated shifts, and moves along what depends on them (hands at an object, a cube on the mat). Adding a second shift, or moving the mat alone,
would have left the clue in. Afterwards a GRU trained to find the old shifts finds nothing beyond what the answers tell (R2 at most 0.01, before
up to 0.70), and red taps are read 30% right from the first picture (before 70%, usual answer 34%). All twelve memories were trained again, three runs each.

Robots left out of training, mean of eight, before -> after:

| memory | where it started | object in play | taps, blue | taps, red |
|---|---|---|---|---|
| GRU | 83 -> 84% | 95 -> 95% | 70 -> 71% | **73 -> 59%** |
| attention | 81 -> 83% | 95 -> 95% | 68 -> 67% | **78 -> 66%** |
| fast weights | 79 -> 78% | 92 -> 94% | 64 -> 64% | **76 -> 56%** |
| no memory | 41 -> 42% | 89 -> 90% | 15 -> 13% | **55 -> 24%** |
| usual answer | 17% | 52% | 14% | 35% |

Robots seen in training:

| memory | where it started | object in play | taps, blue | taps, red |
|---|---|---|---|---|
| GRU | 95 -> 96% | 100 -> 100% | 79 -> 81% | **88 -> 80%** |
| attention | 93 -> 90% | 99 -> 99% | 76 -> 75% | **85 -> 78%** |
| fast weights | 91 -> 92% | 99 -> 99% | 70 -> 71% | **83 -> 65%** |
| no memory | 47 -> 47% | 94 -> 94% | 16 -> 13% | **56 -> 24%** |
| usual answer | 18% | 53% | 15% | 34% |

- **What stands:** the memories keep the starting place, and the no-memory network does not. The clue was not what carried the start.
- **What was wrong:** the red counts, and that "aligned robots" is a poor choice: 49 -> 68% for the start. The clue had held it back. It is still behind the
  GRU. (It improves as much when the new shifts are the same on every robot: 79% on known robots, against 59% before and 80% with separate shifts.)
- **Worse than thought:** keyframes, 72 -> 66% for the start.
- **Not measured again:** everything that reads pictures. A linear reader finds the mat's sideways shift in DINOv2+SigLIP (R2 0.82) and SmolVLA (0.59) features, and
  from the first pictures a reader on DINOv2+SigLIP names the red taps 53% right (usual 34%). For SmolVLA it was 41% and 51% in two versions of the check. So their red-tap scores may be too high. ResNet-18 (0.13) and
  π0.5 (0.10) show little of it. For OpenVLA and Qwen3-VL there are too few episodes to say.
- **Long tasks** had a second clue: their extra skills came from that stream too. No memory was trained on them, so none could learn to use it.

`python galaxea_sim/lab/latent/clue.py` repeats these checks.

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

These first two tables are from the old recordings with the robots' own cameras and were not measured again. ResNet-18 features show the
clue hardly at all (red taps from the first pictures: 29%, usual 34%), so it probably changed little here.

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

`scramble.py` prepares recordings made before 2026-12-28, `variants.py` trains, `methods.py` and `compare.py` build the page. All robots now share one fixed camera. The input is `objects+touch`: cube and mat
positions from OWLv2 boxes, and the nearest fingertips relative to each of them. Share right on a robot left out of training, three runs each,
averaged over eight robots (R1 Pro is trained on and tested, but not averaged: its cubes stand elsewhere):

| memory | where it started | taps | current skill |
|---|---|---|---|
| adversarial (hide the robot) | 84% | 66% | 70% |
| **GRU** | 84% | 65% | 70% |
| hiding (hide an input) | 83% | 64% | 70% |
| attention | 83% | 67% | 56% |
| fast weights | 78% | 60% | 55% |
| stems (own input layer per robot) | 72% | 60% | 66% |
| aligned | 68% | 43% | 68% |
| keyframes | 66% | 45% | 52% |
| prototypes / world / actions (never see the answers) | 43 / 38 / 28% | 21 / 18 / 23% | 54 / 68 / 64% |
| no memory | 42% | 18% | 49% |
| always the usual answer | 17% | 24% | 11% |

Measured on `runs/latent-fresh`, without the clue. "taps" is the mean of red and blue.

- **Go for `objects+touch` with the GRU.** A fairer comparison (next section) replaces this ranking. The input decides whether anything carries over: the same GRU, one run each, gets 86% with
  true positions, 72% with object positions only, 55% with raw hand positions, and on the old recordings 42% with DINOv2+SigLIP and 40% with ResNet-18.
- **It fails on two robots.** Galbot 63% and TienKung 54% (GRU), and true positions help little (69% and 47%, one run). Without `touch` they get 79% and 64% (one run).
  Their idle hands hover near the cubes, which is the likely reason, not a proven one. The input was not changed after seeing this.
- **Six episodes of the new robot do not help** (83% instead of 84% for the GRU, readers refitted only).
- **Longer tasks** with other skills mixed in, never trained on, on six known robots: 78% for the GRU, 96% on tasks of the trained kind.
- **π0.5, Qwen3-VL and SmolVLA cannot be ranked yet.** They were run on 50 tasks only, and with 50 tasks `objects+touch` does not learn to
  remember either (45%, old recordings). A reader does tell the robot from their features 100% of the time.
- The input was designed while looking at Franka, UR5, WidowX and YAM. R1 Lite, AgiBot, Galbot and TienKung had no part in that.

## Thirteen memories under a fairer test (2027-01-01)

The table above uses one split, one learning rate, and also counts moments when the cube is back in place and its start can be seen. The new test
has five splits (every task is tested once), six learning rates picked by validation loss, the same number of weights for every design, three
random starts, and counts only moments while the cube lies on the mat. Same recordings, same input. Robots left out of training, mean of eight (longer tasks: five, without Galbot, TienKung and AgiBot):

| memory | where it started | taps | start, after a 60 s wait | after 180 s | longer tasks |
|---|---|---|---|---|---|
| **GRU** | 92.8% | 91.0% | 88.2% | 74.2% | 94.4% |
| LSTM | 91.3% | 89.7% | 69.9% | 42.9% | 89.9% |
| GRU + 8 keyframes | 91.2% | 91.9% | 81.9% | 60.1% | 88.2% |
| Mamba-style | 91.0% | 87.4% | 82.5% | 65.7% | 88.3% |
| Transformer | 85.0% | 84.0% | 67.4% | 30.3% | 90.0% |
| fast weights | 82.9% | 71.6% | 57.9% | 45.7% | 79.6% |
| attention | 82.3% | 67.5% | 71.8% | 38.3% | 80.1% |
| last 16 s | 79.7% | 25.5% | 24.8% | 24.8% | 61.3% |
| LRU | 75.8% | 85.6% | 24.1% | 23.4% | 63.8% |
| 8 keyframes | 74.9% | 44.2% | 74.7% | 74.8% | 69.4% |
| no gates | 57.2% | 60.7% | 55.4% | 55.4% | 51.4% |
| last 2.7 s | 25.8% | 23.9% | 25.8% | 25.8% | 26.3% |
| no memory | 27.3% | 25.5% | 27.3% | 27.3% | 26.5% |

- The GRU is among the best. GRU + keyframes and Mamba are as good within 5 points without a wait. After 60 s the GRU is clearly ahead of all.
- Three of the six learning rates were added after the first results. With the planned three: Mamba 91.3%, LSTM 90.5%, GRU + keyframes 89.7%, GRU 89.4% (one start).
  After a 60 s wait, Mamba then leads with 84.8% against 67.3% for the GRU, so the GRU's lead after waits depends on the added rates.
- The scored moments end about 12 s after the cube is picked up, so without a wait this is a short test.
- Waits replay five recorded samples back and forth, and no memory was trained with them here. More studies are running.
- The code for this test is not in this repository yet.

## Limits

- The memory layers are X-Mem's attention and fast weights from the November history study, trained again here: the saved ones read three
  frames of one R1 Lite task. They are trained to answer the same questions the readers ask. This shows whether a layer *can* keep a
  fact over an episode, not that a robot policy would learn to keep it by itself.
- Nothing here acts: no robot is driven by these memories yet.
- G0.5 is served without history (its six history pictures are copies of the current one).
