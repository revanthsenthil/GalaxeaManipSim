# Skills: small motions that chain into long tasks

One library for all nine robots (`galaxea_sim/lab/library.py`). Tasks are short files in `galaxea_sim/lab/tasks/`.

```bash
python -m galaxea_sim.lab skills                                             # every skill, what it needs, and the tasks
python -m galaxea_sim.lab rollout --task tower_and_back --robot yam          # run one, with videos
python -m galaxea_sim.lab rollout --task count_and_sort --robot yam --drive pick   # G0.5 does the picks (start its server first)
python -m galaxea_sim.lab skills --measure runs/measure                      # success rates from finished runs
python -m galaxea_sim.lab.drills --robot yam --episodes 5 --out runs/drills  # every skill on its own, on layouts not used while building
```

A task is a list of skills and what they take. Names are the scene's own, and `[x, y]` is a spot on the table in metres:

```yaml
steps:
- repeat: {times: 3, steps: [tap: red cube]}
- push: [green cube, [0.43, -0.05]]
- put: [red cube, red mat]
- put_back: red cube
```

## The method

**1. An atomic skill** is one motion with a contract:

| part | meaning | example: `grasp(cube)` |
|---|---|---|
| needs | facts that must hold before | `aimed cube` |
| motion | what the hand does, planned from the current state | straight in, then close |
| gives | facts that change | `+held cube`, `-aimed cube` |
| ok | the same result, checked in the physics | both fingers touch the cube |

There are 32. Carrying: home, go_to, reach, grasp, lift, turn, hand_over, move_over, lower, set_down, release, retreat, drop. Along
the table: push, drag, wipe, sweep. With things that move or fit: pull (drawer), twist (knob), insert (peg, searches in a spiral when it catches),
stir, tip_over. Touching and signs: tap, press, point_at, circle, wave, show. With something in hand: shake, tilt. And
turn_body, wait. Checks of a movement, such as "shaken three times", look at the recorded path of the hand or the object.
`go_to` is only for robots with a moving body, `hand_over` for two arms whose fingers point along the hand (not the R1 robots).

**2. A rule** makes bigger skills out of smaller ones: pick, place, put, put_back, put_aside, swap, cycle, stack,
unstack, line_up, gather, reorient, nudge, drag_to, drop_in, pour_over, wipe_with, shake_it, show_it, look_around, repeat, open_drawer, close_drawer,
put_in_drawer, turn_knob, insert_in, stir_in, sweep_to. A rule is a function of the
*current state*, not a fixed list. `put` goes on from an object that is already held, changes hands when the object belongs on the
other side, and brings it to the middle for the other hand when one hand can't do the whole way.

**3. A plan is checked before anything moves.** The facts are followed through the whole plan. A step whose needs are not met is
an error that names the step, such as `step 2 (tap) needs: free hand. At that point: held red cube`.

**4. A failed try is repeated from where things are now.** `put`, `pick`, `tap` and `push` are *units*: when any skill inside one
fails its check, the unit's rule is worked out again on the new state, up to 4 times.

**5. Any skill can be handed to a policy.** `PlanEpisode(..., drivers={"pick": policy})` gives that policy the skill's sentence
("pick up the red cube") and its turn, until the check holds or the time is up. The planner does the rest.

## The math

**Contract.** Let $s$ be the state. Skill $i$ has a start set $I_i$ (its needs), a motion $\pi_i$, and a goal set $G_i$ (its check):

$$p_i = \Pr\big(s' \in G_i \mid s \in I_i,\ \pi_i\big)$$

**Chaining.** Skill $i$ may be followed by $j$ only if finishing one allows the other to start: $G_i \subseteq I_j$. In symbols, with
the facts $F$ known so far, each step needs $\text{needs}_j \subseteq F$ and then $F \leftarrow (F \setminus \text{del}_j) \cup \text{add}_j$.
This is checked for the whole plan. Facts leave out geometry (can this arm reach that spot?), so a legal plan can still fail.

**A chain without second tries.** By the chain rule of probability

$$P(\text{all work}) = \prod_{i=1}^{n} \Pr(i \text{ works} \mid 1..i{-}1 \text{ worked}) = \prod_{i=1}^{n} p_i$$

exactly, if $p_i$ is measured *in place* (after the skills before it). If $p_i$ was measured alone, from clean starts, the product
is only a guess: where one skill ends may be a bad place for the next to start.

**Why long tasks need second tries.** With 1% failure per skill, 60 skills all work only $0.99^{60} = 55\%$ of the time.

**Units with $K$ tries.** One try of a unit works with $q=\prod p_i$ over its skills. If tries were independent:

$$Q = 1-(1-q)^K,\qquad \mathbb{E}[\text{tries}] = \sum_{k=0}^{K-1}(1-q)^k = \frac{1-(1-q)^K}{q},\qquad P_\text{task} = \prod_{u=1}^{m} Q_u$$

**Tries are not independent.** A cube out of reach stays out of reach. Say a share $\beta$ of the units is impossible from the state they
start in, and the rest work with $r$ per try:

$$q = (1-\beta)\,r,\qquad Q = (1-\beta)\big(1-(1-r)^K\big)\ \xrightarrow{K\to\infty}\ 1-\beta$$

So more tries stop helping at $1-\beta$. Past that, only a better rule (another hand, another spot, another way round) helps.
$\beta$ and $r$ can be solved from the two rates that are measured, $q$ and $Q$.

## Measured

Every task on every robot it suits, 5 layouts each (seeds 11 to 15, never used while building the library), through the command above.
**146 of 165 long tasks worked (88%, 95% interval 83% to 92%).** A task is 5.5 units on average.

| robot | tower and back | swap and back | count and sort | pass and return | two way haul |
|---|---|---|---|---|---|
| franka | 5/5 | 5/5 | 5/5 | - | - |
| widowx | 5/5 | 4/5 | 4/5 | - | - |
| yam | 5/5 | 5/5 | 5/5 | 5/5 | - |
| ur5 | 5/5 | 5/5 | 5/5 | 5/5 | - |
| r1lite | 5/5 | 4/5 | 5/5 | - | - |
| r1pro | 5/5 | - | 4/5 | - | - |
| galbot | 5/5 | 5/5 | 5/5 | 0/5 | 5/5 |
| agibot | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| tienkung | 5/5 | 5/5 | 5/5 | 0/5 | - |

A dash means the task needs something that robot lacks, such as a second hand.

**Each skill**, over all robots, every try counted:

| skill | worked | rate | 95% interval |
|---|---|---|---|
| hand_over | 26 of 49 | 53.1% | 39.4% to 66.3% |
| push | 43 of 51 | 84.3% | 72.0% to 91.8% |
| reach | 642 of 689 | 93.2% | 91.0% to 94.8% |
| tap | 217 of 227 | 95.6% | 92.1% to 97.6% |
| move_over | 590 of 616 | 95.8% | 93.9% to 97.1% |
| grasp | 623 of 642 | 97.0% | 95.4% to 98.1% |
| go_to | 568 of 583 | 97.4% | 95.8% to 98.4% |
| release | 606 of 613 | 98.9% | 97.7% to 99.5% |
| home | 774 of 779 | 99.4% | 98.5% to 99.7% |
| lift | 620 of 623 | 99.5% | 98.6% to 99.8% |
| lower | 590 of 590 | 100.0% | 99.4% to 100.0% |
| retreat | 607 of 607 | 100.0% | 99.4% to 100.0% |
| set_down | 23 of 23 | 100.0% | 85.7% to 100.0% |

**What second tries bring.** One try of a unit works in 89.8% of cases, up to 4 tries in 97.8%.

| for a task of 5.5 units | success |
|---|---|
| no second tries, $q^m$ | 56% |
| 4 tries, if they were independent | 100% |
| 4 tries, from the measured unit rate, $Q^m$ | 88% |
| **measured on whole tasks** | **88%** |

Solving for the two unknowns: 2.2% of the units can't be done from where they start, and on the rest one try works in 91.9%.

**Can the math predict a task it has not seen?** Each task's success is predicted from the unit rates of the *same robot's other tasks* only.

| task | predicted | measured |
|---|---|---|
| tower and back | 87% | 100% (45 of 45) |
| swap and back | 80% | 95% (38 of 40) |
| count and sort | 90% | 93% (42 of 45) |
| pass and return | 100% | 44% (11 of 25) |
| two way haul | 88% | 100% (10 of 10) |

**What this says.**

- Second tries are what makes long tasks work: without them about half would succeed.
- They do not work as if independent. The failures left over are situations that no try gets out of, so more tries won't help.
- The rate of whole tasks agrees with $Q^m$, but both come from the same episodes, so that only shows that units fail
  independently *of each other*. The prediction from other tasks is the real test.
- It is a little too low for tasks made of known parts, and **far too high for the baton task**. All other tasks lack `hand_over`, so
  their `put` is not the same `put`. Rates carry over only between tasks that use the same small skills. The table by skill shows it:
  `hand_over` is the weak one, and it fails on the three robots with a moving body (1 of 15) while the fixed YAM and UR5 pairs
  pass (10 of 10).

## Which way works best (ablation)

Five ways to run the same chains: 8 random tasks of 2 to 6 skills that no method had seen, nine robots, same layouts, same number of tries,
once undisturbed and once with a cube moved by 5 cm on the way (it could be moved in 66 of 72). Code: `chains.py`, `compose.py`.

| way (`--arm`) | what it does | prior work | undisturbed, of 72 | cube moved, of 72 |
|---|---|---|---|---|
| open | nothing is tried again | options, Sutton 1999 | 25 | 20 |
| blind | the same list of motions again, aimed at where things are now | fallback, 1709.00084 | 43 | 41 |
| reactive | the unit is worked out anew | reactive behaviour trees, 1709.00084 | 44 | 43 |
| **lookahead** (default) | and the grasp must also reach the next place | TAMP, 2010.01083 | **63** | **57** |
| joint | and the best of 6 workable grasps by estimated odds | STAP, 2210.12250 | 58 | 61 |

**Use lookahead.** Second tries add 25 to 29 points and looking ahead another 19 to 26 (95% intervals leave out zero for both). `joint` is
119 of 144 against 120 of 144: no measurable gain for more computing. R1 Pro finishes at most 3 of 8 with any way, mostly for lack of reach.

**Which math predicts an unseen chain?** 180 runs of 20 unseen tasks, fitted on 540 single skills and 108 other chains (`compose_fit.py`).
Brier score, lower is better:

| math | Brier | said on average (counted: 78%) |
|---|---|---|
| product, tries independent (the formula $Q=1-(1-q)^K$ above) | 0.174 | 86% |
| one average rate for every step | 0.167 | 77% |
| later tries work less often (beta-geometric) | 0.139 | 76% |
| product of the rates after all tries | 0.120 | 80% |
| the same, rare skills pulled to the average (partial pooling) | 0.118 | 79% |
| **rates measured inside chains** | **0.106** | 79% |
| rate given the skill before it | 0.113 | 77% |
| rate given where things are by then | 0.104 | 78% |

**Use rates measured inside chains.** They beat rates of skills measured alone by 0.012 (95% interval 0.004 to 0.021). Knowing the skill before,
or the tracked positions, adds nothing that this much data can show.

## Every skill on every robot

`drills.py` runs each skill on its own. All 28 were counted at once with the final code, on five fresh layouts per robot (seeds 21-25, never used while
building): **1154 of 1230 (94%)**. The 20 older skills: 816 of 870, before 803. The 8 added on 2026-12-28: 338 of 360.

| Franka | UR5 | WidowX | YAM | R1 Lite | AgiBot | Galbot | TienKung | R1 Pro |
|---|---|---|---|---|---|---|---|---|
| 135 of 135 | 135 of 135 | 131 of 135 | 131 of 135 | 128 of 135 | 127 of 140 | 129 of 140 | 127 of 140 | 111 of 135 |

| added skill | worked, of 45 | | added skill | worked, of 45 |
|---|---|---|---|---|
| open_drawer | 43 | | insert_in | 44 |
| close_drawer | 44 | | stir_in | 34 |
| put_in_drawer | 39 | | sweep_to | 45 |
| turn_knob | 44 | | tip_over | 45 |

Weakest: pour_over (33 of 45, the wrist cannot turn far enough), stir_in (34) and reorient (36). Fewer than 3 of 5: R1 Pro cycle 0, line_up 0 and
wipe_with 1, AgiBot put_in_drawer 1 and pour_over 2, TienKung pour_over 1, reorient 2 and stir_in 2, Galbot stir_in 2, YAM show_it 2. Most are limits
of reach. Five tries is few: 5 of 5 still allows a true rate of 57%.

The long tasks and the ablation above were run before these skills were added.

## Limits

- The planner is told exact object positions. These rates are for the motions and the chaining, not for seeing.
- Each rate holds for these scenes and this physics, which is not calibrated to a real robot yet.
- The checks (`ok`) use the simulator's contacts. A real robot needs its own: gripper width, force, or a camera.
- `turn` is only measured inside `reorient`, and `wait` has no rate.
