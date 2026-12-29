"""Random long tasks: 2 to 6 skills in a row on three cubes and a mat, each possible given the ones before it.
The same seed always gives the same task, so every method gets the same ones."""
import numpy as np

CUBES = ("red cube", "blue cube", "green cube")
SCENE = [dict(id="red_mat", x=0.58, y=0.0, fixed=True), dict(id="red_cube", x=0.44, y=0.22), dict(id="blue_cube", x=0.44, y=-0.22), dict(id="green_cube", x=0.43, y=0.05)]


def chain(seed, length=None):
    rng = np.random.default_rng(50_000 + seed)
    length, steps, last = length or 2 + seed % 5, [], None
    on, moved = {}, set()  # cube -> what it stands on, if not the table
    while len(steps) < length:
        clear = [c for c in CUBES if c not in on.values()]
        table = [c for c in clear if c not in on]
        kind = rng.choice(["put_mat", "put_cube", "put_back", "tap", "press", "shake_it", "swap", "reorient", "put_aside", "nudge"],
                          p=[.16, .2, .16, .08, .06, .08, .1, .06, .06, .04])
        c = str(rng.choice(clear))
        if kind == "put_mat" and "red mat" not in on.values():
            step = {"put": [c, "red mat"]}
            on[c] = "red mat"
        elif kind == "put_cube" and len(clear) > 1:
            d = str(rng.choice([x for x in clear if x != c]))
            step = {"put": [c, d]}
            on[c] = d
        elif kind == "put_back" and c in moved:
            step = {"put_back": c}
            on.pop(c, None)
        elif kind in ("tap", "press", "shake_it"):
            step = {kind: c}
        elif kind == "swap" and len(table) > 1:
            a, b = map(str, rng.choice(table, 2, replace=False))
            step = {"swap": [a, b]}
            moved |= {a, b}
        elif kind in ("reorient", "put_aside", "nudge") and table:
            c = str(rng.choice(table))
            step = {kind: {"reorient": [c, 40], "put_aside": c, "nudge": [c, [0.04, 0.0]]}[kind]}
        else:
            continue
        if step == last:
            continue
        if kind in ("put_mat", "put_cube", "put_aside", "nudge"):
            moved.add(c)
        if kind == "put_back":
            moved.discard(c)
        steps.append(step)
        last = step
    return dict(name=f"chain_{seed:03d}", say=f"chain {seed}", steps=steps,
                scene=dict(name="chains", table="oak", randomize=dict(xy=0.015, yaw=15), objects=[dict(o) for o in SCENE]))


SINGLES = {  # each kind of step on its own, from the starting layout
    "put_mat": [{"put": ["red cube", "red mat"]}, {"put": ["blue cube", "red mat"]}],
    "put_cube": [{"put": ["red cube", "green cube"]}, {"put": ["blue cube", "green cube"]}],
    "put_spot": [{"put": ["green cube", [0.44, -0.08]]}, {"put": ["red cube", [0.50, 0.14]]}],
    "tap": [{"tap": "red cube"}, {"tap": "blue cube"}],
    "press": [{"press": "red cube"}, {"press": "blue cube"}],
    "shake_it": [{"shake_it": "red cube"}, {"shake_it": "blue cube"}],
    "swap": [{"swap": ["red cube", "green cube"]}, {"swap": ["red cube", "blue cube"]}],
    "reorient": [{"reorient": ["green cube", 40]}, {"reorient": ["red cube", 40]}],
    "put_aside": [{"put_aside": "green cube"}, {"put_aside": "red cube"}],
    "nudge": [{"nudge": ["green cube", [0.04, 0.0]]}, {"nudge": ["red cube", [0.04, 0.0]]}]}


def single(kind, seed):
    return dict(name=f"chain_one_{kind}", say=kind, steps=[SINGLES[kind][seed % len(SINGLES[kind])]],
                scene=dict(name="chains", table="oak", randomize=dict(xy=0.015, yaw=15), objects=[dict(o) for o in SCENE]))
