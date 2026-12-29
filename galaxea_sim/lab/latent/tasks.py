"""Random tasks whose past cannot be read off the current picture: how often each cube was tapped, and where a cube that is now
on the mat came from. Four home places and two cubes, so an empty place does not give it away.

Recordings made before 2026-12-28 used an older random stream, remember(seed, robot, old=True). It was the same stream from which env.py draws
the small shifts of the objects, so the shifts told the answers: the mat's shift to the side gives the taps on the red cube every time. Never
train or test on old and new recordings together: the same seed is another task. scramble.py takes the clue out of old recordings."""
import numpy as np

HOMES = {"far left": 0.27, "left": 0.09, "right": -0.09, "far right": -0.27}
BESIDE = {"far left": 0.32, "left": 0.21, "right": -0.21, "far right": -0.32}  # R1 Pro: no hand reaches the mat and a place in front of it


def remember(seed, robot, old=False):
    """A task in the form of the files in lab/tasks. The same seed gives the same task on every robot. old: as recorded before 2026-12-28."""
    rng = np.random.default_rng(seed if old else [seed, 1])  # the scene itself draws from default_rng(seed)
    a, b = rng.choice(len(HOMES), 2, replace=False)
    at = dict(zip(("red cube", "blue cube"), (list(HOMES)[a], list(HOMES)[b])))
    taps = {c: int(rng.integers(0, 4)) for c in at}
    order, moved = [str(c) for c in rng.permutation(list(at))], str(rng.choice(list(at)))
    x, mat, places = (0.45, 0.50, BESIDE) if robot == "r1pro" else (0.44, 0.58, HOMES)
    cubes = [dict(id=c.replace(" ", "_"), x=x, y=places[p]) for c, p in at.items()]
    steps = [dict(repeat=dict(times=taps[c], steps=[dict(tap=c)])) for c in order if taps[c]]
    steps += [dict(put=[moved, "red mat"]), dict(put_back=moved)]
    return dict(name=f"remember-{seed}", say="tap the cubes, put one on the mat, then put it back where it was", steps=steps,
                scene=dict(name="remember", robot=robot, table="oak", objects=[dict(id="red_mat", x=mat, y=0.0, fixed=True), *cubes],
                           randomize=dict(xy=0.01, yaw=10)),
                facts=dict(taps=taps, moved=moved, home=at))


LONG = 1000  # seeds from here on are long tasks


def remember_long(seed, robot, old=False):
    """The same questions, with other skills in between: other things happen to both cubes before, and while one is away."""
    rng, task = np.random.default_rng(seed if old else [seed, 2]), remember(seed, robot, old)
    moved = task["facts"]["moved"]
    other = next(c for c in task["facts"]["taps"] if c != moved)

    def aside(things):
        what, c = str(rng.choice(["point_at", "circle", "press", "wave", "show_it", "shake_it"])), str(rng.choice(things))
        return {"wave": {"wave": 2}, "press": {"press": [c, 1.0]}, "shake_it": {"shake_it": [c, 2]}}.get(what, {what: c})
    taps, put, back = task["steps"][:-2], *task["steps"][-2:]
    touch = lambda: next(s for s in iter(lambda: aside([other]), None) if not {"show_it", "shake_it"} & set(s))  # noqa: E731  the question is what was moved last
    task["steps"] = [aside([moved, other]), *taps, aside([moved, other]), put, *(touch() for _ in range(int(rng.integers(1, 3)))), back]
    task["say"] = "do some things with the cubes, put one on the mat, then put it back where it was"
    return task
