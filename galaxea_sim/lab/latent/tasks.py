"""Random tasks whose past cannot be read off the current picture: how often each cube was tapped, and where a cube that is now
on the mat came from. Four home places and two cubes, so an empty place does not give it away."""
import numpy as np

HOMES = {"far left": 0.27, "left": 0.09, "right": -0.09, "far right": -0.27}


def remember(seed, robot):
    """A task in the form of the files in lab/tasks. The same seed gives the same task on every robot."""
    rng = np.random.default_rng(seed)
    a, b = rng.choice(len(HOMES), 2, replace=False)
    at = dict(zip(("red cube", "blue cube"), (list(HOMES)[a], list(HOMES)[b])))
    taps = {c: int(rng.integers(0, 4)) for c in at}
    order, moved = [str(c) for c in rng.permutation(list(at))], str(rng.choice(list(at)))
    cubes = [dict(id=c.replace(" ", "_"), x=0.44, y=HOMES[p]) for c, p in at.items()]
    steps = [dict(repeat=dict(times=taps[c], steps=[dict(tap=c)])) for c in order if taps[c]]
    steps += [dict(put=[moved, "red mat"]), dict(put_back=moved)]
    return dict(name=f"remember-{seed}", say="tap the cubes, put one on the mat, then put it back where it was", steps=steps,
                scene=dict(name="remember", robot=robot, table="oak", objects=[dict(id="red_mat", x=0.58, y=0.0, fixed=True), *cubes],
                           randomize=dict(xy=0.01, yaw=10)),
                facts=dict(taps=taps, moved=moved, home=at))
