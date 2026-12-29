"""Ways to carry out a chain of skills, for a fair comparison: same tasks, seeds, motions and number of tries for each.

    open       every rule is worked out once, and nothing is tried again (Sutton et al. 1999: options run in sequence)
    blind      a failed unit runs the same list of motions again, each aimed at where things are now (a plain fallback)
    reactive   a failed unit is worked out again from what is on the table now (reactive behaviour trees, Colledanchise & Ogren)
    lookahead  reactive, and a grasp is chosen that can also reach the place it goes to (backward reachability, as in TAMP). The lab's default
    joint      lookahead, and of several grasps that work, the one with the best chance of all that follows (STAP, arXiv 2210.12250)

python -m galaxea_sim.lab.compose --arm reactive --robot yam --task tower_and_back --seeds 21-24 [--bump] --out DIR
--bump: somebody moves one block by 5 cm in the middle of the task."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import transforms3d as t3d

from .chains import SINGLES, chain, single
from .env import LabEnv
from .library import SKILLS, Hands, PlanEpisode, SkillFailed, load_task
from .skills import sk

ARMS = ("open", "blind", "reactive", "lookahead", "joint")


class Choosy(Hands):
    """Reach for the grasp with the best product of chances for the skills that follow, not for the first one that works."""
    options, score = 6, None
    single = None

    def reach(self, env, obj, dest=None, end=False):
        if end or self.two_handed(env, obj):
            yield from super().reach(env, obj, dest, end)
            return
        listed = Hands._grasps(self, env, obj)
        free, found = [s for s in env.arm_sides if s not in self.holding(env)], []
        self.aim(env, obj, dest)
        self._set_obstacles(env)
        self.stage, self.folds, self.there, self.dropping, self.over = "grasp IK", [], None, None, None
        at = env._box_frame(obj).p
        self.ride = env.body is not None and dest is not None and not self._same_stand(self._stand(env, at), self._stand(env, env.destination(dest)["frame"].p))
        for g in (g for g in listed if g[0] in free):
            side, p, q, a = g
            self._target_obstacle(False)
            if not (self._ik_ok(env, side, p, q) and self._ik_ok(env, side, p + np.array([0, 0, sk.LIFT]), q)):
                continue
            self._target_obstacle(True)
            if self._ik_ok(env, side, p - a * sk.PRE_GRASP, q) and self._drop_pose(env, side, obj, q, p) is not None:
                found.append((self.chance(env, side, p, q, obj, dest), len(found), g))
                if len(found) == self.options:
                    break
        if found:
            order = [g for _, _, g in sorted(found, key=lambda f: (-f[0], f[1]))]
            self.single = order + [g for g in listed if all(g is not o for o in order)]
        try:
            yield from super().reach(env, obj, dest, end)
        finally:
            self.single = None

    def _grasps(self, env, obj):
        return self.single if self.single is not None else super()._grasps(env, obj)

    def chance(self, env, side, p, q, obj, dest):
        """log P(grasp, lift, carry, lower all work), from a model fitted to earlier runs (compose_fit.grasp_model)."""
        x = grasp_features(len(env.arm_sides) == 2, side, p, t3d.quaternions.quat2mat(q), env.destination(dest)["frame"].p if dest else p)
        m = self.score
        return float(sum(-np.log1p(np.exp(-np.dot(np.r_[1, (x - m["mean"]) / m["std"]], w))) for w in m["weights"])) if m else 0.0


def grasp_features(two_arms, side, p, rot, goal):
    """Distance from the shoulder, reach across the body, tilt of the hand from fingers-down, and the same for the goal."""
    s, y = (1 if side == "left" else -1), (0.3 if side == "left" else -0.3) if two_arms else 0.0

    def where(v):
        return [np.hypot(v[0], v[1] - y), -s * v[1] if two_arms else abs(v[1])]
    return np.array([*where(p), float(np.arccos(np.clip(max(-rot[2, 0], -rot[2, 2]), -1, 1))), *where(goal)])


class Arm(PlanEpisode):
    def __init__(self, env, seed, steps, say, arm, bump=False, attempts=4, score=None):
        super().__init__(env, seed, steps, say, attempts=1 if arm == "open" else attempts)
        self.arm, self.frozen, self.bumped = arm, {}, None
        self.features = []
        if arm == "joint":
            hands = Choosy(seed)
            hands.score = score
            hands.start(env)
            self.hands = self.policy = hands
        rng = np.random.default_rng(7000 + seed)
        self.bump_at = int(rng.integers(60, 220)) if bump else None
        self.bump_rng = rng

    # somebody moves a block
    def _step(self, action, sentence):
        if self.bump_at is not None and self.bumped is None and len(self.steps) >= self.bump_at:
            self._bump()
        return super()._step(action, sentence)

    def _bump(self):
        env, rng = self.env, self.bump_rng
        loose = [o for o in env.objects if not env.is_hidden(o) and not env._held() & {o["key"]}
                 and all(np.linalg.norm(self.hands.hand(env, s).p - env._box_frame(o).p) > 0.16 for s in env.arm_sides)]
        alone = [o for o in loose if self.where_is(o).get("spot") is not None and not any(self.where_is(b).get("dest") == o["key"] for b in env.objects if b is not o)]
        for o in sorted(alone, key=lambda o: o["key"]):
            for a in rng.permutation(8) * np.pi / 4:
                xy = env._box_frame(o).p[:2] + 0.05 * np.array([np.cos(a), np.sin(a)])
                x0 = env.tabletop_center_in_world[0]
                if x0 - 0.14 < xy[0] < x0 + 0.08 and abs(xy[1]) < 0.32 and all(
                        np.linalg.norm(xy - env._box_frame(b).p[:2]) > (np.linalg.norm(b["size"][:2]) + np.linalg.norm(o["size"][:2])) / 2 + 0.01 for b in env.items if b is not o and not env.is_hidden(b)):
                    env.move_object(o["name"], *xy)
                    self.bumped = dict(object=o["key"], step=len(self.steps))
                    self.first_place = {**self.first_place}
                    return

    def _act(self, name, args, parents):
        if name == "reach" and self.arm in ("open", "blind", "reactive"):
            args = {k: v for k, v in args.items() if k != "dest"}
        before = self._features(name, args)
        try:
            yield from super()._act(name, args, parents)
        finally:
            if self.log and self.log[-1].get("skill") == name:
                self.log[-1].update(before)

    def _features(self, name, args):
        o, env = args.get("obj"), self.env
        if not o:
            return {}
        p, sides = env._box_frame(o).p, self.hands.holders(env, o)
        x = dict(object=o["id"], at=[round(float(v), 4) for v in p], width=round(float(min(o["size"][:2])), 4), held=bool(sides))
        if sides:
            h = self.hands.hand(env, sides[0])
            x.update(side=sides[0], hand=[round(float(v), 4) for v in (*h.p, *h.q)])
        elif name == "grasp" and self.hands.took:
            (s, (hp, hq)), *_ = self.hands.took["hands"].items()
            x.update(side=s, hand=[round(float(v), 4) for v in (*hp, *hq)])
        if args.get("dest"):
            x["goal"] = [round(float(v), 4) for v in env.destination(args["dest"])["frame"].p]
        return x

    def _do(self, name, args, parents=(), retry=True):
        skill = SKILLS[name]
        if self.arm != "blind" or not (skill.retry and retry) or skill.parts is None:
            yield from super()._do(name, args, parents, retry)
            return
        first, plan = len(self.steps), None
        for attempt in range(self.attempts):  # the first plan again, whatever happened in between
            self.tries = attempt + 1
            try:
                if plan is None:
                    plan = skill.parts(self, **args)
                elif self.hands.holding(self.env):
                    held = next(iter(self.hands.holding(self.env).values()))
                    for part in ("release", "retreat"):
                        yield from super()._do(part, dict(obj=held), (*parents, name), False)
                before = self._now()
                for part, given in plan:
                    yield from self._do(part, given, (*parents, name), False)
                if not skill.ok(self, before, **args):
                    raise SkillFailed(f"{name}: the check afterwards failed")
                if name in ("put", "drop_in"):
                    self.expected[args["obj"]["key"]] = args["dest"]
                self.env.goals = list(self.expected.values())
                self.log.append(dict(unit=name, first=first, step=len(self.steps), tries=attempt + 1, met=True))
                return
            except SkillFailed:
                if attempt == self.attempts - 1:
                    self.log.append(dict(unit=name, first=first, step=len(self.steps), tries=attempt + 1, met=False))
                    raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--robot", required=True)
    p.add_argument("--task", nargs="+", default=[])
    p.add_argument("--chains", help="random long tasks with these seeds, such as 1-8, each on its own layout")
    p.add_argument("--seeds", default="21-22")
    p.add_argument("--bump", choices=("no", "yes", "both"), default="no")
    p.add_argument("--singles", action="store_true", help="every kind of step on its own, with --seeds")
    p.add_argument("--attempts", type=int, default=4)
    p.add_argument("--score", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.seeds.split("-"))
    score = json.loads(a.score.read_text()) if a.score and a.score.exists() else None
    env, jobs = None, [(load_task(name, a.robot), range(lo, hi + 1)) for name in a.task]
    if a.chains:
        first, final = map(int, a.chains.split("-"))
        jobs += [(chain(n), [n]) for n in range(first, final + 1)]
    if a.singles:
        jobs += [(single(kind, n), [n]) for kind in SINGLES for n in range(lo, hi + 1)]
    for task, seeds in jobs:
        name = task["name"]
        if env is None or not name.startswith("chain_"):
            env = LabEnv(task["scene"], quality="fast", robot=a.robot)
        for seed in seeds:
            for bump in ((False, True) if a.bump == "both" else (a.bump == "yes",)):
                for arm in a.arm:
                    path = a.out / f"{a.robot}-{name}-{seed}-{'bump' if bump else 'calm'}-{arm}.json"
                    if path.exists():
                        continue
                    t0, row = time.time(), dict(robot=a.robot, task=name, seed=seed, bump=bump, arm=arm, plan=task["steps"])
                    env.reset(seed=seed)
                    try:
                        ep = Arm(env, seed, task["steps"], task.get("say", name), arm, bump, a.attempts, score)
                        for _ in ep.run():
                            if len(ep.steps) > 6000:
                                raise SkillFailed("took too long")
                        row.update(ep.result, log=ep.log, bumped=ep.bumped)
                    except Exception as e:  # noqa: BLE001  # one crash must not hide the other rows
                        row.update(success=False, error=f"{type(e).__name__}: {e}")
                    row["seconds"] = round(time.time() - t0, 1)
                    path.write_text(json.dumps(row, default=float))
                    print(json.dumps({k: v for k, v in row.items() if k not in ("log", "plan")}, default=float), flush=True)


if __name__ == "__main__":
    main()
