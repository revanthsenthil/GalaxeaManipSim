"""Run one instruction in LabEnv, step by step, and save it."""
import json
from pathlib import Path

import h5py
import numpy as np

from galaxea_sim.utils.data_utils import NumpyEncoder, save_dict_list_to_hdf5

from .env import CONTROL_HZ
from .instructions import InstructionError, parse

FORMAT = "xmem-lab-1"


class Episode:
    """One instruction, from the env's current state. Iterate over run(). Every step is kept in self.steps, and the
    outcome is in self.result."""

    def __init__(self, env, policy, instruction, max_steps=600, attempts=4):
        self.env, self.policy, self.instruction = env, policy, instruction
        self.max_steps, self.attempts = max_steps, attempts
        self.steps, self.log, self.fired = [], [], set()
        try:
            self.goals = parse(instruction, env.items)
        except InstructionError:
            if policy.name != "g05":
                raise
            self.goals = []  # G0.5 can take free text, there is just no success check for it
        env.goals, env.language_instruction = self.goals, instruction
        self.reset_info = env._get_reset_info()
        self.start = env._get_obs()
        self.result = dict(success=False, scored=bool(self.goals), goals=[], steps=0, reason="not finished")

    def _events(self, goals_done):
        for i, e in enumerate(self.env.scene_spec["events"]):
            due = len(self.steps) >= e["step"] if "step" in e else goals_done >= e["after_goal"]
            if i in self.fired or not due:
                continue
            if e["do"] == "remove":
                self.env.hide_object(e["object"])
            else:
                self.env.move_object(e["object"], e["x"], e["y"], e.get("yaw"))
            self.fired.add(i)
            self.log.append(dict(step=len(self.steps), event=e))

    def _step(self, action, prompt):
        self.env.language_instruction = prompt
        obs, *_ = self.env.step(action)
        self.steps.append(obs)

    def run(self):
        env, finished = self.env, []
        for g in self.goals or [None]:
            prompt = g["prompt"] if g else self.instruction
            ok, tries, used, ended = False, 0, 0, ""
            while not ok and tries < (self.attempts if self.policy.retries else 1) and used < self.max_steps:
                tries += 1
                self.policy.reset(env, g)
                while used < self.max_steps:
                    self._events(len(finished))
                    action = self.policy.act(env, prompt)
                    if action is None:
                        ended = getattr(self.policy, "stage", "policy stopped")
                        break
                    self._step(action, prompt)
                    used += 1
                    yield dict(step=len(self.steps), goal=len(finished), prompt=prompt, attempt=tries)
                    # G0.5 never says it is done, so stop once the goal holds. The planner finishes its motion first
                    if g and not self.policy.retries and env.goal_met(g):
                        break
                else:
                    ended = "max steps"
                ok = g is None or env.goal_met(g)
                self.log.append(dict(step=len(self.steps), goal=prompt, attempt=tries, met=ok, ended="done" if ok else ended))
            finished.append(ok)
            if not ok:
                break
        self._events(len(finished))
        hold = np.concatenate([env.left_arm_joint_position_cmd, [env.last_gripper_cmd[0]],
                               env.right_arm_joint_position_cmd, [env.last_gripper_cmd[1]]])
        for _ in range(CONTROL_HZ):  # it has to stay done for a second
            self._step(hold, self.instruction)
            yield dict(step=len(self.steps), goal=len(finished), prompt="hold", attempt=0)
        met = [env.goal_met(g) for g in self.goals]
        failed = next((e for e in reversed(self.log) if "met" in e and not e["met"]), None)
        success = bool(met) and all(met)
        if success:
            reason = "all goals met"
        elif not self.goals:
            reason = "free text: no success check"
        elif failed and not all(finished):
            reason = f"'{failed['goal']}' stopped at: {failed['ended']}"
        else:
            reason = "a finished goal was undone: " + ", ".join(g["prompt"] for g, m in zip(self.goals, met) if not m)
        self.result = dict(success=success, scored=bool(self.goals), goals=met, steps=len(self.steps), reason=reason)

    def save(self, path, **extra):
        """Write <path>.h5: row 0 is the start state, each later row the state after one action. Everything needed to
        rebuild the scene is in the file's attributes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_dict_list_to_hdf5([self.start, *self.steps], str(path))
        meta = dict(robot=self.env.lab_robot, instruction=self.instruction, policy=self.policy.name, goals=self.goals,
                    result=self.result, log=self.log, control_hz=CONTROL_HZ, **extra)
        with h5py.File(path, "a") as f:
            f.attrs["format"] = FORMAT
            f.attrs["reset_info_json"] = json.dumps(self.reset_info, cls=NumpyEncoder)
            f.attrs["meta_json"] = json.dumps(meta, cls=NumpyEncoder)
        return path
