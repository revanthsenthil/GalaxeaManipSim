"""Physics checks with known right answers. Run on LabEnv, or with old=True on the original KittingEnv for comparison."""
import json

import numpy as np
import sapien


def _old_env():
    import gymnasium as gym
    env = gym.make("R1LiteKitting-v0", headless=True, obs_mode="state").unwrapped
    env._reset_robot()
    for it in env.items:
        env._scene.remove_actor(it["actor"])
    env.items = []
    return env


def _box(env, old, pos, half=0.02, mass=None, q=(1, 0, 0, 0)):
    """A 4 cm cube as each simulator makes one."""
    if old:
        from galaxea_sim.utils.robotwin_utils import create_box
        actor = create_box(env._scene, sapien.Pose(pos, q), (half,) * 3, (1, 0, 0), "probe")
        body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if mass:
            inertia, m0 = body.get_inertia(), body.get_mass()
            body.set_mass(mass)
            body.set_inertia(inertia * mass / m0)
    else:
        from .catalog import get
        spec = get("red_cube")
        spec.mass = mass or spec.mass
        actor = env._build_item(spec, "probe")["actor"]
        actor.set_pose(sapien.Pose(pos, q))
        body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    return actor, body


def _clear(env, old, actors):
    for a in actors:
        env._scene.remove_actor(a)
    env.items = []


def _free(env, seconds, each=lambda: None):
    for _ in range(int(round(seconds / env.timestep))):
        env.robot.set_qf(env.robot.compute_passive_force())
        env._scene.step()
        each()


def _action(env, grip=0.05, arms=None):
    q = np.asarray(env.init_qpos, float) if arms is None else arms
    return np.concatenate([q[env.left_arm_joint_indices], [grip], q[env.right_arm_joint_indices], [grip]])


def run(old=False, physics=None):
    if old:
        env = _old_env()
    else:
        from .env import LabEnv
        env = LabEnv("empty", quality="fast", physics=physics)
    out, top, g = {}, env.tabletop_center_in_world[2], 9.81
    x0 = env.tabletop_center_in_world[0]
    out["control_rate_hz"] = 1 / (env.decimation * env.timestep)

    # stack: five cubes left alone for 5 s
    stack = [_box(env, old, [x0, 0, top + 0.02 + 0.0402 * i]) for i in range(5)]
    _free(env, 1.0)
    p0 = np.array([a.get_pose().p for a, _ in stack])
    _free(env, 4.0)
    out["stack_drift_mm"] = 1e3 * np.linalg.norm(np.array([a.get_pose().p for a, _ in stack]) - p0, axis=1).max()
    _clear(env, old, [a for a, _ in stack])

    # drop: how deep a cube sinks into the table when it lands from 20 cm, and whether the fall time is right
    a, body = _box(env, old, [x0, 0, top + 0.02 + 0.20])
    lowest, landed, clock = [0.0], [None], [0.0]

    def watch():
        clock[0] += env.timestep
        gap = a.get_pose().p[2] - 0.02 - top
        lowest[0] = min(lowest[0], gap)
        if landed[0] is None and gap < 0.002:
            landed[0] = clock[0]
    _free(env, 1.0, watch)
    out["impact_penetration_mm"] = -1e3 * lowest[0]
    out["fall_time_error_ms"] = 1e3 * abs(landed[0] - np.sqrt(2 * 0.20 / g))
    _clear(env, old, [a])

    # friction: a sideways push of 90% / 110% of the limit must hold / slide
    def mu_of(entity, kind):
        return entity.find_component_by_type(kind).get_collision_shapes()[0].physical_material.static_friction
    slid = []
    for part in (0.9, 1.1):
        a, body = _box(env, old, [x0, 0, top + 0.0201])
        mu = (mu_of(a, sapien.physx.PhysxRigidDynamicComponent) + mu_of(env.table, sapien.physx.PhysxRigidStaticComponent)) / 2
        _free(env, 0.5)
        start, force = a.get_pose().p.copy(), [part * mu * body.get_mass() * g, 0, 0]
        for _ in range(int(0.5 / env.timestep)):
            body.add_force_at_point(force, a.get_pose().p - [0, 0, 0.018])  # low, so it slides instead of tipping
            env.robot.set_qf(env.robot.compute_passive_force())
            env._scene.step()
        slid.append(1e3 * np.linalg.norm(a.get_pose().p[:2] - start[:2]))
        _clear(env, old, [a])
    out["friction_slide_mm_at_90pct"], out["friction_slide_mm_at_110pct"] = slid

    # arm: follow a 0.5 Hz sweep
    env._reset_robot()
    if not old:
        env._hold_here()
    q0, errors, jolt = np.asarray(env.init_qpos, float), [], []
    joints = list(env.left_arm_joint_indices)
    for k in range(60):
        q = q0.copy()
        q[joints] += 0.25 * np.sin(2 * np.pi * 0.5 * k / 15) * np.array([1, 1, -1, 1, 1, 1])
        env.step(_action(env, arms=q))
        errors.append(np.abs(env.robot.get_qpos()[joints] - q[joints]).max())
    out["arm_tracking_error_deg"] = np.rad2deg(np.max(errors[5:]))

    # grasp: close on a cube in mid-air, hold it for 3 s, then swing it for 3 s
    links = {l.get_name(): l for l in env.robot.links}
    for label, mass, offset in (("light_50g", 0.05, 0.0), ("heavy_500g", 0.5, 0.0), ("off_center_350g", 0.35, 0.012)):
        env._reset_robot()
        if not old:
            env._hold_here()
        for _ in range(15):
            env.step(_action(env))
        f = [links[f"left_gripper_finger_link{i}"].entity_pose for i in (1, 2)]
        ee = links["left_gripper_link"].entity_pose
        close = f[0].p - f[1].p
        close /= np.linalg.norm(close)
        reach = (f[0].p + f[1].p) / 2 - ee.p
        reach -= reach @ close * close
        reach /= np.linalg.norm(reach)
        rot = np.stack([reach, close, np.cross(reach, close)], 1)
        m = np.eye(4)
        # finger pads: the middle of the finger collision boxes
        m[:3, :3], m[:3, 3] = rot, (f[0].p + f[1].p) / 2 + close * offset
        a, body = _box(env, old, [0, 0, 0], mass=mass)
        a.set_pose(sapien.Pose(m))
        body.set_disable_gravity(True)
        for _ in range(15):
            env.step(_action(env, grip=0.0))
        body.set_disable_gravity(False)
        body.wake_up()
        rel0 = links["left_gripper_link"].entity_pose.inv() * a.get_pose()
        mid = np.array([links[f"left_gripper_finger_link{i}"].entity_pose.p for i in (1, 2)]).mean(0)
        centering, force = 1e3 * abs((mid - links["left_gripper_link"].entity_pose.p) @ close - (f[0].p + f[1].p) @ close / 2 + ee.p @ close), []

        def slip():
            rel = links["left_gripper_link"].entity_pose.inv() * a.get_pose()
            turn = rel0.inv() * rel
            return 1e3 * np.linalg.norm(rel.p - rel0.p), np.rad2deg(2 * np.arccos(min(1, abs(turn.q[0]))))
        held = []
        for _ in range(45):
            env.step(_action(env, grip=0.0))
            held.append(slip())
            for c in env._scene.get_contacts():
                names = [b.entity.name for b in c.bodies]
                if "probe" in names and "left_gripper_finger_link1" in names:
                    force.append(np.linalg.norm(sum(p.impulse for p in c.points)) / env.timestep)
        for k in range(45):
            q = q0.copy()
            q[joints[0]] += 0.3 * np.sin(2 * np.pi * k / 15)
            env.step(_action(env, grip=0.0, arms=q))
            held.append(slip())
        held = np.array(held)
        out[f"grasp_{label}"] = dict(slip_mm=held[:, 0].max(), twist_deg=held[:, 1].max(), dropped=bool(held[-1, 0] > 30),
                                     finger_force_n=float(np.median(force)) if force else 0.0, fingers_off_center_mm=centering)
        _clear(env, old, [a])
    return json.loads(json.dumps(out, default=float), parse_float=lambda v: round(float(v), 3))
