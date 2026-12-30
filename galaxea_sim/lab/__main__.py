"""Command line for the X-Mem simulator: python -m galaxea_sim.lab <command> --help"""
import argparse
import json
import sys
from pathlib import Path

from .robots import SPECS


def main():
    ap = argparse.ArgumentParser(prog="python -m galaxea_sim.lab", description="The X-Mem simulator, for robots that G0.5 knows")
    sub = ap.add_subparsers(dest="cmd", required=True)
    quality = dict(choices=("fast", "high", "film"), default="high", help="fast: rasterized. high: ray traced. film: ray traced for final videos")

    p = sub.add_parser("studio", help="open the simulator in a browser")
    p.add_argument("--scene", default="xmem_kit")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--quality", **quality)
    p.add_argument("--server", default="ws://127.0.0.1:8765", help="G0.5 policy server")
    p.add_argument("--demos", nargs="*", default=[], help="more folders to look for demos in")

    p = sub.add_parser("rollout", help="run a batch of episodes and save data, videos and a summary")
    p.add_argument("--scene", help="scene name, .yaml path, or kitting:<scene>:<layout>")
    p.add_argument("--task", help="a long task made of skills: name or .yaml path (see xmem/SKILLS.md)")
    p.add_argument("--drive", nargs="*", default=[], metavar="SKILL", help="with --task: skills that G0.5 does instead of the planner, such as pick")
    p.add_argument("--robot", choices=tuple(SPECS), help="override the scene's robot")
    p.add_argument("--instruction", help="default: the scene's own")
    p.add_argument("--policy", choices=("scripted", "g05"), default="scripted")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1, help="first seed. Episode i uses seed + i")
    p.add_argument("--video", choices=("all", "failures", "none"), default="all")
    p.add_argument("--max-steps", type=int, default=600, help="per goal, 15 a second")
    p.add_argument("--attempts", type=int, default=4, help="scripted planner's tries per goal")
    p.add_argument("--quality", **quality)
    p.add_argument("--server", default="ws://127.0.0.1:8765")
    p.add_argument("--out", type=Path)

    p = sub.add_parser("replay", help="play demos: render a video, or check them against the current physics")
    p.add_argument("demos", nargs="+", type=Path)
    p.add_argument("--mode", choices=("exact", "physics"), default="exact")
    p.add_argument("--check", action="store_true", help="no video: re-run the commands and report how far objects end from the recording")
    p.add_argument("--out", type=Path, default=Path("runs/replays"))
    p.add_argument("--table", default="oak", choices=("oak", "walnut", "white", "black"))
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--quality", **quality)

    p = sub.add_parser("import-mesh", help="add your own mesh file to the catalog")
    p.add_argument("path", type=Path)
    p.add_argument("--name")
    p.add_argument("--mass", type=float, default=0.2, help="kg")
    p.add_argument("--height", type=float, help="scale to this height, m")
    p.add_argument("--units", choices=("m", "cm", "mm"))
    p.add_argument("--up", choices=("y", "z"))
    p.add_argument("--kind", choices=("object", "container"), default="object")
    p.add_argument("--friction", type=float, default=0.6)

    sub.add_parser("objects", help="list the catalog and scenes")
    p = sub.add_parser("skills", help="list the skills and tasks, or measure them from finished runs")
    p.add_argument("--measure", nargs="+", type=Path, metavar="RUN", help="run folders of rollout --task")
    p = sub.add_parser("robots", help="list the robots, or build the ones made from other makers' models")
    p.add_argument("--build", nargs="*", metavar="NAME", help="download the models and build these robots (default: all)")
    p = sub.add_parser("bench", help="physics checks")
    p.add_argument("--old", action="store_true", help="the original KittingEnv instead")
    args = ap.parse_args()

    if args.cmd == "studio":
        from .studio import serve
        serve(args.port, scene=args.scene, quality=args.quality, server=args.server, demo_dirs=args.demos)
    elif args.cmd == "rollout":
        from .env import LabEnv
        from .rollout import run_batch
        from .skills import make_policy
        make, say = None, args.instruction
        if bool(args.scene) == bool(args.task):
            ap.error("give either --scene or --task")
        if args.task:
            from .library import SKILLS, PlanEpisode, load_task
            if unknown := set(args.drive) - set(SKILLS):
                ap.error(f"no skill called {', '.join(sorted(unknown))}")
            task = load_task(args.task, args.robot)
            args.scene, say, driver = task["scene"], task.get("say", task["name"]), make_policy("g05", 0, args.server)
            make = lambda seed: PlanEpisode(env, seed, task["steps"], say, args.max_steps, args.attempts, {name: driver for name in args.drive})  # noqa: E731
        env = LabEnv(args.scene, quality=args.quality, robot=args.robot)
        out, summary = run_batch(env, lambda s: make_policy(args.policy, s, args.server), say or env.scene_spec["instruction"],
                                 args.episodes, args.seed, args.video, args.out, args.max_steps, args.attempts, say=lambda s: print(s, flush=True), make_episode=make)
        print(json.dumps(summary))
        print(f"saved to {out}")
    elif args.cmd == "replay":
        from . import demos
        from .env import LabEnv
        env, home, bad = None, None, 0
        for path in args.demos:
            demo = demos.load_demo(path)
            if env is None or env.lab_robot != demo.robot:
                env = LabEnv(dict(name="replay", robot=demo.robot, table=args.table), quality="fast" if args.check else args.quality)
                home = list(env.init_qpos)
            env.robot.init_qpos = list(home)
            if args.check:
                report = demos.compare_physics(env, demo)
                bad += not report["same_outcome"]
                print(json.dumps(report), flush=True)
            else:
                name = "_".join([*path.resolve().parts[-3:-1], path.stem])
                print("wrote", demos.render_video(env, demo, args.out / f"{name}_{args.mode}.mp4", args.mode, args.every), flush=True)
        if args.check:
            print(f"{len(args.demos) - bad} of {len(args.demos)} demos end the same way in the current physics")
    elif args.cmd == "import-mesh":
        from .catalog import import_mesh
        spec = import_mesh(args.path, args.name, args.mass, args.height, args.up, args.kind, args.friction, args.units)
        print(f"added '{spec.name}' as {spec.id}: {' x '.join(f'{100 * s:.1f}' for s in spec.size)} cm, {spec.mass} kg, {spec.extra['convex_parts']} collision parts")
    elif args.cmd == "objects":
        from .catalog import catalog
        from .scene import list_scenes
        for s in catalog().values():
            print(f"{s.id:22} {s.kind:10} {s.mass:5.2f} kg  {s.name}")
        print("scenes:", ", ".join(list_scenes()), "and kitting:<0-9>:<0-4>")
    elif args.cmd == "skills":
        from . import library, skill_math
        if args.measure:
            print(json.dumps(skill_math.measure(args.measure), indent=2))
        else:
            for s in library.SKILLS.values():
                kind = "atomic" if s.parts is None else "rule"
                print(f"{s.name:10} {kind:7} {', '.join(s.args):18} needs: {', '.join(s.needs) or '-':32} {('only with ' + s.can) if s.can else ''}".rstrip())
            print("tasks:", ", ".join(library.list_tasks()))
    elif args.cmd == "robots":
        from .robot_build import BUILDERS, build, built, fetch
        if args.build is not None:
            if unknown := set(args.build) - set(BUILDERS):
                sys.exit(f"cannot build {', '.join(sorted(unknown))}. Choose from {', '.join(BUILDERS)}")
            fetch()
            for name in args.build or BUILDERS:
                build(name)
        for r in SPECS.values():
            print(f"{r.name:10} {r.label:28} {r.kind:18} G0.5: {r.embodiment:28} {'' if r.name not in BUILDERS or built(r.name) else 'not built'}".rstrip())
    elif args.cmd == "bench":
        from .bench import run
        print(json.dumps(run(args.old), indent=2))


if __name__ == "__main__":
    sys.exit(main())
