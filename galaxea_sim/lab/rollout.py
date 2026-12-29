"""Batches of rollouts, each saved in its own folder under runs/."""
import csv
import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

from galaxea_sim.utils.data_utils import NumpyEncoder

from . import demos
from .catalog import slug
from .episode import Episode

RUNS_DIR = Path("runs")


def graphics_memory_free():
    """Free graphics memory in MiB on the card with the least, or None if it can't be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return min(int(v) for v in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def new_run_dir(label, root=RUNS_DIR):
    base = Path(root) / f"{datetime.now():%Y%m%d-%H%M%S}-{slug(label)[:50] or 'run'}"
    path, n = base, 2
    while path.exists():
        path, n = Path(f"{base}-{n}"), n + 1
    path.mkdir(parents=True)
    return path


def wilson(k, n, z=1.96):
    """95% interval of a success rate."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def _dump(path, data):
    path.write_text(json.dumps(data, cls=NumpyEncoder, indent=2) + "\n")


def run_batch(env, policy_factory, instruction, episodes=10, first_seed=1, video="all", out=None, max_steps=600, attempts=4,
              on_step=None, stop=lambda: False, say=print, make_episode=None):
    """Roll out `episodes` resets with seeds first_seed, first_seed+1, ... Returns (folder, summary).

    policy_factory(seed) makes a fresh policy, so an episode depends only on its seed. video: all, failures or none.
    make_episode(seed): use this episode, such as a library.PlanEpisode, instead of one policy following the instruction.
    An episode that crashes is recorded as an error and counts as not successful."""
    out = Path(out) if out else new_run_dir(f"{env.scene_spec['name']}-{instruction}")
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    _dump(out / "config.json", dict(scene=env.scene_spec, instruction=instruction, episodes=episodes, first_seed=first_seed,
                                    quality=env.quality, physics=env.physics.to_dict(), max_steps=max_steps, attempts=attempts,
                                    started=datetime.now().isoformat(timespec="seconds")))
    for i in range(episodes):
        if stop():
            break
        seed, folder, t1, ep = first_seed + i, out / f"ep_{i:03d}", time.time(), None
        folder.mkdir()
        try:
            env.reset(seed=seed)
            ep = make_episode(seed) if make_episode else Episode(env, policy_factory(seed), instruction, max_steps, attempts)
            stopped = False
            for progress in ep.run():
                if on_step:
                    on_step(dict(progress, episode=i, episodes=episodes))
                if stop():
                    stopped = True
                    break
            if stopped:
                ep.result["reason"] = "stopped by user"
            result = dict(ep.result, error=None)
            ep.save(folder / "episode.h5", seed=seed)
        except Exception as e:  # one broken episode must not lose the batch
            (folder / "error.txt").write_text(traceback.format_exc())
            result, stopped = dict(success=False, scored=True, goals=[], steps=len(ep.steps) if ep else 0,
                                   reason=f"error: {type(e).__name__}: {e}", error=str(e)), False
        row = dict(episode=i, seed=seed, **result, seconds=round(time.time() - t1, 1))
        _dump(folder / "result.json", dict(row, log=ep.log if ep else []))
        film = (folder / "episode.h5").exists() and (video == "all" or (video == "failures" and not row["success"]))
        if film and env.quality != "fast" and (free := graphics_memory_free()) is not None and free < 1500:
            # the ray tracer does not fail when the card is full, it waits forever
            say(f"no video of episode {i}: only {free} MiB of graphics memory is free. Make it later with: lab replay {folder / 'episode.h5'}")
            film = False
        if film:
            demos.render_video(env, demos.load_demo(folder / "episode.h5"), folder / "video.mp4", every=2,
                               note=f"seed {seed}: {'success' if row['success'] else row['reason']}")
        if stopped:
            say(f"stopped during episode {i}, which is saved but not counted")
            break
        rows.append(row)
        say(f"episode {i + 1}/{episodes} seed {seed}: {'success' if row['success'] else 'FAILED, ' + row['reason']} ({row['steps']} steps, {row['seconds']} s)")
        _write_summary(out, rows, t0)
    return out, _write_summary(out, rows, t0)


def _write_summary(out, rows, t0):
    scored = [r for r in rows if r["scored"]]
    k, n = sum(r["success"] for r in scored), len(scored)
    lo, hi = wilson(k, n)
    summary = dict(successes=k, scored=n, episodes=len(rows), success_rate=round(k / n, 3) if n else None,
                   interval_95=[round(lo, 3), round(hi, 3)] if n else None, errors=sum(bool(r["error"]) for r in rows),
                   minutes=round((time.time() - t0) / 60, 1))
    _dump(out / "summary.json", dict(summary, rows=rows))
    if rows:
        with open(out / "episodes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["episode", "seed", "success", "steps", "seconds", "reason"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return summary
