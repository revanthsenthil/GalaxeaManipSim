"""The lab in a browser: add objects by clicking the table, type instructions, play demos, run rollout batches.

One thread owns the simulator and works through a queue of commands. The web server only queues them and serves the
latest frame. It listens on 127.0.0.1 only."""
import base64
import io
import json
import queue
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image

from galaxea_sim.utils.data_utils import NumpyEncoder

from . import catalog, demos, rollout
from .env import LabEnv
from .episode import Episode
from .robots import SPECS
from .scene import list_scenes, load_scene, save_scene
from .skills import make_policy

PAGE = Path(__file__).with_name("studio.html")
MESH_TYPES = (".glb", ".obj", ".stl", ".ply")
MAX_UPLOAD = 80 * 2 ** 20
VIEWS = ("all", "scene", "head", "left_hand", "right_hand")


class Studio:
    def __init__(self, scene="xmem_kit", quality="high", server="ws://127.0.0.1:8765", demo_dirs=()):
        self.quality, self.server = quality, server
        self.runs_dir = rollout.RUNS_DIR.resolve()
        self.demo_dirs = [self.runs_dir, Path("datasets"), *map(Path, demo_dirs)]
        self.commands, self.stop_flag = queue.Queue(), threading.Event()
        self.lock, self.frame, self.frame_id, self.fresh = threading.Lock(), None, 0, threading.Condition()
        self.view, self.last_episode, self.demo_paths = "all", None, {}
        self.state = dict(state="starting", message="building the scene", caption="", objects=[], instruction="", scene="",
                          robot="", progress=None, last=None)
        self.first_scene = scene
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- called from web threads ----
    def submit(self, command):
        name = command.get("do")
        if name == "stop":
            self.stop_flag.set()
            return
        if name == "view":
            if command.get("view") not in VIEWS:
                raise ValueError("unknown view")
            self.view = command["view"]
        elif not hasattr(self, f"do_{name}"):
            raise ValueError(f"unknown command {name}")
        self.commands.put(command)

    def snapshot(self):
        with self.lock:
            return dict(self.state, view=self.view, queued=self.commands.qsize())

    def lists(self):
        found = {str(i): p for i, p in enumerate(demos.find_demos(self.demo_dirs)[:300])}
        self.demo_paths = found
        items = [dict(id=s.id, name=s.name, kind=s.kind, mass=s.mass, color=list(s.color) if s.shape != "robotwin2" else None,
                      yours=s.shape == "mesh") for s in catalog.catalog().values()]
        return dict(catalog=items, robots=[dict(id=r.name, name=r.label, kind=r.kind) for r in SPECS.values()], scenes=list_scenes() + [f"kitting:{s}:0" for s in range(10)],
                    demos=[dict(id=i, name=p.stem if p.stem != "episode" else p.parent.name, folder=p.parent.parent.name if p.stem == "episode" else p.parent.parent.name + "/" + p.parent.name)
                           for i, p in found.items()], runs=self._runs())

    def _runs(self):
        out = []
        for path in sorted(self.runs_dir.glob("*/summary.json"), reverse=True)[:40]:
            data = json.loads(path.read_text())
            for r in data["rows"]:
                video = path.parent / f"ep_{r['episode']:03d}" / "video.mp4"
                r["video"] = str(video.relative_to(self.runs_dir)) if video.exists() else None
            out.append(dict(name=path.parent.name, **data))
        return out

    # ---- simulator thread ----
    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _loop(self):
        self.env = None
        self.commands.put(dict(do="scene", scene=self.first_scene))
        while True:
            command = self.commands.get()
            self.stop_flag.clear()
            try:
                if command["do"] != "view":
                    self._set(state="busy", message=dict(import_mesh="importing the mesh").get(command["do"], ""))
                    done = getattr(self, f"do_{command.pop('do')}")(**command)
                    self._set(state="ready", message=done or "", progress=None)
            except (ValueError, KeyError, FileNotFoundError, ConnectionError, RuntimeError) as e:
                self._set(state="error", message=str(e.args[0] if e.args else e), progress=None)
            except Exception as e:
                traceback.print_exc()
                self._set(state="error", message=f"{type(e).__name__}: {e}", progress=None)
            if self.env is not None:
                self._refresh()

    def _refresh(self, caption=""):
        env = self.env
        objects = []
        for it in env.items:
            p = it["actor"].get_pose().p
            if not env.is_hidden(it):
                objects.append(dict(name=it["name"], kind=it["kind"], x=round(float(p[0]), 3), y=round(float(p[1]), 3), fixed=it["fixed"]))
        self._set(objects=objects, scene=env.scene_spec["name"], robot=env.lab_robot, caption=caption)
        if self.view == "all":
            image = demos.composite(env, caption or env.scene_spec["name"])
        else:
            one_arm = self.view == "left_hand" and "left" not in env.arm_sides
            image = env.picture("right_hand" if one_arm else self.view)
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, "JPEG", quality=88)
        with self.fresh:
            self.frame, self.frame_id = buf.getvalue(), self.frame_id + 1
            self.fresh.notify_all()

    def _need(self, scene):
        """An env for this scene. A new robot needs a new simulator."""
        if self.env is None or any(self.env.scene_spec[k] != scene[k] for k in ("robot", "table", "stand", "view")):
            self.env = LabEnv(scene, quality=self.quality)
        else:
            self.env.scene_spec = scene
        return self.env

    def do_scene(self, scene, robot=None):
        spec = load_scene(scene)
        if robot and robot != spec["robot"]:
            spec = load_scene({**spec, "robot": robot, "stand": {}, "view": None})
        self._need(spec).reset()
        self._set(instruction=spec["instruction"])

    def do_reset(self, seed=0):
        self.env.reset(seed=int(seed))
        return f"scene reset (seed {int(seed)})" if seed else "scene reset"

    def do_add(self, id, u=None, v=None, x=None, y=None, yaw=0.0, name=None):
        if u is not None:
            x, y = self._spot(u, v)
        if x is None:
            x, y = self.env.tabletop_center_in_world[0] + 0.05, 0.0
        item = self.env.add_object(id, float(x), float(y), float(yaw), (name or "").strip()[:60] or None)
        self.env.advance(0.5)
        return f"added {item['name']}"

    def do_move(self, name, u=None, v=None, x=None, y=None, yaw=None):
        if u is not None:
            x, y = self._spot(u, v)
        self.env.move_object(name, float(x), float(y), None if yaw is None else float(yaw))
        self.env.advance(0.5)
        return f"moved {name}"

    def do_remove(self, name):
        self.env.remove_object(name)
        return f"removed {name}"

    def _spot(self, u, v):
        """Table point under a click, given as a fraction of the shown image."""
        camera = self.view
        if camera == "all":  # the room view fills the left 3/4, under a 40 px caption bar (see demos.composite)
            camera, u, v = "scene", u / 0.75, (v * 580 - 40) / 540
        spot = self.env.table_point(camera, u, v) if 0 <= u <= 1 and 0 <= v <= 1 else None
        if spot is None:
            raise ValueError("click on the table")
        return spot

    def _spec_now(self):
        """The scene as it stands, as a scene file."""
        objects = []
        for it in self.env.items:
            if self.env.is_hidden(it):
                continue
            f = self.env._box_frame(it).to_transformation_matrix()
            import math
            o = dict(id=it["id"], name=it["name"], x=round(float(f[0, 3]), 4), y=round(float(f[1, 3]), 4),
                     yaw=round(math.degrees(math.atan2(f[1, 0], f[0, 0])), 1))
            if it["fixed"]:
                o["fixed"] = True
            if it["text"]:
                o["text"] = it["text"]
            objects.append(o)
        names = {o["name"] for o in objects}
        old = self.env.scene_spec
        return load_scene(dict(old, objects=objects, events=[e for e in old["events"] if e["object"] in names]))

    def do_save_scene(self, name, instruction=""):
        if not catalog.slug(name):
            raise ValueError("give the scene a name")
        if catalog.slug(name) in ("empty", "cube_bowl", "xmem_kit"):
            raise ValueError(f"'{name}' is a built-in scene. Choose another name")
        spec = dict(self._spec_now(), instruction=instruction)
        path = save_scene(spec, name)
        self.env.scene_spec = load_scene(path.stem)
        return f"saved scene {path.stem}"

    def do_run(self, instruction, policy="scripted", seed=1):
        self._set(instruction=instruction)
        self.env.scene_spec = dict(self._spec_now(), instruction=instruction)
        ep = Episode(self.env, make_policy(policy, int(seed), self.server), instruction)
        self._set(state="running")
        for p in ep.run():
            if p["step"] % 2 == 0:
                self._refresh(f"{p['step'] / 15:5.1f} s   {p['prompt']}" + (f"   (try {p['attempt']})" if p["attempt"] > 1 else ""))
            if self.stop_flag.is_set():
                ep.result["reason"] = "stopped"
                break
        folder = rollout.new_run_dir(f"studio-{instruction}")
        ep.save(folder / "ep_000" / "episode.h5", seed=int(seed))
        r = ep.result
        self._set(last=dict(success=r["success"], reason=r["reason"], steps=r["steps"], folder=folder.name))
        return ("Success" if r["success"] else r["reason"][:1].upper() + r["reason"][1:]) + f". Saved to runs/{folder.name}"

    def do_batch(self, instruction, policy="scripted", episodes=10, seed=1, video="all", xy=None, yaw=None):
        n = int(episodes)
        if not 1 <= n <= 500:
            raise ValueError("choose 1 to 500 episodes")
        spec = dict(self._spec_now(), instruction=instruction)
        if xy is not None:
            spec["randomize"] = dict(xy=max(0.0, float(xy)), yaw=max(0.0, float(yaw or 0)))
        self.env.scene_spec = load_scene(spec)
        self._set(state="running", instruction=instruction)

        def show(p):
            self._set(progress=dict(episode=p["episode"] + 1, episodes=p["episodes"]))
            if p["step"] % 6 == 0:
                self._refresh(f"episode {p['episode'] + 1}/{p['episodes']}   {p['prompt']}")
        out, s = rollout.run_batch(self.env, lambda k: make_policy(policy, k, self.server), instruction, n, int(seed), video,
                                   on_step=show, stop=self.stop_flag.is_set)
        self.env.reset()
        return f"{s['successes']} of {s['scored']} succeeded. Saved to runs/{out.name}"

    def do_demo(self, id, mode="exact"):
        if id not in self.demo_paths:
            raise ValueError("that demo is no longer in the list. Refresh and try again")
        demo = demos.load_demo(self.demo_paths[id])
        self._need(load_scene(dict(name="demo", robot=demo.robot, table=self.env.scene_spec["table"])))
        self._set(state="running", instruction=demo.instruction)
        home, worst = list(self.env.init_qpos), 0.0
        try:
            for t, error in demos.play(self.env, demo, mode):
                worst = max(worst, error)
                if t % 2 == 0:
                    began = time.time()
                    self._refresh(f"{t / 15:5.1f} s   {demo.instruction}" + (f"   {error * 100:.1f} cm from recording" if mode == "physics" else ""))
                    if mode == "exact":
                        time.sleep(max(0, 2 / 15 - (time.time() - began)))
                if self.stop_flag.is_set():
                    return "stopped"
        finally:
            self.env.robot.init_qpos = home
        return "played the recording" if mode == "exact" else f"re-ran it in the current physics: objects end {error * 100:.1f} cm from the recording"

    def do_import_mesh(self, filename, data, name, mass=0.2, height=None, kind="object", up=None):
        suffix = Path(filename).suffix.lower()
        if suffix not in MESH_TYPES:
            raise ValueError(f"use a {', '.join(MESH_TYPES)} file")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"mesh{suffix}"
            path.write_bytes(base64.b64decode(data))
            spec = catalog.import_mesh(path, name or Path(filename).stem, float(mass), float(height) if height else None, up or None, kind)
        return f"added {spec.name} to the catalog ({' x '.join(f'{100 * s:.1f}' for s in spec.size)} cm)"


def make_handler(studio, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, body, ctype="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, cls=NumpyEncoder).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _local(self):
            """Only pages served from this address may talk to the simulator, not other sites open in the browser."""
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0]
            if host in hosts or name in ("127.0.0.1", "localhost"):
                return True
            self._send(dict(error="open the studio at http://localhost"), code=403)
            return False

        def do_GET(self):
            if not self._local():
                return
            path = urlparse(self.path).path
            if path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                self._send(studio.snapshot())
            elif path == "/lists":
                self._send(studio.lists())
            elif path.startswith("/runs/"):
                file = (studio.runs_dir / unquote(path[6:])).resolve()
                if file.suffix != ".mp4" or studio.runs_dir not in file.parents or not file.is_file():
                    return self._send(dict(error="not found"), code=404)
                self._video(file)
            elif path == "/stream":
                self._stream()
            else:
                self._send(dict(error="not found"), code=404)

        def _video(self, file):
            """Browsers need byte ranges to seek."""
            size, start, end = file.stat().st_size, 0, None
            asked = self.headers.get("Range", "")
            if asked.startswith("bytes=") and "," not in asked:
                a, _, b = asked[6:].partition("-")
                if a.isdigit():
                    start, end = int(a), int(b) if b.isdigit() else None
            end = min(size - 1, end if end is not None else size - 1)
            if start > end:
                return self._send(b"", "video/mp4", 416)
            with open(file, "rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self.send_response(206 if asked else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if asked:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection, seen = True, -1
            try:
                while True:
                    with studio.fresh:  # browsers show a frame only once the next one starts, so resend when idle
                        studio.fresh.wait_for(lambda: studio.frame_id != seen, timeout=0.5)
                        frame, seen = studio.frame, studio.frame_id
                    if frame:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(frame), frame))
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_UPLOAD:
                self.close_connection = True
                return self._send(dict(error="that file is over 60 MB"), code=413)
            body = self.rfile.read(size)
            # the custom header makes browsers refuse this request from any other site
            if not self._local():
                return
            if self.path != "/do" or self.headers.get("X-Lab") != "1":
                return self._send(dict(error="not found"), code=404)
            try:
                studio.submit(json.loads(body))
                self._send(dict(ok=True))
            except (ValueError, TypeError, AttributeError) as e:
                self._send(dict(error=str(e)), code=400)

    return Handler


def serve(port=8000, **kw):
    studio = Studio(**kw)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(studio, port))
    httpd.daemon_threads = True
    print(f"Open http://localhost:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
