"""Materials, lights and render quality for LabEnv. All textures are generated here, so there is nothing to download."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import sapien
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, zoom

# fast: rasterized. high: ray traced, for live use and policy images. film: ray traced, for final videos
QUALITY = dict(fast=None, high=dict(spp=32, depth=6), film=dict(spp=192, depth=10))


def install_quality(quality):
    """Choose the renderer. SAPIEN fixes a camera's renderer when it is created, so call this first."""
    rt = QUALITY[quality]
    shader = "default" if rt is None else "rt"
    sapien.render.set_camera_shader_dir(shader)
    sapien.render.set_viewer_shader_dir(shader)
    if rt:
        sapien.render.set_ray_tracing_samples_per_pixel(rt["spp"])
        sapien.render.set_ray_tracing_path_depth(rt["depth"])
        sapien.render.set_ray_tracing_denoiser("optix")
    else:
        sapien.render.set_msaa(4)


def _noise(rng, shape, cells):
    """Smooth noise in 0..1 with about `cells` (rows, cols) blobs."""
    n = rng.random((max(2, cells[0]) + 3, max(2, cells[1]) + 3))
    big = zoom(n, (shape[0] / (n.shape[0] - 3), shape[1] / (n.shape[1] - 3)), order=3)[:shape[0], :shape[1]]
    return np.clip(big, 0, 1)


def _normal(height, strength):
    gy, gx = np.gradient(height)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def _tex(rgb, srgb):
    a = np.clip(rgb, 0, 1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    a = np.concatenate([a, np.ones(a.shape[:2] + (1,))], -1)
    return sapien.render.RenderTexture2D((a * 255).astype(np.uint8), "R8G8B8A8Unorm", mipmap_levels=6, srgb=srgb)


@lru_cache(maxsize=None)
def _wood(palette, seed=3):
    """Planks running along the table's long side: (color, roughness, height)."""
    dark, light = dict(oak=((0.60, 0.43, 0.27), (0.82, 0.66, 0.47)), walnut=((0.16, 0.09, 0.05), (0.36, 0.22, 0.13)))[palette]
    rng, (h, w), planks = np.random.default_rng(seed), (1024, 2048), 6
    color, rough, height = np.zeros((h, w, 3)), np.zeros((h, w)), np.ones((h, w))
    ph = h // planks + 1
    for i in range(planks):
        rows = slice(i * ph, min(h, (i + 1) * ph))
        n = rows.stop - rows.start
        warp = _noise(rng, (n, w), (3, 5)) * 5 + np.linspace(0, 3, n)[:, None]
        rings = 0.5 + 0.5 * np.sin(warp * 6 + _noise(rng, (n, w), (14, 4)) * 2)
        fibre = gaussian_filter(rng.random((n, w)), (0.5, 22))
        fibre = (fibre - fibre.min()) / np.ptp(fibre)
        t = np.clip(0.45 * rings + 0.45 * fibre + rng.uniform(-0.08, 0.14), 0, 1)
        color[rows] = np.array(dark) + (np.array(light) - dark) * t[..., None]
        rough[rows] = 0.42 + 0.18 * (1 - t)
        height[rows] = 0.4 * t
        color[rows.start:rows.start + 2] *= 0.45
        height[rows.start:rows.start + 2] = -0.8
    return color, rough, height


@lru_cache(maxsize=None)
def _speckled(base, contrast, seed, size=1024):
    """Painted plaster, laminate or concrete."""
    rng = np.random.default_rng(seed)
    n = 0.5 * _noise(rng, (size, size), (5, 5)) + 0.3 * _noise(rng, (size, size), (24, 24)) + 0.2 * rng.random((size, size))
    return np.array(base) * (1 + contrast * (n[..., None] - 0.5)), 0.55 + 0.25 * n, n


def material(color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0, specular=0.5):
    return sapien.render.RenderMaterial(base_color=[*color, 1], roughness=roughness, metallic=metallic, specular=specular)


@lru_cache(maxsize=None)
def surface(kind):
    """Textured material by name: oak, walnut, white, black (table tops), wall, floor."""
    if kind in ("oak", "walnut"):
        color, rough, height = _wood(kind)
        strength = 1.5
    else:
        base, contrast, strength, seed = dict(
            white=((0.80, 0.80, 0.78), 0.03, 0.15, 1), black=((0.055, 0.057, 0.06), 0.25, 0.3, 2),
            wall=((0.66, 0.67, 0.66), 0.05, 0.8, 4), floor=((0.33, 0.33, 0.32), 0.35, 0.5, 5))[kind]
        color, rough, height = _speckled(base, contrast, seed)
    m = material(roughness=0.5, specular=0.4)
    m.set_base_color_texture(_tex(color, True))
    m.set_roughness_texture(_tex(rough, False))
    m.set_normal_texture(_tex(_normal(height, strength), False))
    return m


def label_material(text, size_px, color=(0.93, 0.93, 0.90), ink=(0.05, 0.05, 0.05), scale=0.75, border=0):
    """Printed text on a flat color. size_px is (width, height)."""
    w, h = size_px
    im = Image.new("RGB", (w, h), tuple(int(c * 255) for c in color))
    draw, lines = ImageDraw.Draw(im), text.split("\n")
    px = int(h * scale / len(lines))
    while px > 8 and max(draw.textlength(s, font=ImageFont.load_default(size=px)) for s in lines) > 0.88 * w:
        px -= 2
    font = ImageFont.load_default(size=px)
    for i, s in enumerate(lines):
        draw.text((w / 2, h * (i + 0.5) / len(lines)), s, font=font, fill=tuple(int(c * 255) for c in ink), anchor="mm")
    if border:
        draw.rectangle((0, 0, w - 1, h - 1), outline=tuple(int(c * 255) for c in ink), width=border)
    m = material(roughness=0.7)
    m.set_base_color_texture(_tex(np.asarray(im) / 255.0, True))
    return m


def plane_mesh(half_u, half_v, mat, tile=None):
    """A rectangle facing +z with x = u, y = v and the texture upright (v up). tile: texture size in m, else it fills once."""
    v = np.array([[-half_u, -half_v, 0], [half_u, -half_v, 0], [half_u, half_v, 0], [-half_u, half_v, 0]], np.float32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)  # image rows run downwards
    if tile:
        uv *= [2 * half_u / tile[0], 2 * half_v / tile[1]]
    return sapien.render.RenderShapeTriangleMesh(v, np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
                                                 np.tile(np.float32([0, 0, 1]), (4, 1)), uv.astype(np.float32), mat)


def add_visual(scene, shapes, pose=sapien.Pose(), name="decor"):
    """Add render-only shapes, given as (shape, local pose)."""
    body = sapien.render.RenderBodyComponent()
    for shape, local in shapes:
        shape.local_pose = local
        body.attach(shape)
    entity = sapien.Entity()
    entity.set_name(name)
    entity.add_component(body)
    entity.set_pose(pose)
    scene.add_entity(entity)
    return entity


@lru_cache(maxsize=None)
def _environment():
    """A soft room: bright ceiling panels, one window side, darker floor. Lights metals and shiny plastics."""
    folder, n = Path.home() / ".cache" / "xmem-lab" / "environment-1", 256  # SAPIEN reads these on first render
    folder.mkdir(parents=True, exist_ok=True)
    a, b = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    one, files = np.ones_like(a), []
    for i, d in enumerate(([one, -b, -a], [-one, -b, a], [a, one, b], [a, -one, -b], [a, -b, one], [-a, -b, -one])):
        d = np.stack(d, -1) / np.linalg.norm(np.stack(d, -1), axis=-1, keepdims=True)
        up = d[..., 2]
        rgb = np.array([0.30, 0.30, 0.31]) + np.clip(up, 0, 1)[..., None] * [0.28, 0.28, 0.27] - np.clip(-up, 0, 1)[..., None] * [0.14, 0.15, 0.16]
        with np.errstate(divide="ignore", invalid="ignore"):
            px, py = d[..., 0] / up, d[..., 1] / up
            panel = (up > 0.2) & (np.abs(np.abs(py) - 0.55) < 0.16) & (np.abs(px) < 0.9)
        rgb[panel] = 1.0
        rgb[(d[..., 1] > 0.75) & (np.abs(up) < 0.4)] = [0.82, 0.88, 0.95]
        files.append(str(folder / f"{i}.png"))
        if not Path(files[-1]).exists():
            part = folder / f"{i}.{os.getpid()}.tmp"  # written whole, then renamed: several runs may start at once
            Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(part, format="PNG")
            part.replace(files[-1])
    return sapien.render.RenderCubemap(*files)


def add_lights(scene, center, quality):
    """Two ceiling panels and a soft fill over the table at `center`."""
    x, y, z = center
    scene.set_environment_map(_environment())
    if QUALITY[quality]:
        scene.set_ambient_light([0, 0, 0])
        down = sapien.Pose(q=[0.7071068, 0, 0.7071068, 0])  # an area light shines along its +x
        for side, color in ((0.85, [22, 21.2, 20]), (-0.85, [17, 17.3, 17.8])):
            scene.add_area_light_for_ray_tracing(sapien.Pose([x - 0.1, y + side, z + 1.7]) * down, color, 0.55, 0.22)
    else:
        scene.set_ambient_light([0.22, 0.22, 0.23])
        scene.add_directional_light([0.35, 0.25, -1], [1.3, 1.25, 1.2], shadow=True, shadow_scale=1.6, shadow_map_size=4096,
                                    position=[x - 0.5, y - 0.4, z + 1.8])
        for side in (1, -1):
            scene.add_point_light([x - 0.2, y + 0.9 * side, z + 1.4], [0.7, 0.7, 0.72], shadow=False)


def restyle_robot(links):
    """The robot's meshes come with one flat, over-shiny material. Make them read as painted metal and matte plastic."""
    for link in links:
        body = link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        for shape in body.render_shapes if body else []:
            for part in getattr(shape, "parts", [shape]):
                part.material.set_roughness(0.42)
                part.material.set_metallic(0.0)
                part.material.set_specular(0.5)
