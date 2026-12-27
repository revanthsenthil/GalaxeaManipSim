"""A robot as a tree of links that can be read from MuJoCo XML, URDF or USD meshes, edited, and written as one URDF.
Lengths in m, angles in rad. Every link's meshes are kept in the link's own frame."""
import copy
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import transforms3d as t3d
import trimesh

GREY = (0.6, 0.6, 0.6, 1.0)


def pose(xyz=(0, 0, 0), rpy=None, quat=None):
    m = np.eye(4)
    m[:3, 3] = xyz
    if rpy is not None:
        m[:3, :3] = t3d.euler.euler2mat(*rpy, "sxyz")
    if quat is not None:
        m[:3, :3] = t3d.quaternions.quat2mat(quat)
    return m


def turn(axis, angle):
    m = np.eye(4)
    m[:3, :3] = t3d.axangles.axangle2mat(axis, angle)
    return m


def frame(p, x, y):
    """Pose at p whose x axis is along x and y axis as close as possible to y."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.asarray(y, float) - (np.asarray(y, float) @ x) * x
    y /= np.linalg.norm(y)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([x, y, np.cross(x, y)], 1), p
    return m


@dataclass
class Link:
    name: str
    parent: str = None
    origin: np.ndarray = field(default_factory=lambda: np.eye(4))  # in the parent, with the joint at 0
    joint: str = None        # None: rigidly fixed to the parent
    kind: str = "fixed"      # revolute, prismatic or fixed
    axis: tuple = (0, 0, 1)
    limits: tuple = (0.0, 0.0)
    effort: float = 100.0
    velocity: float = 3.0
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # about com, link axes
    visuals: list = field(default_factory=list)      # (trimesh, rgba, roughness, metallic)
    collisions: list = field(default_factory=list)   # trimesh (its convex hull is used)

    def motion(self, q):
        if self.kind == "prismatic":
            return pose(np.asarray(self.axis, float) * q)
        return turn(self.axis, q) if self.kind == "revolute" else np.eye(4)


class Tree(dict):
    """Links by name, parents before children."""

    @property
    def root(self):
        return next(l.name for l in self.values() if l.parent is None)

    def joint(self, name):
        return next(l for l in self.values() if l.joint == name)

    def fk(self, q=None):
        """World pose of every link. q: {joint name: position}, 0 where missing."""
        q, out = q or {}, {}
        for l in self.values():
            out[l.name] = (out[l.parent] if l.parent else np.eye(4)) @ l.origin @ l.motion(q.get(l.joint, 0.0))
        return out

    def freeze(self, q):
        """Turn joints into rigid connections at these positions."""
        for name, value in q.items():
            l = self.joint(name)
            l.origin, l.joint, l.kind = l.origin @ l.motion(value), None, "fixed"
        return self

    def rename(self, links=lambda n: n, joints=lambda n: n):
        out = Tree()
        for l in self.values():
            l.name, l.parent, l.joint = links(l.name), links(l.parent) if l.parent else None, joints(l.joint) if l.joint else None
            out[l.name] = l
        return out

    def drop(self, name):
        """Remove a link and everything after it."""
        gone = {name}
        for l in list(self.values()):
            if l.parent in gone:
                gone.add(l.name)
        for n in gone:
            del self[n]
        return self

    def attach(self, other, parent, at=np.eye(4)):
        """Mount another robot's root on one of these links."""
        other = copy.deepcopy(other)
        for l in other.values():
            if l.name in self:
                raise ValueError(f"both robots have a link named {l.name}")
            if l.parent is None:
                l.parent, l.origin = parent, at @ l.origin
            self[l.name] = l
        return self

    def add(self, name, parent, origin=np.eye(4), **kw):
        self[name] = Link(name, parent, np.asarray(origin, float), **kw)
        return self[name]

    def paint(self, rule):
        """rule(link name, rgba) -> (rgba, roughness, metallic) or None to keep."""
        for l in self.values():
            l.visuals = [(m, *(rule(l.name, c) or (c, r, k))) for m, c, r, k in l.visuals]
        return self

    # ---- writing ----
    def write(self, folder, name):
        folder = Path(folder)
        (folder / "meshes").mkdir(parents=True, exist_ok=True)
        robot = ElementTree.Element("robot", name=name)
        text = lambda v: " ".join(f"{float(x):.7g}" for x in v)  # noqa: E731

        def put_origin(parent, m):
            ElementTree.SubElement(parent, "origin", xyz=text(m[:3, 3]), rpy=text(t3d.euler.mat2euler(m[:3, :3], "sxyz")))
        for l in self.values():
            e = ElementTree.SubElement(robot, "link", name=l.name)
            mass = max(l.mass, 0.001)
            inertia = l.inertia if l.mass > 0.001 else np.eye(3) * 1e-6
            i = ElementTree.SubElement(e, "inertial")
            put_origin(i, pose(l.com))
            ElementTree.SubElement(i, "mass", value=f"{mass:.6g}")
            ElementTree.SubElement(i, "inertia", **{k: f"{inertia[a, b]:.6g}" for k, a, b in (
                ("ixx", 0, 0), ("ixy", 0, 1), ("ixz", 0, 2), ("iyy", 1, 1), ("iyz", 1, 2), ("izz", 2, 2))})
            if l.visuals:
                scene = trimesh.Scene()
                for k, (mesh, rgba, rough, metal) in enumerate(l.visuals):
                    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
                    mesh.merge_vertices()
                    mesh = trimesh.graph.smooth_shade(mesh, angle=0.6)
                    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                        baseColorFactor=[*np.clip(rgba[:3], 0, 1), 1.0], roughnessFactor=rough, metallicFactor=metal))
                    scene.add_geometry(mesh, node_name=f"v{k}", geom_name=f"v{k}")
                scene.export(folder / "meshes" / f"{l.name}.glb")
                v = ElementTree.SubElement(e, "visual")
                ElementTree.SubElement(ElementTree.SubElement(v, "geometry"), "mesh", filename=f"meshes/{l.name}.glb")
            for k, mesh in enumerate(l.collisions):
                hull = mesh.convex_hull
                if len(hull.faces) > 250:  # PhysX allows 256 faces per hull
                    hull = trimesh.convex.convex_hull(trimesh.sample.sample_surface_even(hull, 110, seed=0)[0])
                file = f"meshes/{l.name}_c{k}.stl"
                hull.export(folder / file)
                c = ElementTree.SubElement(e, "collision")
                ElementTree.SubElement(ElementTree.SubElement(c, "geometry"), "mesh", filename=file)
        for l in self.values():
            if l.parent is None:
                continue
            j = ElementTree.SubElement(robot, "joint", name=l.joint or f"{l.name}_fixed", type=l.kind)
            put_origin(j, l.origin)
            ElementTree.SubElement(j, "parent", link=l.parent)
            ElementTree.SubElement(j, "child", link=l.name)
            if l.kind != "fixed":
                ElementTree.SubElement(j, "axis", xyz=text(l.axis))
                ElementTree.SubElement(j, "limit", lower=f"{l.limits[0]:.6g}", upper=f"{l.limits[1]:.6g}",
                                       effort=f"{l.effort:.6g}", velocity=f"{l.velocity:.6g}")
        ElementTree.indent(robot)
        ElementTree.ElementTree(robot).write(folder / "robot.urdf")
        return folder / "robot.urdf"


# ---- reading ----
def read_mjcf(path):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(path))
    kinds = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere"}
    tree, clean = Tree(), lambda n: n.split("/")[-1]
    shift = np.zeros((m.nbody, 3))  # a hinge may sit away from its body's origin: move the link's frame onto it
    for b in range(1, m.nbody):
        parent = int(m.body_parentid[b])
        l = Link(clean(m.body(b).name), clean(m.body(parent).name) if parent else None, pose(m.body_pos[b], quat=m.body_quat[b]))
        if m.body_jntnum[b]:
            j = int(m.body_jntadr[b])
            assert m.body_jntnum[b] == 1, l.name
            shift[b] = m.jnt_pos[j]
            l.joint, l.axis, l.limits = clean(m.joint(j).name), tuple(m.jnt_axis[j]), tuple(m.jnt_range[j])
            l.kind = "prismatic" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute"
        l.origin = pose(-shift[parent]) @ l.origin @ pose(shift[b])
        l.mass, l.com = float(m.body_mass[b]), m.body_ipos[b] - shift[b]
        r = t3d.quaternions.quat2mat(m.body_iquat[b])
        l.inertia = r @ np.diag(m.body_inertia[b]) @ r.T
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            size, kind = m.geom_size[g], int(m.geom_type[g])
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                d = int(m.geom_dataid[g])
                va, vn, fa, fn = m.mesh_vertadr[d], m.mesh_vertnum[d], m.mesh_faceadr[d], m.mesh_facenum[d]
                mesh = trimesh.Trimesh(m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn], process=False)
            elif kinds.get(kind) == "box":
                mesh = trimesh.creation.box(2 * size)
            elif kinds.get(kind) == "sphere":
                mesh = trimesh.creation.icosphere(2, size[0])
            elif kinds.get(kind) == "capsule":
                mesh = trimesh.creation.capsule(2 * size[1], size[0], count=[12, 12])
                mesh.apply_translation(-mesh.bounds.mean(0))
            elif kinds.get(kind) == "cylinder":
                mesh = trimesh.creation.cylinder(size[0], 2 * size[1], sections=24)
            else:
                continue
            mesh.apply_transform(pose(m.geom_pos[g] - shift[b], quat=m.geom_quat[g]))
            if m.geom_group[g] >= 3 or (m.geom_contype[g] and m.geom_group[g] != 2):
                l.collisions.append(mesh)
            else:
                mat = int(m.geom_matid[g])
                rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
                l.visuals.append((mesh, tuple(rgba), 0.42, 0.0))
        tree[l.name] = l
    return tree


def read_urdf(path, mesh_dir=None, load=None):
    """load(filename) -> [(trimesh, rgba)] overrides how mesh files are found."""
    path, root = Path(path), ElementTree.parse(path).getroot()
    colors = {m.get("name"): m.find("color") for m in root.findall("material")}

    def nums(e, key, default):
        return [float(x) for x in e.get(key).split()] if e is not None and e.get(key) else list(default)

    def origin(e):
        o = e.find("origin")
        return pose(nums(o, "xyz", (0, 0, 0)), rpy=nums(o, "rpy", (0, 0, 0)))

    def read_mesh(name, scale):
        if load:
            return load(name)
        file = (Path(mesh_dir) / name.split("/")[-1]) if mesh_dir else path.parent.parent / name
        scene = trimesh.load(file, force="scene")
        out = []
        for node in scene.graph.nodes_geometry:
            t, geom = scene.graph[node]
            mesh = scene.geometry[geom].copy()
            material = getattr(mesh.visual, "material", None)
            rgba = getattr(material, "main_color", None)
            mesh.apply_transform(t)
            mesh.apply_scale(scale)
            out.append((mesh, tuple(np.asarray(rgba, float) / 255) if rgba is not None and file.suffix.lower() != ".stl" else None))
        return out
    links = {}
    for e in root.findall("link"):
        l = Link(e.get("name"))
        if (i := e.find("inertial")) is not None:
            m = origin(i)
            v = {k: float(i.find("inertia").get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
            t = np.array([[v["ixx"], v["ixy"], v["ixz"]], [v["ixy"], v["iyy"], v["iyz"]], [v["ixz"], v["iyz"], v["izz"]]])
            l.mass, l.com, l.inertia = float(i.find("mass").get("value")), m[:3, 3], m[:3, :3] @ t @ m[:3, :3].T
        for tag in ("visual", "collision"):
            for v in e.findall(tag):
                g = v.find("geometry")[0]
                if g.tag == "mesh":
                    parts = read_mesh(g.get("filename"), nums(g, "scale", (1, 1, 1)))
                elif g.tag == "box":
                    parts = [(trimesh.creation.box(nums(g, "size", ())), None)]
                elif g.tag == "cylinder":
                    parts = [(trimesh.creation.cylinder(float(g.get("radius")), float(g.get("length")), sections=24), None)]
                else:
                    parts = [(trimesh.creation.icosphere(2, float(g.get("radius"))), None)]
                mat = v.find("material")
                color = None if mat is None else mat.find("color") if mat.find("color") is not None else colors.get(mat.get("name"))
                for mesh, rgba in parts:
                    mesh.apply_transform(origin(v))
                    if tag == "collision":
                        l.collisions.append(mesh)
                    else:
                        l.visuals.append((mesh, rgba or tuple(nums(color, "rgba", GREY)), 0.42, 0.0))
        links[l.name] = l
    mimics = {}
    for e in root.findall("joint"):
        l = links[e.find("child").get("link")]
        l.parent, l.origin = e.find("parent").get("link"), origin(e)
        if e.get("type") in ("revolute", "prismatic", "continuous"):
            l.joint, l.kind = e.get("name"), e.get("type").replace("continuous", "revolute")
            l.axis = tuple(nums(e.find("axis"), "xyz", (1, 0, 0)))
            lim = e.find("limit")
            if lim is not None:
                l.limits = (float(lim.get("lower", -3.14)), float(lim.get("upper", 3.14)))
                l.effort, l.velocity = float(lim.get("effort", 100)), float(lim.get("velocity", 3))
            if (mi := e.find("mimic")) is not None:
                mimics[l.joint] = (mi.get("joint"), float(mi.get("multiplier", 1)), float(mi.get("offset", 0)))
    tree, todo = Tree(), [l for l in links.values() if l.parent is None]
    while todo:  # parents first
        l = todo.pop(0)
        tree[l.name] = l
        todo += [c for c in links.values() if c.parent == l.name]
    tree.mimics = mimics
    return tree


def usd_meshes(path, prefix="/visuals/", only=""):
    """{link name: [(trimesh in the link's frame, rgba)]} from the prims <prefix><link>/... of a USD file."""
    from pxr import Tf, Usd, UsdGeom, UsdShade  # noqa: F401
    stage, cache, out = Usd.Stage.Open(str(path)), UsdGeom.XformCache(), {}

    def color(prim):
        rel = prim.GetRelationship("material:binding")
        for target in rel.GetTargets() if rel else []:
            for shader in Usd.PrimRange(stage.GetPrimAtPath(target)):
                for key in ("inputs:diffuse_color_constant", "inputs:diffuse_tint", "inputs:diffuseColor", "inputs:base_color"):
                    a = shader.GetAttribute(key)
                    if a and a.Get() is not None:
                        return (*map(float, list(a.Get())[:3]), 1.0)
        return None
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not str(prim.GetPath()).startswith(prefix):
            continue
        link = str(prim.GetPath())[len(prefix):].split("/")[0]
        if not link.startswith(only):
            continue
        mesh = UsdGeom.Mesh(prim)
        counts, index = np.array(mesh.GetFaceVertexCountsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get())
        points = np.array(mesh.GetPointsAttr().Get(), float)
        m = np.array(cache.GetLocalToWorldTransform(prim)).T
        points = points @ m[:3, :3].T + m[:3, 3]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])

        def triangles(faces):
            faces, out = np.asarray(faces), []
            for k in range(1, counts[faces].max() - 1):  # fan around each face's first corner
                s = starts[faces[counts[faces] > k + 1]]
                out.append(np.stack([index[s], index[s + k], index[s + k + 1]], 1))
            return np.concatenate(out)
        base, left = color(prim) or color(prim.GetParent()), np.ones(len(counts), bool)
        for sub in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
            faces = np.array(sub.GetIndicesAttr().Get())
            if len(faces):
                left[faces] = False
                part = trimesh.Trimesh(points, triangles(faces), process=False)
                part.remove_unreferenced_vertices()
                out.setdefault(link, []).append((part, color(sub.GetPrim()) or base))
        if left.any():
            part = trimesh.Trimesh(points, triangles(np.nonzero(left)[0]), process=False)
            part.remove_unreferenced_vertices()
            out.setdefault(link, []).append((part, base))
    return out
