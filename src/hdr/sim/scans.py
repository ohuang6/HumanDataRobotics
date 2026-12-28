"""Real objects for the simulator, from the 3D scans that come with DexYCB.

The body's own frame is the box around the object: its middle, with x along the longest side and z
along the shortest. So "where is the box" and "where is the object" are the same question.
"""

from pathlib import Path

import mujoco
import numpy as np

from hdr.kinematics.transforms import make_transform

# Folder and weight in kg, as published with the objects (Calli et al. 2015 and 2017)
SCANS = {
    "master chef can": ("002_master_chef_can", 0.414),
    "cracker box": ("003_cracker_box", 0.411),
    "sugar box": ("004_sugar_box", 0.514),
    "tomato soup can": ("005_tomato_soup_can", 0.349),
    "mustard bottle": ("006_mustard_bottle", 0.603),
    "tuna can": ("007_tuna_fish_can", 0.171),
    "pudding box": ("008_pudding_box", 0.187),
    "gelatin box": ("009_gelatin_box", 0.097),
    "potted meat can": ("010_potted_meat_can", 0.370),
    "banana": ("011_banana", 0.066),
    "pitcher": ("019_pitcher_base", 0.178),
    "bleach bottle": ("021_bleach_cleanser", 1.131),
    "bowl": ("024_bowl", 0.147),
    "mug": ("025_mug", 0.118),
    "power drill": ("035_power_drill", 0.895),
    "wood block": ("036_wood_block", 0.729),
    "scissors": ("037_scissors", 0.082),
    "marker": ("040_large_marker", 0.0158),
    "foam brick": ("061_foam_brick", 0.028),
}
SLICES = 8  # contacts need bulging shapes, so an object is cut into this many along its longest side
TEXTURE = "texture_small.png"  # made by scripts/prepare_scans.py


def scan_box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tightest upright box around a scan: its 4x4 pose in the scan's frame, and its sides, longest first."""
    turns = np.radians(np.arange(0, 90, 0.5))
    ways = np.stack([np.cos(turns), np.sin(turns)]), np.stack([-np.sin(turns), np.cos(turns)])
    lows, highs = (np.array([edge(points[:, :2] @ way, axis=0) for way in ways]) for edge in (np.min, np.max))
    best = np.argmin((highs - lows).prod(axis=0))
    low, high = (np.append(edge[:, best], z(points[:, 2])) for edge, z in ((lows, np.min), (highs, np.max)))
    axes = np.eye(3)
    axes[:2, 0], axes[:2, 1] = ways[0][:, best], ways[1][:, best]
    centre, order = axes @ (low + high) / 2, np.argsort(low - high, kind="stable")
    x, z = axes[:, order[0]], axes[:, order[2]]
    return make_transform(np.column_stack([x, np.cross(z, x), z]), centre), (high - low)[order]


def load_scan(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scan's surface points, and its box as `scan_box` gives it."""
    points = np.loadtxt(folder / "points.xyz")
    return points, *scan_box(points)


def add_scan(spec: mujoco.MjSpec, body, name: str, folder: Path, mass: float) -> None:
    """Give a body the look and the shape of a scanned object."""
    points, box, sizes = load_scan(folder)
    points = (points - box[:3, 3]) @ box[:3, :3]
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, box[:3, :3].T.ravel())

    spec.add_mesh(name=f"{name}_look", file=str(folder / "textured_simple.obj"), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.add_texture(name=f"{name}_look", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(folder / TEXTURE))
    material = spec.add_material(name=f"{name}_look")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_look"
    body.add_geom(
        name=f"{name}_look", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_look", material=f"{name}_look",
        pos=-box[:3, :3].T @ box[:3, 3], quat=quaternion, contype=0, conaffinity=0, mass=0, group=2,
    )  # fmt: skip

    cuts, overlap = np.linspace(-sizes[0] / 2, sizes[0] / 2, SLICES + 1), sizes[0] / SLICES / 4
    for i, (low, high) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        part = points[(points[:, 0] >= low - overlap) & (points[:, 0] <= high + overlap)]
        spec.add_mesh(name=f"{name}_{i}", uservert=part.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
        body.add_geom(
            name=f"{name}_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_{i}", mass=mass / SLICES,
            friction=[1.0, 0.01, 0.001], condim=6, group=3,
        )  # fmt: skip
