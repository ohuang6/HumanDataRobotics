"""Real objects for the simulator, from the 3D scans that come with DexYCB, and more from the same makers.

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
    "large clamp": ("051_large_clamp", 0.125),
    "extra large clamp": ("052_extra_large_clamp", 0.202),
    "foam brick": ("061_foam_brick", 0.028),
}
# The rest of the YCB objects that are one solid piece. None is in the human videos, so they only test
MORE_SCANS = {
    "strawberry": ("012_strawberry", 0.018),
    "apple": ("013_apple", 0.068),
    "lemon": ("014_lemon", 0.029),
    "peach": ("015_peach", 0.033),
    "pear": ("016_pear", 0.049),
    "orange": ("017_orange", 0.047),
    "plum": ("018_plum", 0.025),
    "spray bottle": ("022_windex_bottle", 1.022),
    "sponge": ("026_sponge", 0.0062),
    "fork": ("030_fork", 0.034),
    "spoon": ("031_spoon", 0.030),
    "knife": ("032_knife", 0.031),
    "spatula": ("033_spatula", 0.0515),
    "padlock": ("038_padlock", 0.304),
    "wrench": ("042_adjustable_wrench", 0.252),
    "phillips screwdriver": ("043_phillips_screwdriver", 0.097),
    "flat screwdriver": ("044_flat_screwdriver", 0.0984),
    "hammer": ("048_hammer", 0.665),
    "medium clamp": ("050_medium_clamp", 0.059),
    "soccer ball": ("053_mini_soccer_ball", 0.123),
    "softball": ("054_softball", 0.191),
    "baseball": ("055_baseball", 0.148),
    "tennis ball": ("056_tennis_ball", 0.058),
    "racquetball": ("057_racquetball", 0.041),
    "golf ball": ("058_golf_ball", 0.046),
    "rubiks cube": ("077_rubiks_cube", 0.094),
}
HOLLOW = ("pitcher", "bowl", "mug")  # solid in our simulator, so their rims and handles cannot be gripped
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
