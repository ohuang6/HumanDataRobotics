"""The picked-up object as a cloud of 3D points, from a video's depth pictures.

The first picture of each camera, before the person comes: the pixels inside the object's outline
become 3D points, and the cameras' points are put together. Nothing is left out to make it look
like what the robot sees. The robot's own cloud comes from depth_box.py.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from hdr.data.dexycb import camera_matrix, camera_poses
from hdr.kinematics.transforms import invert
from hdr.sim.scene import REPO_ROOT
from hdr.vision.fit_box import main_cluster, main_part, smooth_depth
from hdr.vision.live import point_cloud
from hdr.vision.picked import FOLLOWED, load_pickup
from hdr.vision.reconstruct import CAMERAS

CLOUDS = REPO_ROOT / "data/clouds"
KEPT = 2048  # points per object


def cloud_from_video(folder: Path) -> np.ndarray:
    """(KEPT, 3) seen from the middle of the object's box, so that the points can move along with it."""
    with np.load(FOLLOWED / f"{folder.name}.npz") as saved:
        outlines = np.unpackbits(saved["masks"][:, 0], axis=-1).astype(bool)
    places, points = camera_poses(folder), []
    for camera, outline in zip(CAMERAS, outlines, strict=True):
        depth = np.array(Image.open(folder / camera / "aligned_depth_to_color_000000.png")) / 1000
        depth, good = smooth_depth(depth, main_part(outline).astype(bool))
        points.append(point_cloud(depth, good, camera_matrix(camera)) @ places[camera][:3, :3].T + places[camera][:3, 3])
    points = main_cluster(np.concatenate(points))
    if len(points) < 100:
        raise ValueError(f"{folder.name}: the depth cameras hardly see the object")
    points = points[np.random.default_rng(0).choice(len(points), KEPT, replace=len(points) < KEPT)]
    seen_from_box = invert(load_pickup(folder)[0].object_pose[0])
    return points @ seen_from_box[:3, :3].T + seen_from_box[:3, 3]


def save_cloud(folder: Path) -> None:
    CLOUDS.mkdir(parents=True, exist_ok=True)
    np.save(CLOUDS / f"{folder.name}.npy", cloud_from_video(folder).astype(np.float32))


def load_cloud(folder: Path) -> np.ndarray:
    """Made from the video the first time."""
    if not (CLOUDS / f"{folder.name}.npy").exists():
        save_cloud(folder)
    return np.load(CLOUDS / f"{folder.name}.npy")
