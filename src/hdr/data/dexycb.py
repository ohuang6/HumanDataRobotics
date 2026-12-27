"""Read DexYCB clips: a person picks up one object, filmed by 8 fixed cameras.

Everything is returned in the table frame: the origin is a marker on the table and z points up.
DexYCB is licensed CC BY-NC 4.0 and shows people's faces, so it must never be committed.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hdr.kinematics.transforms import invert
from hdr.sim.scene import REPO_ROOT

DEXYCB = REPO_ROOT / "data/dexycb"
SOUP_CAN = 4  # DexYCB's number for the tomato soup can
FRAMES_PER_SECOND = 30
CAMERA = "840412060917"  # any camera gives the same labels once they are in the table frame

# Rows of the hand joints
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 0, 4, 8, 12


@dataclass(frozen=True)
class Clip:
    name: str
    hand: np.ndarray  # (frames, 21, 3) joint positions; NaN while the hand is out of view
    object_pose: np.ndarray  # (frames, 4, 4) pose of the grasped object


class _Loader(yaml.SafeLoader):
    """The calibration files store matrices as Python tuples, which plain YAML does not know."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))


def _read_yaml(path: Path) -> dict:
    return yaml.load(path.read_text(), Loader=_Loader)


def _rotations(quaternions: np.ndarray) -> np.ndarray:
    """Rotation matrices from (x, y, z, w) quaternions, DexYCB's order."""
    x, y, z, w = (quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)).T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), -1, 0)


def clips_of(object_id: int, root: Path = DEXYCB) -> list[Path]:
    """Folders of every clip in which this object is the one picked up."""
    folders = []
    for path in sorted(root.glob("*-subject-*/*/meta.yml")):
        meta = _read_yaml(path)
        if meta["ycb_ids"][meta["ycb_grasp_ind"]] == object_id:
            folders.append(path.parent)
    return folders


def camera_poses(folder: Path, root: Path = DEXYCB) -> dict[str, np.ndarray]:
    """Where every camera was in a clip: 4x4 poses in the table frame, by serial number.

    "main" is the camera that DexYCB gives the object poses in.
    """
    meta = _read_yaml(folder / "meta.yml")
    extrinsics = _read_yaml(root / f"calibration/extrinsics_{meta['extrinsics']}/extrinsics.yml")["extrinsics"]
    # Each entry is the pose of a camera, or of the table marker, seen from the main camera
    from_main = {name: np.vstack([np.reshape(values, (3, 4)), [0, 0, 0, 1]]) for name, values in extrinsics.items()}
    table_from_main = invert(from_main.pop("apriltag"))
    return {"main": table_from_main} | {name: table_from_main @ pose for name, pose in from_main.items()}


def picked_poses(folder: Path, root: Path = DEXYCB) -> np.ndarray:
    """The answer key: (frames, 4, 4) pose of the object that gets picked up, in the table frame."""
    with np.load(folder / "pose.npz") as poses:
        tracked = poses["pose_y"][:, _read_yaml(folder / "meta.yml")["ycb_grasp_ind"]].astype(float)
    object_in_main = np.tile(np.eye(4), (len(tracked), 1, 1))
    object_in_main[:, :3, :3], object_in_main[:, :3, 3] = _rotations(tracked[:, :4]), tracked[:, 4:]
    return camera_poses(folder, root)["main"] @ object_in_main


def load_clip(folder: Path, root: Path = DEXYCB) -> Clip:
    meta = _read_yaml(folder / "meta.yml")
    poses = camera_poses(folder, root)
    table_from_camera = poses[CAMERA]

    def joints(frame: int) -> np.ndarray:
        with np.load(folder / CAMERA / f"labels_{frame:06d}.npz") as labels:
            return labels["joint_3d"][0].astype(float)

    with ThreadPoolExecutor(8) as pool:
        hand = np.array(list(pool.map(joints, range(meta["num_frames"]))))
    hand[hand[:, 0, 0] == -1] = np.nan  # DexYCB's mark for "no hand in view"
    hand = hand @ table_from_camera[:3, :3].T + table_from_camera[:3, 3]

    return Clip(folder.name, hand, picked_poses(folder, root))


OBJECTS = (  # DexYCB's objects, numbered from 1
    "master chef can, cracker box, sugar box, tomato soup can, mustard bottle, tuna can, pudding box, "
    "gelatin box, potted meat can, banana, pitcher, bleach bottle, bowl, mug, power drill, wood block, "
    "scissors, marker, large clamp, extra large clamp, foam brick"
).split(", ")


def picked_object(folder: Path) -> tuple[int, str]:
    """The answer key: number and name of the object that gets picked up."""
    meta = _read_yaml(folder / "meta.yml")
    number = meta["ycb_ids"][meta["ycb_grasp_ind"]]
    return number, OBJECTS[number - 1]


def model_points(name: str = "005_tomato_soup_can", root: Path = DEXYCB) -> np.ndarray:
    """Surface points of an object's scanned model, in the object's own frame."""
    return np.loadtxt(root / "models" / name / "points.xyz")


def camera_matrix(camera: str, root: Path = DEXYCB) -> np.ndarray:
    """Turns a point in the camera's frame into a pixel."""
    color = _read_yaml(root / f"calibration/intrinsics/{camera}_640x480.yml")["color"]
    return np.array([[color["fx"], 0, color["ppx"]], [0, color["fy"], color["ppy"]], [0, 0, 1]])


def load_images(folder: Path, camera: str) -> list[np.ndarray]:
    """One camera's pictures of a clip, in order."""
    return [np.array(Image.open(path).convert("RGB")) for path in sorted((folder / camera).glob("color_*.jpg"))]


def hand_labels(folder: Path, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """The answer key: labelled joints in this camera's frame and in pixels. NaN when out of view."""
    joints, pixels = [], []
    for path in sorted((folder / camera).glob("labels_*.npz")):
        with np.load(path) as labels:
            joints.append(labels["joint_3d"][0].astype(float))
            pixels.append(labels["joint_2d"][0].astype(float))
    joints, pixels = np.array(joints), np.array(pixels)
    missing = joints[:, 0, 0] == -1
    joints[missing], pixels[missing] = np.nan, np.nan
    return joints, pixels
