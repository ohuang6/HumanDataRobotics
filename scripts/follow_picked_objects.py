"""Follow each object that scripts/find_picked_objects.py found while the person lifts it.

    .venv/bin/python scripts/follow_picked_objects.py           # all clips, about 50 minutes the first time
    .venv/bin/python scripts/follow_picked_objects.py --grade   # only grade what is there already

Can be stopped and started again: finished clips are kept in data/followed/. DexYCB's labels are only
used at the end, to grade the answers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from find_picked_objects import EMPTIED, HANDS, PICKED
from PIL import Image

from hdr.data.dexycb import DEXYCB, camera_matrix, camera_poses, picked_object, picked_poses
from hdr.sim.scene import REPO_ROOT
from hdr.vision.find_grab import hand_in_3d
from hdr.vision.fit_box import box_from_outlines
from hdr.vision.follow_object import follow
from hdr.vision.reconstruct import CAMERAS

FOLLOWED = REPO_ROOT / "data/followed"
BEFORE, AFTER, EVERY = 4, 30, 2  # look from this many frames before the grab to this many after, at every 2nd
WORKERS = 4


def usable(folder: Path) -> bool:
    path = PICKED / f"{folder.name}.npz"
    if not path.exists():
        return False
    with np.load(path) as saved:
        return "changed" in saved and saved["changed"].min() >= EMPTIED


def save_outlines(folder: Path) -> None:
    """The object's outline in every camera, for the first picture and those around the grab."""
    from hdr.vision.object_masks import track_masks  # slow to load

    path = FOLLOWED / f"{folder.name}.npz"
    if path.exists():
        return
    with np.load(PICKED / f"{folder.name}.npz") as saved:
        outlines, grab = np.unpackbits(saved["masks"], axis=-1).astype(bool), int(saved["frame"])
    pictures = [sorted((folder / camera).glob("color_*.jpg")) for camera in CAMERAS]
    frames = [0, *range(max(grab - BEFORE, 1), min(grab + AFTER + 1, len(pictures[0])), EVERY)]
    masks = [
        track_masks([np.array(Image.open(files[i]).convert("RGB")) for i in frames], outline=outline)
        for files, outline in zip(pictures, outlines, strict=True)
    ]
    np.savez_compressed(path, masks=np.packbits(masks, axis=-1), frames=frames, grab=grab)


def locate(folder: Path):
    """The object's box, the frames looked at, and how it had moved by each of them."""
    poses = camera_poses(folder)
    matrices, places = [camera_matrix(c) for c in CAMERAS], [poses[c] for c in CAMERAS]
    with np.load(HANDS / f"{folder.name}.npz") as saved:
        hand = hand_in_3d(saved["hands"].astype(float), matrices, places)
    with np.load(FOLLOWED / f"{folder.name}.npz") as saved:
        masks, frames = np.unpackbits(saved["masks"], axis=-1).astype(bool), saved["frames"]
    box = box_from_outlines(masks[:, 0], matrices, places)
    return box, frames, follow(box, masks, hand[frames], matrices, places)


def grade(folder: Path) -> tuple[str, float, float]:
    """Typical error of the motion after the first picture: millimetres at the box's middle, and degrees."""
    box, frames, motions = locate(folder)
    truth = picked_poses(folder)[frames]
    truth = truth @ np.linalg.inv(truth[0])
    middle = np.append(box.centre, 1)
    off = np.linalg.norm(((motions - truth) @ middle)[:, :3], axis=1) * 1000
    # Compare where the longest side points: spinning a can about its own axis cannot be seen
    ours, theirs = motions[:, :3, :3] @ box.axes[:, 0], truth[:, :3, :3] @ box.axes[:, 0]
    turned = np.degrees(np.arccos(np.clip(np.abs((ours * theirs).sum(axis=1)), 0, 1)))
    return picked_object(folder)[1], float(np.median(off[1:])), float(np.median(turned[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grade", action="store_true", help="do not look at more videos")
    args = parser.parse_args()
    clips = [path.parent for path in sorted(DEXYCB.glob("*-subject-*/*/meta.yml")) if usable(path.parent)]
    if not clips:
        parser.error("nothing to follow. Is the SSD plugged in? Then run scripts/find_picked_objects.py first.")
    FOLLOWED.mkdir(parents=True, exist_ok=True)
    if not args.grade:
        for number, clip in enumerate(clips, 1):
            save_outlines(clip)
            if number % 10 == 0:
                print(f"{number} of {len(clips)} clips", flush=True)

    done = [clip for clip in clips if (FOLLOWED / f"{clip.name}.npz").exists()]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(grade, done))
    errors = np.array([result[1:] for result in results])
    print(f"\nTypical error while the object is lifted, over {len(done)} clips")
    for name, column in (("position, mm", errors[:, 0]), ("long side, degrees", errors[:, 1])):
        print(f"  {name:20s} median {np.median(column):4.1f}   9 in 10 clips under {np.percentile(column, 90):4.1f}")
    for name in sorted({result[0] for result in results}):
        mine = np.array([result[1:] for result in results if result[0] == name])
        print(f"  {name:20s} {len(mine):2d} clips  {np.median(mine[:, 0]):5.1f} mm  {np.median(mine[:, 1]):5.1f} degrees")
