"""Watch people pick things up from a cluttered table, and outline what they picked. No names, no labels.

    .venv/bin/python scripts/find_picked_objects.py            # all clips, about 15 minutes the first time
    .venv/bin/python scripts/find_picked_objects.py --redo

What it finds is kept in data/hands/ and data/picked/. DexYCB knows which object was picked, and is
only used at the end, to grade the answers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from hdr.data.dexycb import DEXYCB, camera_matrix, camera_poses, load_images, picked_object
from hdr.sim.scene import REPO_ROOT
from hdr.vision.find_grab import find_grab, hand_in_3d
from hdr.vision.reconstruct import CAMERAS

HANDS, PICKED = REPO_ROOT / "data/hands", REPO_ROOT / "data/picked"
WORKERS = 4
EMPTIED = 0.25  # an object is gone if at least this much of its old place looks different in every camera
SAME = 0.7  # outlines that share this much (shared / either) count as the same thing


def save_hands(folder: Path) -> None:
    from hdr.vision.hand_tracking import find_hands  # slow to load

    path = HANDS / f"{folder.name}.npz"
    if not path.exists():
        found = np.array([find_hands(load_images(folder, camera)) for camera in CAMERAS], dtype=np.float32)
        np.savez_compressed(path, hands=found)


def save_picked(folder: Path) -> None:
    """The grab, the object's outlines, and how much of its place changed. An empty file if there was no pickup."""
    from hdr.vision.grabbed_object import outline_grabbed, part_changed  # slow to load

    path = PICKED / f"{folder.name}.npz"
    if path.exists():
        return
    poses = camera_poses(folder)
    matrices, places = [camera_matrix(c) for c in CAMERAS], [poses[c] for c in CAMERAS]
    with np.load(HANDS / f"{folder.name}.npz") as saved:
        grab = find_grab(hand_in_3d(saved["hands"].astype(float), matrices, places))
    if grab is None:
        return np.savez_compressed(path)
    pictures = [sorted((folder / camera).glob("color_*.jpg")) for camera in CAMERAS]
    first, last = ([np.array(Image.open(files[i]).convert("RGB")) for files in pictures] for i in (0, -1))
    masks = outline_grabbed(first, grab.point, matrices, places)
    if masks is None:
        return np.savez_compressed(path)
    changed = [part_changed(a, b, mask) for a, b, mask in zip(first, last, masks, strict=True)]
    np.savez_compressed(path, masks=np.packbits(masks, axis=-1), point=grab.point, frame=grab.frame, changed=changed)


def grade(folder: Path) -> dict:
    """Compare with DexYCB's own pixels for every object on the table."""
    picked, name = picked_object(folder)
    with np.load(PICKED / f"{folder.name}.npz") as saved:
        if "masks" not in saved:
            return {"clip": folder.name, "object": name, "kept": False, "right": False, "outlined": False, "changed": 0.0}
        masks, changed = np.unpackbits(saved["masks"], axis=-1).astype(bool), saved["changed"]
    shares, votes = [], []
    for camera, mask in zip(CAMERAS, masks, strict=True):
        with np.load(folder / camera / "labels_000000.npz") as labels:
            objects = labels["seg"]
        truth = objects == picked
        shares.append((mask & truth).sum() / (mask | truth).sum())
        votes.append(np.bincount(objects[mask]).argmax() == picked)
    return {
        "clip": folder.name,
        "object": name,
        "kept": min(changed) >= EMPTIED,
        "right": sum(votes) >= 2,
        "outlined": sum(share > SAME for share in shares) >= 2,
        "changed": min(changed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--redo", action="store_true", help="outline the objects again")
    args = parser.parse_args()
    clips = [path.parent for path in sorted(DEXYCB.glob("*-subject-*/*/meta.yml"))]
    if not clips:
        parser.error("no DexYCB clips found in data/dexycb. Is the SSD plugged in?")
    for folder in (HANDS, PICKED):
        folder.mkdir(parents=True, exist_ok=True)
    if args.redo:
        for path in PICKED.glob("*.npz"):
            path.unlink()

    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(save_hands, clips))
    for number, clip in enumerate(clips, 1):
        save_picked(clip)
        if number % 20 == 0:
            print(f"{number} of {len(clips)} clips", flush=True)

    results = [grade(clip) for clip in clips]
    kept = [r for r in results if r["kept"]]
    print(f"\nRight object: {sum(r['right'] for r in results)} of {len(results)} clips")
    print(f"Right object, and well outlined: {sum(r['outlined'] for r in results)} of {len(results)}")
    print(f"Passed the picked-up check: {len(kept)}. Of those, right {sum(r['right'] for r in kept)}, "
          f"well outlined {sum(r['outlined'] for r in kept)}")  # fmt: skip
    for name in sorted({r["object"] for r in results}):
        mine = [r for r in results if r["object"] == name]
        counts = [sum(r[key] for r in mine) for key in ("right", "outlined", "kept")]
        print(f"  {name:24s} right {counts[0]:2d}  well outlined {counts[1]:2d}  passed the check {counts[2]:2d}  of {len(mine)}")
