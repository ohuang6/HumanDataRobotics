"""Work out the hand and the can in 3D from three videos, and grade it against DexYCB's labels.

    .venv/bin/python scripts/reconstruct_clips.py          # about 13 minutes the first time
    .venv/bin/python scripts/reconstruct_clips.py --redo   # look at the videos again

What each camera saw is kept in data/seen/. The labels are only used for the grading at the end.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hdr.data.dexycb import SOUP_CAN, clips_of, load_clip, model_points
from hdr.retarget.hand_to_gripper import as_states, retarget
from hdr.retarget.replay import HALF_TURN, try_clip
from hdr.vision.reconstruct import CAMERAS, SEEN, load_seen


def saved(folder: Path) -> Path:
    return SEEN / f"{folder.name}.npz"


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees between two sets of rotations."""
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", a, b) - 1) / 2, -1, 1)))


def grade(folder: Path) -> tuple[dict[str, np.ndarray], str, str]:
    ours, labels, points = load_seen(folder), load_clip(folder), model_points()
    a, b = retarget(ours, points, point_down=False), retarget(labels, points, point_down=False)
    first = max(a.first_frame, b.first_frame)
    last = min(a.first_frame + len(a.poses), b.first_frame + len(b.poses))
    i, j = slice(first - a.first_frame, last - a.first_frame), slice(first - b.first_frame, last - b.first_frame)

    pa, pb, ca, cb = a.poses[i], b.poses[j], a.object_poses[i], b.object_poses[j]
    flipped = angle((pa @ HALF_TURN)[:, :3, :3], pb[:, :3, :3])  # swapping the two jaws changes nothing
    in_gripper = [np.einsum("nji,nj->ni", p[:, :3, :3], c[:, :3, 3] - p[:, :3, 3]) for p, c in ((pa, ca), (pb, cb))]
    if np.median(flipped) < np.median(angle(pa[:, :3, :3], pb[:, :3, :3])):
        in_gripper[0] = in_gripper[0] * [-1, -1, 1]
    errors = {
        "hand": np.linalg.norm(pa[:, :3, 3] - pb[:, :3, 3], axis=1) * 1000,
        "can": np.linalg.norm(ca[:, :3, 3] - cb[:, :3, 3], axis=1) * 1000,
        "can seen from gripper": np.linalg.norm(in_gripper[0] - in_gripper[1], axis=1) * 1000,
        "opening": np.abs(a.widths[i] - b.widths[j]) * 1000,
        "gripper turn": np.minimum(flipped, angle(pa[:, :3, :3], pb[:, :3, :3])),
        "can tilt": np.degrees(np.arccos(np.clip(np.abs((ca[:, :3, 2] * cb[:, :3, 2]).sum(1)), 0, 1))),
    }
    assert np.isfinite(as_states(a)).all()
    outcomes = []
    for clip in (ours, labels):
        result = try_clip(clip, points)
        outcomes.append(f"lifted {result.height * 100:.0f} cm" if result.lifted else result.how)
    return errors, *outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--redo", action="store_true", help="look at the videos again")
    args = parser.parse_args()

    folders = clips_of(SOUP_CAN)
    if not folders:
        parser.error("no DexYCB clips found in data/dexycb. Is the SSD plugged in?")
    SEEN.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        if args.redo or not saved(folder).exists():
            from hdr.vision.reconstruct import see  # slow to load, so only when needed

            print(f"Looking at {folder.name} ...", flush=True)
            masks, hands = zip(*(see(folder, camera) for camera in CAMERAS), strict=True)
            np.savez_compressed(saved(folder), masks=np.packbits(masks, axis=-1), hands=hands)

    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(grade, folders))
    names = list(results[0][0])
    print("\nTypical error (and the worst tenth) against the labels. Millimetres, then degrees")
    print("clip             " + "".join(f"{name:>23s}" for name in names) + "   robot copies ours / labels")
    rows = [(f.name, *r) for f, r in zip(folders, results, strict=True)]
    rows.append(("all", {n: np.concatenate([r[0][n] for r in results]) for n in names}, "", ""))
    for name, errors, ours, labels in rows:
        cells = "".join(f"{np.median(e):15.0f} ({np.percentile(e, 90):4.0f}) " for e in errors.values())
        print(f"{name:17s}{cells}   {ours} / {labels}")
