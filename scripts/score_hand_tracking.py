"""Track the hand in the soup can clips from one camera, and grade it against DexYCB's labels.

    .venv/bin/python scripts/score_hand_tracking.py

The tracker only gets that camera's pictures. The labels, made from all 8 cameras, are the answer
key. Also saves a picture with our joints in orange and the labelled ones in green, plus a graph of
the hand's distance from the camera, to outputs/human/hand_tracking.png.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import matplotlib
import numpy as np

from hdr.data.dexycb import (
    FRAMES_PER_SECOND,
    INDEX_TIP,
    MIDDLE_TIP,
    SOUP_CAN,
    THUMB_TIP,
    camera_matrix,
    clips_of,
    hand_labels,
    load_images,
)
from hdr.sim.scene import REPO_ROOT
from hdr.vision.hand_tracking import track_hand

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP]  # the joints that become the gripper
AHEAD = 6  # frames in 200 ms, the length of one action
BONES = [(0 if joint % 4 == 1 else joint - 1, joint) for joint in range(1, 21)]
OURS, LABELS = "#e8590c", "#2b8a3e"


def score(ours: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Typical (median) errors in mm of the grasp point, which is the average of the fingertips."""
    a, b = ours[:, TIPS].mean(axis=1), labels[:, TIPS].mean(axis=1)
    error = a - b
    line_of_sight = b / np.linalg.norm(b, axis=1, keepdims=True)
    along = (error * line_of_sight).sum(axis=1)
    sideways = np.linalg.norm(error - along[:, None] * line_of_sight, axis=1)
    moves = np.linalg.norm((a[AHEAD:] - a[:-AHEAD]) - (b[AHEAD:] - b[:-AHEAD]), axis=1)
    return {
        "total": np.nanmedian(np.linalg.norm(error, axis=1)) * 1000,
        "sideways": np.nanmedian(sideways) * 1000,
        "distance": np.nanmedian(np.abs(along)) * 1000,
        "200 ms move": np.nanmedian(moves) * 1000,
    }


def at_true_distance(ours: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """What we would get if only the distance were corrected. Uses the answer key: for grading only."""
    scale = labels[:, TIPS, 2].mean(axis=1) / ours[:, TIPS, 2].mean(axis=1)
    return ours * scale[:, None, None]


def process(folder, camera):
    return track_hand(load_images(folder, camera), camera_matrix(camera)), hand_labels(folder, camera)


def draw(folders, results, camera) -> None:
    figure, axes = plt.subplots(2, len(folders), figsize=(4 * len(folders), 6.4), layout="constrained")
    for column, (folder, ((ours, our_pixels), (labels, label_pixels))) in enumerate(zip(folders, results, strict=True)):
        frame = 34
        top, bottom = axes[:, column]
        top.imshow(load_images(folder, camera)[frame])
        for pixels, color in ((label_pixels[frame], LABELS), (our_pixels[frame], OURS)):
            for a, b in BONES:
                top.plot(*pixels[[a, b]].T, color=color, linewidth=1.5)
        middle = np.nanmean(label_pixels[frame], axis=0)
        top.set(xlim=(middle[0] - 90, middle[0] + 90), ylim=(middle[1] + 70, middle[1] - 70), xticks=[], yticks=[])
        top.set_title(f"Clip {column + 1}")
        seconds = np.arange(len(ours)) / FRAMES_PER_SECOND
        bottom.plot(seconds, labels[:, TIPS, 2].mean(axis=1), color=LABELS, linewidth=2, label="Labels (8 cameras)")
        bottom.plot(seconds, ours[:, TIPS, 2].mean(axis=1), color=OURS, linewidth=2, label="Ours (1 camera)")
        bottom.set(xlabel="Seconds", ylim=(0.3, 1.6))
        bottom.grid(alpha=0.25)
        bottom.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_ylabel("Hand's distance from camera (m)")
    axes[1, 0].legend(frameon=False, loc="lower left")
    path = REPO_ROOT / "outputs/human/hand_tracking.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="836212060125", help="serial number of the camera to use")
    args = parser.parse_args()

    folders = clips_of(SOUP_CAN)
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(partial(process, camera=args.camera), folders))

    print("\nTypical error of the grasp point, in mm")
    print("clip              found   total  sideways  distance  200 ms move | if the distance were right: total  200 ms move")
    for folder, ((ours, _), (labels, _)) in zip(folders, results, strict=True):
        labelled, found = ~np.isnan(labels[:, 0, 0]), ~np.isnan(ours[:, 0, 0])
        if (labelled & found).sum() <= AHEAD:
            print(f"{folder.name}  {(labelled & found).sum():2d}/{labelled.sum()}   too few frames to grade")
            continue
        s, best = score(ours, labels), score(at_true_distance(ours, labels), labels)
        print(
            f"{folder.name}  {(labelled & found).sum():2d}/{labelled.sum()} {s['total']:7.0f} {s['sideways']:9.0f}"
            f" {s['distance']:9.0f} {s['200 ms move']:12.0f} | {best['total']:33.0f} {best['200 ms move']:12.0f}"
        )
    draw(folders, results, args.camera)
