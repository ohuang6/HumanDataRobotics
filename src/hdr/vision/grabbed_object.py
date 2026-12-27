"""Outline whatever a hand is about to pick up, in every camera, without knowing what it is.

    1. The grab (find_grab.py) says where in 3D the object is. It was already there in the first
       picture, with no hand in front of it.
    2. Point SAM 2 at that spot in each camera's first picture. It answers with several outlines,
       such as the label, the whole can, or the can and its shadow.
    3. Keep the outlines, one per camera, that could all be the same solid thing.
    4. Check that the spot is empty at the end. If not, the object was never picked up.
"""

from functools import cache
from itertools import product

import numpy as np
import torch

from hdr.vision.object_masks import DEVICE, TRACKER
from hdr.vision.triangulate import project

VOXEL = 0.006  # metres; the space around the grab is cut into cubes of this size
REACH = 0.18  # metres to each side of the grab that an object may extend
TALLEST = 0.33  # metres
BLOCK = 8  # pixels; outlines are compared in blocks of this many
SMALLEST = 80  # pixels
CHANGED = 30  # how different a pixel's color must be, out of 255, to count as changed


@cache
def _load():
    from transformers import Sam2Model, Sam2Processor

    return Sam2Processor.from_pretrained(TRACKER), Sam2Model.from_pretrained(TRACKER).to(DEVICE).eval()


@torch.inference_mode()
def outlines_at(image: np.ndarray, points) -> list[tuple[np.ndarray, float]]:
    """SAM's outlines of the thing at some pixels, each with how sure it is (0 to 1)."""
    processor, model = _load()
    where = [[[[float(u), float(v)] for u, v in points]]]
    inputs = processor(images=image, input_points=where, input_labels=[[[1] * len(points)]], return_tensors="pt")
    sizes = inputs["original_sizes"]
    result = model(**inputs.to(DEVICE), multimask_output=True)
    masks = processor.post_process_masks(result.pred_masks.float().cpu(), sizes.cpu())[0][0].numpy().astype(bool)
    return list(zip(masks, result.iou_scores.float().cpu().numpy().ravel().tolist(), strict=True))


def _suggestions(image, point, camera_matrix, table_from_camera) -> list[tuple[np.ndarray, float]]:
    """Outlines for the grabbed spot, the spot halfway down to the table, and both together."""
    spots = np.array([point, point * [1, 1, 0.5]])
    at, below = project(spots, camera_matrix, table_from_camera)
    kept = []
    for points in ([at, below], [below], [at]):
        for mask, sure in outlines_at(image, points):
            same = any((mask & other).sum() > 0.95 * (mask | other).sum() for other, _ in kept)
            if mask.sum() >= SMALLEST and not same:
                kept.append((mask, sure))
    return kept


def agree(suggestions, point, camera_matrices, table_from_cameras) -> list[np.ndarray] | None:
    """One outline per camera, chosen so that they fit the same solid thing around `point`.

    Take one outline from each camera and keep the space that lies inside all of them. If they show
    the same thing, that space fills each outline completely. If one shows only the label, it
    cannot fill the others. SAM's own confidence decides between choices that fit equally well.
    """
    side = np.arange(-REACH, REACH, VOXEL)
    grid = np.meshgrid(point[0] + side, point[1] + side, np.arange(VOXEL / 2, TALLEST, VOXEL), indexing="ij")
    space = np.stack(grid, axis=-1).reshape(-1, 3)
    views = []
    for outlines, matrix, place in zip(suggestions, camera_matrices, table_from_cameras, strict=True):
        if not outlines:
            return None
        height, width = outlines[0][0].shape
        pixels = np.round(project(space, matrix, place)).astype(int)
        visible = ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
        u, v = np.clip(pixels, 0, [width - 1, height - 1]).T
        block = (v // BLOCK) * (width // BLOCK) + u // BLOCK
        view = []
        for mask, sure in outlines:
            blocks = mask.reshape(height // BLOCK, BLOCK, width // BLOCK, BLOCK).mean(axis=(1, 3)).ravel()
            view.append((mask, sure, visible & mask[v, u], blocks))
        views.append((view, block))

    def score(choice) -> float:
        inside = np.logical_and.reduce([one[2] for one in choice])
        filled = []
        for (_, _, _, blocks), (_, block) in zip(choice, views, strict=True):
            hit = np.zeros(len(blocks), dtype=bool)
            hit[block[inside]] = True
            filled.append(blocks[hit].sum() / blocks.sum())
        return min(filled) + float(np.mean([one[1] for one in choice]))

    best = max(product(*(view for view, _ in views)), key=score)
    return [one[0] for one in best]


def outline_grabbed(first_images, point, camera_matrices, table_from_cameras) -> list[np.ndarray] | None:
    """The grabbed object's outline in each camera's first picture. `point` is where the grab was."""
    cameras = list(zip(first_images, camera_matrices, table_from_cameras, strict=True))
    return agree([_suggestions(image, point, *camera) for image, *camera in cameras], point, camera_matrices, table_from_cameras)


def part_changed(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float:
    """How much of an outline (0 to 1) looks different in a later picture from the same camera."""
    difference = np.abs(before.astype(int) - after.astype(int)).max(axis=-1)
    return float((difference[mask] > CHANGED).mean())
