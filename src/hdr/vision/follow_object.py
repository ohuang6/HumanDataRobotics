"""Follow an object while a hand lifts it.

Its box was measured in the first picture, before the hand covered it. From then on only its pose
is unknown. The hand's motion gives a first guess, but fingers shift and objects swing, so the pose
is then adjusted until the box matches the object's outline in every camera. Pixels under the
hand count neither for nor against.
"""

import cv2
import numpy as np

from hdr.kinematics.transforms import make_transform, vector_to_rotation
from hdr.vision.fit_box import Box, climb, cropped, draw, main_part
from hdr.vision.fit_cylinder import hand_cover
from hdr.vision.triangulate import project

LEAST_SEEN = 150  # pixels of the object a camera must show, or it is not asked
STAY_CLOSE = 0.02  # overlap lost per cm, or per 6 degrees, away from the guess. Settles what outlines cannot
ROOM = 60  # pixels around the outline


def rigid_motion(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The 4x4 move and turn that best takes one set of points (n, 3) to the other."""
    a, b = before.mean(axis=0), after.mean(axis=0)
    U, _, V = np.linalg.svd((before - a).T @ (after - b))
    rotation = V.T @ np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T
    return make_transform(rotation, b - rotation @ a)


def _adjust(guess: np.ndarray, box: Box, views) -> tuple[float, np.ndarray]:
    """The motion near `guess` that matches the outlines best. Each view also has the hand's pixels."""
    middle = (guess @ np.append(box.centre, 1))[:3]
    corners = box.corners

    def motion(change) -> np.ndarray:
        turn = make_transform(vector_to_rotation(change[3:]))
        return make_transform(position=middle + change[:3]) @ turn @ make_transform(position=-middle) @ guess

    def score(change) -> float:
        pose = motion(change)
        overlaps = []
        for view, hidden in views:
            drawn = draw(corners @ pose[:3, :3].T + pose[:3, 3], view)
            drawn[hidden] = 0
            shared = cv2.countNonZero(drawn & view[0])
            overlaps.append(shared / max(view[1] + cv2.countNonZero(drawn) - shared, 1))
        away = np.linalg.norm(change[:3]) / 0.01 + np.linalg.norm(change[3:]) / 0.1
        return float(np.mean(overlaps)) - STAY_CLOSE * away

    best, change = climb(np.zeros(6), 0.01, score, (1, 1, 1, 10, 10, 10))
    return best, motion(change)


def follow(box: Box, masks, hand, camera_matrices, table_from_cameras) -> np.ndarray:
    """(frames, 4, 4) How the object has moved since the first picture.

    `masks` is (cameras, frames, h, w) and `hand` is (frames, 21, 3). Times a point of the object in
    the first picture, a motion gives that point now.
    """
    motions = [np.eye(4)]
    for frame in range(1, len(hand)):
        guesses = [motions[-1]]
        if not np.isnan(hand[frame - 1 : frame + 1]).any():
            guesses.append(rigid_motion(hand[frame - 1], hand[frame]) @ motions[-1])
        views = []
        for mask, matrix, place in zip(masks[:, frame], camera_matrices, table_from_cameras, strict=True):
            hidden = hand_cover(project(hand[frame], matrix, place), mask.shape)
            seen = main_part(mask & ~hidden)
            if seen.sum() < LEAST_SEEN:
                continue
            view = cropped(seen, matrix, place, ROOM)
            left, top = view[3]
            views.append((view, hidden[top : top + view[0].shape[0], left : left + view[0].shape[1]]))
        if len(views) < 2:  # too little to go on: trust the hand
            motions.append(guesses[-1])
            continue
        motions.append(max((_adjust(guess, box, views) for guess in guesses), key=lambda found: found[0])[1])
    return np.array(motions)
