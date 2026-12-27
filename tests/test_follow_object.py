import cv2
import numpy as np
from test_picked_object import CAN, MATRIX, cameras, outline

from hdr.kinematics.transforms import make_transform, vector_to_rotation
from hdr.vision.fit_box import box_from_outlines
from hdr.vision.fit_cylinder import hand_cover
from hdr.vision.follow_object import follow, rigid_motion
from hdr.vision.triangulate import project

SIZE = np.array([0.12, 0.06, 0.10])


def test_rigid_motion():
    points = np.random.default_rng(0).normal(size=(21, 3))
    motion = make_transform(vector_to_rotation([0.3, -0.5, 0.2]), (0.1, 0.2, 0.3))
    np.testing.assert_allclose(rigid_motion(points, points @ motion[:3, :3].T + motion[:3, 3]), motion, atol=1e-9)


def test_follows_a_lifted_object_that_swings_in_the_hand():
    matrices, places = cameras()
    corners = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)]) * SIZE + CAN
    motions, hands, masks = [], [], [[], [], []]
    fingers = CAN + np.random.default_rng(1).normal(scale=0.015, size=(21, 3)) + [0, 0, 0.06]
    for t in np.linspace(0, 1, 9):
        about = make_transform(position=CAN)
        swing = about @ make_transform(vector_to_rotation([0.5 * t, 0, 0.2 * t]), (0.05 * t, 0, 0.15 * t)) @ np.linalg.inv(about)
        motions.append(swing)
        hands.append(fingers + [0.05 * t, 0, 0.15 * t])  # the hand itself does not turn
        for camera, place in enumerate(places):
            seen = project(corners @ swing[:3, :3].T + swing[:3, 3], MATRIX, place)
            mask = cv2.fillConvexPoly(np.zeros((480, 640), np.uint8), cv2.convexHull(np.round(seen).astype(np.int32)), 1)
            masks[camera].append(mask.astype(bool) & ~hand_cover(project(hands[-1], MATRIX, place), mask.shape))
    masks = np.array(masks)
    first = [outline(place, CAN, SIZE) for place in places]  # nothing in front of it yet
    found = follow(box_from_outlines(first, matrices, places), masks, np.array(hands), matrices, places)
    for ours, truth in zip(found, motions, strict=True):
        assert np.linalg.norm((ours - truth) @ np.append(CAN, 1)) < 0.006
        assert np.degrees(np.arccos(np.clip((np.trace(ours[:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1))) < 5
