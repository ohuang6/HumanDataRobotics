"""Find the can from the robot's own sensors: the wrist camera, its depth sensor and the joints.

    1. Color picture: which pixels are the can?             (the same detector as for human video)
    2. Depth at those pixels: a cloud of 3D points on the side of the can facing the camera.
    3. Fit a can-sized cylinder to that cloud and to the can's outline. The cloud alone is not
       enough: it is only the near side, so its middle is up to a can's radius too close.
    4. Camera to gripper: a fixed step, because the camera is bolted to the hand.
       Gripper to robot base: forward kinematics from the joint angles.

When the can is out of view, or too close for the depth sensor, we assume it stayed where it was,
or, if the jaws are holding it, that it moved with the gripper.
"""

import mujoco
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert, make_transform
from hdr.sim.scene import ACROSS_AIM, ACROSS_EYE, ACROSS_FOVY, CAMERA_AIM, CAMERA_EYE, CAMERA_FOVY, HAND_TO_TCP
from hdr.sim.sensors import HOLDING_FORCE, body_readings, camera_readings, depth_reading
from hdr.vision.fit_cylinder import (
    DIRECTIONS,
    best_fit,
    cylinder_outline,
    outline_misses,
    sideways,
    steadiness,
    visible_edge,
)

HEIGHT, WIDTH = 480, 640  # pixels, what common wrist cameras give
NEAREST = 0.07  # metres; closer than this a close-range depth sensor sees nothing
CLOUD_POINTS = 200
MM_PER_PIXEL = 2.0  # how many mm of depth error count as much as one pixel of outline error
MIN_EDGE, MIN_CLOUD = 15, 30  # with fewer points than this, do not trust the picture


def _matrix(fovy: float) -> np.ndarray:
    focal = HEIGHT / 2 / np.tan(np.radians(fovy) / 2)
    return np.array([[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]])


def _pose(eye, aim, up) -> np.ndarray:
    """A camera's 4x4 pose. Its axes: x right, y down, z into the picture. `up` is where the picture's top points."""
    z = (aim - eye) / np.linalg.norm(aim - eye)
    y = -np.array(up, dtype=float)
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    return make_transform(np.column_stack([np.cross(y, z), y, z]), eye)


WRIST_CAMERA_MATRIX, ACROSS_CAMERA_MATRIX = _matrix(CAMERA_FOVY), _matrix(ACROSS_FOVY)
GRIPPER_FROM_CAMERA = make_transform(position=(0, 0, -HAND_TO_TCP)) @ _pose(CAMERA_EYE, CAMERA_AIM, (1, 0, 0))
BASE_FROM_ACROSS = _pose(ACROSS_EYE, ACROSS_AIM, (0, 0, 1))


def point_cloud(depth: np.ndarray, mask: np.ndarray, camera_matrix: np.ndarray = WRIST_CAMERA_MATRIX) -> np.ndarray:
    """3D points (n, 3) in the camera's frame for the pixels in the mask. `depth` is in metres."""
    v, u = np.nonzero(mask & (depth >= NEAREST))
    z = depth[v, u]
    x = (u - camera_matrix[0, 2]) / camera_matrix[0, 0] * z
    y = (v - camera_matrix[1, 2]) / camera_matrix[1, 1] * z
    return np.column_stack([x, y, z])


def distance_to_surface(points: np.ndarray, centre, axis, radius: float, height: float) -> np.ndarray:
    """How far points are outside (+) or inside (-) a cylinder, in metres."""
    offset = points - centre
    along = offset @ axis
    beyond_side = np.linalg.norm(offset - along[:, None] * axis, axis=1) - radius
    beyond_end = np.abs(along) - height / 2
    outside = np.hypot(np.maximum(beyond_side, 0), np.maximum(beyond_end, 0))
    return outside + np.minimum(np.maximum(beyond_side, beyond_end), 0)


def in_front_of(mask: np.ndarray, depth: np.ndarray, reach: int = 4) -> np.ndarray:
    """Pixels near something that is closer to the camera than the can, such as a finger.

    The mask's edge there is the finger's edge, not the can's.
    """
    import cv2

    square = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    # The can's own depth, spread a few pixels past its edge
    nearest_can = cv2.erode(np.where(mask, depth, 9.0).astype(np.float32), square)
    blocker = ~mask & (nearest_can < 9.0) & (depth < nearest_can - 0.002)
    return cv2.dilate(blocker.astype(np.uint8), square).astype(bool)


class WristCamera:
    """The robot's own sensors. `depth_noise` is the depth sensor's error as a fraction of the distance."""

    def __init__(self, model, depth_noise: float = 0.0, seed: int = 0):
        self.model, self.depth_noise = model, depth_noise
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.rng = np.random.default_rng(seed)

    def _noisy(self, millimetres: np.ndarray) -> np.ndarray:
        return millimetres / 1000 * (1 + self.depth_noise * self.rng.normal(size=(HEIGHT, WIDTH)))

    def read_across(self, data: mujoco.MjData) -> np.ndarray:
        """Depth in metres from the fixed camera across the table."""
        return self._noisy(depth_reading(self.renderer, data, "across"))

    def read_sensors(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Color picture, depth in metres, gripper pose, and whether the jaws are holding something."""
        sensed, seen = body_readings(self.model, data), camera_readings(self.renderer, data)
        depth = self._noisy(seen["wrist_depth"])
        return seen["wrist_image"], depth, forward_kinematics(sensed["joint_angles"]), sensed["grip_force"] > HOLDING_FORCE


class CanFinder(WristCamera):
    """Call it with the simulation's `data` to get the can's centre and axis in the robot's frame.

    `find_mask(image)` says which pixels are the can. Only sensor readings are used, never the
    simulator's answer.
    """

    def __init__(self, model, radius, height, find_mask, depth_noise: float = 0.0, seed: int = 0):
        super().__init__(model, depth_noise, seed)
        self.size, self.find_mask = (radius, height), find_mask
        self.base_from_can = self.last_gripper = None
        self.saw_it = False  # whether the last answer came from the picture or was carried over

    def __call__(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return self.locate(*self.read_sensors(data))

    def locate(self, image, depth, gripper, holding) -> tuple[np.ndarray, np.ndarray]:
        mask = self.find_mask(image)
        camera = gripper @ GRIPPER_FROM_CAMERA
        cloud = point_cloud(depth, mask)
        cloud = cloud[self.rng.permutation(len(cloud))[:CLOUD_POINTS]] @ camera[:3, :3].T + camera[:3, 3]
        edge = visible_edge(mask, in_front_of(mask, depth))
        self.saw_it = len(edge) >= MIN_EDGE and len(cloud) >= MIN_CLOUD

        if self.base_from_can is None:
            if not self.saw_it:
                raise ValueError("the can must be in view at the start")
            middle = np.median(cloud, axis=0)
            away = (middle - camera[:3, 3]) / np.linalg.norm(middle - camera[:3, 3])
            tries = [self._fit(middle + away * self.size[0], axis, cloud, edge, camera, False) for axis in DIRECTIONS]
            centre, axis, _ = min(tries, key=lambda fit: fit[2])
        else:
            expected = self.base_from_can
            if holding:
                expected = gripper @ invert(self.last_gripper) @ expected
            centre, axis = expected[:3, 3], expected[:3, 2]
            if self.saw_it:
                centre, axis, _ = self._fit(centre, axis, cloud, edge, camera, True)

        self.base_from_can = make_transform(np.column_stack([*sideways(axis), axis]), centre)
        self.last_gripper = gripper
        return centre, axis

    def _fit(self, centre, axis, cloud, edge, camera, steady: bool):
        expected, count = (centre, axis), len(edge) + len(cloud)

        def misses(centre, axis):
            outline = cylinder_outline(centre, axis, *self.size, WRIST_CAMERA_MATRIX, camera)
            off_surface = distance_to_surface(cloud, centre, axis, *self.size) * 1000 / MM_PER_PIXEL
            found = [outline_misses(edge, outline), off_surface]
            return np.concatenate([*found, steadiness(centre, axis, *expected, count)] if steady else found)

        return best_fit(misses, centre, axis, rounds=8 if steady else 15)
