"""Find the object on the table with the robot's depth cameras: the wrist one, and a fixed one if there is one.

    1. The robot knows its joint angles and its own shape, so it knows what each camera would see if
       there were only the robot and the table. Whatever is closer than that is the object.
    2. Each of those pixels becomes a 3D point in the robot's frame. The joint angles say where the
       wrist camera is; the fixed camera's place is known. From here on it does not matter which saw what.
    3. Keep the biggest clump.

`cloud` does this every time it is called, so it notices when the object moves. Calling the finder itself
gives the tightest box around the points (fit_box.py), from the first look only: after that the box stays
where it is, or moves with the gripper while held.
"""

import cv2
import mujoco
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert
from hdr.sim.scene import ARM_JOINTS, FINGER_JOINTS, build_model, show_fixed_camera
from hdr.sim.sensors import HOLDING_FORCE, body_readings, depth_reading
from hdr.vision.fit_box import Box, box_from_points, main_cluster
from hdr.vision.live import (
    ACROSS_CAMERA_MATRIX,
    BASE_FROM_ACROSS,
    GRIPPER_FROM_CAMERA,
    HEIGHT,
    WIDTH,
    WRIST_CAMERA_MATRIX,
    WristCamera,
    point_cloud,
)
from hdr.vision.picked import box_pose

STANDS_OUT = 0.01  # metres above the table, and closer to the camera than the robot or the table would be
SMOOTHING = 5  # pixels; each depth is the middle one of a square this wide
EVEN = 0.004  # metres; keep one point per cube this big, or the closer camera's points would drown the other's
CLOUD_POINTS = 512  # kept, in random order, for a policy that looks at points instead of the box
FEWEST = 40  # with fewer points than this the object is hidden: use the last ones instead
ROBOT_REACHES = 0.25  # metres around the robot's base where only the robot itself is


class BoxFinder(WristCamera):
    """Call it with the simulation's `data` for the box as the policy needs it.

    Only sensor readings are used, never the simulator's answer. Raises ValueError if it sees no object.
    """

    box: Box | None = None

    def __init__(self, model, depth_noise: float = 0.0, seed: int = 0, fixed_camera: bool = False):
        super().__init__(model, depth_noise, seed)
        self.fixed_camera = fixed_camera
        self.alone = build_model(())  # the robot's idea of itself and the table, with nothing on it
        show_fixed_camera(self.alone)
        self.alone_data, self.alone_renderer = mujoco.MjData(self.alone), mujoco.Renderer(self.alone, HEIGHT, WIDTH)

    def look(self, data: mujoco.MjData) -> np.ndarray:
        """(n, 3) Points on the object that the cameras see right now, in the robot's frame, spread evenly."""
        sensed = body_readings(self.model, data)
        for joint, angle in zip(ARM_JOINTS + FINGER_JOINTS, [*sensed["joint_angles"], *sensed["finger_positions"]], strict=True):
            self.alone_data.joint(joint).qpos[0] = angle
        mujoco.mj_forward(self.alone, self.alone_data)
        wrist = forward_kinematics(sensed["joint_angles"]) @ GRIPPER_FROM_CAMERA
        points = [self._view(data, "wrist", wrist, WRIST_CAMERA_MATRIX)]
        if self.fixed_camera:
            points.append(self._view(data, "across", BASE_FROM_ACROSS, ACROSS_CAMERA_MATRIX))
        points = main_cluster(np.concatenate(points))
        points = points[self.rng.permutation(len(points))]
        points = points[np.unique(np.floor(points / EVEN).astype(int), axis=0, return_index=True)[1]]
        return points[self.rng.permutation(len(points))]

    def _view(self, data, camera: str, pose: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        depth = cv2.medianBlur(self._noisy(depth_reading(self.renderer, data, camera)).astype(np.float32), SMOOTHING)
        alone = (depth_reading(self.alone_renderer, self.alone_data, camera) / 1000).astype(np.float32)
        alone = cv2.erode(alone, np.ones((SMOOTHING, SMOOTHING)))  # so that the robot's edges never count
        points = point_cloud(depth, depth < alone - STANDS_OUT, matrix) @ pose[:3, :3].T + pose[:3, 3]
        return points[(points[:, 2] > STANDS_OUT) & (np.hypot(*points[:, :2].T) > ROBOT_REACHES)]

    def __call__(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The box's middle, the ways its longest and shortest sides point, and its side lengths."""
        sensed = body_readings(self.model, data)
        gripper = forward_kinematics(sensed["joint_angles"])
        if self.box is None:
            points = self.look(data)
            self.box = box_from_points(points)
            self.pose = box_pose(self.box)
            self._remember(points)
        elif sensed["grip_force"] > HOLDING_FORCE:
            self.pose = gripper @ invert(self.last_gripper) @ self.pose
        self.last_gripper = gripper
        return self.pose[:3, 3].copy(), self.pose[:3, 0].copy(), self.pose[:3, 2].copy(), self.box.sizes

    def _remember(self, points: np.ndarray) -> None:
        self.points = (points[:CLOUD_POINTS] - self.pose[:3, 3]) @ self.pose[:3, :3]

    def cloud(self, data: mujoco.MjData) -> np.ndarray:
        """(n, 3) The points the robot sees on the object now, in its own frame.

        If something hides the object, they are the last ones it saw, moved with the gripper while held.
        """
        self(data)
        points = self.look(data)
        if len(points) >= FEWEST:
            self._remember(points)
        return self.points @ self.pose[:3, :3].T + self.pose[:3, 3]
