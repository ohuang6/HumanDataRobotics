"""Find the object on the table with the robot's wrist depth sensor, and a fixed one if there is one.

    1. Every depth pixel becomes a 3D point in the robot's frame. The joint angles say where the wrist
       camera is; the fixed camera's place is known. From here on it does not matter which camera saw what.
    2. Keep what stands above the table, and of that the biggest clump: the object.
    3. Wrap the tightest box around those points (fit_box.py).

This happens once, from home. After that the box stays where it is, or moves with the gripper while held.
"""

import mujoco
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert
from hdr.sim.sensors import HOLDING_FORCE, body_readings
from hdr.vision.fit_box import Box, box_from_points, main_cluster, smooth_depth
from hdr.vision.live import (
    ACROSS_CAMERA_MATRIX,
    BASE_FROM_ACROSS,
    GRIPPER_FROM_CAMERA,
    WRIST_CAMERA_MATRIX,
    WristCamera,
    point_cloud,
)
from hdr.vision.picked import box_pose

STANDS_OUT = 0.01  # metres above the table
BELOW_GRIPPER = 0.03  # metres; what the fixed camera sees higher than this under the gripper is the robot
FINGERS_END = 0.15  # metres; anything closer to the camera is the gripper itself
CLOUD_POINTS = 512  # kept, in random order, for a policy that looks at points instead of the box
ROBOT_REACHES = 0.25  # metres around the robot's base where only the robot itself is


def points_above_table(depth: np.ndarray, camera: np.ndarray, matrix: np.ndarray = WRIST_CAMERA_MATRIX) -> np.ndarray:
    """(n, 3) in the robot's frame. `camera` is the camera's 4x4 pose, and `matrix` its camera matrix."""
    depth, good = smooth_depth(depth, depth > FINGERS_END)
    points = point_cloud(depth, good, matrix) @ camera[:3, :3].T + camera[:3, 3]
    return points[(points[:, 2] > STANDS_OUT) & (np.hypot(*points[:, :2].T) > ROBOT_REACHES)]


class BoxFinder(WristCamera):
    """Call it with the simulation's `data` for the box as the policy needs it.

    Only sensor readings are used, never the simulator's answer. Raises ValueError if it sees no object.
    """

    box: Box | None = None

    def __init__(self, model, depth_noise: float = 0.0, seed: int = 0, fixed_camera: bool = False):
        super().__init__(model, depth_noise, seed)
        self.fixed_camera = fixed_camera

    def __call__(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The box's middle, the ways its longest and shortest sides point, and its side lengths."""
        sensed = body_readings(self.model, data)
        gripper = forward_kinematics(sensed["joint_angles"])
        if self.box is None:
            _, depth, _, _ = self.read_sensors(data)
            points = points_above_table(depth, gripper @ GRIPPER_FROM_CAMERA)
            if self.fixed_camera:
                more = points_above_table(self.read_across(data), BASE_FROM_ACROSS, ACROSS_CAMERA_MATRIX)
                points = np.concatenate([points, more[more[:, 2] < gripper[2, 3] - BELOW_GRIPPER]])
            points = main_cluster(points)
            self.box = box_from_points(points)
            self.pose = box_pose(self.box)
            points = points[self.rng.permutation(len(points))[:CLOUD_POINTS]]
            self.points = (points - self.pose[:3, 3]) @ self.pose[:3, :3]
        elif sensed["grip_force"] > HOLDING_FORCE:
            self.pose = gripper @ invert(self.last_gripper) @ self.pose
        self.last_gripper = gripper
        return self.pose[:3, 3].copy(), self.pose[:3, 0].copy(), self.pose[:3, 2].copy(), self.box.sizes

    def cloud(self, data: mujoco.MjData) -> np.ndarray:
        """(n, 3) The points the robot saw on the object, in its own frame. They stay or move like the box."""
        self(data)
        return self.points @ self.pose[:3, :3].T + self.pose[:3, 3]
