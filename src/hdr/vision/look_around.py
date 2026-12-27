"""Wrap a box around an object of unknown shape with the robot's own wrist camera.

The videos show each object from three cameras. The robot has one, but can carry it to three places:

    1. From home, find something that stands out above the table in the depth picture. In the videos
       the person's grab says where the object is. Here it is the biggest thing on the table.
    2. Take a color picture from three sides. The joint angles say where the camera was each time.
    3. Outline the object in each picture and wrap a box around the outlines, with the very same
       functions as for the videos (`outline_grabbed` and `box_from_outlines`). In between, drop
       what the depth sensor says is flat on the table: the object's shadow.

After that the object is assumed to stay where it is, or to move with the gripper while it is held.
"""

from itertools import product

import mujoco
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import invert, make_transform
from hdr.motion.reach import CONTROL_PERIOD, command_at, plan_waypoints
from hdr.sim.sensors import HOLDING_FORCE, body_readings
from hdr.vision.fit_box import ABOVE_TABLE, Box, box_from_outlines, main_cluster, smooth_depth
from hdr.vision.live import GRIPPER_FROM_CAMERA, NEAREST, WRIST_CAMERA_MATRIX, WristCamera, point_cloud
from hdr.vision.picked import box_pose

SIDES = np.radians([90, 0, -90])  # where to look from, seen from the object. 0 is the side away from the robot
OTHER_SIDES = np.radians([0, 15, -15, 30, -30, 45, -45])  # tried in this order if the arm cannot get there
STEEPNESS = np.radians([50, 65, 80])  # how far the camera looks down; steeper only if the arm cannot reach
DISTANCE = 0.30  # metres from the camera to the object, plus the object's height
SETTLE = 0.3  # seconds to hold still before a picture
STANDS_OUT = 0.01  # metres above the table
FINGERS_END = 0.15  # metres; anything closer to the camera is the gripper itself
ROBOT_REACHES = 0.25  # metres around the robot's base where only the robot itself is


def camera_looking_at(eye: np.ndarray, point: np.ndarray, roll: float) -> np.ndarray:
    """4x4 camera pose: x right, y down, z towards the point."""
    z = (point - eye) / np.linalg.norm(point - eye)
    x = np.cross(z, [0.0, 0, 1])
    x /= np.linalg.norm(x)
    y, c, s = np.cross(z, x), np.cos(roll), np.sin(roll)
    return make_transform(np.column_stack([c * x + s * y, c * y - s * x, z]), eye)


def find_something(depth: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """The surface points of the biggest thing on the table, in the robot's frame."""
    depth, good = smooth_depth(depth, depth > FINGERS_END)
    points = point_cloud(depth, good) @ camera[:3, :3].T + camera[:3, 3]
    found = main_cluster(points[(points[:, 2] > STANDS_OUT) & (np.hypot(*points[:, :2].T) > ROBOT_REACHES)])
    if len(found) == 0:
        raise ValueError("nothing on the table")
    return found


def plan_look(joints: np.ndarray, point: np.ndarray, side: float, distance: float) -> list[np.ndarray] | None:
    """The shortest path that ends with the camera looking at the point from about that side."""
    outward = np.arctan2(point[1], point[0])
    for steepness, other in product(STEEPNESS, OTHER_SIDES):
        turn = outward + side + other
        flat = np.cos(steepness) * np.array([np.cos(turn), np.sin(turn), 0])
        eye = point + distance * (flat + [0, 0, np.sin(steepness)])
        cameras = [camera_looking_at(eye, point, roll) for roll in np.radians([0, 90, 180, 270])]
        paths = [plan_waypoints(joints, [camera @ invert(GRIPPER_FROM_CAMERA)]) for camera in cameras]
        if paths := [path for path in paths if path]:
            return min(paths, key=len)
    return None


def without_shadow(outline: np.ndarray, depth: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """The outline without the pixels that lie flat on the table."""
    smooth, good = smooth_depth(depth, outline)
    good &= smooth >= NEAREST
    v, u = np.nonzero(good)
    height = (point_cloud(smooth, good) @ camera[:3, :3].T + camera[:3, 3])[:, 2]
    result = outline.copy()
    result[v, u] = height > ABOVE_TABLE
    return result


class BoxFinder(WristCamera):
    """`look_around` first. Then call it with the simulation's `data` for the box as the policy needs it.

    Only sensor readings are used, never the simulator's answer.
    """

    box: Box | None = None

    def look_around(self, data: mujoco.MjData, step) -> Box:
        """`step()` must advance the simulation once. Raises ValueError if no box can be found."""
        from hdr.vision.grabbed_object import outline_grabbed  # slow to load

        mujoco.mj_forward(self.model, data)
        home = data.ctrl[:7].copy()
        _, depth, gripper, _ = self.read_sensors(data)
        surface = find_something(depth, gripper @ GRIPPER_FROM_CAMERA)
        point, distance = np.median(surface, axis=0), DISTANCE + surface[:, 2].max()

        images, depths, places = [], [], []
        for side in SIDES:
            path = plan_look(data.ctrl[:7].copy(), point, side, distance)
            if path is None:
                continue
            self._play(path, data, step)
            image, depth, gripper, _ = self.read_sensors(data)
            images.append(image)
            depths.append(depth)
            places.append(gripper @ GRIPPER_FROM_CAMERA)
        self._play(plan_waypoints(data.ctrl[:7].copy(), [forward_kinematics(home)]) or [home], data, step)

        matrices = [WRIST_CAMERA_MATRIX] * len(images)
        outlines = outline_grabbed(images, point, matrices, places) if len(images) >= 2 else None
        if outlines is None:
            raise ValueError("the object could not be outlined")
        outlines = [without_shadow(*seen) for seen in zip(outlines, depths, places, strict=True)]
        self.box = box_from_outlines(outlines, matrices, places)
        self.pose, self.last_gripper = box_pose(self.box), self.read_sensors(data)[2]
        return self.box

    def _play(self, path, data, step) -> None:
        began = data.time
        while data.time - began < len(path) * CONTROL_PERIOD + SETTLE:
            data.ctrl[:7] = command_at(path, data.time - began)
            step()
        mujoco.mj_forward(self.model, data)

    def __call__(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The box's middle, the ways its longest and shortest sides point, and its side lengths."""
        sensed = body_readings(self.model, data)
        gripper = forward_kinematics(sensed["joint_angles"])
        if sensed["grip_force"] > HOLDING_FORCE:
            self.pose = gripper @ invert(self.last_gripper) @ self.pose
        self.last_gripper = gripper
        return self.pose[:3, 3].copy(), self.pose[:3, 0].copy(), self.pose[:3, 2].copy(), self.box.sizes
