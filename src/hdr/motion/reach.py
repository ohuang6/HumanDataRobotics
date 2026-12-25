"""Move the gripper smoothly: along waypoints, or to a point by going up, across, then down."""

import numpy as np

from hdr.kinematics.inverse import solve_ik
from hdr.kinematics.panda import forward_kinematics
from hdr.kinematics.transforms import make_transform, rot_x, rotation_to_vector, vector_to_rotation

CONTROL_PERIOD = 0.02  # seconds between planned poses
SPEED = 0.4  # top speed of the gripper, metres per second
TURN_SPEED = 1.0  # top turning speed, radians per second
MIN_MOVE_TIME = 0.5  # seconds; stops very short moves from being jerky
MAX_JOINT_SPEED = 1.5  # radians per second; slow down rather than exceed this
PAUSE = 0.1  # seconds to settle at each corner
TRAVEL_HEIGHT = 0.28  # high enough for the fingers to clear every item

BASE_KEEP_OUT = 0.25  # metres around the base's axis that the gripper must not cross
IN_FRONT = (0.45, 0.0)  # a detour point for getting from one side of the robot to the other

# The fingertips reach 8 mm past the tool point, so stop slightly above the surface.
SURFACE_CLEARANCE = 0.011

GRIPPER_DOWN = rot_x(np.pi)  # reach along -z, jaws opening along y


def quintic(u):
    """Fraction of the distance covered after a fraction `u` of the time (both 0 to 1).

    The only 5th-degree polynomial that goes from 0 to 1 with zero velocity and zero
    acceleration at both ends.
    """
    return 10 * u**3 - 15 * u**4 + 6 * u**5


QUINTIC_PEAK_SPEED = 1.875  # top speed relative to the average, reached at u = 0.5


def straight_line(T_start: np.ndarray, T_end: np.ndarray) -> list[np.ndarray]:
    """Poses along a straight line, one per CONTROL_PERIOD, easing in and out of the move.

    The start pose is left out and the end pose is included.
    """
    turn = rotation_to_vector(T_end[:3, :3] @ T_start[:3, :3].T)
    move = T_end[:3, 3] - T_start[:3, 3]
    distance, angle = np.linalg.norm(move), np.linalg.norm(turn)
    if distance < 1e-6 and angle < 1e-6:
        return []
    seconds = max(QUINTIC_PEAK_SPEED * max(distance / SPEED, angle / TURN_SPEED), MIN_MOVE_TIME)
    steps = int(np.ceil(seconds / CONTROL_PERIOD))
    return [
        make_transform(vector_to_rotation(s * turn) @ T_start[:3, :3], T_start[:3, 3] + s * move)
        for s in quintic(np.linspace(0, 1, steps + 1)[1:])
    ]


def plan_reach(q_start, surface_point) -> list[np.ndarray] | None:
    """Joint angles, one row per CONTROL_PERIOD, that bring the gripper to a point on a surface.

    The first row is `q_start`. Play the path back with `command_at`. The whole path is solved
    before anything moves. Returns None if any part is out of reach.
    """
    x, y, z = surface_point
    direct = [(x, y)]
    around_the_base = [IN_FRONT, (x, y)]
    return _plan_via(q_start, direct, z) or _plan_via(q_start, around_the_base, z)


def command_at(path, seconds: float) -> np.ndarray:
    """Joint command at any time along a path, blending between the planned poses.

    Holding each pose until the next one would feel like a staircase to the motors.
    """
    position = np.clip(seconds / CONTROL_PERIOD, 0, len(path) - 1)
    before = int(position)
    after = min(before + 1, len(path) - 1)
    return path[before] + (position - before) * (path[after] - path[before])


def _plan_via(q_start, stops, z) -> list[np.ndarray] | None:
    T_start = forward_kinematics(q_start)
    above_start = T_start.copy()
    above_start[2, 3] = max(T_start[2, 3], TRAVEL_HEIGHT)
    waypoints = [
        above_start,
        *[make_transform(GRIPPER_DOWN, (*stop, TRAVEL_HEIGHT)) for stop in stops],
        make_transform(GRIPPER_DOWN, (*stops[-1], z + SURFACE_CLEARANCE)),
    ]
    return plan_waypoints(q_start, waypoints)


def plan_waypoints(q_start, waypoints: list[np.ndarray]) -> list[np.ndarray] | None:
    """Joint angles that take the gripper through some poses, stopping briefly at each one."""
    q, T = np.array(q_start, dtype=float), forward_kinematics(q_start)
    path = [q]
    for waypoint in waypoints:
        for pose in straight_line(T, waypoint):
            if np.linalg.norm(pose[:2, 3]) < BASE_KEEP_OUT:
                return None
            q_next = solve_ik(pose, q)
            if q_next is None:
                return None
            commands = max(1, int(np.ceil(np.abs(q_next - q).max() / (MAX_JOINT_SPEED * CONTROL_PERIOD))))
            path += [q + s * (q_next - q) for s in np.linspace(0, 1, commands + 1)[1:]]
            q = q_next
        path += [q] * int(PAUSE / CONTROL_PERIOD)
        T = waypoint
    return path
