"""Record expert pickups as raw data: what happened, with no decision about training labels.

One demo is one .npz file. Every array has one row per LOG_PERIOD. Each row is the state at that
moment plus the commands being sent at that moment. Units are metres, radians and seconds, in the
robot's base frame.
"""

import mujoco
import numpy as np

from hdr.learn.state import Motion
from hdr.motion.pickup import (
    PickupExpert,
    ball_is_lifted,
    ball_position,
    place_ball,
    random_ball_xy,
)
from hdr.sim.scene import reset
from hdr.sim.sensors import body_readings, camera_readings

LOG_PERIOD = 0.02  # seconds between rows: 50 per second


def _row(model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> dict:
    return {
        "time": data.time,
        "phase": phase,
        # What the robot can sense about itself; see hdr/sim/sensors.py
        **body_readings(model, data),
        # Follows from the joint angles, by forward kinematics
        "gripper_position": data.site("tcp").xpos.copy(),
        "gripper_rotation": data.site("tcp").xmat.reshape(3, 3).copy(),
        # What the expert commanded
        "joint_targets": data.ctrl[:7].copy(),
        "finger_target": data.ctrl[7],
        # Only the simulator knows these
        "ball_position": ball_position(data),
        "sim_qpos": data.qpos.copy(),
        "sim_qvel": data.qvel.copy(),
    }


def record_demo(model: mujoco.MjModel, renderer: mujoco.Renderer, seed, fixed_camera=False) -> dict[str, np.ndarray]:
    """Run one pickup with the ball somewhere random. The same seed gives the same demo."""
    data = mujoco.MjData(model)
    reset(model, data)
    place_ball(model, data, random_ball_xy(np.random.default_rng(seed)))
    expert = PickupExpert(data)
    steps_per_row = round(LOG_PERIOD / model.opt.timestep)

    rows, step = [], 0
    while True:
        expert.update(data)
        if expert.phase == "done":
            break
        if step % steps_per_row == 0:
            mujoco.mj_forward(model, data)  # bring positions up to date with this instant
            rows.append(_row(model, data, expert.phase) | camera_readings(renderer, data, fixed_camera))
        mujoco.mj_step(model, data)
        step += 1

    demo = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    demo["success"] = np.array(ball_is_lifted(data))
    return demo


def load_motion(path) -> Motion:
    """The part of a saved demo that a state → action policy learns from. No pictures."""
    with np.load(path) as demo:
        grippers = np.tile(np.eye(4), (len(demo["time"]), 1, 1))
        grippers[:, :3, :3], grippers[:, :3, 3] = demo["gripper_rotation"], demo["gripper_position"]
        held = np.isin(demo["phase"], ["lift", "hold"])
        return Motion(grippers, demo["finger_positions"].sum(axis=1), demo["ball_position"], held=held)
