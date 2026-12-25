"""Record expert pickups as raw data: what happened, with no decision about training labels.

One demo is one .npz file. Every array has one row per LOG_PERIOD. Each row is the state at that
moment plus the commands being sent at that moment. Units are metres, radians and seconds, in the
robot's base frame.
"""

import mujoco
import numpy as np

from hdr.motion.pickup import (
    PickupExpert,
    ball_is_lifted,
    ball_position,
    place_ball,
    random_ball_xy,
)
from hdr.sim.scene import ARM_JOINTS, FINGER_JOINTS, reset

LOG_PERIOD = 0.02  # seconds between rows: 50 per second
CAMERAS = ("wrist", "third_person")
IMAGE_HEIGHT, IMAGE_WIDTH = 120, 160


def _row(data: mujoco.MjData, phase: str) -> dict:
    return {
        "time": data.time,
        "phase": phase,
        # What the robot can sense about itself
        "joint_angles": [data.joint(name).qpos[0] for name in ARM_JOINTS],
        "joint_speeds": [data.joint(name).qvel[0] for name in ARM_JOINTS],
        "finger_positions": [data.joint(name).qpos[0] for name in FINGER_JOINTS],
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


def record_demo(model: mujoco.MjModel, renderer: mujoco.Renderer, seed) -> dict[str, np.ndarray]:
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
            row = _row(data, expert.phase)
            for camera in CAMERAS:
                renderer.update_scene(data, camera=camera)
                row[f"{camera}_image"] = renderer.render().copy()
            rows.append(row)
        mujoco.mj_step(model, data)
        step += 1

    demo = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    demo["success"] = np.array(ball_is_lifted(data))
    return demo
