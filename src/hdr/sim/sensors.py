"""What the robot can sense. Everything here has a counterpart on a real arm.

    joint_angles, joint_speeds   encoders in the joints (rad, rad/s)
    joint_torques                torque sensors in the joints (N m), without the arm's own weight
    finger_positions             encoder in the gripper (m, one number per finger)
    grip_force                   force sensors in the fingertips (N, how hard the jaws squeeze an item)
    wrist_image                  wrist camera, color
    wrist_depth                  the same camera's depth sensor (whole millimetres)
    third_person_image           optional fixed camera on the scene

A real Panda has all of these built in except the fingertip force sensors and the cameras.
These readings are perfect. Real ones are noisy, so noise must be added before using a real robot.
"""

import mujoco
import numpy as np

from hdr.sim.scene import ARM_JOINTS, FINGER_JOINTS

IMAGE_HEIGHT, IMAGE_WIDTH = 120, 160
MAX_DEPTH = np.iinfo(np.uint16).max  # millimetres
HOLDING_FORCE = 2.0  # newtons per finger; more than this and the robot is holding something
FINGERS = ("left_finger", "right_finger")


def body_readings(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray | float]:
    """Everything except the cameras. Call mj_forward first if the state has just changed."""
    arm = [model.joint(name).dofadr[0] for name in ARM_JOINTS]
    return {
        "joint_angles": np.array([data.joint(name).qpos[0] for name in ARM_JOINTS]),
        "joint_speeds": data.qvel[arm].copy(),
        "joint_torques": data.qfrc_actuator[arm].copy(),
        "finger_positions": np.array([data.joint(name).qpos[0] for name in FINGER_JOINTS]),
        "grip_force": grip_force(model, data),
    }


def grip_force(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """How hard an item is squeezed between the fingers, in newtons per finger.

    Holding something needs both fingers, so this is the smaller of the two pushes. It stays zero
    when one finger bumps into something, or when the empty jaws close on each other.
    """
    fingers = [model.body(name).id for name in FINGERS]
    robot = model.body_rootid[fingers[0]]
    outward = data.body("hand").xmat.reshape(3, 3)[:, 1]  # from the right finger to the left one
    pushes, wrench = np.zeros(2), np.zeros(6)
    for i, contact in enumerate(data.contact):
        bodies = model.geom_bodyid[contact.geom]
        for side, finger in enumerate(fingers):
            if finger not in bodies:
                continue
            other = bodies[0] if bodies[1] == finger else bodies[1]
            if model.body_rootid[other] == robot:
                continue
            mujoco.mj_contactForce(model, data, i, wrench)
            on_second = contact.frame.reshape(3, 3).T @ wrench[:3]
            on_finger = on_second if bodies[1] == finger else -on_second
            pushes[side] += on_finger @ outward * (1 if side == 0 else -1)
    return float(max(0.0, pushes.min()))


def depth_reading(renderer: mujoco.Renderer, data: mujoco.MjData, camera: str) -> np.ndarray:
    """Distance into the picture at every pixel, in whole millimetres."""
    renderer.update_scene(data, camera=camera)
    renderer.enable_depth_rendering()
    metres = renderer.render()
    renderer.disable_depth_rendering()
    return np.clip(np.round(metres * 1000), 0, MAX_DEPTH).astype(np.uint16)


def camera_readings(renderer: mujoco.Renderer, data: mujoco.MjData, fixed_camera: bool = False) -> dict[str, np.ndarray]:
    renderer.update_scene(data, camera="wrist")
    pictures = {"wrist_image": renderer.render().copy(), "wrist_depth": depth_reading(renderer, data, "wrist")}
    if fixed_camera:
        renderer.update_scene(data, camera="third_person")
        pictures["third_person_image"] = renderer.render().copy()
    return pictures
