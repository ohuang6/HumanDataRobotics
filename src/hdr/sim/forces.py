"""Forces on the gripper, in newtons along the world's x, y and z axes."""

import mujoco
import numpy as np

GRIPPER_BODIES = ("hand", "left_finger", "right_finger")


def outside_force(model: mujoco.MjModel, data: mujoco.MjData, body_names=GRIPPER_BODIES) -> np.ndarray:
    """Total push on some bodies from outside: everything touching them, plus mouse drags.

    Forces between the listed bodies are ignored. A symmetric squeeze on an item also cancels
    out here, because the two fingers are pushed in opposite directions.
    """
    ids = {model.body(name).id for name in body_names}
    total = sum((data.xfrc_applied[i, :3] for i in ids), np.zeros(3))
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        first, second = (model.geom_bodyid[g] in ids for g in contact.geom)
        if first == second:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        # MuJoCo reports the push on the second geom, along the rows of the contact's frame
        push = contact.frame.reshape(3, 3).T @ wrench[:3]
        total += push if second else -push
    return total


class NetForce:
    """Net force on a body and everything attached beyond it: the rate of change of its momentum (F = ma)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, body_name: str = "hand"):
        self.model, self.data = model, data
        self.body = model.body(body_name).id
        self.mass = model.body_subtreemass[self.body]
        self.last_time, self.last_momentum = data.time, self._momentum()

    def _momentum(self) -> np.ndarray:
        mujoco.mj_subtreeVel(self.model, self.data)
        return self.mass * self.data.subtree_linvel[self.body].copy()

    def update(self) -> np.ndarray:
        """Average net force since the previous call. Lags by one physics step, as MuJoCo's velocities do."""
        momentum = self._momentum()
        elapsed = self.data.time - self.last_time
        force = (momentum - self.last_momentum) / elapsed if elapsed > 0 else np.zeros(3)
        self.last_time, self.last_momentum = self.data.time, momentum
        return force
