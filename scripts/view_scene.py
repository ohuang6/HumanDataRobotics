"""Open the scene in an interactive window, with a live readout of the gripper.

macOS needs MuJoCo's own launcher:  .venv/bin/mjpython scripts/view_scene.py
With --click, double-click a point and the gripper moves there.
With --forces, graph the forces on the gripper.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from hdr.kinematics.panda import forward_kinematics
from hdr.motion.reach import CONTROL_PERIOD, command_at, plan_reach
from hdr.sim.force_graph import ForceGraph
from hdr.sim.scene import ARM_JOINTS, FINGER_JOINTS, build_model, reset

ROBOT_BODIES = {f"link{i}" for i in range(8)} | {"hand", "left_finger", "right_finger"}
READOUT_PERIOD = 0.1  # seconds between readout updates
GRAPH_PERIOD = 0.05  # seconds between graph redraws
FRAME_PERIOD = 1 / 60  # seconds between window updates
MAX_LAG = 0.2  # seconds the simulation may trail real time before we stop catching up


def gripper_readout(data: mujoco.MjData) -> tuple[str, str, str]:
    """Labels and values for the on-screen box, and a one-line version for the terminal.

    The pose comes from our own matrix chain, fed with the arm's current joint angles.
    """
    q = np.array([data.joint(name).qpos[0] for name in ARM_JOINTS])
    opening = sum(data.joint(name).qpos[0] for name in FINGER_JOINTS)
    T = forward_kinematics(q) + 0.0  # + 0.0 turns -0.0 into 0.0

    def fmt(values, spec):
        return " ".join(format(v, spec) for v in values)

    x, y, z = T[:3, 3]
    rows = [
        ("GRIPPER (tcp)", ""),
        ("x forward", f"{x:+.3f} m"),
        ("y left", f"{y:+.3f} m"),
        ("z up", f"{z:+.3f} m"),
        ("reaches along", fmt(T[:3, 2], "+.2f")),
        ("jaws open along", fmt(T[:3, 1], "+.2f")),
        ("jaw opening", f"{opening * 100:.1f} cm"),
        ("", ""),
        ("T base->tcp", fmt(T[0], "+.2f")),
        *[("", fmt(row, "+.2f")) for row in T[1:]],
        ("", ""),
        *[(f"joint {i}", f"{angle:+.1f} deg") for i, angle in enumerate(np.degrees(q), start=1)],
    ]
    labels, values = ("\n".join(column) for column in zip(*rows, strict=True))
    line = f"x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m | open {opening * 100:4.1f} cm | joints {fmt(np.degrees(q), '+6.1f')} deg"
    return labels, values, line


class ClickToMove:
    """Watches for double-clicks and feeds the arm the joint commands that take it there."""

    def __init__(self, model, data, viewer):
        self.model, self.data, self.viewer = model, data, viewer
        self.path = None
        self.start_time = 0.0
        self.last_click = self._click()

    def _click(self) -> tuple:
        """The viewer stores a double-click as a body plus a point in that body's frame."""
        return self.viewer.perturb.select, *self.viewer.perturb.localpos

    def update(self) -> None:
        """Call once per simulation step."""
        click = self._click()
        if click != self.last_click:
            self.last_click = click
            self._go_to(click[0], np.array(click[1:]))
        if self.path is not None:
            elapsed = self.data.time - self.start_time
            self.data.ctrl[:7] = command_at(self.path, elapsed)
            if elapsed >= (len(self.path) - 1) * CONTROL_PERIOD:
                self.path = None  # done; the sliders work again

    def _go_to(self, body_id: int, local_point: np.ndarray) -> None:
        body = self.data.body(body_id)
        point = body.xpos + body.xmat.reshape(3, 3) @ local_point
        where = "({:.3f}, {:.3f}, {:.3f})".format(*(point + 0.0))
        if body.name in ROBOT_BODIES:
            print("\nThat is the robot itself. Double-click the table or an item.")
            return
        path = plan_reach(self.data.ctrl[:7], point) if point[2] > -0.005 else None
        self._mark(point, reachable=path is not None)
        if path is None:
            print(f"\n{where} is out of reach")
            return
        print(f"\nMoving to {where}")
        self.path, self.start_time = path, self.data.time

    def _mark(self, point: np.ndarray, reachable: bool) -> None:
        """Dot on the clicked point: pink if the arm is going there, dark if it cannot."""
        color = [1, 0, 0.8, 1] if reachable else [0.15, 0.15, 0.15, 1]
        scene = self.viewer.user_scn
        mujoco.mjv_initGeom(
            scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.008), point, np.eye(3).ravel(), np.array(color)
        )
        scene.ngeom = 1


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seconds", type=float, default=float("inf"), help="close automatically after this long")
parser.add_argument("--frames", action="store_true", help="draw each body's axes: x red, y green, z blue")
parser.add_argument("--click", action="store_true", help="double-click a point to send the gripper there")
parser.add_argument("--forces", action="store_true", help="graph the forces on the gripper")
args = parser.parse_args()

model = build_model()
data = mujoco.MjData(model)
reset(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.35, 0, 0.2]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.9, 140, -25
    if args.frames:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    click_to_move = ClickToMove(model, data, viewer) if args.click else None
    force_graph = ForceGraph(model, data) if args.forces else None
    next_readout = next_graph = 0.0
    start = time.time()
    clock_offset = start - data.time  # real time minus simulated time

    while viewer.is_running() and time.time() - start < args.seconds:
        frame_start = time.time()
        if abs(frame_start - clock_offset - data.time) > MAX_LAG:
            clock_offset = frame_start - data.time  # fell behind or was reset: carry on from here
        while data.time < frame_start - clock_offset:
            if click_to_move:
                click_to_move.update()
            mujoco.mj_step(model, data)
            if force_graph:
                force_graph.record()

        if frame_start >= next_readout:
            labels, values, line = gripper_readout(data)
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, labels, values))
            print(f"\r{line}", end="", flush=True)
            next_readout = frame_start + READOUT_PERIOD
        if force_graph and frame_start >= next_graph and viewer.viewport is not None:
            viewer.set_figures(force_graph.figures(viewer.viewport))
            next_graph = frame_start + GRAPH_PERIOD
        viewer.sync()
        time.sleep(max(0, FRAME_PERIOD - (time.time() - frame_start)))
print()
