"""Scrolling force graphs drawn inside the MuJoCo window."""

from collections import deque

import mujoco
import numpy as np

from hdr.sim.forces import NetForce, outside_force

HISTORY = 10.0  # seconds shown
SAMPLE_PERIOD = 0.02  # each plotted point is the average force over this long
AXIS_COLORS = ((1.0, 0.35, 0.35), (0.35, 0.9, 0.4), (0.45, 0.65, 1.0))  # x red, y green, z blue


def _figure(title: str) -> mujoco.MjvFigure:
    figure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(figure)
    figure.title = title
    figure.xlabel = "seconds ago    (x red, y green, z blue)"
    figure.xformat, figure.yformat = "%.0f", "%.1f"
    figure.flg_legend, figure.flg_extend = 0, 0
    figure.flg_ticklabel[:] = 1
    figure.gridsize[:] = (6, 5)
    figure.figurergba[:] = (0.1, 0.1, 0.12, 0.75)
    figure.range[0] = (-HISTORY, 0)
    for i, color in enumerate(AXIS_COLORS):
        figure.linergb[i] = color
    return figure


class ForceGraph:
    """Records the forces every physics step and draws the last few seconds of them."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model, self.data = model, data
        self.net_force = NetForce(model, data)
        self.steps_per_sample = round(SAMPLE_PERIOD / model.opt.timestep)
        self.pending = []
        points = round(HISTORY / SAMPLE_PERIOD)
        # (title, samples, smallest range in newtons, so tiny ripples do not fill the graph)
        self.graphs = [
            (_figure("Touching or pulling the gripper (N)"), deque(maxlen=points), 5.0),
            (_figure("Net force moving the gripper (N)"), deque(maxlen=points), 1.0),
        ]

    def record(self) -> None:
        """Call once after every physics step."""
        self.pending.append(outside_force(self.model, self.data))
        if len(self.pending) == self.steps_per_sample:
            self.graphs[0][1].append(np.mean(self.pending, axis=0))
            self.graphs[1][1].append(self.net_force.update())
            self.pending.clear()

    def figures(self, viewport: mujoco.MjrRect) -> list[tuple[mujoco.MjrRect, mujoco.MjvFigure]]:
        """The graphs, stacked in the bottom left corner of the 3D view."""
        width, height = int(viewport.width * 0.5), int(viewport.height * 0.25)
        placed = []
        for row, (figure, samples, smallest_range) in enumerate(self.graphs):
            if samples:
                values = np.array(samples)
                ages = (np.arange(len(values)) - len(values) + 1) * SAMPLE_PERIOD
                for axis in range(3):
                    figure.linepnt[axis] = len(values)
                    figure.linedata[axis, : 2 * len(values)] = np.column_stack([ages, values[:, axis]]).ravel()
                limit = max(smallest_range, 1.15 * np.abs(values).max())
                figure.range[1] = (-limit, limit)
            rect = mujoco.MjrRect(viewport.left, viewport.bottom + (1 - row) * height, width, height)
            placed.append((rect, figure))
        return placed
