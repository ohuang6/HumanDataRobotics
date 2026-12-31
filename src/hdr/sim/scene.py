"""The tabletop scene: a Franka Panda arm, a table, a ball and two cameras.

Frames and units
    World frame = robot base frame. The origin is the centre of the robot's base,
    on the table surface.
        +x  forward, away from the robot
        +y  the robot's left
        +z  up (the table top is z = 0)
    Distances are metres, angles are radians, quaternions are (w, x, y, z).
"""

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from hdr.sim.scans import MORE_SCANS, SCANS, add_scan

REPO_ROOT = Path(__file__).resolve().parents[3]


def find_data(name: str) -> Path:
    """A file or folder in data/, or its copy in data_copy/ when the SSD with data/ is not connected."""
    original = REPO_ROOT / "data" / name
    try:
        found = original.exists()
    except OSError:  # it was disconnected a moment ago
        found = False
    return original if found else REPO_ROOT / "data_copy" / name


CAN_SCAN = find_data("dexycb/models/005_tomato_soup_can")  # optional: makes the can look real
PANDA_XML = REPO_ROOT / "third_party/mujoco_menagerie/franka_emika_panda/panda.xml"

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]

# Resting pose: arm bent, gripper pointing straight down, jaws opening left-right (along y).
HOME_ARM_QPOS = np.array([0, 0, 0, -np.pi / 2, 0, np.pi / 2, np.pi / 4])
FINGER_OPEN = 0.04  # each finger slides 0-4 cm, so the jaws open to 8 cm
FINGER_CLOSED = 0.0

TABLE_SIZE = np.array([1.3, 1.2, 0.04])  # length (x), width (y), thickness
TABLE_CENTER_X = 0.35
TABLE_HEIGHT = 0.75  # table top above the floor

# Distance from the hand's frame to the point midway between the fingertips.
HAND_TO_TCP = 0.1034
# Only about 4.5 cm fits between the fingertips and the palm, so tall items must be grasped
# near the top (the bottle by its neck) or from the side.

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE


# The wrist camera, seen from the hand: where it is, and the point it looks at.
CAMERA_EYE = np.array([0.075, 0.0, 0.035])
CAMERA_AIM = np.array([0.0, 0.0, HAND_TO_TCP + 0.08])
CAMERA_FOVY = 75  # degrees, top to bottom

# A fixed depth camera across the table, looking back at the robot. On a real robot this is measured once.
ACROSS_EYE = np.array([1.25, 0.55, 0.65])
ACROSS_AIM = np.array([0.53, 0.0, 0.05])
ACROSS_FOVY = 45
ACROSS_PARTS = ("across_camera_housing", "across_camera_stand")  # hidden unless show_fixed_camera is called
CAMERA_COLOR = [1.0, 0.45, 0.05, 1]


@dataclass(frozen=True)
class Shape:
    """One solid. `size` holds MuJoCo half-sizes; `z` is its centre above the item's base."""

    type: mujoco.mjtGeom
    size: tuple[float, ...]
    z: float
    rgb: tuple[float, float, float]


@dataclass(frozen=True)
class Item:
    name: str
    mass: float
    xy: tuple[float, float]
    shapes: tuple[Shape, ...]
    grip_width: float  # width the jaws must span at the widest intended grasp
    yaw: float = 0.0
    scan: Path | None = None  # folder with a 3D scan of a real object, instead of simple shapes


def scan_item(kind: str, name: str = "box") -> Item:
    """A real object, such as "banana". Its origin is the middle of the box around it."""
    source, (folder, mass) = ("dexycb", SCANS[kind]) if kind in SCANS else ("ycb", MORE_SCANS[kind])
    return Item(name, mass, (0.5, 0.0), (), 0.0, scan=find_data(f"{source}/models/{folder}"))


# Every item we have, laid out so they can all be on the table at once. Simple shapes at real
# grocery sizes. An item's origin is the centre of its base.
ALL_ITEMS = (
    Item("cube", 0.10, (0.45, 0.00), (Shape(BOX, (0.025, 0.025, 0.025), 0.025, (0.85, 0.20, 0.20)),), 0.050),
    Item("can", 0.35, (0.55, 0.18), (Shape(CYLINDER, (0.0336, 0.0508), 0.0508, (0.90, 0.55, 0.15)),), 0.067),
    Item("carton", 0.50, (0.62, -0.02), (Shape(BOX, (0.022, 0.046, 0.088), 0.088, (0.95, 0.85, 0.30)),), 0.044, 0.3),
    Item(
        "bottle",
        0.40,
        (0.53, -0.20),
        (
            Shape(CYLINDER, (0.030, 0.070), 0.070, (0.25, 0.65, 0.35)),
            Shape(CYLINDER, (0.013, 0.025), 0.165, (0.95, 0.95, 0.95)),
        ),
        0.060,
    ),
    Item("ball", 0.06, (0.38, 0.20), (Shape(SPHERE, (0.030,), 0.030, (0.25, 0.45, 0.90)),), 0.060),
)

# What is on the table by default: one ball, straight in front of the robot.
BALL = next(item for item in ALL_ITEMS if item.name == "ball")
ITEMS = (replace(BALL, xy=(0.50, 0.0)),)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion for a camera at `eye` facing `target`. MuJoCo cameras look along their -z axis."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
    return quat


def _add_surroundings(spec: mujoco.MjSpec) -> None:
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]
    # Largest offscreen image we can render.
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.86, 0.92],
        rgb2=[0.55, 0.62, 0.70],
        width=256,
        height=1536,
    )

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.6, 2.0], dir=[0.0, 0.3, -1.0], diffuse=[0.5, 0.5, 0.5])
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3, 3, 0.1],
        pos=[0, 0, -TABLE_HEIGHT],
        rgba=[0.45, 0.48, 0.52, 1],
    )
    world.add_geom(
        name="table_top",
        type=BOX,
        size=TABLE_SIZE / 2,
        pos=[TABLE_CENTER_X, 0, -TABLE_SIZE[2] / 2],
        rgba=[0.72, 0.58, 0.42, 1],
        friction=[1.0, 0.005, 0.0001],
    )
    leg = (TABLE_HEIGHT - TABLE_SIZE[2]) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            world.add_geom(
                type=BOX,
                size=[0.03, 0.03, leg],
                pos=[
                    TABLE_CENTER_X + sx * (TABLE_SIZE[0] / 2 - 0.05),
                    sy * (TABLE_SIZE[1] / 2 - 0.05),
                    -TABLE_SIZE[2] - leg,
                ],
                rgba=[0.35, 0.28, 0.20, 1],
            )


def _set_up_gripper(spec: mujoco.MjSpec) -> None:
    """Command the gripper in metres of finger travel, and give it a realistic squeeze.

    The stock model acts like a weak spring (about 3 N on a can) and drops things. This one
    is stiff but capped. The motor's force is shared by two fingers, so 70 N is 35 N per
    finger.

    The fingers also stop hard at the end of their travel, like real ones. MuJoCo's usual stops are
    springy: pushed down on a wide box, the jaws gave way and opened to 11 cm instead of 8.
    """
    for name in FINGER_JOINTS:
        joint = spec.joint(name)
        joint.solref_limit = [2 * spec.option.timestep, 1]  # as stiff as MuJoCo can handle
        joint.solimp_limit = [0.99, 0.999, 0.0005, 0.5, 2]
    stiffness, damping, max_force = 10_000.0, 100.0, 70.0
    gripper = spec.actuator("actuator8")
    gripper.name = "gripper"
    gripper.gainprm[0] = stiffness
    gripper.biasprm[1], gripper.biasprm[2] = -stiffness, -damping
    gripper.ctrlrange = [FINGER_CLOSED, FINGER_OPEN]
    gripper.forcerange = [-max_force, max_force]


def _cancel_arm_gravity(spec: mujoco.MjSpec) -> None:
    """Hold the arm's own weight, as a real Panda's controller does, so it does not sag."""
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1


def _add_looks(body, name: str, **shape) -> None:
    """Something to look at only: it does not collide and has no mass."""
    body.add_geom(name=name, contype=0, conaffinity=0, mass=0, **shape)


def _add_housing(body, name: str, eye, aim, quat, group: int) -> None:
    """A depth camera's case, 9 cm wide. It sits just behind the eye, so the camera does not see it."""
    middle = eye - 0.016 * (aim - eye) / np.linalg.norm(aim - eye)
    _add_looks(body, name, type=BOX, size=[0.045, 0.012, 0.012], pos=middle, quat=quat, rgba=CAMERA_COLOR, group=group)


def show_fixed_camera(model: mujoco.MjModel) -> None:
    """Draw the camera across the table, for a robot that uses it."""
    for name in ACROSS_PARTS:
        model.geom(name).group = 2


def _add_tool_point_and_cameras(spec: mujoco.MjSpec) -> None:
    hand = spec.body("hand")
    # Tool centre point (TCP): midway between the fingertips. This is the frame we will
    # command when moving the arm.
    hand.add_site(name="tcp", pos=[0, 0, HAND_TO_TCP], size=[0.004] * 3, rgba=[1, 0, 1, 1], group=4)

    # Wrist camera, bolted to the front of the hand and tilted towards the fingertips. The tilt
    # and the wide view keep a ball in the picture from the home pose right up to the grasp.
    eye, aim = CAMERA_EYE, CAMERA_AIM
    quat = look_at(eye, aim, up=(1, 0, 0))
    _add_housing(hand, "wrist_camera_housing", eye, aim, quat, group=2)
    hand.add_camera(name="wrist", pos=eye, quat=quat, fovy=CAMERA_FOVY)

    eye = [1.55, -1.05, 0.95]
    spec.worldbody.add_camera(name="third_person", pos=eye, quat=look_at(eye, [0.30, 0.0, 0.30]), fovy=45)

    eye, aim, world = ACROSS_EYE, ACROSS_AIM, spec.worldbody
    quat = look_at(eye, aim)
    world.add_camera(name="across", pos=eye, quat=quat, fovy=ACROSS_FOVY)
    housing, stand = ACROSS_PARTS
    _add_housing(world, housing, eye, aim, quat, group=3)
    top = eye - 0.03 * (aim - eye) / np.linalg.norm(aim - eye)
    _add_looks(world, stand, type=CYLINDER, size=[0.012, 0, 0], fromto=[*top[:2], -TABLE_HEIGHT, *top], rgba=[0.3, 0.3, 0.33, 1], group=3)


def _add_item(spec: mujoco.MjSpec, item: Item) -> None:
    body = spec.worldbody.add_body(
        name=item.name,
        pos=[*item.xy, 0.0],
        quat=[np.cos(item.yaw / 2), 0, 0, np.sin(item.yaw / 2)],
    )
    body.add_freejoint(name=f"{item.name}_free")
    if item.scan:
        add_scan(spec, body, item.name, item.scan, item.mass)
    for i, shape in enumerate(item.shapes):
        body.add_geom(
            name=f"{item.name}_{i}",
            type=shape.type,
            size=[*shape.size, *[0.0] * (3 - len(shape.size))],
            pos=[0, 0, shape.z],
            rgba=[*shape.rgb, 1],
            mass=item.mass / len(item.shapes),
            # Sliding, twisting and rolling friction. condim=6 enables all three, so
            # items resist spinning in the jaws and the ball does not roll forever.
            friction=[1.0, 0.01, 0.001],
            condim=6,
        )


def _dress_can(spec: mujoco.MjSpec) -> None:
    """Cover the plain can with a scan of a real one. Looks only: contacts still use the cylinder."""
    points = np.loadtxt(CAN_SCAN / "points.xyz")
    spec.add_mesh(name="can_scan", file=str(CAN_SCAN / "textured_simple.obj"), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.add_texture(name="can_label", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(CAN_SCAN / "texture_map.png"))
    material = spec.add_material(name="can_label")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "can_label"
    plain = spec.geom("can_0")
    plain.group = 3  # hidden
    spec.body("can").add_geom(
        name="can_look",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="can_scan",
        material="can_label",
        pos=plain.pos - (points.min(0) + points.max(0)) / 2,
        contype=0,
        conaffinity=0,
        mass=0,
        group=2,
    )


def build_model(items: tuple[Item, ...] = ITEMS) -> mujoco.MjModel:
    """Build the scene. Keyframe "home" has the arm at rest and every item in place."""
    if not PANDA_XML.exists():
        raise FileNotFoundError(f"{PANDA_XML} is missing. Run scripts/setup.sh first.")
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.modelname = "tabletop"
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # with impratio, reduces slow slipping in a grasp
    spec.option.impratio = 10

    _cancel_arm_gravity(spec)  # must run before the items are added, so they still fall
    _add_surroundings(spec)
    _set_up_gripper(spec)
    _add_tool_point_and_cameras(spec)
    for item in items:
        _add_item(spec, item)
    if any(item.name == "can" for item in items) and CAN_SCAN.exists():
        _dress_can(spec)

    home = spec.key("home")
    item_qpos = [[*i.xy, 0, np.cos(i.yaw / 2), 0, 0, np.sin(i.yaw / 2)] for i in items]
    home.qpos = np.concatenate([HOME_ARM_QPOS, [FINGER_OPEN] * 2, *item_qpos])
    home.ctrl = np.append(HOME_ARM_QPOS, FINGER_OPEN)
    return spec.compile()


def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Return the arm and all items to their starting positions."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
