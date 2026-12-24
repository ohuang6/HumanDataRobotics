"""Save what each camera sees at the home pose to outputs/."""

import mujoco
from PIL import Image

from hdr.sim.scene import REPO_ROOT, build_model, reset

model = build_model()
data = mujoco.MjData(model)
reset(model, data)

out = REPO_ROOT / "outputs"
out.mkdir(exist_ok=True)
with mujoco.Renderer(model, height=720, width=960) as renderer:
    for camera in ("third_person", "wrist"):
        renderer.update_scene(data, camera=camera)
        path = out / f"{camera}.png"
        Image.fromarray(renderer.render()).save(path)
        print(path)
