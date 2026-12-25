"""Copy human soup can pickups from DexYCB onto the robot.

    .venv/bin/python scripts/replay_human.py            # try every clip, save side-by-side videos
    .venv/bin/mjpython scripts/replay_human.py --watch  # watch the ones that work, on repeat

The videos go to outputs/human/. They show the person's face, so they stay out of git.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

from hdr.data.dexycb import CAMERA, SOUP_CAN, clips_of, load_clip, model_points
from hdr.motion.reach import CONTROL_PERIOD
from hdr.retarget.replay import Result, build_scene, replay, start_replay, try_clip
from hdr.sim.scene import REPO_ROOT

VIDEO_CAMERA = "836212060125"  # films from the front, at table height
VIDEO_FPS = 10
OUT = REPO_ROOT / "outputs/human"


def save_video(folder: Path, result: Result) -> None:
    """The person on the left and the robot on the right, showing the same moment."""
    model, data = build_scene(result.motion)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = result.motion.object_start[:3, 3] + [-0.05, 0, 0.12]
    camera.distance, camera.azimuth, camera.elevation = 1.1, 130, -18
    pictures, every = [], 1 / VIDEO_FPS

    with mujoco.Renderer(model, height=360, width=480) as renderer:

        def film() -> None:
            if data.time >= len(pictures) * every:
                row = min(int(data.time / CONTROL_PERIOD), len(result.plan.frames) - 1)
                photo = Image.open(folder / VIDEO_CAMERA / f"color_{int(result.plan.frames[row]):06d}.jpg")
                renderer.update_scene(data, camera)
                pictures.append(Image.fromarray(np.hstack([photo.resize((480, 360)), renderer.render()])))

        replay(model, data, result.plan, film)
    pictures[0].save(
        OUT / f"{folder.name}.gif", save_all=True, append_images=pictures[1:], duration=round(1000 * every), loop=0
    )


def process(folder: Path) -> Result:
    result = try_clip(load_clip(folder), model_points())
    if result.plan:
        save_video(folder, result)
    return result


def watch(results: list[Result]) -> None:
    """Every clip uses the same robot and can, so one window can show them all in turn."""
    model, data = build_scene(results[0].motion)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.45, 0, 0.15]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.5, 130, -20
        while True:
            for result in results:
                start_replay(model, data, result.motion)
                started, shown = time.time(), 0.0

                def show() -> None:
                    nonlocal shown
                    if not viewer.is_running():
                        raise SystemExit
                    if data.time - shown >= 1 / 60:
                        shown = data.time
                        viewer.sync()
                        time.sleep(max(0, started + data.time - time.time()))

                height = replay(model, data, result.plan, show)
                print(f"lifted {height * 100:.0f} cm, {result.how}", flush=True)
                time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true", help="watch the successful ones (needs mjpython)")
    args = parser.parse_args()

    folders = clips_of(SOUP_CAN)
    if not folders:
        parser.error("no DexYCB clips found in data/dexycb. Is the SSD plugged in?")
    if args.watch:
        points = model_points()
        watch([r for r in (try_clip(load_clip(f), points) for f in folders) if r.lifted])
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(5) as pool:
            results = list(pool.map(process, folders))
        for folder, result in zip(folders, results, strict=True):
            outcome = f"lifted {result.height * 100:.0f} cm" if result.lifted else "not lifted"
            print(f"{folder.name}  {outcome:13s}  {result.how}")
        print(f"\nLifted {sum(r.lifted for r in results)} of {len(results)}. Videos are in {OUT}")
