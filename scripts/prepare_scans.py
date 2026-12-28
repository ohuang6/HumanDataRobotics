"""Unpack the 3D scans of DexYCB's objects, shrink their pictures, and keep a copy for use without the SSD.

The other YCB objects are downloaded, about 150 MB in all. evaluate_pickups.py tests with them.

    .venv/bin/python scripts/prepare_scans.py
"""

import shutil
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from hdr.sim.scans import MORE_SCANS, SCANS, TEXTURE
from hdr.sim.scene import REPO_ROOT

MODELS, COPY = (REPO_ROOT / folder / "dexycb/models" for folder in ("data", "data_copy"))
FILES = ("points.xyz", "textured_simple.obj", "texture_map.png")
PIXELS = 1024  # the originals are 4096 wide, 50 MB each once loaded
MORE, MORE_COPY = (REPO_ROOT / folder / "ycb/models" for folder in ("data", "data_copy"))
YCB = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz"


def shrink_and_copy(folder: Path, copy: Path) -> None:
    if not (folder / TEXTURE).exists():
        Image.open(folder / "texture_map.png").convert("RGB").resize((PIXELS, PIXELS)).save(folder / TEXTURE)
    copy.mkdir(parents=True, exist_ok=True)
    for file in ("points.xyz", "textured_simple.obj", TEXTURE):
        shutil.copy(folder / file, copy / file)
    print(folder.name, flush=True)


def download(name: str) -> None:
    """Get one YCB object, with its files named like DexYCB's."""
    folder, archive = MORE / name, MORE.parent / "archives" / f"{name}.tgz"
    if all((folder / file).exists() for file in FILES):
        return
    for place in (folder, archive.parent):
        place.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(YCB.format(name), archive)
    with tarfile.open(archive) as files:
        for inside, file in (("textured.obj", "textured_simple.obj"), ("texture_map.png", "texture_map.png")):
            (folder / file).write_bytes(files.extractfile(f"{name}/google_16k/{inside}").read())
    corners = [line.split()[1:4] for line in (folder / "textured_simple.obj").read_text().splitlines() if line.startswith("v ")]
    np.savetxt(folder / "points.xyz", np.array(corners, dtype=float), fmt="%.6f")

if __name__ == "__main__":
    folders = [folder for folder, _ in SCANS.values()]
    missing = {f"models/{folder}/{file}" for folder in folders for file in FILES if not (MODELS / folder / file).exists()}
    if missing:
        with tarfile.open(MODELS.parent / "archives/models.tar.gz") as archive:
            archive.extractall(MODELS.parent, [m for m in archive if m.name in missing], filter="data")
    for folder in folders:
        shrink_and_copy(MODELS / folder, COPY / folder)

    more = [folder for folder, _ in MORE_SCANS.values()]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, more))
    for folder in more:
        shrink_and_copy(MORE / folder, MORE_COPY / folder)
