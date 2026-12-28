"""Unpack the 3D scans of DexYCB's objects, shrink their pictures, and keep a copy for use without the SSD.

    .venv/bin/python scripts/prepare_scans.py
"""

import shutil
import tarfile

from PIL import Image

from hdr.sim.scans import SCANS, TEXTURE
from hdr.sim.scene import REPO_ROOT

MODELS, COPY = (REPO_ROOT / folder / "dexycb/models" for folder in ("data", "data_copy"))
FILES = ("points.xyz", "textured_simple.obj", "texture_map.png")
PIXELS = 1024  # the originals are 4096 wide, 50 MB each once loaded

if __name__ == "__main__":
    folders = [folder for folder, _ in SCANS.values()]
    missing = {f"models/{folder}/{file}" for folder in folders for file in FILES if not (MODELS / folder / file).exists()}
    if missing:
        with tarfile.open(MODELS.parent / "archives/models.tar.gz") as archive:
            archive.extractall(MODELS.parent, [m for m in archive if m.name in missing], filter="data")
    for folder in folders:
        if not (MODELS / folder / TEXTURE).exists():
            Image.open(MODELS / folder / "texture_map.png").convert("RGB").resize((PIXELS, PIXELS)).save(MODELS / folder / TEXTURE)
        (COPY / folder).mkdir(parents=True, exist_ok=True)
        for file in ("points.xyz", "textured_simple.obj", TEXTURE):
            shutil.copy(MODELS / folder / file, COPY / folder / file)
        print(folder)
