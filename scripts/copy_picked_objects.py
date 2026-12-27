"""Which of the people's pickups can our robot copy? Run follow_picked_objects.py first.

    .venv/bin/python scripts/copy_picked_objects.py

Each object is a plain box in the simulator, with the size and place seen in the videos. The names
are only used to print the results.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hdr.data.dexycb import DEXYCB, picked_object
from hdr.retarget.replay import try_clip
from hdr.vision.picked import PICKUPS, box_points, load_pickup


def copy(folder: Path) -> tuple[str, str]:
    clip, sizes = load_pickup(folder)
    try:
        result = try_clip(clip, box_points(sizes), sizes)
    except ValueError:
        outcome = "hand not seen in time"
    else:
        outcome = "lifted" if result.lifted else "too wide" if result.how.startswith("held") else result.how
    return picked_object(folder)[1], outcome


if __name__ == "__main__":
    folders = [f.parent for f in sorted(DEXYCB.glob("*-subject-*/*/meta.yml")) if (PICKUPS / f"{f.parent.name}.npz").exists()]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(copy, folders, chunksize=4))
    for name in sorted({name for name, _ in results}):
        counts = Counter(outcome for other, outcome in results if other == name)
        print(f"{name:18s}", ", ".join(f"{count} {outcome}" for outcome, count in counts.most_common()))
    print(f"\nAll {len(results)}:", ", ".join(f"{n} {what}" for what, n in Counter(o for _, o in results).most_common()))
