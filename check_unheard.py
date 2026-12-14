
import gzip
import json
from pathlib import Path

base = Path("data/datasets/audionav/replica/v1")

splits = [
    "train_multiple",
    "val_multiple_unheard",
    "test_telephone",
]

for split in splits:
    path = base / split / f"{split}.json.gz"

    with gzip.open(path, "rt") as f:
        data = json.load(f)

    episodes = data["episodes"]

    scenes = sorted(set(ep["scene_id"].split("/")[0] for ep in episodes))
    sounds = sorted(set(ep.get("info", {}).get("sound", "?")
                        for ep in episodes))

    print(f"\n===== {split} =====")
    print("Episodes:", len(episodes))
    print("Scenes:", scenes)
    print("Sounds:", sounds)
