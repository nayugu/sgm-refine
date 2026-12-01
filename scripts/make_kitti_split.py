import json

split = {
    "note": "KITTI 2015 training scenes. Boundary at 156/157 chosen from "
    "devkit/mapping/train_mapping.txt so that no raw drive appears "
    "in both sets.",
    "train": list(range(0, 157)),
    "val": list(range(157, 200)),
}
with open("configs/kitti_split.json", "w") as f:
    json.dump(split, f, indent=2)
