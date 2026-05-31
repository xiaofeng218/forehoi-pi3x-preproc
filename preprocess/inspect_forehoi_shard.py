import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def count_obj_geometry(obj_path: Path) -> tuple[int, int]:
    vertex_count = 0
    face_count = 0
    with obj_path.open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                vertex_count += 1
            elif line.startswith("f "):
                face_count += 1
    return vertex_count, face_count


def load_transforms(transforms_path: Path) -> dict:
    with gzip.open(transforms_path, "rt") as handle:
        return json.load(handle)


def summarize_shard(shard_dir: Path) -> dict:
    metadata = np.load(shard_dir / "metadata.npy", allow_pickle=True).item()
    object_keys = sorted(key for key in metadata.keys() if key != "right_hand")
    if len(object_keys) != 1:
        raise ValueError(f"Expected exactly one object key, found {object_keys}")
    object_key = object_keys[0]

    hand = metadata["right_hand"]
    obj = metadata[object_key]
    transforms = load_transforms(shard_dir / "transforms.json")
    vertex_count, face_count = count_obj_geometry(shard_dir / "object_mesh.obj")

    return {
        "metadata_top_keys": sorted(metadata.keys()),
        "object_key": object_key,
        "hand_frame_count": int(hand["pose"].shape[0]),
        "object_frame_count": int(obj["trans"].shape[0]),
        "object_mesh_vertex_count": vertex_count,
        "object_mesh_face_count": face_count,
        "transform_view_count": len(transforms["views"]),
        "transform_object_pose_count": len(transforms["object_poses"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_shard(args.shard_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
