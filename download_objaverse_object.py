#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import objaverse


def extract_uid_from_shard(shard_dir: Path) -> str:
    metadata = np.load(shard_dir / "metadata.npy", allow_pickle=True).item()
    object_keys = sorted(key for key in metadata.keys() if key != "right_hand")
    if len(object_keys) != 1:
        raise ValueError(f"Expected exactly one object key, found: {object_keys}")
    return object_keys[0]


def resolve_uid(uid: str | None, shard_dir: Path | None) -> str:
    if uid:
        return uid.strip()
    if shard_dir is None:
        raise ValueError("Either --uid or --shard-dir must be provided.")
    return extract_uid_from_shard(shard_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uid", default=None, help="Objaverse UID")
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=None,
        help="ForeHOI shard directory used to extract the object UID",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to save annotation json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to copy the downloaded object into",
    )
    args = parser.parse_args()

    uid = resolve_uid(args.uid, args.shard_dir)
    print(f"uid: {uid}")

    annotations = objaverse.load_annotations([uid])
    annotation = annotations.get(uid)
    if annotation is None:
        raise SystemExit(f"UID not found in Objaverse annotations: {uid}")

    print("annotation:")
    print(json.dumps(annotation, indent=2, ensure_ascii=False))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(annotation, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"saved annotation json to {args.out_json}")

    objects = objaverse.load_objects([uid])
    object_path = objects.get(uid)
    if object_path is None:
        raise SystemExit(f"UID found, but object download failed: {uid}")

    print(f"downloaded object: {object_path}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(object_path)
        dst_path = args.out_dir / src_path.name
        shutil.copy2(src_path, dst_path)
        print(f"copied object to: {dst_path}")


if __name__ == "__main__":
    main()
