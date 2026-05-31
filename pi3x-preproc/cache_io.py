import json
from pathlib import Path

import numpy as np


def load_cached_forehoi_clip(cache_dir: Path, max_frames: int | None = None) -> dict:
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    frame_count = int(meta["frame_count"])
    if max_frames is not None:
        frame_count = min(frame_count, int(max_frames))

    hand_vertices_world = np.load(cache_dir / "hand_vertices_world.npy").astype(np.float32)
    hand_rigid_transforms = np.load(cache_dir / "hand_rigid_transforms.npy").astype(np.float32)
    hand_triangle_indices = np.load(cache_dir / "hand_triangle_indices.npy").astype(np.int32)
    hand_vertex_texcoords = np.load(cache_dir / "hand_vertex_texcoords.npy").astype(np.float32)
    object_poses = np.load(cache_dir / "object_poses.npy").astype(np.float32)
    sampled_frame_indices = np.load(cache_dir / "sampled_frame_indices.npy").astype(np.int32)

    object_parts_root = meta.get("object_parts_root")
    object_parts_key = meta.get("object_parts_key")
    if object_parts_root and object_parts_key:
        parts_base = Path(object_parts_root) / object_parts_key
    else:
        parts_base = cache_dir / "object_parts"

    object_parts = []
    for part_meta in meta["object_parts"]:
        part_dir = parts_base / part_meta["key"]
        object_parts.append(
            {
                "name": part_meta["name"],
                "key": part_meta["key"],
                "vertex_positions_local": np.load(part_dir / "vertex_positions_local.npy").astype(np.float32),
                "triangle_indices": np.load(part_dir / "triangle_indices.npy").astype(np.int32),
                "vertex_texcoords": np.load(part_dir / "vertex_texcoords.npy").astype(np.float32),
                "texture_path": str(part_dir / part_meta["texture_file"]),
            }
        )

    return {
        "cache_dir": cache_dir,
        "frame_count": frame_count,
        "handedness": meta["handedness"],
        "hand_texture_path": str(cache_dir / meta["hand_texture_file"]),
        "hand_vertices_world": hand_vertices_world[:frame_count],
        "hand_rigid_transforms": hand_rigid_transforms[:frame_count],
        "hand_triangle_indices": hand_triangle_indices,
        "hand_vertex_texcoords": hand_vertex_texcoords,
        "object_poses": object_poses[:frame_count],
        "sampled_frame_indices": sampled_frame_indices,
        "object_parts": object_parts,
        "clip_bbox_min": np.asarray(meta["clip_bbox_min"], dtype=np.float32),
        "clip_bbox_max": np.asarray(meta["clip_bbox_max"], dtype=np.float32),
        "source_shard_dir": meta.get("source_shard_dir"),
        "objaverse_asset_path": meta.get("objaverse_asset_path"),
    }
