#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def compute_global_bbox(vertex_sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not vertex_sets:
        raise ValueError("vertex_sets must not be empty")
    merged = np.concatenate([verts.astype(np.float32) for verts in vertex_sets], axis=0)
    return merged.min(axis=0).astype(np.float32), merged.max(axis=0).astype(np.float32)


def compute_clip_placement_translation(
    clip_bbox_min: np.ndarray,
    clip_bbox_max: np.ndarray,
    surface_center: np.ndarray,
    surface_height_z: float,
    clearance_z: float,
) -> np.ndarray:
    clip_center_xy = (clip_bbox_min[:2] + clip_bbox_max[:2]) * 0.5
    translation_xy = surface_center[:2] - clip_center_xy
    translation_z = np.float32(surface_height_z + clearance_z - clip_bbox_min[2])
    return np.array([translation_xy[0], translation_xy[1], translation_z], dtype=np.float32)


def compute_working_volume_bbox(
    clip_bbox_min: np.ndarray,
    clip_bbox_max: np.ndarray,
    camera_location: np.ndarray,
    look_at: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    points = [
        clip_bbox_min.astype(np.float32),
        clip_bbox_max.astype(np.float32),
        np.asarray(camera_location, dtype=np.float32),
    ]
    if look_at is not None:
        points.append(np.asarray(look_at, dtype=np.float32))
    stacked = np.stack(points, axis=0)
    return stacked.min(axis=0).astype(np.float32), stacked.max(axis=0).astype(np.float32)


def _load_reconstruction_dependencies():
    from preprocess.reconstruct_forehoi_hand import reconstruct_hand_frame
    from preprocess.reconstruct_forehoi_object import (
        load_obj_geometry,
        load_object_data,
        map_object_points_to_pose_basis,
        mirror_world_points,
        object_pose_from_metadata,
    )

    return {
        "reconstruct_hand_frame": reconstruct_hand_frame,
        "load_obj_geometry": load_obj_geometry,
        "load_object_data": load_object_data,
        "map_object_points_to_pose_basis": map_object_points_to_pose_basis,
        "mirror_world_points": mirror_world_points,
        "object_pose_from_metadata": object_pose_from_metadata,
    }


def _load_object_mesh_local(shard_dir: Path, handedness: str) -> tuple[np.ndarray, np.ndarray]:
    deps = _load_reconstruction_dependencies()
    verts, faces = deps["load_obj_geometry"](shard_dir / "object_mesh.obj")
    verts = deps["map_object_points_to_pose_basis"](verts)
    if handedness == "left":
        verts = deps["mirror_world_points"](verts)
    return verts.astype(np.float32), faces.astype(np.int32)


def load_forehoi_clip(
    shard_dir: Path,
    max_frames: int | None = None,
    handedness: str = "right",
) -> dict:
    deps = _load_reconstruction_dependencies()
    shard_dir = Path(shard_dir)
    _, object_data = deps["load_object_data"](shard_dir)
    frame_count = int(object_data["trans"].shape[0])
    if max_frames is not None:
        frame_count = min(frame_count, int(max_frames))

    object_vertices_local, object_faces = _load_object_mesh_local(shard_dir, handedness=handedness)

    hand_vertices_world = []
    hand_joints_world = []
    hand_world_trans = []
    hand_faces = None
    object_poses = []
    object_vertices_world = []

    for frame_idx in range(frame_count):
        hand = deps["reconstruct_hand_frame"](shard_dir, frame_idx=frame_idx, handedness=handedness)
        hand_vertices_world.append(hand["verts_world"].astype(np.float32))
        hand_joints_world.append(hand["joints_world"].astype(np.float32))
        hand_world_trans.append(hand["world_trans"].astype(np.float32))
        if hand_faces is None:
            hand_faces = hand["faces"].astype(np.int32)

        pose = deps["object_pose_from_metadata"](
            object_data["rot"][frame_idx],
            object_data["trans"][frame_idx],
            handedness=handedness,
        )
        object_poses.append(pose.astype(np.float32))
        object_vertices_world.append(
            (object_vertices_local @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
        )

    clip_bbox_min, clip_bbox_max = compute_global_bbox(hand_vertices_world + object_vertices_world)
    return {
        "shard_dir": shard_dir,
        "frame_count": frame_count,
        "handedness": handedness,
        "hand_faces": hand_faces,
        "hand_vertices_world": hand_vertices_world,
        "hand_joints_world": hand_joints_world,
        "hand_world_trans": hand_world_trans,
        "object_faces": object_faces,
        "object_vertices_local": object_vertices_local,
        "object_poses": object_poses,
        "object_vertices_world": object_vertices_world,
        "clip_bbox_min": clip_bbox_min,
        "clip_bbox_max": clip_bbox_max,
    }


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
        "reference_camera": {
            "view_index": int(meta["reference_camera"]["view_index"]),
            "source_frame_idx": int(meta["reference_camera"]["source_frame_idx"]),
            "reference_frame_idx": int(meta["reference_camera"]["reference_frame_idx"]),
            "camera_angle_x": float(meta["reference_camera"]["camera_angle_x"]),
            "resolution": int(meta["reference_camera"]["resolution"]),
            "camera_pose": np.asarray(meta["reference_camera"]["camera_pose"], dtype=np.float32),
        } if meta.get("reference_camera") else None,
    }


def _build_summary(clip: dict) -> dict:
    clip_extent = (clip["clip_bbox_max"] - clip["clip_bbox_min"]).astype(np.float32)
    hand_bbox_min, hand_bbox_max = compute_global_bbox(list(clip["hand_vertices_world"]))
    summary = {
        "frame_count": int(clip["frame_count"]),
        "handedness": clip["handedness"],
        "clip_bbox_min": clip["clip_bbox_min"].tolist(),
        "clip_bbox_max": clip["clip_bbox_max"].tolist(),
        "clip_extent": clip_extent.tolist(),
        "hand_bbox_min": hand_bbox_min.tolist(),
        "hand_bbox_max": hand_bbox_max.tolist(),
    }
    if "object_vertices_world" in clip:
        obj_bbox_min, obj_bbox_max = compute_global_bbox(clip["object_vertices_world"])
        summary["object_bbox_min"] = obj_bbox_min.tolist()
        summary["object_bbox_max"] = obj_bbox_max.tolist()
    else:
        per_frame_vertices = []
        for pose in clip["object_poses"]:
            world_parts = [
                (part["vertex_positions_local"] @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
                for part in clip["object_parts"]
            ]
            per_frame_vertices.extend(world_parts)
        obj_bbox_min, obj_bbox_max = compute_global_bbox(per_frame_vertices)
        summary["object_bbox_min"] = obj_bbox_min.tolist()
        summary["object_bbox_max"] = obj_bbox_max.tolist()
        summary["object_part_count"] = len(clip["object_parts"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a ForeHOI clip and summarize scene-bridge geometry.")
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--handedness", choices=("right", "left"), default="right")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary JSON.")
    args = parser.parse_args()

    if args.cache_dir is not None:
        clip = load_cached_forehoi_clip(args.cache_dir, max_frames=args.max_frames)
    elif args.shard_dir is not None:
        clip = load_forehoi_clip(
            shard_dir=args.shard_dir,
            max_frames=args.max_frames,
            handedness=args.handedness,
        )
    else:
        raise SystemExit("One of --shard-dir or --cache-dir is required")

    summary = _build_summary(clip)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    print(f"frame_count {summary['frame_count']}")
    print(f"handedness {summary['handedness']}")
    print(f"clip_extent {summary['clip_extent']}")
    print(f"hand_bbox_min {summary['hand_bbox_min']}")
    print(f"hand_bbox_max {summary['hand_bbox_max']}")
    print(f"object_bbox_min {summary['object_bbox_min']}")
    print(f"object_bbox_max {summary['object_bbox_max']}")


if __name__ == "__main__":
    main()
