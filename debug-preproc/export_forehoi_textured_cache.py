#!/usr/bin/env python3
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from forehoi_scene_bridge import compute_global_bbox
from preprocess.export_forehoi_textured_rrd import (
    DEFAULT_HAND_TEXTURE_MAX_SIZE,
    build_textured_hand_mesh,
    choose_hand_texture,
    get_hand_template_obj,
    load_hand_template_mesh,
)
from preprocess.reconstruct_forehoi_object import (
    load_obj_geometry,
    load_object_data,
    map_object_points_to_pose_basis,
    mirror_world_points,
    object_pose_from_metadata,
)


DEFAULT_OBJAVERSE_ROOT = ROOT_DIR / "objaverse_assets"
DEFAULT_VIEW_MARGIN_PX = 16
DEFAULT_APPEND_MOTION_MAX_ATTEMPTS = 128


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _make_transform(rotation: np.ndarray | None = None, translation: np.ndarray | None = None) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    if rotation is not None:
        transform[:3, :3] = np.asarray(rotation, dtype=np.float32)
    if translation is not None:
        transform[:3, 3] = np.asarray(translation, dtype=np.float32)
    return transform


def _axis_angle_to_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float32)
    axis = axis / max(np.linalg.norm(axis), 1e-8)
    x, y, z = axis
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    one_minus_c = 1.0 - c
    return np.asarray(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float32,
    )


def _apply_transform_to_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _sample_uniform_frame_indices(total_frames: int, max_frames: int | None) -> np.ndarray:
    if max_frames is None or max_frames >= total_frames:
        return np.arange(total_frames, dtype=np.int32)
    if max_frames <= 0:
        raise ValueError("max_frames must be positive when provided")
    indices = np.linspace(0, total_frames - 1, num=max_frames)
    return np.rint(indices).astype(np.int32)


def _load_transforms(transforms_path: Path) -> dict:
    with gzip.open(transforms_path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _select_reference_camera_from_transforms(
    transforms: dict,
    points_world: np.ndarray,
    source_frame_idx: int,
    source_total_frame_count: int,
) -> dict:
    views = transforms["views"]
    resolution = int(transforms["resolution"])
    first_fallback = None
    for view_index, view in enumerate(views):
        camera_poses = view["camera_poses"]
        reference_frame_idx = _map_source_frame_to_reference_index(
            source_frame_idx=source_frame_idx,
            source_total_frame_count=source_total_frame_count,
            reference_frame_count=len(camera_poses),
        )
        camera_pose = np.asarray(camera_poses[reference_frame_idx]["pose"], dtype=np.float32)
        candidate = {
            "view_index": int(view_index),
            "source_frame_idx": int(source_frame_idx),
            "reference_frame_idx": int(reference_frame_idx),
            "camera_angle_x": float(view["camera_angle_x"]),
            "resolution": resolution,
            "camera_pose": camera_pose,
        }
        if first_fallback is None:
            first_fallback = candidate
        if _points_fit_pinhole_view(
            points_world=np.asarray(points_world, dtype=np.float32),
            camera_pose=camera_pose,
            camera_angle_x=float(view["camera_angle_x"]),
            resolution=resolution,
        ):
            return candidate
    if first_fallback is None:
        raise RuntimeError("No reference camera views found in transforms payload.")
    return first_fallback


def _extract_reference_camera(
    shard_dir: Path,
    points_world: np.ndarray,
    source_frame_idx: int,
    source_total_frame_count: int,
) -> dict:
    transforms = _load_transforms(Path(shard_dir) / "transforms.json")
    return _select_reference_camera_from_transforms(
        transforms=transforms,
        points_world=points_world,
        source_frame_idx=source_frame_idx,
        source_total_frame_count=source_total_frame_count,
    )


def _compute_combined_center_and_scale(hand_vertices: np.ndarray, object_vertices: np.ndarray) -> tuple[np.ndarray, float]:
    bbox_min, bbox_max = compute_global_bbox([hand_vertices, object_vertices])
    center = ((bbox_min + bbox_max) * 0.5).astype(np.float32)
    scale = float(np.linalg.norm(bbox_max - bbox_min))
    return center, scale


def _map_source_frame_to_reference_index(
    source_frame_idx: int,
    source_total_frame_count: int,
    reference_frame_count: int,
) -> int:
    if source_total_frame_count <= 0:
        raise ValueError("source_total_frame_count must be positive")
    if reference_frame_count <= 0:
        raise ValueError("reference_frame_count must be positive")
    if source_frame_idx < 0 or source_frame_idx >= source_total_frame_count:
        raise IndexError(
            f"source_frame_idx {source_frame_idx} out of range for source_total_frame_count {source_total_frame_count}"
        )
    if source_total_frame_count == 1 or reference_frame_count == 1:
        return 0
    alpha = float(source_frame_idx) / float(source_total_frame_count - 1)
    return int(np.clip(np.rint(alpha * float(reference_frame_count - 1)), 0, reference_frame_count - 1))


def _make_centered_rigid_transform(center: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    center = np.asarray(center, dtype=np.float32)
    return (
        _make_transform(translation=translation)
        @ _make_transform(translation=center)
        @ _make_transform(rotation=rotation)
        @ _make_transform(translation=-center)
    ).astype(np.float32)


def _world_to_camera(points_world: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    camera_pose = np.asarray(camera_pose, dtype=np.float32)
    world_to_camera = np.linalg.inv(camera_pose).astype(np.float32)
    return _apply_transform_to_points(points_world, world_to_camera)


def _points_fit_pinhole_view(
    points_world: np.ndarray,
    camera_pose: np.ndarray,
    camera_angle_x: float,
    resolution: int,
    margin_px: int = DEFAULT_VIEW_MARGIN_PX,
) -> bool:
    points_camera = _world_to_camera(np.asarray(points_world, dtype=np.float32), camera_pose)
    depth = -points_camera[:, 2]
    if np.any(depth <= 1e-6):
        return False

    focal_x = 0.5 * float(resolution) / np.tan(0.5 * float(camera_angle_x))
    focal_y = focal_x
    principal = 0.5 * float(resolution)
    pixel_x = focal_x * (points_camera[:, 0] / depth) + principal
    pixel_y = focal_y * (points_camera[:, 1] / depth) + principal
    min_px = float(margin_px)
    max_px = float(resolution - margin_px)
    return bool(
        np.all(pixel_x >= min_px)
        and np.all(pixel_x <= max_px)
        and np.all(pixel_y >= min_px)
        and np.all(pixel_y <= max_px)
    )


def _build_appended_motion_transforms(
    hand_vertices_last: np.ndarray,
    object_vertices_last: np.ndarray,
    append_motion_frames: int,
    rng: np.random.Generator,
    camera_pose: np.ndarray | None = None,
    camera_angle_x: float | None = None,
    resolution: int | None = None,
) -> tuple[list[np.ndarray], dict]:
    if append_motion_frames <= 0:
        return [], {
            "append_motion_frames": 0,
            "rotation_center": None,
            "translation_endpoint": None,
            "rotation_axis": None,
            "rotation_angle_deg": 0.0,
            "scale_ref": 0.0,
            "view_constrained": False,
        }

    center, scale_ref = _compute_combined_center_and_scale(hand_vertices_last, object_vertices_last)
    view_constrained = camera_pose is not None and camera_angle_x is not None and resolution is not None
    base_points = np.concatenate(
        [
            np.asarray(hand_vertices_last, dtype=np.float32),
            np.asarray(object_vertices_last, dtype=np.float32),
        ],
        axis=0,
    )

    transforms = None
    translation_endpoint = None
    rotation_axis = None
    rotation_angle_deg = 0.0
    for _ in range(DEFAULT_APPEND_MOTION_MAX_ATTEMPTS):
        translation_dir_xy = rng.normal(size=2).astype(np.float32)
        translation_dir_xy /= max(np.linalg.norm(translation_dir_xy), 1e-8)
        translation_endpoint = np.array(
            [
                translation_dir_xy[0] * rng.uniform(scale_ref, 2.0 * scale_ref),
                translation_dir_xy[1] * rng.uniform(scale_ref, 2.0 * scale_ref),
                0.0,
            ],
            dtype=np.float32,
        )

        rotation_axis = rng.normal(size=3).astype(np.float32)
        rotation_axis /= max(np.linalg.norm(rotation_axis), 1e-8)
        rotation_angle_deg = float(rng.uniform(30.0, 90.0))
        rotation_angle_rad = np.deg2rad(rotation_angle_deg)

        transforms = []
        valid = True
        for step in range(1, append_motion_frames + 1):
            alpha = float(step) / float(append_motion_frames)
            step_rotation = _axis_angle_to_matrix(rotation_axis, rotation_angle_rad * alpha)
            step_translation = translation_endpoint * alpha
            transform = _make_centered_rigid_transform(center, step_rotation, step_translation)
            if view_constrained and not _points_fit_pinhole_view(
                _apply_transform_to_points(base_points, transform),
                camera_pose=np.asarray(camera_pose, dtype=np.float32),
                camera_angle_x=float(camera_angle_x),
                resolution=int(resolution),
            ):
                valid = False
                break
            transforms.append(transform)
        if valid:
            break
    else:
        raise RuntimeError("Failed to sample an appended motion that stays inside the reference camera view.")

    return transforms, {
        "append_motion_frames": append_motion_frames,
        "rotation_center": center.tolist(),
        "translation_endpoint": translation_endpoint.astype(np.float32).tolist(),
        "rotation_axis": rotation_axis.astype(np.float32).tolist(),
        "rotation_angle_deg": rotation_angle_deg,
        "scale_ref": scale_ref,
        "view_constrained": view_constrained,
    }


def resolve_objaverse_asset_path(shard_dir: Path, objaverse_root: Path | None = None) -> Path:
    objaverse_root = Path(objaverse_root) if objaverse_root is not None else DEFAULT_OBJAVERSE_ROOT
    object_key, _ = load_object_data(Path(shard_dir))
    asset_path = objaverse_root / f"{object_key}.glb"
    if asset_path.exists():
        return asset_path
    alt_asset_path = objaverse_root / f"{object_key}.gltf"
    if alt_asset_path.exists():
        return alt_asset_path
    raise FileNotFoundError(
        f"Failed to resolve Objaverse asset for object key {object_key} under {objaverse_root}"
    )


def _texture_image_from_material(material) -> Image.Image | None:
    if material is None:
        return None
    image = getattr(material, "image", None)
    if image is not None:
        return image.convert("RGBA")
    image = getattr(material, "baseColorTexture", None)
    if image is not None:
        return image.convert("RGBA")
    return None


def _flat_color_from_material(material) -> np.ndarray:
    color = getattr(material, "main_color", None)
    if color is None:
        color = getattr(material, "baseColorFactor", [200, 200, 200, 255])
    return np.asarray(color, dtype=np.uint8)


def _save_texture_image(texture_path: Path, material) -> None:
    image = _texture_image_from_material(material)
    if image is not None:
        image.save(texture_path)
        return
    Image.fromarray(_flat_color_from_material(material).reshape(1, 1, 4), mode="RGBA").save(texture_path)


def _compute_bbox_transform(source_vertices: np.ndarray, target_vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_min = source_vertices.min(axis=0)
    source_max = source_vertices.max(axis=0)
    target_min = target_vertices.min(axis=0)
    target_max = target_vertices.max(axis=0)
    source_center = (source_min + source_max) * 0.5
    target_center = (target_min + target_max) * 0.5
    source_extent = source_max - source_min
    target_extent = target_max - target_min
    safe_source_extent = np.maximum(source_extent, 1e-6)
    scale = float(np.mean(target_extent / safe_source_extent))
    return source_center.astype(np.float32), np.asarray([*target_center, scale], dtype=np.float32)


def _load_objaverse_parts(
    objaverse_asset_path: Path,
    target_object_mesh_path: Path,
    handedness: str,
    out_dir: Path,
    object_parts_root: Path | None = None,
    asset_key: str = "",
) -> list[dict]:
    if object_parts_root is not None and asset_key:
        shared_parts_dir = object_parts_root / asset_key
    else:
        shared_parts_dir = out_dir / "object_parts"

    if shared_parts_dir.exists():
        manifest_data = json.loads((shared_parts_dir / "manifest.json").read_text(encoding="utf-8"))
        return manifest_data["parts"], manifest_data["scale_info"]

    scene = trimesh.load(objaverse_asset_path, force="scene")
    target_vertices, _ = load_obj_geometry(target_object_mesh_path)

    source_mesh_vertices = []
    per_node_geometry = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        local_vertices = np.asarray(geometry.vertices, dtype=np.float32)
        transform = np.asarray(transform, dtype=np.float32)
        transformed = (
            np.c_[local_vertices, np.ones(len(local_vertices), dtype=np.float32)] @ transform.T
        )[:, :3]
        source_mesh_vertices.append(transformed)
        per_node_geometry.append((node_name, geometry_name, geometry, transformed))

    source_vertices = np.vstack(source_mesh_vertices)
    source_center, target_info = _compute_bbox_transform(source_vertices, target_vertices)
    target_center = target_info[:3]
    scale = float(target_info[3])

    manifest_parts = []
    object_parts_dir = _ensure_dir(shared_parts_dir)
    for idx, (node_name, geometry_name, geometry, transformed) in enumerate(per_node_geometry):
        key = f"part_{idx:03d}"
        part_dir = _ensure_dir(object_parts_dir / key)
        aligned_vertices = ((transformed - source_center) * scale + target_center).astype(np.float32)
        aligned_vertices = map_object_points_to_pose_basis(aligned_vertices)
        if handedness == "left":
            aligned_vertices = mirror_world_points(aligned_vertices)
        uv = getattr(geometry.visual, "uv", None)
        if uv is None:
            uv = np.zeros((len(aligned_vertices), 2), dtype=np.float32)
        else:
            uv = np.asarray(uv, dtype=np.float32)
        np.save(part_dir / "vertex_positions_local.npy", aligned_vertices)
        np.save(part_dir / "triangle_indices.npy", np.asarray(geometry.faces, dtype=np.int32))
        np.save(part_dir / "vertex_texcoords.npy", uv)
        texture_file = "albedo.png"
        _save_texture_image(part_dir / texture_file, getattr(geometry.visual, "material", None))
        manifest_parts.append(
            {
                "key": key,
                "name": f"{node_name}_{geometry_name}",
                "texture_file": texture_file,
            }
        )
    src_min = source_vertices.min(axis=0)
    src_max = source_vertices.max(axis=0)
    tgt_min = target_vertices.min(axis=0)
    tgt_max = target_vertices.max(axis=0)
    scale_info = {
        "source_center": source_center.tolist(),
        "source_extent": float(np.max(src_max - src_min)),
        "target_center": target_center.tolist(),
        "target_extent": float(np.max(tgt_max - tgt_min)),
        "alignment_scale": float(scale),
    }
    (object_parts_dir / "manifest.json").write_text(
        json.dumps({"parts": manifest_parts, "scale_info": scale_info}, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return manifest_parts, scale_info


def export_textured_cache(
    shard_dir: Path,
    objaverse_asset_path: Path,
    out_dir: Path,
    max_frames: int | None = None,
    append_motion_frames: int = 0,
    random_seed: int | None = None,
    hand_texture_max_size: int | None = DEFAULT_HAND_TEXTURE_MAX_SIZE,
    handedness: str = "right",
    object_parts_root: Path | None = None,
    asset_key: str = "",
) -> dict:
    out_dir = _ensure_dir(out_dir)
    _, object_data = load_object_data(shard_dir)
    total_frame_count = int(object_data["trans"].shape[0])
    sampled_frame_indices = _sample_uniform_frame_indices(total_frame_count, max_frames)
    sampled_frame_count = int(len(sampled_frame_indices))
    rng = np.random.default_rng(random_seed)

    hand_template = load_hand_template_mesh(get_hand_template_obj(handedness))
    hand_texture_src = choose_hand_texture(random_seed=random_seed)
    hand_texture_dst = out_dir / "hand_texture.png"
    hand_texture_image = Image.open(hand_texture_src).convert("RGBA")
    if hand_texture_max_size is not None:
        hand_texture_image.thumbnail((hand_texture_max_size, hand_texture_max_size), Image.Resampling.LANCZOS)
    hand_texture_image.save(hand_texture_dst)

    hand_vertices_world = []
    object_poses = []
    hand_rigid_transforms = []
    object_vertices_local_parts = []
    object_vertices_world = []

    object_parts, scale_info = _load_objaverse_parts(
        objaverse_asset_path=objaverse_asset_path,
        target_object_mesh_path=shard_dir / "object_mesh.obj",
        handedness=handedness,
        out_dir=out_dir,
        object_parts_root=object_parts_root,
        asset_key=asset_key,
    )
    if object_parts_root is not None and asset_key:
        parts_base = object_parts_root / asset_key
    else:
        parts_base = out_dir / "object_parts"
    for part_meta in object_parts:
        part_vertices = np.load(parts_base / part_meta["key"] / "vertex_positions_local.npy")
        object_vertices_local_parts.append(part_vertices.astype(np.float32))

    for frame_idx in sampled_frame_indices.tolist():
        hand_mesh = build_textured_hand_mesh(
            shard_dir=shard_dir,
            frame_idx=frame_idx,
            hand_texture_image=np.asarray(hand_texture_image),
            template=hand_template,
            handedness=handedness,
        )
        hand_vertices_world.append(hand_mesh["vertex_positions"].astype(np.float32))
        hand_rigid_transforms.append(np.eye(4, dtype=np.float32))
        pose = object_pose_from_metadata(
            object_data["rot"][frame_idx],
            object_data["trans"][frame_idx],
            handedness=handedness,
        ).astype(np.float32)
        object_poses.append(pose)
        for part_vertices in object_vertices_local_parts:
            object_vertices_world.append((part_vertices @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32))

    last_object_vertices = np.concatenate(
        [(part_vertices @ object_poses[-1][:3, :3].T + object_poses[-1][:3, 3]).astype(np.float32)
         for part_vertices in object_vertices_local_parts],
        axis=0,
    )
    appended_transforms, appended_motion_meta = _build_appended_motion_transforms(
        hand_vertices_last=hand_vertices_world[-1],
        object_vertices_last=last_object_vertices,
        append_motion_frames=append_motion_frames,
        rng=rng,
    )
    last_hand_vertices = hand_vertices_world[-1].copy()
    last_object_pose = object_poses[-1].copy()
    for transform in appended_transforms:
        hand_vertices_world.append(_apply_transform_to_points(last_hand_vertices, transform))
        hand_rigid_transforms.append(transform.astype(np.float32))
        object_poses.append((transform @ last_object_pose).astype(np.float32))
        for part_vertices in object_vertices_local_parts:
            world_vertices = (part_vertices @ object_poses[-1][:3, :3].T + object_poses[-1][:3, 3]).astype(np.float32)
            object_vertices_world.append(world_vertices)

    clip_bbox_min, clip_bbox_max = compute_global_bbox(hand_vertices_world + object_vertices_world)
    np.save(out_dir / "hand_vertices_world.npy", np.stack(hand_vertices_world, axis=0))
    np.save(out_dir / "hand_triangle_indices.npy", hand_template["triangle_indices"].astype(np.int32))
    np.save(out_dir / "hand_vertex_texcoords.npy", hand_template["vertex_texcoords"].astype(np.float32))
    np.save(out_dir / "object_poses.npy", np.stack(object_poses, axis=0))
    np.save(out_dir / "hand_rigid_transforms.npy", np.stack(hand_rigid_transforms, axis=0))
    np.save(out_dir / "sampled_frame_indices.npy", sampled_frame_indices.astype(np.int32))

    meta = {
        "frame_count": len(hand_vertices_world),
        "source_total_frame_count": total_frame_count,
        "sampled_frame_count": sampled_frame_count,
        "frame_sampling": "uniform",
        "handedness": handedness,
        "clip_bbox_min": clip_bbox_min.tolist(),
        "clip_bbox_max": clip_bbox_max.tolist(),
        "hand_texture_file": hand_texture_dst.name,
        "object_parts": object_parts,
        "object_parts_root": str(object_parts_root) if object_parts_root is not None else None,
        "object_parts_key": asset_key if asset_key else None,
        "source_shard_dir": str(shard_dir),
        "objaverse_asset_path": str(objaverse_asset_path),
        "append_motion": appended_motion_meta,
        "object_scale_info": scale_info,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a textured ForeHOI clip cache for BlenderProc rendering.")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--objaverse-asset", type=Path, default=None)
    parser.add_argument("--objaverse-root", type=Path, default=DEFAULT_OBJAVERSE_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--append-motion-frames", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--handedness", choices=("right", "left"), default="right")
    parser.add_argument("--hand-texture-max-size", type=int, default=DEFAULT_HAND_TEXTURE_MAX_SIZE)
    parser.add_argument("--object-parts-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    objaverse_asset_path = args.objaverse_asset
    if objaverse_asset_path is None:
        objaverse_asset_path = resolve_objaverse_asset_path(
            shard_dir=args.shard_dir,
            objaverse_root=args.objaverse_root,
        )
    asset_key = objaverse_asset_path.stem
    result = export_textured_cache(
        shard_dir=args.shard_dir,
        objaverse_asset_path=objaverse_asset_path,
        out_dir=args.output_dir,
        max_frames=args.max_frames,
        append_motion_frames=args.append_motion_frames,
        random_seed=args.random_seed,
        hand_texture_max_size=args.hand_texture_max_size,
        handedness=args.handedness,
        object_parts_root=args.object_parts_root,
        asset_key=asset_key,
    )
    print(f"frame_count {result['frame_count']}")
    print(f"sampled_frame_count {result['sampled_frame_count']}")
    print(f"handedness {result['handedness']}")
    print(f"object_part_count {len(result['object_parts'])}")
    print(f"objaverse_asset_path {objaverse_asset_path}")
    print(f"cache_dir {args.output_dir}")


if __name__ == "__main__":
    main()
