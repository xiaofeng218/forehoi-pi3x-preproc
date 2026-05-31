#!/usr/bin/env python3
try:
    import blenderproc as bproc
except (ModuleNotFoundError, RuntimeError):  # pragma: no cover - exercised only outside BlenderProc runtime
    bproc = None
try:
    import bpy
except ModuleNotFoundError:  # pragma: no cover - exercised only outside Blender runtime
    bpy = None

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from forehoi_scene_bridge import (
    compute_clip_placement_translation,
    compute_working_volume_bbox,
    load_cached_forehoi_clip,
    load_forehoi_clip,
)


HAND_CATEGORY_ID = 1001
OBJECT_CATEGORY_ID = 1002
SUPPORT_SURFACE_KEYWORDS = ("table", "desk", "cabinet", "shelf", "nightstand", "dresser")


def _default_camera_cfg() -> dict:
    return {
        "width": 512,
        "height": 512,
        "location": np.asarray([0.0, -1.0, 0.0], dtype=np.float32),
        "look_at": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        "fov": 0.9,
    }


def _resolve_render_device_config(config: dict) -> dict:
    desired_gpu_device_type = config.get("desired_gpu_device_type", ["CUDA", "HIP"])
    if not isinstance(desired_gpu_device_type, list):
        desired_gpu_device_type = [desired_gpu_device_type]
    return {
        "use_only_cpu": bool(config.get("use_only_cpu", False)),
        "desired_gpu_device_type": [str(device_type) for device_type in desired_gpu_device_type],
    }


def _apply_render_device_config(bproc, render_device_cfg: dict) -> None:
    bproc.renderer.set_render_devices(
        use_only_cpu=render_device_cfg["use_only_cpu"],
        desired_gpu_device_type=render_device_cfg["desired_gpu_device_type"],
    )
    if bpy is None or render_device_cfg["use_only_cpu"]:
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for device in getattr(prefs, "devices", []):
        if getattr(device, "type", None) == "CPU":
            device.use = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render ForeHOI hand-object motion inside a Front3D scene.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--clip-cache-dir", type=Path, default=None)
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--front-json", type=Path, default=None)
    parser.add_argument("--future-folder", type=Path, default=None)
    parser.add_argument("--front-texture-folder", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-debug-blend", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--clearance-z", type=float, default=None)
    parser.add_argument("--scene-random-seed", type=int, default=None)
    parser.add_argument("--handedness", choices=("right", "left"), default=None)
    parser.add_argument("--batch-config-path", type=Path, default=None)
    return parser.parse_args()


def load_runtime_config(config_path: Path) -> dict:
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    camera_payload = payload.get("camera")
    camera = _default_camera_cfg()
    if camera_payload is not None:
        camera = {
            "width": int(camera_payload.get("width", camera["width"])),
            "height": int(camera_payload.get("height", camera["height"])),
            "location": np.asarray(camera_payload.get("location", camera["location"]), dtype=np.float32),
            "look_at": np.asarray(camera_payload.get("look_at", camera["look_at"]), dtype=np.float32),
            "fov": float(camera_payload.get("fov", camera["fov"])),
        }
    return {
        "clip_cache_dir": Path(payload["clip_cache_dir"]) if payload.get("clip_cache_dir") else None,
        "shard_dir": Path(payload["shard_dir"]) if payload.get("shard_dir") else None,
        "front_json": Path(payload["front_json"]),
        "future_folder": Path(payload["future_folder"]),
        "front_texture_folder": Path(payload["front_texture_folder"]),
        "output_dir": Path(payload["output_dir"]),
        "save_debug_blend": Path(payload["save_debug_blend"]) if payload.get("save_debug_blend") else None,
        "max_frames": int(payload["max_frames"]) if payload.get("max_frames") is not None else None,
        "clearance_z": float(payload.get("clearance_z", 0.12)),
        "scene_random_seed": int(payload["scene_random_seed"]) if payload.get("scene_random_seed") is not None else None,
        "handedness": payload.get("handedness", "right"),
        "use_only_cpu": bool(payload.get("use_only_cpu", False)),
        "desired_gpu_device_type": payload.get("desired_gpu_device_type", ["OPTIX", "CUDA", "HIP"]),
        "camera": camera,
    }


def resolve_runtime_config(args: argparse.Namespace) -> dict:
    config = {}
    if args.config is not None:
        config = load_runtime_config(args.config)

    overrides = {
        "shard_dir": args.shard_dir,
        "clip_cache_dir": args.clip_cache_dir,
        "front_json": args.front_json,
        "future_folder": args.future_folder,
        "front_texture_folder": args.front_texture_folder,
        "output_dir": args.output_dir,
        "save_debug_blend": args.save_debug_blend,
        "max_frames": args.max_frames,
        "clearance_z": args.clearance_z,
        "scene_random_seed": getattr(args, "scene_random_seed", None),
        "handedness": args.handedness,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value

    required = ("front_json", "future_folder", "front_texture_folder", "output_dir")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    if not config.get("clip_cache_dir") and not config.get("shard_dir"):
        raise ValueError("One of clip_cache_dir or shard_dir is required")

    if "camera" not in config:
        config["camera"] = _default_camera_cfg()
    return config


def prepare_output_layout(root_dir: Path) -> dict[str, Path]:
    layout = {"root": Path(root_dir)}
    for name in ("rgb", "depth", "mask", "meta"):
        layout[name] = layout["root"] / name
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout


def _make_transform(translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = translation.astype(np.float32)
    return transform


def _make_z_rotation(yaw_rad: float) -> np.ndarray:
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return transform


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _bbox_corners(bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            [x, y, z]
            for x in (bbox_min[0], bbox_max[0])
            for y in (bbox_min[1], bbox_max[1])
            for z in (bbox_min[2], bbox_max[2])
        ],
        dtype=np.float32,
    )


def _transform_bbox(bbox_min: np.ndarray, bbox_max: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = _bbox_corners(bbox_min, bbox_max)
    transformed = _transform_points(corners, transform)
    return transformed.min(axis=0).astype(np.float32), transformed.max(axis=0).astype(np.float32)


def _create_mesh_object(name: str, vertices: np.ndarray, faces: np.ndarray):
    from blenderproc.python.types.MeshObjectUtility import create_with_empty_mesh

    obj = create_with_empty_mesh(name, f"{name}_mesh")
    mesh = obj.get_mesh()
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    return obj


def _apply_uv_map(obj, vertex_texcoords: np.ndarray):
    if bpy is None:
        raise RuntimeError("bpy is required for UV setup")
    mesh = obj.get_mesh()
    uv_layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for loop_index in poly.loop_indices:
            vertex_index = mesh.loops[loop_index].vertex_index
            uv_layer.data[loop_index].uv = vertex_texcoords[vertex_index].tolist()


def _assign_textured_material(obj, texture_path: str):
    if bpy is None:
        raise RuntimeError("bpy is required for textured material setup")
    mesh = obj.get_mesh()
    material = bpy.data.materials.new(name=f"{obj.get_name()}_mat")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    for node in list(nodes):
        if node.name != "Principled BSDF" and node.name != "Material Output":
            nodes.remove(node)
    bsdf = nodes.get("Principled BSDF")
    image_node = nodes.new(type="ShaderNodeTexImage")
    image_node.image = bpy.data.images.load(texture_path, check_existing=True)
    links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
    if "Alpha" in image_node.outputs:
        links.new(image_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        material.blend_method = "BLEND"
    if mesh.materials:
        mesh.materials[0] = material
    else:
        mesh.materials.append(material)


def _update_mesh_vertices(obj, vertices: np.ndarray):
    mesh = obj.get_mesh()
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).reshape(-1))
    mesh.update()


def _find_support_surface(bproc, room_objs):
    candidates = [obj for obj in room_objs if any(key in obj.get_name().lower() for key in SUPPORT_SURFACE_KEYWORDS)]
    surface_candidates = []
    for obj in candidates:
        with bproc.utility.UndoAfterExecution():
            surface_obj = bproc.object.slice_faces_with_normals(obj)
            if surface_obj is None:
                continue
            bbox = surface_obj.get_bound_box()
            center = np.mean(bbox, axis=0).astype(np.float32)
            surface_z = float(center[2])
            bbox_min = np.min(bbox, axis=0).astype(np.float32)
            bbox_max = np.max(bbox, axis=0).astype(np.float32)
            area_xy = float(max(bbox_max[0] - bbox_min[0], 0.0) * max(bbox_max[1] - bbox_min[1], 0.0))
            surface_candidates.append({
                "table_name": obj.get_name(),
                "surface_center": center,
                "surface_height_z": surface_z,
                "surface_bbox": bbox.astype(np.float32),
                "surface_area_xy": area_xy,
            })
    if not surface_candidates:
        raise RuntimeError("No valid support surface found in the loaded Front3D scene.")
    surface_candidates.sort(key=lambda item: item["surface_area_xy"], reverse=True)
    return surface_candidates[0]


def _build_camera_pose(bproc, camera_cfg: dict, placement_transform: np.ndarray) -> np.ndarray:
    location = _transform_points(camera_cfg["location"][None, :], placement_transform)[0]
    look_at = _transform_points(camera_cfg["look_at"][None, :], placement_transform)[0]
    rotation = bproc.camera.rotation_from_forward_vec(look_at - location, inplane_rot=0.0)
    return bproc.math.build_transformation_mat(location, rotation)


def _build_camera_pose_world(bproc, camera_cfg: dict) -> np.ndarray:
    location = np.asarray(camera_cfg["location"], dtype=np.float32)
    look_at = np.asarray(camera_cfg["look_at"], dtype=np.float32)
    rotation = bproc.camera.rotation_from_forward_vec(look_at - location, inplane_rot=0.0)
    return bproc.math.build_transformation_mat(location, rotation)


def _normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        raise ValueError("Zero-length vector is not a valid direction.")
    return (vec / norm).astype(np.float32)


def _camera_basis_from_cfg(camera_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = _normalize(np.asarray(camera_cfg["look_at"], dtype=np.float32) - np.asarray(camera_cfg["location"], dtype=np.float32))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _normalize(np.cross(forward, world_up))
    up = _normalize(np.cross(right, forward))
    return right, up, forward


def _resolve_front3d_scene_path(front_json: Path, selection_key: str, random_seed: int | None = None) -> Path:
    return _resolve_front3d_scene_candidates(front_json, selection_key, random_seed)[0]


def _resolve_front3d_scene_candidates(front_json: Path, selection_key: str, random_seed: int | None = None) -> list[Path]:
    front_json = Path(front_json)
    if front_json.is_file():
        return [front_json]
    if not front_json.is_dir():
        raise FileNotFoundError(f"Front3D scene path does not exist: {front_json}")
    scene_paths = sorted(front_json.glob("*.json"))
    if not scene_paths:
        raise RuntimeError(f"No Front3D json scenes found under {front_json}")
    stable_seed = 0 if random_seed is None else int(random_seed)
    digest = hashlib.sha256(f"{selection_key}|{stable_seed}".encode("utf-8")).digest()
    start_index = int.from_bytes(digest[:8], byteorder="big", signed=False) % len(scene_paths)
    return scene_paths[start_index:] + scene_paths[:start_index]


def _clip_bbox_fits_camera_cfg(clip_bbox_min: np.ndarray, clip_bbox_max: np.ndarray, camera_cfg: dict) -> bool:
    corners = _bbox_corners(np.asarray(clip_bbox_min, dtype=np.float32), np.asarray(clip_bbox_max, dtype=np.float32))
    right, up, forward = _camera_basis_from_cfg(camera_cfg)
    location = np.asarray(camera_cfg["location"], dtype=np.float32)
    rel = corners - location[None, :]
    x = rel @ right
    y = rel @ up
    z = rel @ forward
    if np.any(z <= 1e-6):
        return False
    fov_x = float(camera_cfg["fov"])
    width = float(camera_cfg["width"])
    height = float(camera_cfg["height"])
    fov_y = 2.0 * np.arctan(np.tan(fov_x * 0.5) * (height / width))
    tan_half_x = float(np.tan(fov_x * 0.5))
    tan_half_y = float(np.tan(fov_y * 0.5))
    return bool(np.all(np.abs(x) <= z * tan_half_x) and np.all(np.abs(y) <= z * tan_half_y))


def _camera_bbox_margin_score(camera_cfg: dict, clip_bbox_min: np.ndarray, clip_bbox_max: np.ndarray) -> float:
    corners = _bbox_corners(np.asarray(clip_bbox_min, dtype=np.float32), np.asarray(clip_bbox_max, dtype=np.float32))
    right, up, forward = _camera_basis_from_cfg(camera_cfg)
    location = np.asarray(camera_cfg["location"], dtype=np.float32)
    rel = corners - location[None, :]
    x = rel @ right
    y = rel @ up
    z = rel @ forward
    if np.any(z <= 1e-6):
        return float("inf")
    fov_x = float(camera_cfg["fov"])
    width = float(camera_cfg["width"])
    height = float(camera_cfg["height"])
    fov_y = 2.0 * np.arctan(np.tan(fov_x * 0.5) * (height / width))
    tan_half_x = float(np.tan(fov_x * 0.5))
    tan_half_y = float(np.tan(fov_y * 0.5))
    norm_x = np.abs(x) / np.maximum(z * tan_half_x, 1e-6)
    norm_y = np.abs(y) / np.maximum(z * tan_half_y, 1e-6)
    max_fill = float(max(np.max(norm_x), np.max(norm_y)))
    return 1.0 - max_fill


def _resolve_camera_cfg(fallback_camera_cfg: dict, clip: dict, motion_axis: np.ndarray | None = None) -> dict:
    clip_center = ((np.asarray(clip["clip_bbox_min"], dtype=np.float32) + np.asarray(clip["clip_bbox_max"], dtype=np.float32)) * 0.5).astype(np.float32)
    right, up, fallback_forward = _camera_basis_from_cfg(fallback_camera_cfg)
    forward = fallback_forward
    if motion_axis is None and "hand_vertices_world" in clip:
        motion_axis = _compute_motion_axis(clip)
    if motion_axis is not None:
        motion_axis = _normalize(motion_axis)
        projected_forward = fallback_forward - motion_axis * float(np.dot(fallback_forward, motion_axis))
        if float(np.linalg.norm(projected_forward)) < 1e-6:
            candidate_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            projected_forward = np.cross(candidate_up, motion_axis)
            if float(np.linalg.norm(projected_forward)) < 1e-6:
                candidate_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                projected_forward = np.cross(candidate_up, motion_axis)
        forward = _normalize(projected_forward)
        right = _normalize(np.cross(forward, up))
        up = _normalize(np.cross(right, forward))
    corners = _bbox_corners(np.asarray(clip["clip_bbox_min"], dtype=np.float32), np.asarray(clip["clip_bbox_max"], dtype=np.float32))
    centered = corners - clip_center[None, :]
    x = centered @ right
    y = centered @ up
    z = centered @ forward

    fov_x = float(fallback_camera_cfg["fov"])
    width = float(fallback_camera_cfg["width"])
    height = float(fallback_camera_cfg["height"])
    fov_y = 2.0 * np.arctan(np.tan(fov_x * 0.5) * (height / width))
    tan_half_x = float(np.tan(fov_x * 0.5))
    tan_half_y = float(np.tan(fov_y * 0.5))
    fit_distance_x = np.max(np.abs(x) / max(tan_half_x, 1e-6) - z)
    fit_distance_y = np.max(np.abs(y) / max(tan_half_y, 1e-6) - z)
    distance = max(float(fit_distance_x), float(fit_distance_y), 0.0) + 0.1
    location = (clip_center - forward * distance).astype(np.float32)

    resolved = {
        "width": int(fallback_camera_cfg["width"]),
        "height": int(fallback_camera_cfg["height"]),
        "location": location,
        "look_at": clip_center.astype(np.float32),
        "fov": fov_x,
    }
    return resolved


def _bbox_intersects(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> bool:
    return bool(np.all(max_a >= min_b) and np.all(max_b >= min_a))


def _compute_candidate_offsets() -> list[np.ndarray]:
    offsets = [np.array([0.0, 0.0, 0.0], dtype=np.float32)]
    radii = [0.25, 0.5, 0.75, 1.0]
    z_lifts = [0.0, 0.15, 0.3]
    directions = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.7071, 0.7071),
        (0.7071, -0.7071),
        (-0.7071, 0.7071),
        (-0.7071, -0.7071),
    ]
    for z_lift in z_lifts:
        for radius in radii:
            for dx, dy in directions:
                offsets.append(np.array([radius * dx, radius * dy, z_lift], dtype=np.float32))
    return offsets


def _compute_candidate_yaws() -> list[float]:
    return [float(np.deg2rad(deg)) for deg in range(0, 360, 30)]


def _collect_scene_bbox_obstacles(room_objs, support_name: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    obstacles = []
    for obj in room_objs:
        if obj.get_name() == support_name:
            continue
        bbox = obj.get_bound_box()
        obstacles.append(
            (
                obj.get_name(),
                np.min(bbox, axis=0).astype(np.float32),
                np.max(bbox, axis=0).astype(np.float32),
            )
        )
    return obstacles


def _translation_has_clear_working_volume(
    working_bbox_min: np.ndarray,
    working_bbox_max: np.ndarray,
    translation: np.ndarray,
    obstacles: list[tuple[str, np.ndarray, np.ndarray]],
) -> bool:
    translated_min = working_bbox_min + translation
    translated_max = working_bbox_max + translation
    for _, obs_min, obs_max in obstacles:
        if _bbox_intersects(translated_min, translated_max, obs_min, obs_max):
            return False
    return True


def _translation_has_clear_view(
    camera_location: np.ndarray,
    clip_center: np.ndarray,
    translation: np.ndarray,
    obstacles: list[tuple[str, np.ndarray, np.ndarray]],
) -> bool:
    origin = camera_location + translation
    target = clip_center + translation
    ray_min = np.minimum(origin, target).astype(np.float32)
    ray_max = np.maximum(origin, target).astype(np.float32)
    for _, obs_min, obs_max in obstacles:
        if _bbox_intersects(ray_min, ray_max, obs_min, obs_max):
            return False
    return True


def _camera_targets_have_clear_view(
    camera_location: np.ndarray,
    targets: list[np.ndarray],
    obstacles: list[tuple[str, np.ndarray, np.ndarray]],
) -> bool:
    origin = np.asarray(camera_location, dtype=np.float32)
    for target in targets:
        target = np.asarray(target, dtype=np.float32)
        ray_min = np.minimum(origin, target).astype(np.float32)
        ray_max = np.maximum(origin, target).astype(np.float32)
        for _, obs_min, obs_max in obstacles:
            if _bbox_intersects(ray_min, ray_max, obs_min, obs_max):
                return False
    return True


def _compute_hand_object_frame_bbox(clip: dict, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    hand_vertices = np.asarray(clip["hand_vertices_world"][frame_idx], dtype=np.float32)
    mins = [hand_vertices.min(axis=0)]
    maxs = [hand_vertices.max(axis=0)]

    if "object_parts" in clip:
        object_pose = np.asarray(clip["object_poses"][frame_idx], dtype=np.float32)
        for part in clip["object_parts"]:
            part_vertices = _transform_points(part["vertex_positions_local"], object_pose)
            mins.append(part_vertices.min(axis=0))
            maxs.append(part_vertices.max(axis=0))
    elif "object_vertices_local" in clip:
        object_pose = np.asarray(clip["object_poses"][frame_idx], dtype=np.float32)
        object_vertices = _transform_points(clip["object_vertices_local"], object_pose)
        mins.append(object_vertices.min(axis=0))
        maxs.append(object_vertices.max(axis=0))
    else:
        raise KeyError("Clip is missing object geometry for hand-object bbox computation.")

    return np.min(np.stack(mins, axis=0), axis=0).astype(np.float32), np.max(np.stack(maxs, axis=0), axis=0).astype(
        np.float32
    )


def _compute_hand_object_centers(clip: dict) -> tuple[np.ndarray, np.ndarray]:
    frame_count = int(clip.get("frame_count", len(clip["hand_vertices_world"])))
    start_min, start_max = _compute_hand_object_frame_bbox(clip, 0)
    end_min, end_max = _compute_hand_object_frame_bbox(clip, frame_count - 1)
    start_center = ((start_min + start_max) * 0.5).astype(np.float32)
    end_center = ((end_min + end_max) * 0.5).astype(np.float32)
    return start_center, end_center


def _compute_hand_object_center_trajectory(clip: dict) -> np.ndarray:
    if "hand_vertices_world" not in clip:
        clip_center = ((np.asarray(clip["clip_bbox_min"], dtype=np.float32) + np.asarray(clip["clip_bbox_max"], dtype=np.float32)) * 0.5).astype(np.float32)
        return clip_center[None, :]
    frame_count = int(clip.get("frame_count", len(clip["hand_vertices_world"])))
    centers = []
    for frame_idx in range(frame_count):
        frame_min, frame_max = _compute_hand_object_frame_bbox(clip, frame_idx)
        centers.append(((frame_min + frame_max) * 0.5).astype(np.float32))
    return np.stack(centers, axis=0).astype(np.float32)


def _sample_trajectory_targets(clip: dict, placement_transform: np.ndarray, max_targets: int = 5) -> list[np.ndarray]:
    centers = _compute_hand_object_center_trajectory(clip)
    if centers.shape[0] == 0:
        return []
    if centers.shape[0] <= max_targets:
        sample_indices = np.arange(centers.shape[0], dtype=np.int32)
    else:
        sample_indices = np.linspace(0, centers.shape[0] - 1, num=max_targets).round().astype(np.int32)
        sample_indices = np.unique(sample_indices)
    return [
        _transform_points(centers[idx][None, :], placement_transform)[0]
        for idx in sample_indices.tolist()
    ]


def _compute_motion_axis(clip: dict) -> np.ndarray:
    centers = _compute_hand_object_center_trajectory(clip)
    if centers.shape[0] <= 1:
        _, _, forward = _camera_basis_from_cfg(_default_camera_cfg())
        return forward
    centered = centers - centers.mean(axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if singular_values.shape[0] == 0 or float(singular_values[0]) < 1e-8:
        displacement = centers[-1] - centers[0]
        if float(np.linalg.norm(displacement)) < 1e-8:
            _, _, forward = _camera_basis_from_cfg(_default_camera_cfg())
            return forward
        return _normalize(displacement)
    return _normalize(vh[0].astype(np.float32))


def _point_within_surface_xy(point: np.ndarray, surface_bbox: np.ndarray, margin: float = 0.0) -> bool:
    bbox_min = np.min(surface_bbox, axis=0).astype(np.float32)
    bbox_max = np.max(surface_bbox, axis=0).astype(np.float32)
    return bool(
        np.all(point[:2] >= (bbox_min[:2] + margin))
        and np.all(point[:2] <= (bbox_max[:2] - margin))
    )


def _centers_fit_surface_xy(
    start_center: np.ndarray,
    end_center: np.ndarray,
    surface_bbox: np.ndarray,
    translation: np.ndarray,
    margin: float = 0.0,
) -> bool:
    translated_start = np.asarray(start_center, dtype=np.float32) + np.asarray(translation, dtype=np.float32)
    translated_end = np.asarray(end_center, dtype=np.float32) + np.asarray(translation, dtype=np.float32)
    return _point_within_surface_xy(translated_start, surface_bbox, margin=margin) and _point_within_surface_xy(
        translated_end,
        surface_bbox,
        margin=margin,
    )


def _point_outside_surface_distance_xy(point: np.ndarray, surface_bbox: np.ndarray) -> float:
    bbox_min = np.min(surface_bbox, axis=0).astype(np.float32)
    bbox_max = np.max(surface_bbox, axis=0).astype(np.float32)
    dx = 0.0
    dy = 0.0
    if point[0] < bbox_min[0]:
        dx = float(bbox_min[0] - point[0])
    elif point[0] > bbox_max[0]:
        dx = float(point[0] - bbox_max[0])
    if point[1] < bbox_min[1]:
        dy = float(bbox_min[1] - point[1])
    elif point[1] > bbox_max[1]:
        dy = float(point[1] - bbox_max[1])
    return float(np.hypot(dx, dy))


def _surface_overlap_score(start_center: np.ndarray, end_center: np.ndarray, surface_bbox: np.ndarray) -> float:
    start_penalty = _point_outside_surface_distance_xy(np.asarray(start_center, dtype=np.float32), surface_bbox)
    end_penalty = _point_outside_surface_distance_xy(np.asarray(end_center, dtype=np.float32), surface_bbox)
    return 0.5 * (start_penalty + end_penalty)


def _camera_surface_alignment_score(
    camera_location: np.ndarray,
    camera_look_at: np.ndarray,
    surface_center: np.ndarray,
) -> float:
    forward = np.asarray(camera_look_at, dtype=np.float32) - np.asarray(camera_location, dtype=np.float32)
    toward_surface = np.asarray(surface_center, dtype=np.float32) - np.asarray(camera_location, dtype=np.float32)
    forward_norm = float(np.linalg.norm(forward))
    surface_norm = float(np.linalg.norm(toward_surface))
    if forward_norm < 1e-8 or surface_norm < 1e-8:
        return float("inf")
    cosine = float(np.dot(forward, toward_surface) / (forward_norm * surface_norm))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return 1.0 - cosine


def _camera_motion_alignment_score(camera_cfg: dict, motion_axis: np.ndarray) -> float:
    _, _, forward = _camera_basis_from_cfg(camera_cfg)
    motion_axis = _normalize(motion_axis)
    return abs(float(np.dot(forward, motion_axis)))


def _camera_topdown_score(camera_cfg: dict, target_center: np.ndarray) -> float:
    location = np.asarray(camera_cfg["location"], dtype=np.float32)
    target_center = np.asarray(target_center, dtype=np.float32)
    view_vec = target_center - location
    view_norm = float(np.linalg.norm(view_vec))
    if view_norm < 1e-8:
        return float("inf")
    downward = float((-view_vec[2]) / view_norm)
    return 1.0 - downward


def _find_valid_translation(
    clip: dict,
    surface: dict,
    room_objs,
    clearance_z: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    obstacles = _collect_scene_bbox_obstacles(room_objs, support_name=surface["table_name"])
    start_center, end_center = _compute_hand_object_centers(clip)
    best_candidate = None
    for yaw_rad in _compute_candidate_yaws():
        rotation_transform = _make_z_rotation(yaw_rad)
        rotated_clip_bbox_min, rotated_clip_bbox_max = _transform_bbox(
            clip["clip_bbox_min"],
            clip["clip_bbox_max"],
            rotation_transform,
        )
        base_translation = compute_clip_placement_translation(
            clip_bbox_min=rotated_clip_bbox_min,
            clip_bbox_max=rotated_clip_bbox_max,
            surface_center=surface["surface_center"],
            surface_height_z=surface["surface_height_z"],
            clearance_z=clearance_z,
        )
        rotated_start_center = _transform_points(start_center[None, :], rotation_transform)[0]
        rotated_end_center = _transform_points(end_center[None, :], rotation_transform)[0]
        for offset in _compute_candidate_offsets():
            translation = base_translation + offset
            if not _translation_has_clear_working_volume(
                rotated_clip_bbox_min,
                rotated_clip_bbox_max,
                translation,
                obstacles,
            ):
                continue
            distance_score = float(np.linalg.norm(offset[:2]))
            z_score = float(abs(offset[2]))
            placed_start_center = rotated_start_center + translation
            placed_end_center = rotated_end_center + translation
            mean_surface_distance = 0.5 * (
                float(np.linalg.norm((placed_start_center - surface["surface_center"])[:2]))
                + float(np.linalg.norm((placed_end_center - surface["surface_center"])[:2]))
            )
            overlap_score = _surface_overlap_score(placed_start_center, placed_end_center, surface["surface_bbox"])
            score = distance_score + 0.25 * z_score + 1.5 * mean_surface_distance + 4.0 * overlap_score
            candidate = (score, rotation_transform.astype(np.float32), translation.astype(np.float32), yaw_rad)
            if best_candidate is None or score < best_candidate[0]:
                best_candidate = candidate
    if best_candidate is None:
        raise RuntimeError("Failed to find a collision-free placement for the working volume near the selected surface.")
    _, rotation_transform, translation, yaw_rad = best_candidate
    return rotation_transform, translation, yaw_rad


def _find_valid_camera_cfg(
    clip: dict,
    base_camera_cfg: dict,
    placement_transform: np.ndarray,
    surface: dict,
    room_objs,
) -> dict:
    placed_bbox_min, placed_bbox_max = _transform_bbox(
        np.asarray(clip["clip_bbox_min"], dtype=np.float32),
        np.asarray(clip["clip_bbox_max"], dtype=np.float32),
        placement_transform,
    )
    placed_clip = {
        "clip_bbox_min": placed_bbox_min,
        "clip_bbox_max": placed_bbox_max,
    }
    motion_axis = _normalize(placement_transform[:3, :3] @ _compute_motion_axis(clip))
    initial_camera_cfg = _resolve_camera_cfg(base_camera_cfg, placed_clip, motion_axis=motion_axis)
    clip_center = ((placed_bbox_min + placed_bbox_max) * 0.5).astype(np.float32)
    start_center, end_center = _compute_hand_object_centers(clip)
    placed_start_center = _transform_points(start_center[None, :], placement_transform)[0]
    placed_end_center = _transform_points(end_center[None, :], placement_transform)[0]
    trajectory_targets = _sample_trajectory_targets(clip, placement_transform, max_targets=5)
    base_distance = float(np.linalg.norm(initial_camera_cfg["location"] - clip_center))
    obstacles = _collect_scene_bbox_obstacles(room_objs, support_name=surface["table_name"])
    _, _, initial_forward = _camera_basis_from_cfg(initial_camera_cfg)
    best_candidate = None
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    min_camera_height = float(clip_center[2] + 0.15)
    for yaw_rad in _compute_candidate_yaws():
        yaw_rotation = _make_z_rotation(yaw_rad)[:3, :3]
        rotated_forward = _normalize(yaw_rotation @ initial_forward)
        for distance_scale in (0.8, 0.95, 1.1, 1.25, 1.4):
            for z_lift in (0.15, 0.3, 0.45, 0.6, 0.8):
                location = (clip_center - rotated_forward * (base_distance * distance_scale) + world_up * z_lift).astype(np.float32)
                if float(location[2]) <= min_camera_height:
                    continue
                candidate_cfg = {
                    "width": int(base_camera_cfg["width"]),
                    "height": int(base_camera_cfg["height"]),
                    "fov": float(base_camera_cfg["fov"]),
                    "location": location,
                    "look_at": clip_center,
                }
                if not _clip_bbox_fits_camera_cfg(placed_bbox_min, placed_bbox_max, candidate_cfg):
                    continue
                if not _camera_targets_have_clear_view(
                    location,
                    [clip_center, placed_start_center, placed_end_center, *trajectory_targets],
                    obstacles,
                ):
                    continue
                alignment_score = _camera_surface_alignment_score(location, clip_center, surface["surface_center"])
                motion_score = _camera_motion_alignment_score(candidate_cfg, motion_axis)
                distance_score = float(np.linalg.norm((location - clip_center)[:2]))
                topdown_score = _camera_topdown_score(candidate_cfg, clip_center)
                bbox_margin_score = _camera_bbox_margin_score(candidate_cfg, placed_bbox_min, placed_bbox_max)
                score = 2.0 * motion_score + 1.5 * alignment_score + 1.25 * topdown_score + 1.5 * bbox_margin_score + 0.05 * distance_score
                candidate = (score, candidate_cfg)
                if best_candidate is None or score < best_candidate[0]:
                    best_candidate = candidate
    if best_candidate is None:
        return initial_camera_cfg
    return best_candidate[1]


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(rgb.astype(np.uint8)).save(path)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def _save_seg(path: Path, seg: np.ndarray) -> None:
    Image.fromarray(seg.astype(np.uint16), mode="I;16").save(path)


def _write_metadata(layout: dict[str, Path], camera_K: np.ndarray, camera_pose: np.ndarray, placement: dict) -> None:
    np.save(layout["meta"] / "camera_intrinsics.npy", camera_K.astype(np.float32))
    np.save(layout["meta"] / "camera_pose.npy", camera_pose.astype(np.float32))
    (layout["meta"] / "placement.json").write_text(json.dumps(placement, indent=2), encoding="utf-8")


def _save_debug_blend(blend_path: Path) -> None:
    if bpy is None:
        raise RuntimeError("bpy is required to save a debug blend file")
    blend_path = Path(blend_path)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


def _build_masks_from_instance_map(
    instance_map: np.ndarray,
    instance_attribute_map: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    hand_ids = set()
    object_ids = set()
    for entry in instance_attribute_map:
        obj_name = str(entry.get("name", ""))
        idx = int(entry["idx"])
        if obj_name.startswith("forehoi_hand"):
            hand_ids.add(idx)
        elif "forehoi_object" in obj_name:
            object_ids.add(idx)
    hand_mask = np.isin(instance_map, list(hand_ids)) if hand_ids else np.zeros_like(instance_map, dtype=bool)
    object_mask = np.isin(instance_map, list(object_ids)) if object_ids else np.zeros_like(instance_map, dtype=bool)
    return hand_mask, object_mask


def render_sequence(config: dict, *, _skip_init: bool = False) -> dict:
    if bproc is None:
        raise RuntimeError("blenderproc is required to render this script via BlenderProc runtime.")

    if config.get("clip_cache_dir") is not None:
        selection_key = Path(config["clip_cache_dir"]).name
        clip = load_cached_forehoi_clip(
            cache_dir=config["clip_cache_dir"],
            max_frames=config.get("max_frames"),
        )
    else:
        selection_key = Path(config["shard_dir"]).name
        clip = load_forehoi_clip(
            shard_dir=config["shard_dir"],
            max_frames=config.get("max_frames"),
            handedness=config.get("handedness", "right"),
        )

    if not _skip_init:
        bproc.init()
        bproc.renderer.enable_depth_output(activate_antialiasing=False)
        bproc.renderer.set_max_amount_of_samples(4)
        bproc.renderer.set_noise_threshold(0.15)
        bproc.renderer.set_denoiser("OPTIX")
    render_device_cfg = _resolve_render_device_config(config)
    _apply_render_device_config(bproc, render_device_cfg)
    mapping_file = bproc.utility.resolve_resource(str(Path("front_3D") / "3D_front_mapping.csv"))
    mapping = bproc.utility.LabelIdMapping.from_csv(mapping_file)
    selection_key = selection_key
    front_json_candidates = _resolve_front3d_scene_candidates(
        config["front_json"],
        selection_key=selection_key,
        random_seed=config.get("scene_random_seed"),
    )
    base_camera_cfg = config["camera"]
    room_objs = None
    surface = None
    front_json_path = None
    scene_errors = []
    for candidate_path in front_json_candidates:
        try:
            room_objs = bproc.loader.load_front3d(
                json_path=str(candidate_path),
                future_model_path=str(config["future_folder"]),
                front_3D_texture_path=str(config["front_texture_folder"]),
                label_mapping=mapping,
            )
            surface = _find_support_surface(bproc, room_objs)
            front_json_path = candidate_path
            break
        except Exception as exc:
            scene_errors.append(f"{candidate_path.name}: {exc}")
            bproc.clean_up(clean_up_camera=True)
            _apply_render_device_config(bproc, render_device_cfg)
            mapping_file = bproc.utility.resolve_resource(str(Path("front_3D") / "3D_front_mapping.csv"))
            mapping = bproc.utility.LabelIdMapping.from_csv(mapping_file)
            continue
    if room_objs is None or surface is None or front_json_path is None:
        raise RuntimeError(
            "Failed to find a usable Front3D scene. Tried candidates: " + "; ".join(scene_errors[:10])
        )

    clearance_z = float(config.get("clearance_z", 0.12))
    rotation_transform, translation, yaw_rad = _find_valid_translation(
        clip=clip,
        surface=surface,
        room_objs=room_objs,
        clearance_z=clearance_z,
    )
    placement_transform = _make_transform(translation) @ rotation_transform
    camera_cfg = _find_valid_camera_cfg(
        clip=clip,
        base_camera_cfg=base_camera_cfg,
        placement_transform=placement_transform,
        surface=surface,
        room_objs=room_objs,
    )
    start_center, end_center = _compute_hand_object_centers(clip)
    placed_start_center = _transform_points(start_center[None, :], placement_transform)[0]
    placed_end_center = _transform_points(end_center[None, :], placement_transform)[0]

    bproc.camera.set_intrinsics_from_blender_params(
        camera_cfg.get("fov", 0.9),
        camera_cfg["width"],
        camera_cfg["height"],
        lens_unit="FOV",
    )
    camera_pose = _build_camera_pose_world(bproc, camera_cfg)
    camera_K = bproc.camera.get_intrinsics_as_K_matrix().astype(np.float32)

    if "hand_triangle_indices" in clip:
        hand_faces = clip["hand_triangle_indices"]
    else:
        hand_faces = clip["hand_faces"]
    hand_vertices_0 = _transform_points(clip["hand_vertices_world"][0], placement_transform)
    hand_obj = _create_mesh_object("forehoi_hand", hand_vertices_0, hand_faces)
    if "hand_vertex_texcoords" in clip and "hand_texture_path" in clip:
        _apply_uv_map(hand_obj, clip["hand_vertex_texcoords"])
        _assign_textured_material(hand_obj, clip["hand_texture_path"])
    else:
        raise RuntimeError("Textured hand cache is required for this render path.")
    hand_obj.set_cp("category_id", HAND_CATEGORY_ID)

    object_objs = []
    if "object_parts" in clip:
        for part_idx, part in enumerate(clip["object_parts"]):
            object_obj = _create_mesh_object(
                f"forehoi_object_{part_idx:03d}",
                part["vertex_positions_local"],
                part["triangle_indices"],
            )
            _apply_uv_map(object_obj, part["vertex_texcoords"])
            _assign_textured_material(object_obj, part["texture_path"])
            object_obj.set_cp("category_id", OBJECT_CATEGORY_ID)
            object_obj.set_local2world_mat(placement_transform @ clip["object_poses"][0])
            object_objs.append(object_obj)
    else:
        raise RuntimeError("Legacy untextured object path is no longer supported in this render mode.")

    # Segmentation output must be enabled after custom ForeHOI meshes are created,
    # because BlenderProc assigns pass indices to the currently existing mesh objects.
    bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])

    layout = prepare_output_layout(config["output_dir"])
    placement_meta = {
        "table_name": surface["table_name"],
        "front_json": str(front_json_path),
        "surface_center": surface["surface_center"].tolist(),
        "surface_height_z": float(surface["surface_height_z"]),
        "surface_bbox": surface["surface_bbox"].tolist(),
        "clip_bbox_min": clip["clip_bbox_min"].tolist(),
        "clip_bbox_max": clip["clip_bbox_max"].tolist(),
        "translation": translation.tolist(),
        "yaw_deg": float(np.rad2deg(yaw_rad)),
        "placed_start_center": placed_start_center.tolist(),
        "placed_end_center": placed_end_center.tolist(),
        "clearance_z": clearance_z,
        "frame_count": int(clip["frame_count"]),
    }
    _write_metadata(layout, camera_K, camera_pose, placement_meta)
    if config.get("save_debug_blend") is not None:
        _save_debug_blend(config["save_debug_blend"])

    for frame_idx in range(clip["frame_count"]):
        bproc.utility.reset_keyframes()
        bproc.camera.add_camera_pose(camera_pose, 0)

        _update_mesh_vertices(hand_obj, _transform_points(clip["hand_vertices_world"][frame_idx], placement_transform))
        object_pose = placement_transform @ clip["object_poses"][frame_idx]
        for object_obj in object_objs:
            object_obj.set_local2world_mat(object_pose)

        data = bproc.renderer.render()
        rgb = data["colors"][0]
        depth = data["depth"][0]
        instance_map = data["instance_segmaps"][0]
        instance_attribute_map = data["instance_attribute_maps"][0]
        hand_mask, object_mask = _build_masks_from_instance_map(instance_map, instance_attribute_map)

        merged_mask = np.zeros_like(hand_mask, dtype=np.uint8)
        merged_mask[hand_mask] = 127
        merged_mask[object_mask] = 255

        stem = f"frame_{frame_idx:06d}"
        _save_rgb(layout["rgb"] / f"{stem}.png", rgb)
        np.save(layout["depth"] / f"{stem}.npy", depth.astype(np.float32))
        Image.fromarray(merged_mask).save(layout["mask"] / f"{stem}.png")

    return {
        "output_dir": layout["root"],
        "frame_count": clip["frame_count"],
        "translation": translation,
        "camera_pose": camera_pose,
        "camera_intrinsics": camera_K,
        "placement": placement_meta,
    }


def render_batch_sequences(batch_config: dict) -> None:
    """Render multiple shards in a single Blender session, reloading Front3D per shard."""
    if bproc is None:
        raise RuntimeError("blenderproc is required for batch rendering.")

    shared = batch_config["config"]
    jobs = batch_config["jobs"]
    print(f"Batch rendering {len(jobs)} shards in one Blender session")

    bproc.init()
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.set_max_amount_of_samples(4)
    bproc.renderer.set_noise_threshold(0.15)
    bproc.renderer.set_denoiser("OPTIX")

    for job_idx, job in enumerate(jobs):
        job_config = dict(shared)
        job_config["clip_cache_dir"] = job["clip_cache_dir"]
        job_config["output_dir"] = job["output_dir"]
        print(f"[batch {job_idx + 1}/{len(jobs)}] {Path(job['output_dir']).name}")
        try:
            render_sequence(job_config, _skip_init=True)
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"  FAILED, continuing to next shard")
        if job_idx < len(jobs) - 1:
            bproc.clean_up(clean_up_camera=True)

def main() -> None:
    args = parse_args()
    if args.batch_config_path is not None:
        import json as _json
        with open(args.batch_config_path) as f:
            batch_config = _json.load(f)
        render_batch_sequences(batch_config)
    else:
        config = resolve_runtime_config(args)
        render_sequence(config)


if __name__ == "__main__":
    main()
