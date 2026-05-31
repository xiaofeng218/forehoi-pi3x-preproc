from pathlib import Path
import random

import numpy as np
from PIL import Image
import trimesh

from object_io import load_obj_geometry, map_object_points_to_pose_basis, mirror_world_points


REPO_ROOT = Path(__file__).resolve().parent.parent
HAND_TEMPLATE_DIR = REPO_ROOT / "DART" / "postprocess" / "extra_data" / "hand_mesh"
HAND_TEMPLATE_OBJ = HAND_TEMPLATE_DIR / "hand.obj"
HAND_TEXTURE_CANDIDATES = sorted(HAND_TEMPLATE_DIR.glob("hand_texture*.png"))
DEFAULT_HAND_TEXTURE_MAX_SIZE = 1024


def load_image_array(image_path: Path, max_size: int | None = None) -> np.ndarray:
    image = Image.open(image_path).convert("RGBA")
    if max_size is not None:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return np.asarray(image)


def choose_hand_texture(random_seed: int | None = None) -> Path:
    if not HAND_TEXTURE_CANDIDATES:
        raise FileNotFoundError(f"No hand textures found in {HAND_TEMPLATE_DIR}")
    rng = random.Random(random_seed)
    return rng.choice(HAND_TEXTURE_CANDIDATES)


def get_hand_template_obj(handedness: str) -> Path:
    if handedness not in {"right", "left"}:
        raise ValueError(f"Unsupported handedness: {handedness}")
    return HAND_TEMPLATE_OBJ


def load_hand_template_mesh(template_obj: Path) -> dict:
    positions = []
    texcoords = []
    triangles = []
    expanded_pos_indices = []
    expanded_texcoords = []

    with template_obj.open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                positions.append((float(x), float(y), float(z)))
            elif line.startswith("vt "):
                _, u, v = line.split()[:3]
                texcoords.append((float(u), 1.0 - float(v)))
            elif line.startswith("f "):
                face = []
                for token in line.split()[1:4]:
                    parts = token.split("/")
                    pos_idx = int(parts[0]) - 1
                    tex_idx = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else pos_idx
                    expanded_pos_indices.append(pos_idx)
                    expanded_texcoords.append(texcoords[tex_idx])
                    face.append(len(expanded_pos_indices) - 1)
                triangles.append(tuple(face))

    return {
        "pos_indices": np.asarray(expanded_pos_indices, dtype=np.int32),
        "vertex_texcoords": np.asarray(expanded_texcoords, dtype=np.float32),
        "triangle_indices": np.asarray(triangles, dtype=np.uint32),
        "vertex_count": len(positions),
    }


def expand_hand_vertices_for_template(vertex_positions: np.ndarray, template: dict) -> np.ndarray:
    if int(vertex_positions.shape[0]) != int(template["vertex_count"]):
        raise ValueError(
            f"Hand vertex count mismatch: {vertex_positions.shape[0]} vs {template['vertex_count']}"
        )
    return np.asarray(vertex_positions, dtype=np.float32)[template["pos_indices"]].astype(np.float32)


def make_flat_texture_from_rgba(color: np.ndarray) -> np.ndarray:
    return np.asarray(color, dtype=np.uint8).reshape(1, 1, 4)


def compute_bbox_transform(source_vertices: np.ndarray, target_vertices: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float]]:
    source_min = source_vertices.min(axis=0)
    source_max = source_vertices.max(axis=0)
    target_min = target_vertices.min(axis=0)
    target_max = target_vertices.max(axis=0)
    source_center = (source_min + source_max) * 0.5
    target_center = (target_min + target_max) * 0.5
    source_extent = np.clip(source_max - source_min, 1e-6, None)
    target_extent = target_max - target_min
    scale = float(np.mean(target_extent / source_extent))
    return source_center.astype(np.float32), (target_center.astype(np.float32), scale)


def _to_rgba_image(image_like) -> np.ndarray | None:
    if image_like is None:
        return None
    if isinstance(image_like, Image.Image):
        return np.asarray(image_like.convert("RGBA"))
    if isinstance(image_like, np.ndarray):
        if image_like.ndim == 2:
            return np.stack([image_like, image_like, image_like, np.full_like(image_like, 255)], axis=-1)
        if image_like.ndim == 3 and image_like.shape[-1] == 3:
            alpha = np.full(image_like.shape[:2] + (1,), 255, dtype=image_like.dtype)
            return np.concatenate([image_like, alpha], axis=-1).astype(np.uint8)
        if image_like.ndim == 3 and image_like.shape[-1] == 4:
            return image_like.astype(np.uint8)
    return None


def _extract_material_texture(geometry) -> np.ndarray:
    visual = getattr(geometry, "visual", None)
    material = getattr(visual, "material", None)
    for attr_name in ("image", "baseColorTexture"):
        texture = _to_rgba_image(getattr(material, attr_name, None))
        if texture is not None:
            return texture
    color = getattr(material, "main_color", None)
    if color is None:
        color = getattr(material, "baseColorFactor", [200, 200, 200, 255])
    return make_flat_texture_from_rgba(np.asarray(color, dtype=np.uint8))


def load_objaverse_textured_meshes_from_scale_info(
    objaverse_asset_path: Path,
    scale_info: dict,
    handedness: str = "right",
) -> list[dict]:
    """Same as load_objaverse_textured_meshes but uses pre-computed scale info."""
    scene = trimesh.load(objaverse_asset_path, force="scene")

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

    if not source_mesh_vertices:
        raise RuntimeError(f"No geometry found in Objaverse asset: {objaverse_asset_path}")

    source_center = np.asarray(scale_info["source_center"], dtype=np.float32)
    target_center = np.asarray(scale_info["target_center"], dtype=np.float32)
    alignment_scale = float(scale_info["alignment_scale"])

    meshes = []
    for node_name, geometry_name, geometry, transformed in per_node_geometry:
        aligned_vertices = ((transformed - source_center) * alignment_scale + target_center).astype(np.float32)
        aligned_vertices = map_object_points_to_pose_basis(aligned_vertices)
        if handedness == "left":
            aligned_vertices = mirror_world_points(aligned_vertices)
        uv = getattr(getattr(geometry, "visual", None), "uv", None)
        if uv is None:
            uv = np.zeros((len(aligned_vertices), 2), dtype=np.float32)
        meshes.append(
            {
                "name": f"{node_name}_{geometry_name}",
                "vertex_positions_local": aligned_vertices,
                "triangle_indices": np.asarray(geometry.faces, dtype=np.uint32),
                "vertex_texcoords": np.asarray(uv, dtype=np.float32),
                "albedo_texture": _extract_material_texture(geometry),
            }
        )
    return meshes


def load_objaverse_textured_meshes(
    objaverse_asset_path: Path,
    target_object_mesh_path: Path,
    handedness: str = "right",
) -> list[dict]:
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

    if not source_mesh_vertices:
        raise RuntimeError(f"No geometry found in Objaverse asset: {objaverse_asset_path}")

    source_vertices = np.vstack(source_mesh_vertices)
    source_center, (target_center, scale) = compute_bbox_transform(source_vertices, target_vertices)

    meshes = []
    for node_name, geometry_name, geometry, transformed in per_node_geometry:
        aligned_vertices = ((transformed - source_center) * scale + target_center).astype(np.float32)
        aligned_vertices = map_object_points_to_pose_basis(aligned_vertices)
        if handedness == "left":
            aligned_vertices = mirror_world_points(aligned_vertices)
        uv = getattr(getattr(geometry, "visual", None), "uv", None)
        if uv is None:
            uv = np.zeros((len(aligned_vertices), 2), dtype=np.float32)
        meshes.append(
            {
                "name": f"{node_name}_{geometry_name}",
                "vertex_positions_local": aligned_vertices,
                "triangle_indices": np.asarray(geometry.faces, dtype=np.uint32),
                "vertex_texcoords": np.asarray(uv, dtype=np.float32),
                "albedo_texture": _extract_material_texture(geometry),
            }
        )
    return meshes
