import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


SUPPORTED_ASSET_SUFFIXES = (".glb", ".gltf", ".obj")
VIEW_SIGNS = [
    (-1, -1, -1, "nnn"),
    (-1, -1, +1, "nnp"),
    (-1, +1, -1, "npn"),
    (-1, +1, +1, "npp"),
    (+1, -1, -1, "pnn"),
    (+1, -1, +1, "pnp"),
    (+1, +1, -1, "ppn"),
    (+1, +1, +1, "ppp"),
]
_CV_TO_GL = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent


class CanonicalViewSpec:
    def __init__(
        self,
        *,
        index: int,
        name: str,
        sign: np.ndarray,
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray,
        t_co: np.ndarray,
        t_oc: np.ndarray,
    ) -> None:
        self.index = index
        self.name = name
        self.sign = sign
        self.eye = eye
        self.target = target
        self.up = up
        self.t_co = t_co
        self.t_oc = t_oc


def resolve_asset_key_from_path(asset_path: Path) -> str:
    return Path(asset_path).stem


def iter_objaverse_asset_paths(objaverse_root: Path) -> list[Path]:
    return sorted(
        path for path in Path(objaverse_root).iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_ASSET_SUFFIXES
    )


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("Cannot normalize a zero-length vector")
    return vector / norm


def _build_t_oc_from_look_at(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    z_axis = _normalize_vector(target - eye)
    x_axis = _normalize_vector(np.cross(z_axis, world_up))
    y_axis = _normalize_vector(np.cross(z_axis, x_axis))

    t_oc = np.eye(4, dtype=np.float32)
    t_oc[:3, 0] = x_axis
    t_oc[:3, 1] = y_axis
    t_oc[:3, 2] = z_axis
    t_oc[:3, 3] = eye.astype(np.float32)
    return t_oc


def generate_canonical_view_specs(radius: float, target: np.ndarray) -> list[CanonicalViewSpec]:
    target = np.asarray(target, dtype=np.float32)
    default_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    specs: list[CanonicalViewSpec] = []
    for index, (sx, sy, sz, name) in enumerate(VIEW_SIGNS):
        sign = np.array([sx, sy, sz], dtype=np.float32)
        eye = target + float(radius) * _normalize_vector(sign)
        view_dir = _normalize_vector(target - eye)
        up = default_up if abs(float(np.dot(view_dir, default_up))) < 0.99 else fallback_up
        t_oc = _build_t_oc_from_look_at(eye, target, up)
        t_co = np.linalg.inv(t_oc).astype(np.float32)
        specs.append(
            CanonicalViewSpec(
                index=index,
                name=name,
                sign=sign,
                eye=eye.astype(np.float32),
                target=target.copy(),
                up=up.copy(),
                t_co=t_co,
                t_oc=t_oc,
            )
        )
    return specs


def generate_orbital_view_specs(
    radius: float,
    target: np.ndarray,
    top_elevation_deg: float = 45.0,
    azimuth_offset_deg: float = 0.0,
) -> list[CanonicalViewSpec]:
    """Return 8 horizontal + 2 diagonal views with randomised azimuth offset.

    Horizontal: 8 views at elevation=0, azimuth stepping every 45°.
    Diagonal: 1 top-down + 1 bottom-up at azimuth 45°+offset and 225°+offset.

    *azimuth_offset_deg* is added to every azimuth so that different objects
    see the canonical views from different starting angles.
    """
    target = np.asarray(target, dtype=np.float32)
    default_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    offset = float(azimuth_offset_deg)
    base_azimuths = [0, 45, 90, 135, 180, 225, 270, 315]
    el_rad = np.deg2rad(top_elevation_deg)

    specs: list[CanonicalViewSpec] = []
    for az_base in base_azimuths:
        az = np.deg2rad(az_base + offset)
        name = f"h{int(round(az_base + offset)) % 360:03d}"
        eye = target + float(radius) * np.array(
            [np.cos(az), np.sin(az), 0.0], dtype=np.float32,
        )
        view_dir = _normalize_vector(target - eye)
        up = default_up if abs(float(np.dot(view_dir, default_up))) < 0.99 else fallback_up
        t_oc = _build_t_oc_from_look_at(eye, target, up)
        t_co = np.linalg.inv(t_oc).astype(np.float32)
        sign = np.sign(eye - target).astype(np.int8)
        specs.append(
            CanonicalViewSpec(
                index=len(specs), name=name, sign=sign,
                eye=eye.astype(np.float32), target=target.copy(), up=up.copy(),
                t_co=t_co, t_oc=t_oc,
            )
        )

    for az_base, el_sign, prefix in [(45, +el_rad, "t"), (225, -el_rad, "b")]:
        az = np.deg2rad(az_base + offset)
        name = f"{prefix}{int(round(az_base + offset)) % 360:03d}"
        eye = target + float(radius) * np.array(
            [np.cos(az) * np.cos(el_sign),
             np.sin(az) * np.cos(el_sign),
             np.sin(el_sign)],
            dtype=np.float32,
        )
        view_dir = _normalize_vector(target - eye)
        up = default_up if abs(float(np.dot(view_dir, default_up))) < 0.99 else fallback_up
        t_oc = _build_t_oc_from_look_at(eye, target, up)
        t_co = np.linalg.inv(t_oc).astype(np.float32)
        sign = np.sign(eye - target).astype(np.int8)
        specs.append(
            CanonicalViewSpec(
                index=len(specs), name=name, sign=sign,
                eye=eye.astype(np.float32), target=target.copy(), up=up.copy(),
                t_co=t_co, t_oc=t_oc,
            )
        )

    return specs


def build_camera_intrinsics(image_size: int, fov_y_degrees: float = 45.0) -> np.ndarray:
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    fov_y_radians = np.deg2rad(float(fov_y_degrees))
    focal = (image_size / 2.0) / np.tan(fov_y_radians / 2.0)
    principal = (image_size - 1) / 2.0
    return np.array(
        [
            [focal, 0.0, principal],
            [0.0, focal, principal],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _intrinsics_batch(image_size: int, count: int, fov_y_degrees: float) -> np.ndarray:
    intrinsics = build_camera_intrinsics(image_size=image_size, fov_y_degrees=fov_y_degrees)
    return np.repeat(intrinsics[None, :, :], count, axis=0).astype(np.float32)


def compute_raw_object_stats(vertices: np.ndarray, radius_scale: float, min_camera_radius: float) -> dict[str, np.ndarray | float]:
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected vertices with shape [N, 3], got {vertices.shape}")
    if len(vertices) == 0:
        raise ValueError("Cannot compute object stats for empty vertices")

    bbox_min = vertices.min(axis=0).astype(np.float32)
    bbox_max = vertices.max(axis=0).astype(np.float32)
    bbox_center = ((bbox_min + bbox_max) * 0.5).astype(np.float32)
    bbox_extent = (bbox_max - bbox_min).astype(np.float32)
    sphere_radius = float(np.linalg.norm(vertices - bbox_center[None, :], axis=1).max())
    camera_radius = max(float(min_camera_radius), float(radius_scale) * sphere_radius)
    return {
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_center": bbox_center,
        "bbox_extent": bbox_extent,
        "bounding_sphere_radius": sphere_radius,
        "camera_radius": camera_radius,
    }


def normalize_vertices_to_unit_bbox(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Center and scale vertices so the max bbox extent becomes 1.0.

    This mirrors what graspxl_renders does to Objaverse objects before
    compositing them into scenes, and what DexYCB's object_canonical_views
    does.  The returned (center, scale) can be used to recover original
    metric coordinates via ``original = normalized * scale + center``.
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected vertices with shape [N, 3], got {vertices.shape}")
    if len(vertices) == 0:
        raise ValueError("Cannot normalize empty vertices")
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    center = ((bbox_min + bbox_max) / 2.0).astype(np.float32)
    scale = float(np.max(bbox_max - bbox_min))
    if scale <= 0.0:
        raise ValueError("Cannot normalize a degenerate mesh with zero extent")
    normalized = ((vertices - center[None, :]) / scale).astype(np.float32)
    return normalized, center, scale


def center_vertices_without_scaling(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected vertices with shape [N, 3], got {vertices.shape}")
    if len(vertices) == 0:
        raise ValueError("Cannot center empty vertices")
    bbox_min = vertices.min(axis=0).astype(np.float32)
    bbox_max = vertices.max(axis=0).astype(np.float32)
    bbox_center = ((bbox_min + bbox_max) * 0.5).astype(np.float32)
    translation = (-bbox_center).astype(np.float32)
    centered = (vertices + translation[None, :]).astype(np.float32)
    return centered, translation


def configure_offscreen_backend(explicit_platform: str | None = None) -> str:
    if explicit_platform:
        os.environ["PYOPENGL_PLATFORM"] = explicit_platform
        return explicit_platform
    configured = os.environ.get("PYOPENGL_PLATFORM")
    if configured:
        return configured
    if os.environ.get("DISPLAY"):
        return "pyglet"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    return "egl"


def _make_pose(translation: tuple[float, float, float]) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.array(translation, dtype=np.float32)
    return pose


def default_light_rig() -> list[dict[str, object]]:
    return [
        {"intensity": 5.0, "pose": _make_pose((0.45, 0.35, 0.25))},
    ]


def auto_expose_rgb(
    rgb: np.ndarray,
    foreground_mask: np.ndarray,
    *,
    target_median: float = 0.42,
    min_gain: float = 0.7,
    max_gain: float = 3.0,
    tone_strength: float = 0.0,
) -> np.ndarray:
    rgb_f32 = np.asarray(rgb, dtype=np.float32) / 255.0
    foreground_mask = np.asarray(foreground_mask, dtype=bool)
    if rgb_f32.ndim != 3 or rgb_f32.shape[-1] != 3:
        raise ValueError(f"Expected RGB image with shape [H, W, 3], got {rgb_f32.shape}")
    if foreground_mask.shape != rgb_f32.shape[:2]:
        raise ValueError(
            f"Foreground mask shape {foreground_mask.shape} does not match image shape {rgb_f32.shape[:2]}"
        )
    if not np.any(foreground_mask):
        return np.asarray(rgb, dtype=np.uint8)

    luminance = (
        0.2126 * rgb_f32[..., 0]
        + 0.7152 * rgb_f32[..., 1]
        + 0.0722 * rgb_f32[..., 2]
    )
    median_luminance = float(np.median(luminance[foreground_mask]))
    if median_luminance <= 1e-4:
        gain = max_gain
    else:
        gain = float(np.clip(target_median / median_luminance, min_gain, max_gain))

    exposed = np.clip(rgb_f32 * gain, 0.0, None)
    toned = exposed / (1.0 + tone_strength * exposed)
    toned = np.clip(toned, 0.0, 1.0)
    return np.round(toned * 255.0).astype(np.uint8)


def concatenate_scene_geometry(scene) -> np.ndarray:
    transformed_vertices = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        local_vertices = np.asarray(geometry.vertices, dtype=np.float32)
        if len(local_vertices) == 0:
            continue
        transform = np.asarray(transform, dtype=np.float32)
        world_vertices = (
            np.c_[local_vertices, np.ones(len(local_vertices), dtype=np.float32)] @ transform.T
        )[:, :3]
        transformed_vertices.append(world_vertices.astype(np.float32))
    if not transformed_vertices:
        raise RuntimeError("No geometry found in scene graph")
    return np.vstack(transformed_vertices).astype(np.float32)


def load_raw_objaverse_mesh(asset_path: str | Path):
    import trimesh

    asset_path = Path(asset_path)
    mesh = trimesh.load(asset_path, force="scene", process=False)
    if isinstance(mesh, trimesh.Scene):
        world_vertices = concatenate_scene_geometry(mesh)
        geometries = [geometry for geometry in mesh.geometry.values() if len(geometry.vertices) > 0]
        if not geometries:
            raise RuntimeError(f"No geometry found in Objaverse asset: {asset_path}")
        mesh = trimesh.util.concatenate(tuple(geometries))
        if len(mesh.vertices) != len(world_vertices):
            raise RuntimeError(f"Geometry vertex count mismatch while loading Objaverse asset: {asset_path}")
        mesh.vertices = world_vertices
    if len(mesh.vertices) == 0:
        raise RuntimeError(f"Empty mesh in Objaverse asset: {asset_path}")
    return mesh


def load_objaverse_world_geometries(asset_path: str | Path) -> list:
    """Load every geometry node from a GLB scene in world space.

    Unlike :func:`load_raw_objaverse_mesh` this preserves each sub-mesh
    separately so that per-part materials and textures survive.  Node
    transforms are baked into vertex positions; UVs are unchanged.
    """
    import trimesh

    asset_path = Path(asset_path)
    scene = trimesh.load(asset_path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        return [scene]

    geometries: list = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geom = scene.geometry[geometry_name]
        if len(geom.vertices) == 0:
            continue
        transform = np.asarray(transform, dtype=np.float32)
        world_verts = (
            np.c_[
                np.asarray(geom.vertices, dtype=np.float32),
                np.ones(len(geom.vertices), dtype=np.float32),
            ]
            @ transform.T
        )[:, :3].astype(np.float32)
        world_geom = geom.copy()
        world_geom.vertices = world_verts
        geometries.append(world_geom)

    if not geometries:
        raise RuntimeError(f"No geometry found in Objaverse asset: {asset_path}")
    return geometries


def _encode_depth_to_uint16(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    valid = np.isfinite(depth) & (depth > 0.0)
    encoded[valid] = np.clip(np.round(depth[valid] * 1000.0), 0, np.iinfo(np.uint16).max).astype(np.uint16)
    return encoded


def _write_rgb_image(path: str | Path, image: np.ndarray) -> Path:
    import cv2

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise IOError(f"Failed to write RGB image: {target}")
    return target


def _write_depth_image(path: str | Path, depth: np.ndarray) -> Path:
    import cv2

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.asarray(depth, dtype=np.uint16)):
        raise IOError(f"Failed to write depth image: {target}")
    return target


def _write_mask_image(path: str | Path, mask: np.ndarray) -> Path:
    import cv2

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.asarray(mask, dtype=np.uint8)):
        raise IOError(f"Failed to write mask image: {target}")
    return target


def build_camera_params_payload(
    specs: Iterable[CanonicalViewSpec],
    intrinsics: np.ndarray,
    normalization_center: np.ndarray | None = None,
    normalization_scale: float | None = None,
) -> dict[str, np.ndarray]:
    specs = list(specs)
    payload: dict[str, np.ndarray] = {
        "K": np.asarray(intrinsics, dtype=np.float32),
        "T_co": np.stack([spec.t_co for spec in specs], axis=0).astype(np.float32),
        "T_oc": np.stack([spec.t_oc for spec in specs], axis=0).astype(np.float32),
        "eye": np.stack([spec.eye for spec in specs], axis=0).astype(np.float32),
        "target": np.stack([spec.target for spec in specs], axis=0).astype(np.float32),
        "up": np.stack([spec.up for spec in specs], axis=0).astype(np.float32),
        "view_dirs": np.stack([spec.sign for spec in specs], axis=0).astype(np.int8),
        "view_names": np.array([spec.name for spec in specs]),
    }
    if normalization_center is not None:
        payload["normalization_center"] = np.asarray(normalization_center, dtype=np.float32)
        payload["normalization_scale"] = np.asarray(normalization_scale, dtype=np.float32)
    return payload


def build_blenderproc_render_command(
    *,
    blenderproc_cli: Path,
    blender_path: Path,
    render_script: Path,
    asset_path: Path,
    output_dir: Path,
    image_size: int,
    fov_y_degrees: float,
    radius_scale: float,
    min_camera_radius: float,
) -> list[str]:
    return [
        sys.executable,
        str(blenderproc_cli),
        "run",
        "--custom-blender-path",
        str(blender_path),
        str(render_script),
        "--asset-path",
        str(asset_path),
        "--output-dir",
        str(output_dir),
        "--image-size",
        str(image_size),
        "--fov-y-degrees",
        str(fov_y_degrees),
        "--radius-scale",
        str(radius_scale),
        "--min-camera-radius",
        str(min_camera_radius),
    ]


def _create_diffuse_mesh_node(mesh):
    """Create a pyrender mesh node with diffuse-only material for consistent brightness.

    GLB assets use glTF PBR materials whose metallicFactor and roughnessFactor
    default to 1.0 when not explicitly set.  pyrender's PBR shader interprets
    metallic=1.0 surfaces as pure Fresnel reflectors, which render nearly black
    without an environment map.  This helper forces metallic=0.0 so that
    directional lights illuminate the surface through a diffuse lobe.

    Each primitive's original baseColorFactor and baseColorTexture are
    preserved so that per-material colours and textures survive.
    """
    import pyrender

    temp_node = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    new_primitives = []
    for prim in temp_node.primitives:
        if prim.material is None:
            material = pyrender.MetallicRoughnessMaterial(
                metallicFactor=0.0, roughnessFactor=0.4, doubleSided=True,
            )
        else:
            old = prim.material
            base_color = list(old.baseColorFactor) if old.baseColorFactor is not None else [1.0, 1.0, 1.0, 1.0]
            material = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=base_color,
                metallicFactor=0.0,
                roughnessFactor=0.4,
                baseColorTexture=old.baseColorTexture,
                metallicRoughnessTexture=old.metallicRoughnessTexture,
                normalTexture=old.normalTexture,
                occlusionTexture=old.occlusionTexture,
                emissiveTexture=old.emissiveTexture,
                doubleSided=old.doubleSided,
                alphaMode=old.alphaMode,
                alphaCutoff=old.alphaCutoff,
            )
        new_primitives.append(
            pyrender.Primitive(
                positions=prim.positions,
                normals=prim.normals,
                texcoord_0=prim.texcoord_0,
                texcoord_1=prim.texcoord_1,
                color_0=prim.color_0,
                indices=prim.indices,
                material=material,
                mode=prim.mode,
                poses=prim.poses,
            )
        )
    return pyrender.Mesh(primitives=new_primitives)


def render_canonical_views(
    meshes,
    view_specs: Iterable[CanonicalViewSpec],
    intrinsics: np.ndarray,
    image_size: int,
    pyopengl_platform: str | None = None,
    light_rig: list[dict[str, object]] | None = None,
    ambient_light: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    configure_offscreen_backend(explicit_platform=pyopengl_platform)
    import pyrender

    view_specs = list(view_specs)
    if not isinstance(meshes, list):
        meshes = [meshes]

    mesh_nodes = [_create_diffuse_mesh_node(m) for m in meshes]
    renderer = pyrender.OffscreenRenderer(viewport_width=image_size, viewport_height=image_size)

    all_world_verts = np.vstack([np.asarray(m.vertices, dtype=np.float32) for m in meshes])
    camera_distance = float(np.linalg.norm(view_specs[0].eye - view_specs[0].target))
    mesh_max_dist = float(np.max(np.linalg.norm(all_world_verts, axis=1)))
    zfar = max(float(camera_distance + mesh_max_dist) * 1.5, camera_distance + 1.0)
    znear = max(0.001, zfar * 0.001)

    rgb_frames: list[np.ndarray] = []
    depth_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    lights = light_rig if light_rig is not None else default_light_rig()
    amb = (
        np.asarray(ambient_light, dtype=np.float32)
        if ambient_light is not None
        else np.array([0.04, 0.04, 0.04], dtype=np.float32)
    )

    try:
        for index, spec in enumerate(view_specs):
            scene = pyrender.Scene(
                bg_color=np.array([0.10, 0.10, 0.10, 1.0], dtype=np.float32),
                ambient_light=amb,
            )
            for mesh_node in mesh_nodes:
                scene.add(mesh_node, pose=np.eye(4, dtype=np.float32))
            K = np.asarray(intrinsics[index], dtype=np.float32)
            camera = pyrender.IntrinsicsCamera(
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
                znear=znear,
                zfar=zfar,
            )
            camera_pose = np.asarray(spec.t_oc, dtype=np.float32) @ _CV_TO_GL
            scene.add(camera, pose=camera_pose)
            for light in lights:
                scene.add(
                    pyrender.DirectionalLight(
                        color=np.ones(3, dtype=np.float32),
                        intensity=float(light["intensity"]),
                    ),
                    pose=camera_pose @ np.asarray(light["pose"], dtype=np.float32),
                )
            rgb, depth = renderer.render(scene)
            depth_u16 = _encode_depth_to_uint16(depth)
            mask_u8 = np.where(depth_u16 > 0, 255, 0).astype(np.uint8)
            rgb_frames.append(np.asarray(rgb, dtype=np.uint8))
            depth_frames.append(depth_u16)
            mask_frames.append(mask_u8)
    finally:
        renderer.delete()

    return rgb_frames, depth_frames, mask_frames


def save_render_bundle(
    output_dir: str | Path,
    asset_key: str,
    asset_path: Path,
    rgb_frames: list[np.ndarray],
    depth_frames: list[np.ndarray],
    mask_frames: list[np.ndarray],
    view_specs: list[CanonicalViewSpec],
    intrinsics: np.ndarray,
    object_stats: dict[str, np.ndarray | float],
    image_size: int,
    fov_y_degrees: float,
    radius_scale: float,
    min_camera_radius: float,
    normalization_center: np.ndarray | None = None,
    normalization_scale: float | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (len(rgb_frames) == len(depth_frames) == len(mask_frames) == len(view_specs)):
        raise ValueError("Expected one RGB/depth/mask frame per view spec")

    for index, (rgb, depth, mask) in enumerate(zip(rgb_frames, depth_frames, mask_frames)):
        _write_rgb_image(output_dir / f"color_{index:06d}.jpg", rgb)
        _write_depth_image(output_dir / f"aligned_depth_to_color_{index:06d}.png", depth)
        _write_mask_image(output_dir / f"mask_{index:06d}.png", mask)

    camera_params_payload = build_camera_params_payload(
        specs=view_specs,
        intrinsics=intrinsics,
        normalization_center=normalization_center,
        normalization_scale=normalization_scale,
    )
    np.savez(output_dir / "camera_params.npz", **camera_params_payload)

    meta = {
        "asset_key": asset_key,
        "asset_path": str(asset_path),
        "image_size": int(image_size),
        "fov_y_degrees": float(fov_y_degrees),
        "view_count": len(view_specs),
        "radius_scale": float(radius_scale),
        "min_camera_radius": float(min_camera_radius),
        "camera_radius": float(object_stats["camera_radius"]),
        "bbox_min": np.asarray(object_stats["bbox_min"], dtype=np.float32).tolist(),
        "bbox_max": np.asarray(object_stats["bbox_max"], dtype=np.float32).tolist(),
        "bbox_center": np.asarray(object_stats["bbox_center"], dtype=np.float32).tolist(),
        "bbox_extent": np.asarray(object_stats["bbox_extent"], dtype=np.float32).tolist(),
        "bounding_sphere_radius": float(object_stats["bounding_sphere_radius"]),
        "depth_encoding": "depth_times_1000_uint16_png",
    }
    if normalization_center is not None:
        meta["coordinate_frame"] = "canonical_object_frame"
        meta["normalization"] = {
            "type": "axis_aligned_bbox_max_extent",
            "center": np.asarray(normalization_center, dtype=np.float32).tolist(),
            "scale": float(normalization_scale),
        }
        meta["center_translation_applied"] = np.asarray(
            normalization_center, dtype=np.float32,
        ).tolist()
    else:
        meta["coordinate_frame"] = "centered_raw_object_frame"
        meta["center_translation_applied"] = np.asarray(
            object_stats.get("center_translation_applied", np.zeros(3, dtype=np.float32)),
            dtype=np.float32,
        ).tolist()

    meta_file = output_dir / "meta.json"
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    return {
        "asset_key": asset_key,
        "asset_path": str(asset_path),
        "output_dir": output_dir,
        "status": "ok",
        "camera_params_file": output_dir / "camera_params.npz",
        "meta_file": meta_file,
    }


def render_object_multiview(
    asset_path: str | Path,
    output_root: str | Path,
    *,
    image_size: int = 224,
    fov_y_degrees: float = 45.0,
    radius_scale: float = 3.1,
    min_camera_radius: float = 0.05,
    blenderproc_cli: str | Path = ROOT_DIR / "BlenderProc" / "cli.py",
    blender_path: str | Path = ROOT_DIR / "blender-bin" / "blender-4.2.1-linux-x64",
    pyopengl_platform: str | None = None,
    overwrite: bool = False,
    skip_existing: bool = False,
    subprocess_runner: Callable[..., object] = subprocess.run,
    mesh_loader: Callable[[str | Path], object] = load_raw_objaverse_mesh,
    renderer: Callable[..., tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = render_canonical_views,
) -> dict[str, object]:
    asset_path = Path(asset_path)
    output_root = Path(output_root)
    blenderproc_cli = Path(blenderproc_cli)
    blender_path = Path(blender_path)
    asset_key = resolve_asset_key_from_path(asset_path)
    output_dir = output_root / asset_key

    if output_dir.exists():
        if skip_existing and not overwrite:
            return {
                "asset_key": asset_key,
                "asset_path": str(asset_path),
                "output_dir": output_dir,
                "status": "skipped",
            }
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
    render_script = SCRIPT_DIR / "blenderproc_render_objaverse_object_multiview.py"
    cmd = build_blenderproc_render_command(
        blenderproc_cli=blenderproc_cli,
        blender_path=blender_path,
        render_script=render_script,
        asset_path=asset_path,
        output_dir=output_dir,
        image_size=image_size,
        fov_y_degrees=fov_y_degrees,
        radius_scale=radius_scale,
        min_camera_radius=min_camera_radius,
    )
    subprocess_runner(cmd, check=True)
    return {
        "asset_key": asset_key,
        "asset_path": str(asset_path),
        "output_dir": output_dir,
        "status": "ok",
        "camera_params_file": output_dir / "camera_params.npz",
        "meta_file": output_dir / "meta.json",
    }


def write_manifest(output_root: str | Path, entries: list[dict[str, object]]) -> dict[str, object]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    normalized_entries = [_jsonify_entry(entry) for entry in entries]
    generated_count = sum(1 for entry in entries if entry.get("status") == "ok")
    failed_count = sum(1 for entry in entries if entry.get("status") == "error")
    skipped_count = sum(1 for entry in entries if entry.get("status") == "skipped")
    payload = {
        "generated_count": generated_count,
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "entries": normalized_entries,
    }
    (output_root / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return payload


def _jsonify_entry(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonify_entry(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonify_entry(item) for item in value]
    return value


def render_dataset_object_multiviews(
    *,
    objaverse_root: str | Path,
    output_root: str | Path,
    object_key: str | None = None,
    max_objects: int | None = None,
    image_size: int = 224,
    fov_y_degrees: float = 45.0,
    radius_scale: float = 3.1,
    min_camera_radius: float = 0.05,
    blenderproc_cli: str | Path = ROOT_DIR / "BlenderProc" / "cli.py",
    blender_path: str | Path = ROOT_DIR / "blender-bin" / "blender-4.2.1-linux-x64",
    pyopengl_platform: str | None = None,
    overwrite: bool = False,
    skip_existing: bool = False,
    render_one: Callable[..., dict[str, object]] = render_object_multiview,
) -> dict[str, object]:
    objaverse_root = Path(objaverse_root)
    output_root = Path(output_root)
    asset_paths = iter_objaverse_asset_paths(objaverse_root)
    if object_key is not None:
        asset_paths = [path for path in asset_paths if resolve_asset_key_from_path(path) == object_key]
    if max_objects is not None:
        asset_paths = asset_paths[: int(max_objects)]

    entries: list[dict[str, object]] = []
    for asset_path in asset_paths:
        try:
            result = render_one(
                asset_path=asset_path,
                output_root=output_root,
                image_size=image_size,
                fov_y_degrees=fov_y_degrees,
                radius_scale=radius_scale,
                min_camera_radius=min_camera_radius,
                blenderproc_cli=blenderproc_cli,
                blender_path=blender_path,
                pyopengl_platform=pyopengl_platform,
                overwrite=overwrite,
                skip_existing=skip_existing,
            )
            entry = dict(result)
            if "output_dir" in entry:
                entry["output_dir"] = str(entry["output_dir"])
            entries.append(entry)
        except Exception as exc:  # noqa: BLE001
            entries.append(
                {
                    "asset_key": resolve_asset_key_from_path(asset_path),
                    "asset_path": str(asset_path),
                    "output_dir": str(output_root / resolve_asset_key_from_path(asset_path)),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return write_manifest(output_root, entries)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render raw Objaverse object multiview bundles.")
    parser.add_argument("--objaverse-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--blenderproc-cli", type=Path, default=ROOT_DIR / "BlenderProc" / "cli.py")
    parser.add_argument("--blender-path", type=Path, default=ROOT_DIR / "blender-bin" / "blender-4.2.1-linux-x64")
    parser.add_argument("--object-key", type=str, default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--fov-y-degrees", type=float, default=45.0)
    parser.add_argument("--radius-scale", type=float, default=3.1)
    parser.add_argument("--min-camera-radius", type=float, default=0.05)
    parser.add_argument("--pyopengl-platform", choices=("egl", "osmesa", "pyglet"), default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    render_dataset_object_multiviews(
        objaverse_root=args.objaverse_root,
        output_root=args.output_root,
        object_key=args.object_key,
        max_objects=args.max_objects,
        image_size=args.image_size,
        fov_y_degrees=args.fov_y_degrees,
        radius_scale=args.radius_scale,
        min_camera_radius=args.min_camera_radius,
        blenderproc_cli=args.blenderproc_cli,
        blender_path=args.blender_path,
        pyopengl_platform=args.pyopengl_platform,
        overwrite=args.overwrite,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
