#!/usr/bin/env python3
import blenderproc as bproc
import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render_objaverse_object_multiview import (  # noqa: E402
    auto_expose_rgb,
    build_camera_intrinsics,
    build_camera_params_payload,
    center_vertices_without_scaling,
    compute_raw_object_stats,
    generate_canonical_view_specs,
    save_render_bundle,
)


OBJECT_CATEGORY_ID = 1
DEFAULT_RENDER_SAMPLES = 8
DEFAULT_WORLD_STRENGTH = 1.8
DEFAULT_VIEW_TRANSFORM = "Standard"
DEFAULT_VIEW_EXPOSURE = 0.5
DEFAULT_MATERIAL_EMISSION_STRENGTH = 0.35
DEFAULT_MATERIAL_METALLIC = 0.0
DEFAULT_MATERIAL_ROUGHNESS = 1.0
DEFAULT_MATERIAL_SPECULAR = 0.0
SUPPORTED_IMPORT_SUFFIXES = (".abc", ".blend", ".dae", ".fbx", ".glb", ".gltf", ".obj", ".ply", ".stl", ".usd", ".usda")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one raw Objaverse object bundle via BlenderProc.")
    parser.add_argument("--asset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--fov-y-degrees", type=float, default=45.0)
    parser.add_argument("--radius-scale", type=float, default=3.1)
    parser.add_argument("--min-camera-radius", type=float, default=0.05)
    return parser.parse_args(argv)


def _clear_scene() -> None:
    import bpy

    for obj in list(bpy.data.objects):
        if obj.type != "CAMERA":
            bpy.data.objects.remove(obj, do_unlink=True)
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material, do_unlink=True)
    for texture in list(bpy.data.textures):
        bpy.data.textures.remove(texture, do_unlink=True)
    for image in list(bpy.data.images):
        bpy.data.images.remove(image, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh, do_unlink=True)


def get_import_call_kwargs(asset_path: Path) -> dict[str, object]:
    asset_path = Path(asset_path)
    suffix = asset_path.suffix.lower()
    if suffix not in SUPPORTED_IMPORT_SUFFIXES:
        raise ValueError(f"Unsupported asset suffix: {suffix}")
    kwargs: dict[str, object] = {"filepath": str(asset_path)}
    if suffix in {".glb", ".gltf"}:
        kwargs["merge_vertices"] = True
    return kwargs


def _import_asset(asset_path: Path):
    import bpy
    from blenderproc.python.types.MeshObjectUtility import MeshObject

    before = {obj.name for obj in bpy.context.scene.objects}
    suffix = asset_path.suffix.lower()
    kwargs = get_import_call_kwargs(asset_path)
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(**kwargs)
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(**kwargs)
    elif suffix in {".usd", ".usda"}:
        bpy.ops.import_scene.usd(**kwargs)
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(**kwargs)
    elif suffix == ".stl":
        bpy.ops.import_mesh.stl(**kwargs)
    elif suffix == ".dae":
        bpy.ops.wm.collada_import(**kwargs)
    elif suffix == ".ply":
        bpy.ops.import_mesh.ply(**kwargs)
    elif suffix == ".abc":
        bpy.ops.wm.alembic_import(**kwargs)
    elif suffix == ".blend":
        bpy.ops.wm.append(directory=str(asset_path), link=False)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported asset suffix: {suffix}")

    imported = [
        MeshObject(obj)
        for obj in bpy.context.scene.objects
        if obj.name not in before and obj.type == "MESH"
    ]
    if not imported:
        raise RuntimeError(f"No mesh objects imported from {asset_path}")
    for obj in imported:
        obj.set_cp("category_id", OBJECT_CATEGORY_ID)
    return imported


def _find_bsdf_input(bsdf, *names: str):
    for name in names:
        socket = bsdf.inputs.get(name)
        if socket is not None:
            return socket
    return None


def _stabilize_imported_materials(mesh_objects) -> None:
    import bpy

    for obj in mesh_objects:
        mesh = obj.get_mesh()
        for material in mesh.materials:
            if material is None:
                continue
            material.use_nodes = True
            nodes = material.node_tree.nodes
            links = material.node_tree.links
            bsdf = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            metallic_input = _find_bsdf_input(bsdf, "Metallic")
            if metallic_input is not None:
                metallic_input.default_value = DEFAULT_MATERIAL_METALLIC

            roughness_input = _find_bsdf_input(bsdf, "Roughness")
            if roughness_input is not None:
                roughness_input.default_value = DEFAULT_MATERIAL_ROUGHNESS

            specular_input = _find_bsdf_input(bsdf, "Specular IOR Level", "Specular")
            if specular_input is not None:
                specular_input.default_value = DEFAULT_MATERIAL_SPECULAR

            base_color_input = _find_bsdf_input(bsdf, "Base Color")
            emission_color_input = _find_bsdf_input(bsdf, "Emission Color", "Emission")
            emission_strength_input = _find_bsdf_input(bsdf, "Emission Strength")

            if emission_color_input is not None and base_color_input is not None:
                for link in list(emission_color_input.links):
                    links.remove(link)
                if base_color_input.is_linked:
                    links.new(base_color_input.links[0].from_socket, emission_color_input)
                else:
                    emission_color_input.default_value = tuple(base_color_input.default_value)

            if emission_strength_input is not None:
                emission_strength_input.default_value = DEFAULT_MATERIAL_EMISSION_STRENGTH


def _collect_world_vertices(mesh_objects) -> np.ndarray:
    import bpy

    all_vertices = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in mesh_objects:
        eval_obj = obj.blender_obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.vertices:
                continue
            local_vertices = np.array([vertex.co[:] for vertex in mesh.vertices], dtype=np.float32)
            transform = np.array(eval_obj.matrix_world, dtype=np.float32)
            world_vertices = (
                np.c_[local_vertices, np.ones(len(local_vertices), dtype=np.float32)] @ transform.T
            )[:, :3]
            all_vertices.append(world_vertices.astype(np.float32))
        finally:
            eval_obj.to_mesh_clear()
    if not all_vertices:
        raise RuntimeError("Imported asset contains no renderable world vertices")
    return np.vstack(all_vertices).astype(np.float32)


def _translate_objects(mesh_objects, translation: np.ndarray) -> None:
    translation = np.asarray(translation, dtype=np.float32)
    for obj in mesh_objects:
        obj.set_location(np.asarray(obj.get_location(), dtype=np.float32) + translation)


def default_light_setup() -> list[dict[str, object]]:
    return [
        {"name": "Key_Light", "type": "SUN", "location": [0.0, 0.0, 0.0], "rotation": [0.785398, 0.0, -0.785398], "energy": 4.0},
        {"name": "Fill_Light", "type": "SUN", "location": [0.0, 0.0, 0.0], "rotation": [0.785398, 0.0, 2.35619], "energy": 3.0},
        {"name": "Rim_Light", "type": "SUN", "location": [0.0, 0.0, 0.0], "rotation": [-0.785398, 0.0, -3.92699], "energy": 4.0},
        {"name": "Bottom_Light", "type": "SUN", "location": [0.0, 0.0, 0.0], "rotation": [3.14159, 0.0, 0.0], "energy": 2.0},
    ]


def postprocess_rgb_frames(rgb_frames: list[np.ndarray], mask_frames: list[np.ndarray]) -> list[np.ndarray]:
    if len(rgb_frames) != len(mask_frames):
        raise ValueError("Expected one mask frame per RGB frame")
    return [
        auto_expose_rgb(np.asarray(rgb, dtype=np.uint8), np.asarray(mask, dtype=np.uint8) > 0)
        for rgb, mask in zip(rgb_frames, mask_frames)
    ]


def _set_camera_and_lights(view_specs: list, image_size: int, fov_y_degrees: float) -> np.ndarray:
    bproc.camera.set_intrinsics_from_blender_params(
        np.deg2rad(float(fov_y_degrees)),
        image_size,
        image_size,
        lens_unit="FOV",
    )
    for light_spec in default_light_setup():
        light = bproc.types.Light()
        light.set_type(light_spec["type"])
        light.set_location(light_spec["location"])
        light.set_energy(light_spec["energy"])
        light.blender_obj.rotation_euler = tuple(float(v) for v in light_spec["rotation"])
        light.blender_obj.data.use_shadow = False
        light.blender_obj.data.specular_factor = 1.0
    for spec in view_specs:
        rotation = bproc.camera.rotation_from_forward_vec(spec.target - spec.eye, inplane_rot=0.0)
        cam2world = bproc.math.build_transformation_mat(spec.eye, rotation)
        bproc.camera.add_camera_pose(cam2world)
        spec.t_oc = np.asarray(cam2world, dtype=np.float32)
        spec.t_co = np.linalg.inv(spec.t_oc).astype(np.float32)
    return bproc.camera.get_intrinsics_as_K_matrix().astype(np.float32)


def render_asset(
    *,
    asset_path: Path,
    output_dir: Path,
    image_size: int,
    fov_y_degrees: float,
    radius_scale: float,
    min_camera_radius: float,
) -> dict[str, object]:
    import bpy

    bproc.init()
    _clear_scene()
    mesh_objects = _import_asset(asset_path)
    _stabilize_imported_materials(mesh_objects)
    world_vertices = _collect_world_vertices(mesh_objects)
    _, center_translation = center_vertices_without_scaling(world_vertices)
    _translate_objects(mesh_objects, center_translation)
    world_vertices = _collect_world_vertices(mesh_objects)
    object_stats = compute_raw_object_stats(
        world_vertices,
        radius_scale=radius_scale,
        min_camera_radius=min_camera_radius,
    )
    object_stats["center_translation_applied"] = np.asarray(center_translation, dtype=np.float32)
    view_specs = generate_canonical_view_specs(
        radius=float(object_stats["camera_radius"]),
        target=np.zeros(3, dtype=np.float32),
    )
    camera_K = _set_camera_and_lights(view_specs, image_size=image_size, fov_y_degrees=fov_y_degrees)

    bpy.context.scene.render.film_transparent = True
    bpy.context.scene.view_settings.view_transform = DEFAULT_VIEW_TRANSFORM
    bpy.context.scene.view_settings.exposure = DEFAULT_VIEW_EXPOSURE
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
    bpy.context.scene.world.use_nodes = True
    world_background = bpy.context.scene.world.node_tree.nodes.get("Background")
    if world_background is not None:
        world_background.inputs[1].default_value = DEFAULT_WORLD_STRENGTH
    bproc.renderer.set_max_amount_of_samples(DEFAULT_RENDER_SAMPLES)
    bproc.renderer.set_noise_threshold(0.01)

    data = bproc.renderer.render()
    rgb_frames = [np.asarray(frame, dtype=np.uint8) for frame in data["colors"]]
    depth_frames = []
    mask_frames = []
    category_maps = data["category_id_segmaps"]
    for depth, seg in zip(data["depth"], category_maps):
        mask = np.where(np.asarray(seg) == OBJECT_CATEGORY_ID, 255, 0).astype(np.uint8)
        depth_mm = np.zeros(mask.shape, dtype=np.uint16)
        valid = np.isfinite(depth) & (depth > 0.0) & (mask > 0)
        depth_mm[valid] = np.clip(np.round(np.asarray(depth)[valid] * 1000.0), 0, np.iinfo(np.uint16).max).astype(np.uint16)
        depth_frames.append(depth_mm)
        mask_frames.append(mask)

    rgb_frames = postprocess_rgb_frames(rgb_frames, mask_frames)
    intrinsics = np.repeat(camera_K[None, :, :], len(view_specs), axis=0).astype(np.float32)
    return save_render_bundle(
        output_dir=output_dir,
        asset_key=asset_path.stem,
        asset_path=asset_path,
        rgb_frames=rgb_frames,
        depth_frames=depth_frames,
        mask_frames=mask_frames,
        view_specs=view_specs,
        intrinsics=intrinsics,
        object_stats=object_stats,
        image_size=image_size,
        fov_y_degrees=fov_y_degrees,
        radius_scale=radius_scale,
        min_camera_radius=min_camera_radius,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    render_asset(
        asset_path=args.asset_path,
        output_dir=args.output_dir,
        image_size=args.image_size,
        fov_y_degrees=args.fov_y_degrees,
        radius_scale=args.radius_scale,
        min_camera_radius=args.min_camera_radius,
    )


if __name__ == "__main__":
    main()
