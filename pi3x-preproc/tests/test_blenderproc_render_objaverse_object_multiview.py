import importlib.util
import os
from pathlib import Path

import numpy as np


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "blenderproc_render_objaverse_object_multiview.py"
    spec = importlib.util.spec_from_file_location("blenderproc_render_objaverse_object_multiview", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    previous = os.environ.get("OUTSIDE_OF_THE_INTERNAL_BLENDER_PYTHON_ENVIRONMENT_BUT_IN_RUN_SCRIPT")
    os.environ["OUTSIDE_OF_THE_INTERNAL_BLENDER_PYTHON_ENVIRONMENT_BUT_IN_RUN_SCRIPT"] = "1"
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            os.environ.pop("OUTSIDE_OF_THE_INTERNAL_BLENDER_PYTHON_ENVIRONMENT_BUT_IN_RUN_SCRIPT", None)
        else:
            os.environ["OUTSIDE_OF_THE_INTERNAL_BLENDER_PYTHON_ENVIRONMENT_BUT_IN_RUN_SCRIPT"] = previous
    return module


def test_build_camera_params_payload_omits_normalization_fields():
    module = _load_module()
    specs = module.generate_canonical_view_specs(radius=1.0, target=np.zeros(3, dtype=np.float32))
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], len(specs), axis=0)

    payload = module.build_camera_params_payload(specs=specs, intrinsics=intrinsics)

    assert "normalization_center" not in payload
    assert "normalization_scale" not in payload
    assert payload["K"].shape == (8, 3, 3)


def test_compute_raw_object_stats_returns_camera_radius():
    module = _load_module()
    vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], dtype=np.float32)

    stats = module.compute_raw_object_stats(vertices, radius_scale=3.1, min_camera_radius=0.05)

    assert stats["camera_radius"] > stats["bounding_sphere_radius"]


def test_save_render_bundle_writes_expected_files(tmp_path):
    module = _load_module()
    specs = module.generate_canonical_view_specs(radius=1.0, target=np.zeros(3, dtype=np.float32))
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], len(specs), axis=0)
    rgb_frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(8)]
    depth_frames = [np.full((4, 4), 10, dtype=np.uint16) for _ in range(8)]
    mask_frames = [np.full((4, 4), 255, dtype=np.uint8) for _ in range(8)]
    stats = {
        "bbox_min": np.zeros(3, dtype=np.float32),
        "bbox_max": np.ones(3, dtype=np.float32),
        "bbox_center": np.full(3, 0.5, dtype=np.float32),
        "bbox_extent": np.ones(3, dtype=np.float32),
        "bounding_sphere_radius": 1.0,
        "camera_radius": 3.1,
    }

    bundle = module.save_render_bundle(
        output_dir=tmp_path / "asset_a",
        asset_key="asset_a",
        asset_path=Path("/tmp/asset_a.glb"),
        rgb_frames=rgb_frames,
        depth_frames=depth_frames,
        mask_frames=mask_frames,
        view_specs=specs,
        intrinsics=intrinsics,
        object_stats=stats,
        image_size=4,
        fov_y_degrees=45.0,
        radius_scale=3.1,
        min_camera_radius=0.05,
    )

    assert bundle["camera_params_file"].is_file()
    assert bundle["meta_file"].is_file()
    assert (tmp_path / "asset_a" / "mask_000000.png").is_file()


def test_default_light_setup_matches_objaverse_xl_style_sun_rig():
    module = _load_module()

    light_specs = module.default_light_setup()

    assert len(light_specs) == 4
    assert [light["type"] for light in light_specs] == ["SUN", "SUN", "SUN", "SUN"]
    assert [light["energy"] for light in light_specs] == [4.0, 3.0, 4.0, 2.0]
    assert module.DEFAULT_WORLD_STRENGTH == 1.8
    assert module.DEFAULT_VIEW_TRANSFORM == "Standard"
    assert module.DEFAULT_MATERIAL_EMISSION_STRENGTH == 0.35


def test_default_render_samples_is_eight():
    module = _load_module()

    assert module.DEFAULT_RENDER_SAMPLES == 8


def test_postprocess_rgb_frames_applies_foreground_auto_exposure():
    module = _load_module()

    rgb_frames = [np.full((2, 2, 3), 12, dtype=np.uint8)]
    mask_frames = [np.full((2, 2), 255, dtype=np.uint8)]

    processed = module.postprocess_rgb_frames(rgb_frames, mask_frames)

    assert len(processed) == 1
    assert processed[0].dtype == np.uint8
    assert processed[0].mean() > rgb_frames[0].mean()


def test_supported_import_suffixes_include_official_objaverse_formats():
    module = _load_module()

    assert ".glb" in module.SUPPORTED_IMPORT_SUFFIXES
    assert ".gltf" in module.SUPPORTED_IMPORT_SUFFIXES
    assert ".obj" in module.SUPPORTED_IMPORT_SUFFIXES
    assert ".fbx" in module.SUPPORTED_IMPORT_SUFFIXES
    assert ".stl" in module.SUPPORTED_IMPORT_SUFFIXES
    assert ".ply" in module.SUPPORTED_IMPORT_SUFFIXES


def test_get_import_call_kwargs_uses_merge_vertices_for_gltf_family():
    module = _load_module()

    assert module.get_import_call_kwargs(Path("/tmp/a.glb")) == {"filepath": "/tmp/a.glb", "merge_vertices": True}
    assert module.get_import_call_kwargs(Path("/tmp/a.gltf")) == {"filepath": "/tmp/a.gltf", "merge_vertices": True}
    assert module.get_import_call_kwargs(Path("/tmp/a.obj")) == {"filepath": "/tmp/a.obj"}


def test_get_import_call_kwargs_rejects_unsupported_suffix():
    module = _load_module()

    try:
        module.get_import_call_kwargs(Path("/tmp/a.xyz"))
    except ValueError as exc:
        assert "Unsupported asset suffix" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported suffix")
