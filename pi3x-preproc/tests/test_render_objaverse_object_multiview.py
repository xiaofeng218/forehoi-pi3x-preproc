import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "render_objaverse_object_multiview.py"
    spec = importlib.util.spec_from_file_location("render_objaverse_object_multiview", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_iter_objaverse_asset_paths_filters_supported_suffixes(tmp_path):
    module = _load_module()
    (tmp_path / "a.glb").write_text("x", encoding="utf-8")
    (tmp_path / "b.gltf").write_text("x", encoding="utf-8")
    (tmp_path / "c.obj").write_text("x", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")

    paths = module.iter_objaverse_asset_paths(tmp_path)

    assert [path.name for path in paths] == ["a.glb", "b.gltf", "c.obj"]


def test_compute_raw_object_stats_preserves_raw_vertices():
    module = _load_module()
    vertices = np.array(
        [
            [1.0, 2.0, 3.0],
            [5.0, 2.0, 3.0],
            [1.0, 8.0, 3.0],
            [1.0, 2.0, 7.0],
        ],
        dtype=np.float32,
    )

    stats = module.compute_raw_object_stats(vertices, radius_scale=2.4, min_camera_radius=0.05)

    np.testing.assert_allclose(stats["bbox_center"], np.array([3.0, 5.0, 5.0], dtype=np.float32))
    np.testing.assert_allclose(stats["bbox_extent"], np.array([4.0, 6.0, 4.0], dtype=np.float32))
    assert stats["camera_radius"] > stats["bounding_sphere_radius"]


def test_center_vertices_without_scaling_preserves_extent_and_moves_center_to_origin():
    module = _load_module()
    vertices = np.array(
        [
            [1.0, 2.0, 3.0],
            [5.0, 2.0, 3.0],
            [1.0, 8.0, 3.0],
            [1.0, 2.0, 7.0],
        ],
        dtype=np.float32,
    )

    centered, translation = module.center_vertices_without_scaling(vertices)

    np.testing.assert_allclose(translation, np.array([-3.0, -5.0, -5.0], dtype=np.float32))
    np.testing.assert_allclose(centered.mean(axis=0), np.array([-1.0, -1.5, -1.0], dtype=np.float32))
    centered_stats = module.compute_raw_object_stats(centered, radius_scale=2.4, min_camera_radius=0.05)
    np.testing.assert_allclose(centered_stats["bbox_center"], np.zeros(3, dtype=np.float32))
    np.testing.assert_allclose(centered_stats["bbox_extent"], np.array([4.0, 6.0, 4.0], dtype=np.float32))


def test_generate_canonical_view_specs_uses_requested_target():
    module = _load_module()
    target = np.array([2.0, -1.0, 0.5], dtype=np.float32)

    specs = module.generate_canonical_view_specs(radius=3.0, target=target)

    assert len(specs) == 8
    for spec in specs:
        np.testing.assert_allclose(spec.target, target)


def test_resolve_asset_key_from_path_uses_stem():
    module = _load_module()

    assert module.resolve_asset_key_from_path(Path("/tmp/example_asset.glb")) == "example_asset"


def test_camera_params_payload_omits_normalization_fields():
    module = _load_module()
    specs = module.generate_canonical_view_specs(radius=1.0, target=np.zeros(3, dtype=np.float32))
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], len(specs), axis=0)

    payload = module.build_camera_params_payload(specs=specs, intrinsics=intrinsics)

    assert "normalization_center" not in payload
    assert "normalization_scale" not in payload
    assert payload["K"].shape == (8, 3, 3)
    assert payload["T_oc"].shape == (8, 4, 4)


def test_save_render_bundle_writes_expected_files(tmp_path):
    module = _load_module()
    specs = module.generate_canonical_view_specs(radius=1.0, target=np.zeros(3, dtype=np.float32))
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], len(specs), axis=0)
    rgb_frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(8)]
    depth_frames = [np.full((4, 4), 10, dtype=np.uint16) for _ in range(8)]
    mask_frames = [np.full((4, 4), 255, dtype=np.uint8) for _ in range(8)]
    stats = {
        "bbox_min": np.full(3, -0.5, dtype=np.float32),
        "bbox_max": np.full(3, 0.5, dtype=np.float32),
        "bbox_center": np.zeros(3, dtype=np.float32),
        "bbox_extent": np.ones(3, dtype=np.float32),
        "bounding_sphere_radius": 1.0,
        "camera_radius": 2.4,
        "center_translation_applied": np.array([-2.0, 1.0, 3.0], dtype=np.float32),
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
        radius_scale=2.4,
        min_camera_radius=0.05,
    )

    assert bundle["camera_params_file"].is_file()
    assert bundle["meta_file"].is_file()
    assert (tmp_path / "asset_a" / "mask_000000.png").is_file()
    meta = bundle["meta_file"].read_text(encoding="utf-8")
    assert "centered_raw_object_frame" in meta
    assert "center_translation_applied" in meta


def test_render_dataset_object_multiviews_respects_max_objects(tmp_path):
    module = _load_module()
    for name in ("a.glb", "b.glb", "c.glb"):
        (tmp_path / name).write_text("x", encoding="utf-8")

    seen = []

    def fake_renderer(asset_path, output_root, **kwargs):
        seen.append(asset_path.stem)
        out_dir = output_root / asset_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        return {"asset_key": asset_path.stem, "output_dir": out_dir, "status": "ok"}

    summary = module.render_dataset_object_multiviews(
        objaverse_root=tmp_path,
        output_root=tmp_path / "out",
        max_objects=2,
        render_one=fake_renderer,
    )

    assert seen == ["a", "b"]
    assert summary["generated_count"] == 2
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_write_manifest_serializes_path_values(tmp_path):
    module = _load_module()

    summary = module.write_manifest(
        tmp_path,
        [
            {
                "asset_key": "asset_a",
                "asset_path": "/tmp/asset_a.glb",
                "output_dir": tmp_path / "asset_a",
                "camera_params_file": tmp_path / "asset_a" / "camera_params.npz",
                "meta_file": tmp_path / "asset_a" / "meta.json",
                "status": "ok",
            }
        ],
    )

    assert summary["generated_count"] == 1
    assert (tmp_path / "manifest.json").is_file()


def test_default_light_rig_uses_brighter_intensities():
    module = _load_module()

    rig = module.default_light_rig()

    assert [light["intensity"] for light in rig] == [5.0]


def test_parse_args_uses_larger_default_radius_scale():
    module = _load_module()

    args = module.parse_args(
        [
            "--objaverse-root",
            "/tmp/objaverse_assets",
            "--output-root",
            "/tmp/out",
        ]
    )

    assert args.radius_scale == 3.1


def test_auto_expose_rgb_brightens_dark_foreground():
    module = _load_module()

    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[1:3, 1:3] = 20
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    adjusted = module.auto_expose_rgb(rgb, mask)

    assert adjusted[mask].mean() > rgb[mask].mean()


def test_auto_expose_rgb_compresses_bright_foreground():
    module = _load_module()

    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[1:3, 1:3] = 245
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    adjusted = module.auto_expose_rgb(rgb, mask)

    assert adjusted[mask].mean() < rgb[mask].mean()


def test_concatenate_scene_geometry_applies_node_transforms():
    module = _load_module()

    class FakeGeometry:
        def __init__(self, vertices):
            self.vertices = np.asarray(vertices, dtype=np.float32)

    class FakeGraph:
        def __init__(self):
            self.nodes_geometry = ["node_a", "node_b"]
            self._entries = {
                "node_a": (np.eye(4, dtype=np.float32), "geom_a"),
                "node_b": (
                    np.array(
                        [
                            [1.0, 0.0, 0.0, 10.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        dtype=np.float32,
                    ),
                    "geom_b",
                ),
            }

        def __getitem__(self, key):
            return self._entries[key]

    class FakeScene:
        def __init__(self):
            self.graph = FakeGraph()
            self.geometry = {
                "geom_a": FakeGeometry([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                "geom_b": FakeGeometry([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            }

    merged = module.concatenate_scene_geometry(FakeScene())

    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(merged, expected)


def test_build_blenderproc_render_command_contains_custom_blender_path(tmp_path):
    module = _load_module()

    command = module.build_blenderproc_render_command(
        blenderproc_cli=Path("/repo/BlenderProc/cli.py"),
        blender_path=Path("/repo/blender-bin/blender"),
        render_script=Path("/repo/pi3x-preproc/blenderproc_render_objaverse_object_multiview.py"),
        asset_path=tmp_path / "asset.glb",
        output_dir=tmp_path / "out",
        image_size=224,
        fov_y_degrees=45.0,
        radius_scale=3.1,
        min_camera_radius=0.05,
    )

    assert command[:4] == [
        sys.executable,
        "/repo/BlenderProc/cli.py",
        "run",
        "--custom-blender-path",
    ]
    assert "--asset-path" in command
    assert "--output-dir" in command


def test_render_object_multiview_uses_subprocess_command(tmp_path):
    module = _load_module()

    captured = {}

    def fake_runner(cmd, check):
        captured["cmd"] = cmd
        captured["check"] = check

    result = module.render_object_multiview(
        asset_path=tmp_path / "asset.glb",
        output_root=tmp_path / "out",
        blenderproc_cli=Path("/repo/BlenderProc/cli.py"),
        blender_path=Path("/repo/blender-bin/blender"),
        subprocess_runner=fake_runner,
    )

    assert captured["check"] is True
    assert captured["cmd"][0] == sys.executable
    assert result["output_dir"] == tmp_path / "out" / "asset"
