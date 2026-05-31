# Pi3X Objaverse Object Multiview Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a ForeHOI-side asset generation stage that renders every object under `objaverse_assets` into 8 canonical multiview RGB/depth/mask bundles with camera metadata, preserving raw object size and omitting all normalization fields.

**Architecture:** Add one new standalone renderer module under `pi3x-preproc` that loads raw Objaverse meshes, computes adaptive camera radius from the raw mesh extent, renders 8 fixed cube-corner views with `pyrender`, and writes DexYCB-like bundle files to `outputs/pi3x-pipeline/object_multiview_raw`. Wire the module into the unified CLI as a new subcommand and document the output contract in the local README. Keep the change strictly inside the data generation boundary and do not modify `/mnt/2/projects/Pi3`.

**Tech Stack:** Python 3, `numpy`, `trimesh`, `pyrender`, `opencv-python`, `Pillow`, local `pi3x-preproc` CLI

---

### Task 1: Create contract tests for raw object-multiview helpers

**Files:**
- Create: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`
- Reference: `pi3x-preproc/textured_mesh_io.py`

**Step 1: Write the failing test**

```python
import importlib.util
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


def test_camera_params_payload_omits_normalization_fields():
    module = _load_module()
    specs = module.generate_canonical_view_specs(radius=1.0, target=np.zeros(3, dtype=np.float32))
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], len(specs), axis=0)

    payload = module.build_camera_params_payload(specs=specs, intrinsics=intrinsics)

    assert "normalization_center" not in payload
    assert "normalization_scale" not in payload
    assert payload["K"].shape == (8, 3, 3)
    assert payload["T_oc"].shape == (8, 4, 4)
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL with `FileNotFoundError` or missing module/functions because `render_objaverse_object_multiview.py` does not exist yet.

**Step 3: Write minimal implementation**

Create the new module with these minimal test-targeted functions:

```python
SUPPORTED_ASSET_SUFFIXES = (".glb", ".gltf", ".obj")


def iter_objaverse_asset_paths(objaverse_root: Path) -> list[Path]:
    return sorted(
        path for path in Path(objaverse_root).iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_ASSET_SUFFIXES
    )


def compute_raw_object_stats(vertices: np.ndarray, radius_scale: float, min_camera_radius: float) -> dict[str, np.ndarray | float]:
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
```

Also add `generate_canonical_view_specs` and `build_camera_params_payload` in the same module with no normalization keys.

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "test: define raw object multiview helper contract"
```

### Task 2: Implement raw Objaverse mesh loading and adaptive view generation

**Files:**
- Modify: `pi3x-preproc/render_objaverse_object_multiview.py`
- Reference: `pi3x-preproc/textured_mesh_io.py:126-170`
- Reference: `/mnt/2/projects/Pi3/dex-ycb-toolkit/dex_ycb_toolkit/object_canonical_views.py:35-145`
- Test: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Extend the test file with:

```python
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
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL because target-aware view generation or asset-key resolution is missing.

**Step 3: Write minimal implementation**

Implement:

- `resolve_asset_key_from_path(path)` returning `path.stem`
- `CanonicalViewSpec` dataclass
- `generate_canonical_view_specs(radius, target)` using the 8 cube-corner signs and `target`
- `load_raw_objaverse_mesh(asset_path)` that:
  - uses `trimesh.load(..., force="scene", process=False)`
  - concatenates scene geometry if needed
  - raises on empty geometry

Do not:

- remap vertices to any pose basis
- mirror handedness
- align to any target template mesh

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "feat: add raw objaverse mesh and view generation helpers"
```

### Task 3: Implement RGB/depth/mask rendering and bundle serialization

**Files:**
- Modify: `pi3x-preproc/render_objaverse_object_multiview.py`
- Test: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Extend the test file with:

```python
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
        "camera_radius": 2.4,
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
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL because bundle writing is not implemented.

**Step 3: Write minimal implementation**

Implement in `render_objaverse_object_multiview.py`:

- `_encode_depth_to_uint16(depth_meters)`
- `_write_rgb_image(path, rgb)`
- `_write_depth_image(path, depth_uint16)`
- `_write_mask_image(path, mask_uint8)`
- `build_camera_params_payload(...)`
- `save_render_bundle(...)`
- `render_object_multiview(...)`

`render_object_multiview(...)` should:

- compute object stats from raw vertices
- generate target-centered view specs
- render 8 RGB/depth frames with `pyrender.OffscreenRenderer`
- derive masks from `depth > 0`

`save_render_bundle(...)` should:

- write 8 RGB images
- write 8 depth images
- write 8 masks
- write `camera_params.npz` without normalization fields
- write `meta.json`

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "feat: render and save raw object multiview bundles"
```

### Task 4: Implement dataset-wide batch runner and manifest generation

**Files:**
- Modify: `pi3x-preproc/render_objaverse_object_multiview.py`
- Test: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Extend the test file with:

```python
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
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL because batch runner and manifest writing are missing.

**Step 3: Write minimal implementation**

Implement:

- `write_manifest(output_root, entries)`
- `render_dataset_object_multiviews(...)`

Behavior:

- enumerate `objaverse_assets` root directly
- optional `--object-key` filters to one path
- optional `--max-objects` truncates the sorted list
- continue on per-object failure
- return summary dict and write root-level `manifest.json`

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "feat: batch render objaverse multiview assets with manifest"
```

### Task 5: Add unified CLI entry point

**Files:**
- Modify: `pi3x-preproc/cli.py`
- Test: `pi3x-preproc/tests/test_cli_render_object_multiview.py`

**Step 1: Write the failing test**

Create:

```python
import argparse
import importlib.util
from pathlib import Path


def _load_cli_module():
    module_path = Path(__file__).resolve().parents[1] / "cli.py"
    spec = importlib.util.spec_from_file_location("pi3x_cli", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_args_supports_render_object_multiview(tmp_path):
    module = _load_cli_module()

    args = module.parse_args(
        [
            "render-object-multiview",
            "--objaverse-root", str(tmp_path / "objaverse_assets"),
            "--output-root", str(tmp_path / "out"),
            "--max-objects", "3",
        ]
    )

    assert args.command == "render-object-multiview"
    assert args.max_objects == 3
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_cli_render_object_multiview.py -v`
Expected: FAIL because the CLI subcommand does not exist.

**Step 3: Write minimal implementation**

In `pi3x-preproc/cli.py`:

- import the new renderer module lazily inside handler
- add `_cmd_render_object_multiview(args)`
- add `render-object-multiview` subparser with:
  - `--objaverse-root`
  - `--output-root`
  - `--object-key`
  - `--max-objects`
  - `--image-size`
  - `--fov-y-degrees`
  - `--radius-scale`
  - `--min-camera-radius`
  - `--pyopengl-platform`
  - `--overwrite`
  - `--skip-existing`

Handler should call `render_dataset_object_multiviews(...)`.

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_cli_render_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_cli_render_object_multiview.py pi3x-preproc/cli.py
git commit -m "feat: expose objaverse multiview renderer in unified cli"
```

### Task 6: Document the new stage and raw-format caveat

**Files:**
- Modify: `pi3x-preproc/README.md`

**Step 1: Write the failing test**

No automated test. Add a manual docs acceptance checklist:

- README includes a new `object_multiview` section
- README explicitly says normalization fields are omitted
- README shows one single-object command
- README shows one batch command

**Step 2: Run check to verify current docs are incomplete**

Run: `rg -n "render-object-multiview|object_multiview_raw|normalization_scale" pi3x-preproc/README.md`
Expected: no matches for the new command/section.

**Step 3: Write minimal implementation**

Update `pi3x-preproc/README.md` with:

- output directory layout for `object_multiview_raw`
- explicit note that the generated bundle is DexYCB-like but intentionally omits normalization keys
- single-object and batch CLI examples
- note that `/mnt/2/projects/Pi3` compatibility is out of scope for this stage

**Step 4: Run check to verify docs updated**

Run: `rg -n "render-object-multiview|object_multiview_raw|omits normalization" pi3x-preproc/README.md`
Expected: matches for the new section and examples.

**Step 5: Commit**

```bash
git add pi3x-preproc/README.md
git commit -m "docs: describe raw objaverse object multiview stage"
```

### Task 7: Run end-to-end verification on a small sample

**Files:**
- No code changes required

**Step 1: Write the failing test**

No unit test. Define an executable smoke command:

```bash
python pi3x-preproc/cli.py render-object-multiview \
  --objaverse-root /mnt/2/data/dataset/ForeHOI/objaverse_assets \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw \
  --max-objects 2 \
  --image-size 224 \
  --fov-y-degrees 45 \
  --radius-scale 2.4 \
  --skip-existing
```

**Step 2: Run smoke command**

Run the command above.
Expected: two object directories plus one root `manifest.json`.

**Step 3: Verify artifact contract**

Run:

```bash
find /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw -maxdepth 2 -type f | sort | sed -n '1,80p'
```

Expected:

- `manifest.json`
- per-object `camera_params.npz`
- `meta.json`
- 8 `color_*.jpg`
- 8 `aligned_depth_to_color_*.png`
- 8 `mask_*.png`

**Step 4: Verify no normalization fields exist**

Run:

```bash
python - <<'PY'
import numpy as np
from pathlib import Path
root = Path("/mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw")
bundle = next(path for path in root.iterdir() if path.is_dir())
data = np.load(bundle / "camera_params.npz")
print(sorted(data.files))
assert "normalization_center" not in data.files
assert "normalization_scale" not in data.files
PY
```

Expected: printed keys exclude both normalization fields; process exits successfully.

**Step 5: Commit**

```bash
git add .
git commit -m "chore: verify raw objaverse multiview generation smoke test"
```
