# Pi3X Objaverse Object Multiview Blender Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the current `pyrender`-based Objaverse object multiview renderer with a Blender/BlenderProc backend while preserving the raw-size output contract and omitting normalization fields.

**Architecture:** Keep `pi3x-preproc/render_objaverse_object_multiview.py` as the high-level coordinator for asset enumeration, output directories, and manifest writing. Add a dedicated BlenderProc single-object renderer script that imports one Objaverse asset, renders 8 canonical views with simple stable lighting, exports RGB/depth/mask frames plus camera metadata, and returns results to the coordinator.

**Tech Stack:** Python 3, BlenderProc CLI, Blender 4.2.1 custom path, `numpy`, `opencv-python`, `Pillow`, existing `pi3x-preproc` CLI

---

### Task 1: Lock the BlenderProc integration contract with tests

**Files:**
- Modify: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`
- Modify: `pi3x-preproc/tests/test_cli_render_object_multiview.py`

**Step 1: Write the failing test**

Add tests that assert:

- the high-level renderer constructs a BlenderProc subprocess command instead of calling `pyrender`
- the CLI still exposes `render-object-multiview`
- the default Blender path argument is required or explicitly passed through

Example test:

```python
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
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL because BlenderProc command builder does not exist.

**Step 3: Write minimal implementation**

In `render_objaverse_object_multiview.py`, add:

- `build_blenderproc_render_command(...)`
- placeholders for subprocess-based rendering

Do not remove existing manifest helpers yet.

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "test: define blenderproc object multiview command contract"
```

### Task 2: Create the BlenderProc single-object renderer script

**Files:**
- Create: `pi3x-preproc/blenderproc_render_objaverse_object_multiview.py`
- Test: `pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Create tests for pure helper functions in the BlenderProc script:

- canonical camera spec generation
- raw bbox stats
- camera parameter payload generation without normalization fields

Example:

```python
def test_build_camera_params_payload_omits_normalization_fields():
    module = _load_module()
    payload = module.build_camera_params_payload(...)
    assert "normalization_center" not in payload
    assert "normalization_scale" not in payload
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py -v`
Expected: FAIL because the script does not exist.

**Step 3: Write minimal implementation**

Implement the script with:

- argument parsing
- `generate_canonical_view_specs`
- `compute_raw_object_stats`
- `build_camera_intrinsics`
- `build_camera_params_payload`

Keep actual BlenderProc render calls minimal at first.

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py pi3x-preproc/blenderproc_render_objaverse_object_multiview.py
git commit -m "feat: scaffold blenderproc object multiview renderer"
```

### Task 3: Implement BlenderProc object import, camera setup, and render outputs

**Files:**
- Modify: `pi3x-preproc/blenderproc_render_objaverse_object_multiview.py`
- Test: `pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Add tests around:

- `save_render_bundle(...)`
- depth conversion to `uint16`
- mask writing

Use synthetic arrays to avoid invoking BlenderProc in unit tests.

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py -v`
Expected: FAIL because file writing helpers are incomplete.

**Step 3: Write minimal implementation**

Implement in the BlenderProc script:

- import Objaverse asset
- compute bbox center in Blender scene
- configure 8 cameras
- configure simple three-light rig
- render RGB, depth, mask
- write:
  - `color_*.jpg`
  - `aligned_depth_to_color_*.png`
  - `mask_*.png`
  - `camera_params.npz`
  - `meta.json`

Keep normalization fields absent.

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_blenderproc_render_objaverse_object_multiview.py pi3x-preproc/blenderproc_render_objaverse_object_multiview.py
git commit -m "feat: implement blenderproc object multiview rendering"
```

### Task 4: Replace the high-level renderer backend from pyrender to BlenderProc

**Files:**
- Modify: `pi3x-preproc/render_objaverse_object_multiview.py`
- Test: `pi3x-preproc/tests/test_render_objaverse_object_multiview.py`

**Step 1: Write the failing test**

Add tests asserting:

- `render_object_multiview(...)` invokes subprocess command construction
- `render_dataset_object_multiviews(...)` still respects `--object-key`, `--max-objects`, `--skip-existing`
- success and error entries still serialize into manifest

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: FAIL because current implementation still renders in-process with `pyrender`.

**Step 3: Write minimal implementation**

Refactor `render_objaverse_object_multiview.py` to:

- stop using `pyrender` for final rendering
- call BlenderProc via subprocess
- keep:
  - asset enumeration
  - output dir policy
  - overwrite / skip-existing handling
  - manifest writing

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_render_objaverse_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_render_objaverse_object_multiview.py pi3x-preproc/render_objaverse_object_multiview.py
git commit -m "refactor: switch object multiview backend to blenderproc"
```

### Task 5: Extend the unified CLI with Blender/BlenderProc path requirements

**Files:**
- Modify: `pi3x-preproc/cli.py`
- Test: `pi3x-preproc/tests/test_cli_render_object_multiview.py`

**Step 1: Write the failing test**

Add a test that `render-object-multiview` now accepts:

- `--blender-path`

and optionally:

- `--blenderproc-cli`

Example:

```python
def test_parse_args_supports_blender_path(tmp_path):
    module = _load_cli_module()
    args = module.parse_args(
        [
            "render-object-multiview",
            "--objaverse-root", str(tmp_path / "objaverse_assets"),
            "--output-root", str(tmp_path / "out"),
            "--blender-path", str(tmp_path / "blender"),
        ]
    )
    assert str(args.blender_path).endswith("blender")
```

**Step 2: Run test to verify it fails**

Run: `pytest pi3x-preproc/tests/test_cli_render_object_multiview.py -v`
Expected: FAIL because Blender-specific args are not present.

**Step 3: Write minimal implementation**

Update CLI parsing and command construction:

- add `--blender-path` as required for `render-object-multiview`
- optionally add `--blenderproc-cli` with sensible default `ROOT_DIR / "BlenderProc" / "cli.py"`
- pass both through to `render_objaverse_object_multiview.py`

**Step 4: Run test to verify it passes**

Run: `pytest pi3x-preproc/tests/test_cli_render_object_multiview.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add pi3x-preproc/tests/test_cli_render_object_multiview.py pi3x-preproc/cli.py
git commit -m "feat: add blenderproc options to object multiview cli"
```

### Task 6: Update README for the BlenderProc backend

**Files:**
- Modify: `pi3x-preproc/README.md`

**Step 1: Write the failing test**

No automated test. Define manual acceptance checks:

- README says object multiview now uses Blender/BlenderProc
- examples include `--blender-path`
- README still says normalization fields are omitted

**Step 2: Run check to verify current docs are outdated**

Run: `rg -n "render-object-multiview|blender-path|BlenderProc|normalization_scale" pi3x-preproc/README.md`
Expected: missing or incomplete BlenderProc object multiview guidance.

**Step 3: Write minimal implementation**

Update README:

- explain object multiview now uses Blender/BlenderProc backend
- include single-object example with `--blender-path`
- include batch example with `--blender-path`
- restate omission of normalization fields

**Step 4: Run check to verify docs updated**

Run: `rg -n "render-object-multiview|blender-path|BlenderProc|normalization_scale" pi3x-preproc/README.md`
Expected: matches confirm updated docs.

**Step 5: Commit**

```bash
git add pi3x-preproc/README.md
git commit -m "docs: describe blenderproc object multiview backend"
```

### Task 7: Run BlenderProc smoke verification

**Files:**
- No new code required

**Step 1: Define the smoke command**

```bash
python pi3x-preproc/cli.py render-object-multiview \
  --objaverse-root /mnt/2/data/dataset/ForeHOI/objaverse_assets \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw \
  --blender-path /mnt/2/data/dataset/ForeHOI/blender-bin/blender-4.2.1-linux-x64 \
  --object-key 04d51f5c2fb643aab3b93b451d1b77c9 \
  --overwrite
```

**Step 2: Run smoke command**

Expected: one object bundle plus successful `manifest.json`.

**Step 3: Verify bundle contract**

Run:

```bash
find /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw/04d51f5c2fb643aab3b93b451d1b77c9 -maxdepth 1 -type f | sort
```

Expected:

- 8 RGB files
- 8 depth files
- 8 mask files
- `camera_params.npz`
- `meta.json`

**Step 4: Verify no normalization fields**

Run:

```bash
python - <<'PY'
import numpy as np
from pathlib import Path
bundle = Path("/mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_raw/04d51f5c2fb643aab3b93b451d1b77c9")
data = np.load(bundle / "camera_params.npz")
print(sorted(data.files))
assert "normalization_center" not in data.files
assert "normalization_scale" not in data.files
PY
```

Expected: success with no normalization fields.

**Step 5: Commit**

```bash
git add .
git commit -m "chore: verify blenderproc object multiview smoke test"
```
