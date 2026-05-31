# ForeHOI Front3D Debug-Preproc Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a first-pass closed-loop renderer that exports one textured ForeHOI hand-object motion cache, places it into one 3D-FRONT indoor scene, and saves RGB, depth, hand mask, object mask, segmentation, and placement metadata for inspection.

**Architecture:** Keep the geometry extraction and placement logic separate from the BlenderProc render entrypoint. Export a textured clip cache in the normal Python environment, load that cache through a Blender-independent bridge module, then use a BlenderProc driver script to load the indoor scene, place the clip above a detected table/desk surface with vertical clearance only, render the sequence with one fixed camera, and save inspection-friendly outputs.

**Tech Stack:** Python, NumPy, BlenderProc, Blender, existing ForeHOI preprocess modules, JSON, PNG, NPY

---

### Task 1: Create the debug-preproc skeleton and config contract

**Files:**
- Create: `debug-preproc/README.md`
- Create: `debug-preproc/configs/minimal_example.json`

**Step 1: Write the files with the minimal contract**

Document:

- required inputs
- expected outputs
- one sample command
- config keys for `shard_dir`, `front_json`, `future_folder`, `front_texture_folder`, `output_dir`, `camera`, `clearance_z`, `max_frames`

**Step 2: Verify paths are explicit**

Run: `sed -n '1,220p' debug-preproc/README.md debug-preproc/configs/minimal_example.json`

Expected: both files exist and describe the same key names.

**Step 3: Commit**

```bash
git add debug-preproc/README.md debug-preproc/configs/minimal_example.json
git commit -m "docs: add debug-preproc scaffold"
```

### Task 2: Build the ForeHOI geometry bridge

**Files:**
- Create: `debug-preproc/forehoi_scene_bridge.py`
- Reference: `preprocess/reconstruct_forehoi_hand.py`
- Reference: `preprocess/reconstruct_forehoi_object.py`

**Step 1: Write the failing test or debug harness**

If no test harness exists yet, create a small CLI in the module that prints:

- frame count
- handedness
- hand bbox extent
- object bbox extent
- clip bbox extent

**Step 2: Run the bridge CLI to verify current failure**

Run: `python debug-preproc/forehoi_scene_bridge.py --help`

Expected: command is available and shows required arguments.

**Step 3: Write minimal implementation**

Implement:

- shard loading
- frame count resolution
- per-frame hand mesh reconstruction
- per-frame object pose reconstruction
- clip bbox accumulation
- helper to compute translation that lifts clip min-z to `surface_z + clearance_z`

**Step 4: Run the CLI on one known shard**

Run: `python debug-preproc/forehoi_scene_bridge.py --shard-dir <known_shard> --max-frames 5`

Expected: bbox statistics print successfully with no Blender dependency.

**Step 5: Commit**

```bash
git add debug-preproc/forehoi_scene_bridge.py
git commit -m "feat: add ForeHOI scene bridge helpers"
```

### Task 3: Add table-surface selection and placement metadata in BlenderProc

**Files:**
- Create: `debug-preproc/render_forehoi_in_front3d.py`
- Reference: `BlenderProc/examples/datasets/front_3d_object_sampling/main.py`

**Step 1: Write a minimal failing entrypoint**

Add argument parsing for:

- `--config`
- `--shard-dir`
- `--front-json`
- `--future-folder`
- `--front-texture-folder`
- `--output-dir`
- `--max-frames`

**Step 2: Run help to verify interface**

Run: `python debug-preproc/render_forehoi_in_front3d.py --help`

Expected: parser lists all required inputs.

**Step 3: Implement scene loading and support-surface selection**

Implement:

- `bproc.init()`
- load `3D_front_mapping.csv`
- `bproc.loader.load_front3d(...)`
- search objects whose names contain `table` or `desk`
- call `bproc.object.slice_faces_with_normals(...)`
- choose the first valid surface for the first pass
- compute surface center and `surface_z`

**Step 4: Implement placement metadata output**

Record:

- selected object name
- selected surface bbox
- computed placement translation
- configured clearance

**Step 5: Smoke-run the loader stage**

Run: `blenderproc run debug-preproc/render_forehoi_in_front3d.py --help`

Expected: BlenderProc starts and the script parses correctly.

**Step 6: Commit**

```bash
git add debug-preproc/render_forehoi_in_front3d.py
git commit -m "feat: add Front3D placement entrypoint"
```

### Task 4: Add animated hand and object import into the scene

**Files:**
- Modify: `debug-preproc/render_forehoi_in_front3d.py`
- Modify: `debug-preproc/forehoi_scene_bridge.py`

**Step 1: Write a minimal per-frame animation path**

Support:

- hand as per-frame mesh updates
- object as static mesh plus per-frame transform updates

If direct per-frame vertex updates inside BlenderProc are awkward, start with:

- exporting temporary per-frame hand OBJ meshes
- loading/updating them in Blender for the first pass

Only simplify if this path is too slow or unstable.

**Step 2: Run a 2-3 frame smoke render**

Run: `blenderproc run debug-preproc/render_forehoi_in_front3d.py ... --max-frames 3`

Expected: render completes and the hand/object are visible in the room.

**Step 3: Validate no obvious scale issue**

Inspect:

- hand size relative to object
- object size relative to table
- bbox-derived placement height

**Step 4: Commit**

```bash
git add debug-preproc/render_forehoi_in_front3d.py debug-preproc/forehoi_scene_bridge.py
git commit -m "feat: place animated hand-object clip into scene"
```

### Task 5: Add the fixed camera strategy

**Files:**
- Modify: `debug-preproc/render_forehoi_in_front3d.py`

**Step 1: Implement a fixed camera config schema**

Support config keys for:

- camera location in ForeHOI world
- camera rotation or look-at target in ForeHOI world
- image width
- image height
- focal or FOV parameters

**Step 2: Apply the placement translation to camera pose**

The same translation applied to the clip must also be applied to the camera pose.

**Step 3: Add one camera pose for the whole sequence**

Use BlenderProc camera utilities and keep the pose fixed across frames.

**Step 4: Run a short render**

Run: `blenderproc run debug-preproc/render_forehoi_in_front3d.py ... --max-frames 5`

Expected: all frames render from the same viewpoint and the clip stays in frame.

**Step 5: Commit**

```bash
git add debug-preproc/render_forehoi_in_front3d.py debug-preproc/configs/minimal_example.json
git commit -m "feat: add fixed camera render path"
```

### Task 6: Add RGB, depth, segmentation, hand mask, and object mask outputs

**Files:**
- Modify: `debug-preproc/render_forehoi_in_front3d.py`

**Step 1: Assign explicit semantic or instance ids**

Hand and object must be distinguishable in segmentation output.

Suggested classes:

- background / room unchanged
- hand class id
- object class id

**Step 2: Enable renderer outputs**

Implement:

- RGB render
- depth render
- segmentation render

Then derive:

- `mask_hand`
- `mask_object`

**Step 3: Save outputs in inspection-friendly layout**

Write:

- `rgb/*.png`
- `depth/*.npy`
- `mask_hand/*.png`
- `mask_object/*.png`
- `seg/*.png`
- `meta/camera_intrinsics.npy`
- `meta/camera_pose.npy`
- `meta/placement.json`

**Step 4: Run a 5-frame render and inspect the saved files**

Run: `find <output_dir> -maxdepth 2 -type f | sort`

Expected: all expected folders contain per-frame outputs and metadata.

**Step 5: Commit**

```bash
git add debug-preproc/render_forehoi_in_front3d.py
git commit -m "feat: export debug multimodal render outputs"
```

### Task 7: Add quick inspection tooling

**Files:**
- Create: `debug-preproc/inspect_render_outputs.py`

**Step 1: Implement a simple inspection CLI**

Support:

- loading a rendered output directory
- sampling a few frame indices
- creating side-by-side panels of rgb, depth, hand mask, object mask, seg

**Step 2: Run the inspection script**

Run: `python debug-preproc/inspect_render_outputs.py --input-dir <output_dir>`

Expected: a summary image or printed diagnostics are created successfully.

**Step 3: Commit**

```bash
git add debug-preproc/inspect_render_outputs.py
git commit -m "feat: add render output inspector"
```

### Task 8: Final closed-loop verification

**Files:**
- Modify: `debug-preproc/README.md`
- Modify: `debug-preproc/configs/minimal_example.json`
- Verify: `debug-preproc/render_forehoi_in_front3d.py`
- Verify: `debug-preproc/inspect_render_outputs.py`

**Step 1: Run the full minimal pipeline**

Run:

```bash
blenderproc run debug-preproc/render_forehoi_in_front3d.py --config debug-preproc/configs/minimal_example.json
```

Expected:

- render completes successfully
- a table or desk is selected automatically
- hand and object appear above the support surface
- output folders contain all artifacts

**Step 2: Run inspection**

Run:

```bash
python debug-preproc/inspect_render_outputs.py --input-dir <render_output_dir>
```

Expected:

- masks are non-empty in at least part of the clip
- depth is finite where foreground exists
- no obvious scene penetration dominates the clip

**Step 3: Update README with exact known-good command**

Document:

- exact command
- known-good shard
- known-good front scene
- expected output folders

**Step 4: Commit**

```bash
git add debug-preproc/README.md debug-preproc/configs/minimal_example.json debug-preproc/render_forehoi_in_front3d.py debug-preproc/inspect_render_outputs.py debug-preproc/forehoi_scene_bridge.py
git commit -m "docs: record closed-loop debug-preproc workflow"
```
