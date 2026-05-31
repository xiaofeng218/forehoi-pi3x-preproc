# ForeHOI Front3D Debug-Preproc Design

**Goal:** Build a closed-loop validation pipeline that places reconstructed ForeHOI hand-object motion inside a 3D-FRONT indoor scene and renders inspectable multimodal outputs.

**Status:** Approved for first-pass implementation.

## Scope

This design covers a first working validation pipeline only. The objective is to prove that the following chain is stable:

`ForeHOI motion reconstruction -> textured cache export -> indoor scene placement -> single-camera rendering -> artifact inspection`

This phase does **not** aim to match the final `Pi3` training dataset contract. Training compatibility is deferred until the geometric and rendering loop is verified.

## Non-Goals

- No direct `Pi3` dataset schema export in the first pass
- No physics-based interaction with tables or furniture
- No contact refinement between hand/object and scene surfaces
- No multi-camera or dynamic camera sampling
- No object replacement with external textured assets beyond the existing ForeHOI object mesh

## Assumptions

- ForeHOI hand reconstruction is already expressed in metric scale in meters after the explicit MANO `0.001` scaling.
- ForeHOI object reconstruction and 3D-FRONT scene geometry can be treated as meter-scale geometry for the first pass.
- A single rigid translation is sufficient for placing the entire animated hand-object clip into the room.
- Small visible hovering above the table is acceptable and preferred over penetration artifacts.

## First-Pass System

### Motion Source

The pipeline will read a single ForeHOI shard in a regular Python environment and export a textured clip cache containing:

- hand mesh vertices for each frame, already expanded to a UV-compatible topology
- hand triangle indices and UV coordinates shared across frames
- one hand texture image
- object pose for each frame
- per-part object mesh vertices/faces/UVs for the Objaverse asset
- one texture image per object part
- clip-level metadata such as handedness, frame count, and motion bbox

The hand remains a per-frame deforming mesh. The object remains a set of static textured meshes driven by one shared per-frame rigid transform sequence.

### Scene Source

The background scene comes from a single 3D-FRONT room loaded through BlenderProc.

Furniture and room geometry remain static. The pipeline will automatically search the loaded scene for candidate support objects whose names contain `table` or `desk`.

### Placement Strategy

The first-pass placement rule is:

- find a table or desk
- extract its upper support surface
- compute the support surface center and surface height
- compute the global motion bbox of the full ForeHOI clip
- translate the entire hand-object animation so that the animation bbox sits above the support surface with a configurable vertical clearance

This placement applies translation only:

- no rotation
- no scaling
- no physical dropping

The final translation is defined so that:

`placed_animation_min_z = table_surface_z + clearance_z`

where `clearance_z` is a configurable safety margin. Initial recommended range:

- `0.08m` to `0.15m`

This explicitly allows hovering to reduce penetration risk.

### Camera Strategy

The first-pass camera is a single fixed camera for the whole clip.

The camera is initially defined in the ForeHOI motion world. During scene placement, the same global translation applied to the animation is also applied to the camera pose so that the relative view remains unchanged.

This preserves the original intended viewpoint while still embedding the motion inside the indoor scene.

### Rendering Products

The first-pass renderer should output per-frame artifacts that are easy to inspect:

- RGB
- depth
- hand mask
- object mask
- combined segmentation map

Metadata should also be exported:

- camera intrinsics
- camera pose
- chosen table object name
- support surface center
- support surface height
- clip bbox before placement
- applied translation
- configured clearance

## Proposed Directory

All closed-loop validation code for this effort will live under a new directory:

- `debug-preproc/`

Recommended first-pass contents:

- `debug-preproc/README.md`
- `debug-preproc/render_forehoi_in_front3d.py`
- `debug-preproc/forehoi_scene_bridge.py`
- `debug-preproc/inspect_render_outputs.py`
- `debug-preproc/configs/minimal_example.json`

## Module Responsibilities

### `debug-preproc/forehoi_scene_bridge.py`

Responsible for:

- loading a ForeHOI shard
- reconstructing the hand mesh sequence
- reconstructing the object mesh and pose sequence
- loading a pre-exported textured cache without importing `torch`
- computing clip-level bbox statistics
- exposing helper functions for placement and frame iteration

This module should remain Blender-independent where practical so that geometry checks can run outside the renderer.

### `debug-preproc/render_forehoi_in_front3d.py`

Responsible for:

- loading a 3D-FRONT scene through BlenderProc
- loading textured hand/object cache data
- locating candidate tables/desks
- choosing a support surface
- computing the clip placement translation
- instantiating textured hand/object animation in Blender
- creating segmentation categories for hand and object
- configuring a single fixed camera
- rendering and saving outputs

This is the main closed-loop entrypoint.

### `debug-preproc/inspect_render_outputs.py`

Responsible for:

- loading rendered outputs from disk
- generating quick inspection grids
- highlighting missing masks, empty frames, or depth anomalies

This script is a debugging aid, not a dataset export path.

## Output Layout

Recommended first-pass output layout:

- `output/<run_id>/rgb/frame_000000.png`
- `output/<run_id>/depth/frame_000000.npy`
- `output/<run_id>/mask_hand/frame_000000.png`
- `output/<run_id>/mask_object/frame_000000.png`
- `output/<run_id>/seg/frame_000000.png`
- `output/<run_id>/meta/camera_intrinsics.npy`
- `output/<run_id>/meta/camera_pose.npy`
- `output/<run_id>/meta/placement.json`

If BlenderProc naturally emits HDF5 in the first pass, a conversion or unpacking step is acceptable, but the final inspection-friendly layout should still be produced.

## Coordinate Conventions

The first implementation must make coordinate handling explicit and inspectable.

Important points:

- ForeHOI reconstruction already maps hand/object geometry into a shared world basis.
- Scene placement is a simple translation from ForeHOI world into scene world.
- Camera pose must receive the exact same translation offset as the animation root placement.

No hidden scale or rotation should be introduced in the first pass.

## Minimal Validation Criteria

The first-pass implementation is considered successful if:

- the hand and object appear inside the 3D-FRONT room
- the animation stays visibly above a table/desk surface
- no obvious systematic scaling issue is present
- the fixed camera sees the animated hand-object clip for most frames
- RGB, depth, hand mask, and object mask are all saved
- metadata records the placement transform used for the run

## Known Risks

- the chosen fixed camera may not see the placed motion well after scene translation
- some tables/desks in 3D-FRONT may have unreliable names or unsuitable surfaces
- object mesh origin assumptions may cause slight mismatch between visual center and intended placement
- hand motion extrema across the clip may still dip into furniture if clearance is too small

## Follow-Up After Closed Loop

Once the first pass is stable, the next phase should address:

- multi-camera rendering
- tighter scene-aware framing
- better placement heuristics
- optional contact-aware placement
- export toward `Pi3`-compatible training structures
