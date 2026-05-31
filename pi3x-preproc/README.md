# pi3x-preproc

Convert ForeHOI + Objaverse + Front3D data into a raw Pi3X-style dataset layout.

This subproject is self-contained: it vendors the minimal hand/object/cache helpers it needs and does not import Python modules from `preprocess/` or `debug-preproc/`.

## Output schema

For each sequence `<shard_name>` the exporter writes:

- `rgb/frame_XXXXXX.png`
- `depth/frame_XXXXXX.npy`
- `mask/frame_XXXXXX.png` — merged: object=255, hand=127, bg=0
- `meta/meta.npz` — all numpy arrays in one file
- `meta/sequence_meta.json`

`sequence_meta.json` stores shared identifiers (`objaverse_asset_key`, `mano_side`, `object_scale_info`, etc.) and the source shard/render paths.

## Pi3X raw dataset format

The exported dataset is a sequence-centric raw dataset. Each sequence directory is named after the source ForeHOI shard:

```text
<output_root>/
  manifest.json
  <shard_name>/
    rgb/
      frame_000000.png
      ...
    depth/
      frame_000000.npy
      ...
    mask/
      frame_000000.png          ← merged: object=255, hand=127, bg=0
      ...
    meta/
      meta.npz                  ← all numpy arrays in one file
      sequence_meta.json
```

`manifest.json` stores a list of exported sequences and their shared metadata.

## Data definitions

All per-frame hand/object absolute pose supervision is defined in the **final render camera coordinate system**.

### Per-frame scene modalities

- `rgb/frame_XXXXXX.png`
  Scene RGB image rendered in Front3D.
- `depth/frame_XXXXXX.npy`
  Metric depth map in meters, aligned with the RGB image.
- `mask/frame_XXXXXX.png`
  Merged segmentation mask: object=255, hand=127, background=0.

### Shared camera metadata (in `meta/meta.npz`)

All per-frame and per-sequence numpy arrays are stored in a single `meta/meta.npz` file.

| Key | Shape | Description |
|-----|-------|-------------|
| `camera_intrinsics` | `(3, 3)` | Camera intrinsic matrix `K` |
| `camera_pose` | `(4, 4)` | Camera-to-world transform |
| `sampled_frame_indices` | `(N,)` | Indices of the original ForeHOI frames |
| `hand_pose_mano` | `(F, 48)` | MANO pose coefficients per frame |
| `hand_transl_cam` | `(F, 3)` | Hand global translation in camera coords |
| `hand_joints_3d_cam` | `(F, J, 3)` | 3D hand joints in camera coords |
| `hand_mano_betas` | `(10,)` | Shared MANO shape coefficients |
| `object_pose_obj2cam` | `(F, 4, 4)` | Object-to-camera rigid transform per frame |
| `hand_valid` | `(F,)` | Frame-level hand validity flag (bool) |
| `object_valid` | `(F,)` | Frame-level object validity flag (bool) |

### Sequence-level metadata

`meta/sequence_meta.json` currently stores:

- `sequence_name`
  Source shard directory name.
- `source_shard_dir`
  Absolute path to the original ForeHOI shard.
- `cache_dir`
  Absolute path to the intermediate cache directory used for this sequence.
- `render_dir`
  Absolute path to the intermediate render directory used for this sequence.
- `frame_count`
  Number of exported frames.
- `mano_side`
  `"right"` or `"left"`.
- `objaverse_asset_key`
  Objaverse asset identifier for the grasped object.
- `object_parts_root` / `object_parts_key`
  Path to the shared object-parts cache for this object.
- `object_scale_info`
  GLB → target mesh alignment parameters (`source_extent`, `target_extent`, `alignment_scale`).
- `image_width` / `image_height`
  Rendered image dimensions in pixels.

## Mapping to future Pi3 dataset code

The exported raw fields are intended to support a future `Pi3` dataset adapter with the following direct mapping:

- `meta/meta.npz` → single-file load for all numpy arrays
- `rgb/*.png` -> `view["img"]`
- `depth/*.npy` -> `view["depthmap"]`
- `camera_intrinsics` (from `meta.npz`) -> `view["camera_intrinsics"]`
- `camera_pose` (from `meta.npz`) -> `view["camera_pose"]`
- `mask/*.png` -> `view["mask"]` (object=255, hand=127, bg=0)
- `hand_pose_mano` (from `meta.npz`) -> `view["hand"]["pose_mano"]`
- `hand_transl_cam` (from `meta.npz`) -> `view["hand"]["hand_transl"]`
- `hand_joints_3d_cam` (from `meta.npz`) -> `view["hand"]["joints_3d_cam"]`
- `hand_mano_betas` (from `meta.npz`) -> `view["hand"]["mano_betas"]`
- `hand_valid` (from `meta.npz`) -> `view["hand"]["valid"]`
- `object_pose_obj2cam` (from `meta.npz`) -> `view["object"]["pose_obj2cam"]`
- `object_valid` (from `meta.npz`) -> `view["object"]["valid"]`
- `mano_side` -> `view["hand"]["mano_side"]`
- `objaverse_asset_key` -> future object loader key used to recover static object geometry
- `object_scale_info` -> stored in `sequence_meta.json`, used to recover original GLB metrics

## Batch naming convention

Batch mode assumes:

- raw shards live in `<graspxl_root>/<shard_name>`
- debug-preproc caches live in `<cache_root>/<shard_name>`
- debug-preproc render outputs live in `<render_root>/<shard_name>`

Only triplets that exist in all three roots are exported.

## Unified CLI

The project now exposes one entry point:

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py <command> ...
```

Commands:

- `build-cache`: build textured motion caches from `graspxl_renders`
- `render-front3d`: render cached sequences into Front3D scenes
- `export-pi3x`: convert rendered sequences into the raw Pi3X dataset layout
- `run-all`: run the three stages in order
- `visualize-rrd`: read one exported Pi3X raw sequence and write an `.rrd` validation file
- `render-object-multiview`: render 10-view unit-bbox Objaverse object bundles (pyrender)

## PNG sequence to MP4

For quick visualization, the project also includes a standalone PNG-to-video helper:

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/pngs_to_mp4.py \
  --input-dir /path/to/png_frames \
  --output /path/to/video.mp4 \
  --fps 24
```

The script reads all `*.png` files in the input directory, sorts them by filename, verifies that every frame has the same image size, and writes an `mp4` file. It requires `Pillow` for image loading and `opencv-python` (`cv2`) for video encoding.

For `render-front3d` and `run-all`, `--front-json` can point either to:

- a single `3D-FRONT` scene json file
- a directory containing many scene json files

When a directory is provided, the renderer picks one scene per shard using a deterministic hash of `shard_name` and `--scene-random-seed`. This gives randomized backgrounds while keeping runs reproducible.

`build-cache` and `render-front3d` currently delegate to the already-validated cache/render implementations, while `export-pi3x` is implemented locally in this subproject.

## Raw Objaverse object multiview

The pyrender-based pipeline renders each object under `objaverse_assets` into
10 canonical multiview RGB/depth/mask frames (8 horizontal at 45° steps + 1
top-down + 1 bottom-up diagonal).  Meshes are normalised to a unit bounding-box
so that every object shares the same canonical scale, consistent with the scale
used in the graspxl → cache → render pipeline.

Each object bundle looks like:

```text
object_multiview_pyrender/
  manifest.json
  <asset_key>/
    color_000000.jpg  ...  color_000009.jpg
    aligned_depth_to_color_000000.png  ...  aligned_depth_to_color_000009.png
    mask_000000.png  ...  mask_000009.png
    camera_params.npz
    meta.json
```

Key properties:

- unit-bbox normalisation recorded in `camera_params.npz` (`normalization_center` / `normalization_scale`) and `meta.json`
- fixed camera radius (2.2) after normalisation
- pyrender diffuse-only material (metallic=0, roughness=0.4)
- single key light + low ambient for strong geometric shading
- dark-gray background
- azimuth offset randomised per object (md5 of asset key) for diversity

## Object multiview (pyrender, lightweight)

For quick rendering without Blender, a pure-Python pyrender path is available.

### Single asset

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/render_objaverse_object_pyrender.py \
  --asset-path /mnt/2/data/dataset/ForeHOI/objaverse_assets/04d5e5e573584fa7831e97ce04e146f4.glb \
  --output-dir /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_pyrender/04d5e5e573584fa7831e97ce04e146f4
```

### Batch (all assets under a directory)

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/render_objaverse_object_pyrender.py \
  --objaverse-root /mnt/2/data/dataset/ForeHOI/objaverse_assets \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/object_multiview_pyrender \
  --skip-existing 
  # --max-objects 10 \
```

The pyrender path handles GLB PBR materials by forcing `metallic=0.0` and `roughness=0.4`
while preserving `baseColorTexture` and per-submesh `baseColorFactor`, avoiding the
dark-output problem caused by glTF's default metallic=1.0 rendering as pure Fresnel
reflectance without an environment map.

## Validate exported Pi3X raw data

The project also provides an `.rrd` exporter that reads the final Pi3X raw sequence directly and visualizes:

- RGB + depth backprojected into a colored point cloud
- textured MANO hand mesh reconstructed from `hand_pose_mano`, `hand_transl_cam`, and `hand_mano_betas`
- textured Objaverse object mesh loaded from the shared `object_parts/` cache, driven per frame by `object_pose_obj2cam`

The visualization lives in the final render camera coordinate system.

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py visualize-rrd \
  --sequence-dir /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/pi3x_raw/large_04d51f5c2fb643aab3b93b451d1b77c9_1 \
  --output-rrd /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/vis/large_04d51f5c2fb643aab3b93b451d1b77c9_1.rrd
```

Optional flags:

- `--max-frames`: only export the first `N` frames
- `--point-stride`: subsample depth pixels before backprojection
- `--hand-texture-seed`: pick a deterministic hand texture variant


## Single sequence

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/build_forehoi_pi3x_raw_dataset.py \
  --shard-dir /mnt/2/data/dataset/ForeHOI/graspxl_renders/large_xxx \
  --cache-dir /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/cache/large_xxx \
  --render-dir /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/render/large_xxx \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/pi3x_raw
```

## Batch / debug

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py export-pi3x \
  --graspxl-root /mnt/2/data/dataset/ForeHOI/graspxl_renders \
  --cache-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/cache \
  --render-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/render \
  --output-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline/pi3x_raw \
  --max-shards 10
```

By default frame assets are symlinked. Add `--copy-assets` if you need physical copies.

## End-to-end

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py run-all \
  --graspxl-root /mnt/2/data/dataset/ForeHOI/graspxl_renders \
  --pipeline-root /mnt/2/data/dataset/ForeHOI/outputs/pi3x-pipeline \
  --objaverse-root /mnt/2/data/dataset/ForeHOI/objaverse_assets \
  --blender-path /mnt/2/data/dataset/ForeHOI/blender-bin/blender-4.2.1-linux-x64 \
  --front-json /mnt/2/data/dataset/ForeHOI/front-3d/3D-FRONT \
  --future-folder /mnt/2/data/dataset/ForeHOI/front-3d/3D-FUTURE-model-part1 \
  --front-texture-folder /mnt/2/data/dataset/ForeHOI/front-3d/3D-FRONT-texture \
  --max-frames 10 \
  --append-motion-frames 6 \
  --scene-random-seed 17 \
  --skip-existing 
```

## Left / right hand

The pipeline supports generating left-hand sequences by mirroring right-hand
motion data (global rotation, joint poses, and translation are all reflected
across the X axis).  The object mesh is mirrored identically, so hand–object
interaction remains consistent.

Add `--left-hand-ratio` to assign a fraction of shards to left-hand:

```bash
python /mnt/2/data/dataset/ForeHOI/pi3x-preproc/cli.py run-all \
  ... \
  --left-hand-ratio 0.5
```

The assignment is deterministic per shard name (md5 hash), so re-running with
the same ratio always produces the same handedness for each shard.

### Object multiview for left-hand data

Object multiview renders are produced only in their normal (unmirrored)
orientation.  For left-hand sequences the mirrored object can be obtained by
horizontally flipping the rendered images:

```python
import cv2
mirrored = cv2.flip(image, 1)  # horizontal flip
```

Camera extrinsics for the flipped view are obtained by negating `eye.x` and
`up.x` in `camera_params.npz`.  All other camera parameters (intrinsics,
camera distance) remain unchanged.
