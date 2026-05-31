# Debug Preproc

Closed-loop validation utilities for placing reconstructed ForeHOI hand-object motion into a 3D-FRONT scene and rendering inspection-friendly outputs.

This directory now uses a two-stage pipeline:

1. Export a textured clip cache in your regular Python environment.
2. Render that cache inside BlenderProc without importing `torch` inside Blender.

## Stage 1: Export Textured Cache

Inputs:

- `shard_dir`: one ForeHOI shard directory
- `objaverse_asset`: optional explicit Objaverse `.glb` asset override
- `objaverse_root`: optional Objaverse asset root, defaults to `/mnt/2/data/dataset/ForeHOI/objaverse_assets`
- `output_dir`: cache directory to create
- `max_frames`: number of frames sampled uniformly from the source shard
- `append_motion_frames`: number of synthetic rigid-motion frames appended after the sampled sequence

Command:

```bash
python /mnt/2/data/dataset/ForeHOI/debug-preproc/export_forehoi_textured_cache.py \
  --shard-dir /mnt/2/data/dataset/ForeHOI/graspxl_renders/large_04d5e5e573584fa7831e97ce04e146f4_9 \
  --output-dir /mnt/2/data/dataset/ForeHOI/outputs/debug-preproc/cache_example \
  --max-frames 10 \
  --append-motion-frames 6
```

The exporter resolves the object asset automatically from `metadata.npy`:

- shard object key `04d5...46f4`
- asset path `/mnt/2/data/dataset/ForeHOI/objaverse_assets/04d5...46f4.glb`

Cache contents:

- `hand_vertices_world.npy`
- `hand_rigid_transforms.npy`
- `hand_triangle_indices.npy`
- `hand_vertex_texcoords.npy`
- `hand_texture.png`
- `object_poses.npy`
- `sampled_frame_indices.npy`
- `object_parts/<part>/vertex_positions_local.npy`
- `object_parts/<part>/triangle_indices.npy`
- `object_parts/<part>/vertex_texcoords.npy`
- `object_parts/<part>/albedo.png`
- `meta.json`

## Stage 2: Render In Front3D

Inputs:

- `clip_cache_dir`: textured cache exported in stage 1
- `front_json`: one 3D-FRONT room json
- `future_folder`: 3D-FUTURE model root
- `front_texture_folder`: 3D-FRONT texture root
- `output_dir`: render output root
- `save_debug_blend`: optional `.blend` file path for saving the assembled debug scene
- `camera`: fixed camera definition in ForeHOI world
- `clearance_z`: hover distance above the detected support surface

Command:

```bash
cd /mnt/2/data/dataset/ForeHOI/BlenderProc

HOME=/tmp python cli.py run \
  --custom-blender-path /mnt/2/data/dataset/ForeHOI/blender-bin/blender-4.2.1-linux-x64 \
  /mnt/2/data/dataset/ForeHOI/debug-preproc/render_forehoi_in_front3d.py \
  --config /mnt/2/data/dataset/ForeHOI/debug-preproc/configs/minimal_example.json \
  --max-frames 16 \
  --output-dir /mnt/2/data/dataset/ForeHOI/outputs/debug-preproc/smoke_2f
```

Render outputs:

- `rgb/frame_000000.png`
- `depth/frame_000000.npy`
- `mask_hand/frame_000000.png`
- `mask_object/frame_000000.png`
- `seg/frame_000000.png`
- `meta/camera_intrinsics.npy`
- `meta/camera_pose.npy`
- `meta/placement.json`

If `save_debug_blend` is configured, the renderer also writes:

- `debug_scene.blend`
