#!/usr/bin/env python3
"""Render Objaverse GLB assets into 8 canonical multiview frames via pyrender.

This is the lightweight pure-Python path that does not require Blender.
It forces diffuse-only materials (metallic=0, roughness=0.5) to work around
glTF PBR defaults that render dark in pyrender's environment.

Supports two modes:

  Single asset:
    python render_objaverse_object_pyrender.py --asset-path <path> --output-dir <dir>

  Batch (all assets under a root):
    python render_objaverse_object_pyrender.py --objaverse-root <dir> --output-root <dir>
"""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from render_objaverse_object_multiview import (
    build_camera_intrinsics,
    compute_raw_object_stats,
    generate_orbital_view_specs,
    iter_objaverse_asset_paths,
    load_objaverse_world_geometries,
    normalize_vertices_to_unit_bbox,
    render_canonical_views,
    resolve_asset_key_from_path,
    save_render_bundle,
    write_manifest,
)

_CAMERA_RADIUS = 2.2


def _render_one(args: argparse.Namespace, asset_path: Path) -> dict:
    geometries = load_objaverse_world_geometries(asset_path)

    all_world_verts = np.vstack([np.asarray(g.vertices, dtype=np.float32) for g in geometries])
    _, norm_center, norm_scale = normalize_vertices_to_unit_bbox(all_world_verts)

    for g in geometries:
        verts = np.asarray(g.vertices, dtype=np.float32)
        g.vertices = ((verts - norm_center) / norm_scale).astype(np.float32)

    stats = compute_raw_object_stats(
        np.vstack([np.asarray(g.vertices, dtype=np.float32) for g in geometries]),
        radius_scale=args.radius_scale,
        min_camera_radius=args.min_camera_radius,
    )

    import hashlib
    asset_key = resolve_asset_key_from_path(asset_path)
    azimuth_offset = float(int(hashlib.md5(asset_key.encode()).hexdigest(), 16) % 360)
    view_specs = generate_orbital_view_specs(
        radius=_CAMERA_RADIUS,
        target=np.zeros(3, dtype=np.float32),
        azimuth_offset_deg=azimuth_offset,
    )
    K = build_camera_intrinsics(image_size=args.image_size, fov_y_degrees=args.fov_y_degrees)
    intrinsics = np.repeat(K[None, :, :], len(view_specs), axis=0).astype(np.float32)

    rgbs, depths, masks = render_canonical_views(
        geometries, view_specs, intrinsics, args.image_size,
        pyopengl_platform=args.pyopengl_platform,
    )

    return save_render_bundle(
        output_dir=args.output_dir,
        asset_key=resolve_asset_key_from_path(asset_path),
        asset_path=asset_path,
        rgb_frames=rgbs,
        depth_frames=depths,
        mask_frames=masks,
        view_specs=view_specs,
        intrinsics=intrinsics,
        object_stats=stats,
        image_size=args.image_size,
        fov_y_degrees=args.fov_y_degrees,
        radius_scale=args.radius_scale,
        min_camera_radius=args.min_camera_radius,
        normalization_center=norm_center,
        normalization_scale=norm_scale,
    )


def render_single(args: argparse.Namespace) -> None:
    result = _render_one(args, args.asset_path)
    print(f"Rendered {result['asset_key']} -> {result['output_dir']}")


def render_batch(args: argparse.Namespace) -> None:
    asset_paths = iter_objaverse_asset_paths(args.objaverse_root)
    if args.object_key is not None:
        asset_paths = [p for p in asset_paths if resolve_asset_key_from_path(p) == args.object_key]
    if args.max_objects is not None:
        asset_paths = asset_paths[: args.max_objects]

    entries: list[dict] = []
    for i, asset_path in enumerate(asset_paths):
        asset_key = resolve_asset_key_from_path(asset_path)
        args.output_dir = args.output_root / asset_key
        if args.output_dir.exists():
            if args.skip_existing and not args.overwrite:
                entries.append({"asset_key": asset_key, "asset_path": str(asset_path),
                                "output_dir": args.output_dir, "status": "skipped"})
                continue
            if not args.overwrite:
                print(f"Skipping {asset_key}: output already exists (use --overwrite)")
                continue

        try:
            result = _render_one(args, asset_path)
            entries.append({"asset_key": asset_key, "asset_path": str(asset_path),
                            "output_dir": str(result["output_dir"]), "status": "ok"})
            print(f"[{i + 1}/{len(asset_paths)}] {asset_key} -> {result['output_dir']}")
        except Exception:
            traceback.print_exc()
            entries.append({"asset_key": asset_key, "asset_path": str(asset_path),
                            "output_dir": str(args.output_dir), "status": "error",
                            "error": traceback.format_exc()})

    summary = write_manifest(args.output_root, entries)
    print(f"Done: {summary['generated_count']} ok, {summary['skipped_count']} skipped, "
          f"{summary['failed_count']} failed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Objaverse assets with pyrender (lightweight, no Blender)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--asset-path", type=Path, help="Single .glb asset path.")
    mode.add_argument("--objaverse-root", type=Path, help="Directory containing .glb assets (batch mode).")

    parser.add_argument("--output-dir", type=Path, help="Output directory (single mode).")
    parser.add_argument("--output-root", type=Path, help="Output root directory (batch mode).")
    parser.add_argument("--object-key", type=str, default=None, help="Filter by asset key (batch mode).")
    parser.add_argument("--max-objects", type=int, default=None, help="Max objects to render (batch mode).")
    parser.add_argument("--skip-existing", action="store_true", help="Skip objects with existing outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--fov-y-degrees", type=float, default=45.0)
    parser.add_argument("--radius-scale", type=float, default=3.1)
    parser.add_argument("--min-camera-radius", type=float, default=0.05)
    parser.add_argument("--pyopengl-platform", choices=("egl", "osmesa", "pyglet"), default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.asset_path is not None:
        if args.output_dir is None:
            raise ValueError("--output-dir is required in single mode")
        render_single(args)
    elif args.objaverse_root is not None:
        if args.output_root is None:
            raise ValueError("--output-root is required in batch mode")
        render_batch(args)


if __name__ == "__main__":
    main()
