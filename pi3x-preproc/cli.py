#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent


def _default_pipeline_dirs(pipeline_root: Path) -> dict[str, Path]:
    pipeline_root = Path(pipeline_root)
    return {
        "cache_root": pipeline_root / "cache",
        "render_root": pipeline_root / "render",
        "pi3x_root": pipeline_root / "pi3x_raw",
        "object_parts_root": pipeline_root / "object_parts",
    }


def _list_shard_dirs(graspxl_root: Path, max_shards: int | None = None) -> list[Path]:
    shard_dirs = sorted(
        path for path in Path(graspxl_root).iterdir()
        if path.is_dir() and path.name.startswith("large_")
    )
    if max_shards is not None:
        shard_dirs = shard_dirs[: int(max_shards)]
    return shard_dirs


def _infer_named_jobs(
    *,
    graspxl_root: Path,
    cache_root: Path,
    render_root: Path,
    max_shards: int | None,
) -> list[dict]:
    jobs = []
    for shard_dir in _list_shard_dirs(graspxl_root, max_shards=max_shards):
        name = shard_dir.name
        jobs.append(
            {
                "name": name,
                "shard_dir": shard_dir,
                "cache_dir": Path(cache_root) / name,
                "render_dir": Path(render_root) / name,
            }
        )
    return jobs


def _run_silent(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _print_progress(stage: str, current: int, total: int, elapsed: float) -> None:
    rate = current / elapsed if elapsed > 0 else 0.0
    print(f"\r  [{stage}] {current}/{total} shards  ({rate:.1f} shard/s)", end="", flush=True)


def _cmd_build_cache(args: argparse.Namespace) -> None:
    import hashlib

    jobs = _infer_named_jobs(
        graspxl_root=args.graspxl_root,
        cache_root=args.cache_root,
        render_root=args.render_root,
        max_shards=args.max_shards,
    )
    exporter = ROOT_DIR / "debug-preproc" / "export_forehoi_textured_cache.py"
    left_ratio = float(getattr(args, "left_hand_ratio", 0.0) or 0.0)
    skip_existing = bool(getattr(args, "skip_existing", False))
    print(f"\n=== Stage 1/3: build-cache ({len(jobs)} shards, left_ratio={left_ratio}) ===")
    t0 = time.time()
    skipped = 0
    for i, job in enumerate(jobs):
        if skip_existing and (job["cache_dir"] / "meta.json").exists():
            skipped += 1
            _print_progress("build-cache", i + 1, len(jobs), time.time() - t0)
            continue

        shard_name = job["shard_dir"].name
        h = int(hashlib.md5(shard_name.encode()).hexdigest(), 16)
        handedness = "left" if (h % 1000) / 1000.0 < left_ratio else "right"

        cmd = [
            sys.executable,
            str(exporter),
            "--shard-dir", str(job["shard_dir"]),
            "--output-dir", str(job["cache_dir"]),
            "--handedness", handedness,
        ]
        if args.max_frames is not None:
            cmd.extend(["--max-frames", str(args.max_frames)])
        if args.append_motion_frames is not None:
            cmd.extend(["--append-motion-frames", str(args.append_motion_frames)])
        if args.objaverse_root is not None:
            cmd.extend(["--objaverse-root", str(args.objaverse_root)])
        if args.random_seed is not None:
            cmd.extend(["--random-seed", str(args.random_seed)])
        if args.object_parts_root is not None:
            cmd.extend(["--object-parts-root", str(args.object_parts_root)])
        try:
            _run_silent(cmd)
        except subprocess.CalledProcessError:
            pass  # skip failed shards, continue with next
        _print_progress("build-cache", i + 1, len(jobs), time.time() - t0)
    print()


def _cmd_render_front3d(args: argparse.Namespace) -> None:
    import json as _json, tempfile as _tempfile

    jobs = _infer_named_jobs(
        graspxl_root=args.graspxl_root,
        cache_root=args.cache_root,
        render_root=args.render_root,
        max_shards=args.max_shards,
    )
    blenderproc_cli = ROOT_DIR / "BlenderProc" / "cli.py"
    render_script = ROOT_DIR / "debug-preproc" / "render_forehoi_in_front3d.py"
    skip_existing = bool(getattr(args, "skip_existing", False))
    print(f"\n=== Stage 2/3: render-front3d ({len(jobs)} shards) ===")

    # Filter out already-completed shards
    pending = []
    for job in jobs:
        if skip_existing and (job["render_dir"] / "meta" / "camera_intrinsics.npy").exists():
            continue
        pending.append(job)

    if not pending:
        print("  All shards already rendered.")
        return

    # Write a single batch config and run Blender once
    shared_config = {
        "front_json": str(args.front_json),
        "future_folder": str(args.future_folder),
        "front_texture_folder": str(args.front_texture_folder),
        "clearance_z": float(getattr(args, "clearance_z", 0.12)),
        "scene_random_seed": args.scene_random_seed,
        "camera": {"width": 512, "height": 512, "location": [0.0, -1.0, 0.0], "look_at": [0.0, 0.0, 0.0], "fov": 0.9},
    }
    if args.max_frames is not None:
        shared_config["max_frames"] = int(args.max_frames)

    batch_payload = {
        "config": shared_config,
        "jobs": [{"clip_cache_dir": str(j["cache_dir"]),
                  "output_dir": str(j["render_dir"])} for j in pending],
    }

    with _tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        _json.dump(batch_payload, tf)
        config_path = tf.name

    cmd = [
        sys.executable,
        str(blenderproc_cli),
        "run",
        "--custom-blender-path", str(args.blender_path),
        str(render_script),
        "--batch-config-path", config_path,
    ]

    t0 = time.time()
    env = os.environ.copy()
    env.setdefault("TMPDIR", str(ROOT_DIR / "tmp"))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("[batch"):
            print(f"\r  {line}", end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    os.unlink(config_path)
    elapsed = time.time() - t0
    print(f"\r  {len(pending)}/{len(jobs)} shards rendered in {elapsed:.0f}s ({len(pending)/elapsed:.2f} shard/s)")


def _cmd_export_pi3x(args: argparse.Namespace) -> None:
    exporter = SCRIPT_DIR / "build_forehoi_pi3x_raw_dataset.py"
    print(f"\n=== Stage 3/3: export-pi3x ===")
    cmd = [
        sys.executable,
        str(exporter),
        "--graspxl-root", str(args.graspxl_root),
        "--cache-root", str(args.cache_root),
        "--render-root", str(args.render_root),
        "--output-root", str(args.output_root),
    ]
    if args.max_shards is not None:
        cmd.extend(["--max-shards", str(args.max_shards)])
    if args.copy_assets:
        cmd.append("--copy-assets")
    # export-pi3x runs single-process, keep its summary output
    subprocess.run(cmd, check=True)


def _cmd_run_all(args: argparse.Namespace) -> None:
    paths = _default_pipeline_dirs(args.pipeline_root)
    object_parts_root = args.object_parts_root or paths["object_parts_root"]

    build_args = argparse.Namespace(
        graspxl_root=args.graspxl_root,
        cache_root=paths["cache_root"],
        render_root=paths["render_root"],
        max_shards=args.max_shards,
        max_frames=args.max_frames,
        append_motion_frames=args.append_motion_frames,
        objaverse_root=args.objaverse_root,
        random_seed=args.random_seed,
        object_parts_root=object_parts_root,
        left_hand_ratio=args.left_hand_ratio,
        skip_existing=args.skip_existing,
    )
    _cmd_build_cache(build_args)

    render_args = argparse.Namespace(
        graspxl_root=args.graspxl_root,
        cache_root=paths["cache_root"],
        render_root=paths["render_root"],
        max_shards=args.max_shards,
        blender_path=args.blender_path,
        front_json=args.front_json,
        future_folder=args.future_folder,
        front_texture_folder=args.front_texture_folder,
        skip_existing=args.skip_existing,
        object_parts_root=object_parts_root,
        max_frames=None,
        clearance_z=args.clearance_z,
        scene_random_seed=args.scene_random_seed,
    )
    _cmd_render_front3d(render_args)

    export_args = argparse.Namespace(
        graspxl_root=args.graspxl_root,
        cache_root=paths["cache_root"],
        render_root=paths["render_root"],
        output_root=paths["pi3x_root"],
        max_shards=args.max_shards,
        copy_assets=args.copy_assets,
    )
    _cmd_export_pi3x(export_args)


def _cmd_visualize_rrd(args: argparse.Namespace) -> None:
    visualizer = SCRIPT_DIR / "visualize_pi3x_raw_rrd.py"
    cmd = [
        sys.executable,
        str(visualizer),
        "--sequence-dir",
        str(args.sequence_dir),
        "--output-rrd",
        str(args.output_rrd),
    ]
    if args.max_frames is not None:
        cmd.extend(["--max-frames", str(args.max_frames)])
    if args.point_stride is not None:
        cmd.extend(["--point-stride", str(args.point_stride)])
    if args.hand_texture_seed is not None:
        cmd.extend(["--hand-texture-seed", str(args.hand_texture_seed)])
    subprocess.run(cmd, check=True)


def _cmd_render_object_multiview(args: argparse.Namespace) -> None:
    render_script = SCRIPT_DIR / "render_objaverse_object_multiview.py"
    cmd = [
        sys.executable,
        str(render_script),
        "--objaverse-root",
        str(args.objaverse_root),
        "--output-root",
        str(args.output_root),
        "--blenderproc-cli",
        str(args.blenderproc_cli),
        "--blender-path",
        str(args.blender_path),
        "--image-size",
        str(args.image_size),
        "--fov-y-degrees",
        str(args.fov_y_degrees),
        "--radius-scale",
        str(args.radius_scale),
        "--min-camera-radius",
        str(args.min_camera_radius),
    ]
    if args.object_key is not None:
        cmd.extend(["--object-key", args.object_key])
    if args.max_objects is not None:
        cmd.extend(["--max-objects", str(args.max_objects)])
    if args.pyopengl_platform is not None:
        cmd.extend(["--pyopengl-platform", args.pyopengl_platform])
    if args.overwrite:
        cmd.append("--overwrite")
    if args.skip_existing:
        cmd.append("--skip-existing")
    _run_silent(cmd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified ForeHOI -> Front3D -> Pi3X preprocessing CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_cache = subparsers.add_parser("build-cache")
    build_cache.add_argument("--graspxl-root", type=Path, required=True)
    build_cache.add_argument("--cache-root", type=Path, required=True)
    build_cache.add_argument("--render-root", type=Path, required=True)
    build_cache.add_argument("--objaverse-root", type=Path, default=None)
    build_cache.add_argument("--max-shards", type=int, default=None)
    build_cache.add_argument("--max-frames", type=int, default=None)
    build_cache.add_argument("--append-motion-frames", type=int, default=0)
    build_cache.add_argument("--random-seed", type=int, default=None)
    build_cache.add_argument("--object-parts-root", type=Path, default=None)
    build_cache.add_argument("--left-hand-ratio", type=float, default=0.5,
                             help="Fraction of shards to assign left hand (0.0-1.0).")
    build_cache.add_argument("--skip-existing", action="store_true")
    build_cache.set_defaults(func=_cmd_build_cache)

    render = subparsers.add_parser("render-front3d")
    render.add_argument("--graspxl-root", type=Path, required=True)
    render.add_argument("--cache-root", type=Path, required=True)
    render.add_argument("--render-root", type=Path, required=True)
    render.add_argument("--blender-path", type=Path, required=True)
    render.add_argument("--front-json", type=Path, required=True)
    render.add_argument("--future-folder", type=Path, required=True)
    render.add_argument("--front-texture-folder", type=Path, required=True)
    render.add_argument("--max-shards", type=int, default=None)
    render.add_argument("--max-frames", type=int, default=None)
    render.add_argument("--clearance-z", type=float, default=0.12)
    render.add_argument("--scene-random-seed", type=int, default=None)
    render.add_argument("--object-parts-root", type=Path, default=None)
    render.add_argument("--left-hand-ratio", type=float, default=0.5,
                        help="Fraction of shards with left hand (read from cache meta, informational).")
    render.add_argument("--skip-existing", action="store_true")
    render.set_defaults(func=_cmd_render_front3d)

    export = subparsers.add_parser("export-pi3x")
    export.add_argument("--graspxl-root", type=Path, required=True)
    export.add_argument("--cache-root", type=Path, required=True)
    export.add_argument("--render-root", type=Path, required=True)
    export.add_argument("--output-root", type=Path, required=True)
    export.add_argument("--max-shards", type=int, default=None)
    export.add_argument("--copy-assets", action="store_true")
    export.set_defaults(func=_cmd_export_pi3x)

    run_all = subparsers.add_parser("run-all")
    run_all.add_argument("--graspxl-root", type=Path, required=True)
    run_all.add_argument("--pipeline-root", type=Path, required=True)
    run_all.add_argument("--objaverse-root", type=Path, default=None)
    run_all.add_argument("--blender-path", type=Path, required=True)
    run_all.add_argument("--front-json", type=Path, required=True)
    run_all.add_argument("--future-folder", type=Path, required=True)
    run_all.add_argument("--front-texture-folder", type=Path, required=True)
    run_all.add_argument("--max-shards", type=int, default=None)
    run_all.add_argument("--max-frames", type=int, default=None)
    run_all.add_argument("--append-motion-frames", type=int, default=0)
    run_all.add_argument("--random-seed", type=int, default=None)
    run_all.add_argument("--clearance-z", type=float, default=0.12)
    run_all.add_argument("--scene-random-seed", type=int, default=None)
    run_all.add_argument("--copy-assets", action="store_true")
    run_all.add_argument("--object-parts-root", type=Path, default=None)
    run_all.add_argument("--left-hand-ratio", type=float, default=0.5,
                         help="Fraction of shards to assign left hand (0.0-1.0).")
    run_all.add_argument("--skip-existing", action="store_true")
    run_all.set_defaults(func=_cmd_run_all)

    visualize = subparsers.add_parser("visualize-rrd")
    visualize.add_argument("--sequence-dir", type=Path, required=True)
    visualize.add_argument("--output-rrd", type=Path, required=True)
    visualize.add_argument("--max-frames", type=int, default=None)
    visualize.add_argument("--point-stride", type=int, default=2)
    visualize.add_argument("--hand-texture-seed", type=int, default=None)
    visualize.set_defaults(func=_cmd_visualize_rrd)

    render_object_multiview = subparsers.add_parser("render-object-multiview")
    render_object_multiview.add_argument("--objaverse-root", type=Path, required=True)
    render_object_multiview.add_argument("--output-root", type=Path, required=True)
    render_object_multiview.add_argument("--blenderproc-cli", type=Path, default=ROOT_DIR / "BlenderProc" / "cli.py")
    render_object_multiview.add_argument("--blender-path", type=Path, required=True)
    render_object_multiview.add_argument("--object-key", type=str, default=None)
    render_object_multiview.add_argument("--max-objects", type=int, default=None)
    render_object_multiview.add_argument("--image-size", type=int, default=224)
    render_object_multiview.add_argument("--fov-y-degrees", type=float, default=45.0)
    render_object_multiview.add_argument("--radius-scale", type=float, default=3.1)
    render_object_multiview.add_argument("--min-camera-radius", type=float, default=0.05)
    render_object_multiview.add_argument(
        "--pyopengl-platform",
        choices=("egl", "osmesa", "pyglet"),
        default=None,
    )
    render_object_multiview.add_argument("--overwrite", action="store_true")
    render_object_multiview.add_argument("--skip-existing", action="store_true")
    render_object_multiview.set_defaults(func=_cmd_render_object_multiview)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
