#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cache_io import load_cached_forehoi_clip
from geometry_utils import make_transform, make_z_rotation, transform_points
from hand_io import HAND_LOCAL_TO_WORLD_BASIS, MANO_TO_WORLD_SCALE, get_mano_layer, load_hand_motion, reconstruct_hand_frame
from object_io import load_object_data

ZERO_MANO_BETAS = np.zeros((10,), dtype=np.float32)
BLENDER_CAM_TO_OPENCV_CAM = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
BLENDER_CAM_TO_OPENCV_ROT = BLENDER_CAM_TO_OPENCV_CAM[:3, :3]


def _list_shard_dirs(graspxl_root: Path, max_shards: int | None = None) -> list[Path]:
    shard_dirs = sorted(
        path for path in Path(graspxl_root).iterdir()
        if path.is_dir() and path.name.startswith("large_")
    )
    if max_shards is not None:
        shard_dirs = shard_dirs[: int(max_shards)]
    return shard_dirs


def _make_transform(translation: np.ndarray) -> np.ndarray:
    return make_transform(translation)


def _make_z_rotation(yaw_rad: float) -> np.ndarray:
    return make_z_rotation(yaw_rad)


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return transform_points(points, transform)


def _transform_point_through_pipeline(
    point_world: np.ndarray,
    *,
    rigid_transform: np.ndarray,
    placement_transform: np.ndarray,
    camera_pose: np.ndarray,
) -> np.ndarray:
    world2cam = np.linalg.inv(np.asarray(camera_pose, dtype=np.float32)).astype(np.float32)
    point_after_rigid = _transform_points(np.asarray(point_world, dtype=np.float32)[None, :], rigid_transform)[0]
    point_after_placement = _transform_points(point_after_rigid[None, :], placement_transform)[0]
    point_blender_cam = _transform_points(point_after_placement[None, :], world2cam)[0]
    return _transform_points(point_blender_cam[None, :], BLENDER_CAM_TO_OPENCV_CAM)[0]


def _placement_transform_from_meta(placement_meta: dict) -> np.ndarray:
    translation = np.asarray(placement_meta["translation"], dtype=np.float32)
    yaw_rad = np.deg2rad(float(placement_meta["yaw_deg"]))
    return _make_transform(translation) @ _make_z_rotation(float(yaw_rad))


def _object_pose_obj2cam(object_pose_clip: np.ndarray, placement_transform: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    world2cam = np.linalg.inv(np.asarray(camera_pose, dtype=np.float32)).astype(np.float32)
    return (BLENDER_CAM_TO_OPENCV_CAM @ world2cam @ placement_transform @ np.asarray(object_pose_clip, dtype=np.float32)).astype(np.float32)


def _load_render_bundle(render_dir: Path) -> dict:
    render_dir = Path(render_dir)
    camera_intrinsics = np.load(render_dir / "meta" / "camera_intrinsics.npy").astype(np.float32)
    camera_pose = np.load(render_dir / "meta" / "camera_pose.npy").astype(np.float32)
    placement_meta = json.loads((render_dir / "meta" / "placement.json").read_text(encoding="utf-8"))
    frame_paths = {
        "rgb": sorted((render_dir / "rgb").glob("frame_*.png")),
        "depth": sorted((render_dir / "depth").glob("frame_*.npy")),
        "mask": sorted((render_dir / "mask").glob("frame_*.png")),
    }
    frame_count = len(frame_paths["rgb"])
    for key, paths in frame_paths.items():
        if len(paths) != frame_count:
            raise RuntimeError(f"Render dir {render_dir} has inconsistent frame counts for {key}")
    return {
        "render_dir": render_dir,
        "camera_intrinsics": camera_intrinsics,
        "camera_pose": camera_pose,
        "placement_meta": placement_meta,
        "placement_transform": _placement_transform_from_meta(placement_meta),
        "frame_paths": frame_paths,
        "frame_count": frame_count,
    }


def _copy_or_link(src: Path, dst: Path, *, copy_assets: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if copy_assets:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(axis_angle, dtype=np.float32))[0].astype(np.float32)


def _matrix_to_axis_angle(rotation: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rotation, dtype=np.float32))[0].reshape(3).astype(np.float32)


def _hand_global_orient_cam_axis_angle(
    raw_global_rot: np.ndarray,
    rigid_transform: np.ndarray,
    placement_transform: np.ndarray,
    camera_pose: np.ndarray,
) -> np.ndarray:
    mano_to_world_basis = HAND_LOCAL_TO_WORLD_BASIS.astype(np.float32)
    world2cam = np.linalg.inv(np.asarray(camera_pose, dtype=np.float32)).astype(np.float32)
    effective_rotation_world = (
        BLENDER_CAM_TO_OPENCV_ROT
        @ world2cam[:3, :3]
        @ np.asarray(placement_transform[:3, :3], dtype=np.float32)
        @ np.asarray(rigid_transform[:3, :3], dtype=np.float32)
    )
    raw_rotmat = _axis_angle_to_matrix(raw_global_rot)
    rotmat_cam = effective_rotation_world @ mano_to_world_basis @ raw_rotmat
    return _matrix_to_axis_angle(rotmat_cam)


def _hand_translation_cam_from_zero_joints(
    *,
    zero_joints_cam: np.ndarray,
    direct_joints_cam: np.ndarray,
) -> np.ndarray:
    zero_joints_cam = np.asarray(zero_joints_cam, dtype=np.float32)
    direct_joints_cam = np.asarray(direct_joints_cam, dtype=np.float32)
    return (direct_joints_cam[0] - zero_joints_cam[0]).astype(np.float32)


def _collect_sampled_hand_frames(shard_dir: Path, sampled_frame_indices: np.ndarray, handedness: str) -> list[dict]:
    return [
        reconstruct_hand_frame(Path(shard_dir), int(frame_idx), handedness=handedness)
        for frame_idx in sampled_frame_indices.tolist()
    ]


def _frame_source_index(frame_idx: int, sampled_frame_count: int) -> int:
    return min(frame_idx, sampled_frame_count - 1)


def _build_camera_space_hand_annotations(
    *,
    shard_dir: Path,
    clip: dict,
    placement_transform: np.ndarray,
    camera_pose: np.ndarray,
) -> dict:
    import torch

    handedness = clip["handedness"]
    sampled_frame_indices = np.asarray(clip["sampled_frame_indices"], dtype=np.int32)
    sampled_frame_count = int(sampled_frame_indices.shape[0])
    sampled_hand_frames = _collect_sampled_hand_frames(shard_dir, sampled_frame_indices, handedness)
    hand_motion = load_hand_motion(shard_dir, handedness=handedness)
    mano_layer = get_mano_layer(side=handedness)
    betas_tensor = torch.from_numpy(ZERO_MANO_BETAS.copy()).unsqueeze(0)

    pose_mano = []
    hand_transl_cam = []
    hand_joints_3d_cam = []

    for frame_idx in range(int(clip["frame_count"])):
        source_idx = _frame_source_index(frame_idx, sampled_frame_count)
        sampled_hand = sampled_hand_frames[source_idx]
        rigid_transform = np.asarray(clip["hand_rigid_transforms"][frame_idx], dtype=np.float32)

        global_rot_cam = _hand_global_orient_cam_axis_angle(
            raw_global_rot=hand_motion["global_rot"][sampled_frame_indices[source_idx]],
            rigid_transform=rigid_transform,
            placement_transform=placement_transform,
            camera_pose=camera_pose,
        )
        pose_mano.append(
            np.concatenate([global_rot_cam, hand_motion["hand_pose"][sampled_frame_indices[source_idx]]], axis=0).astype(np.float32)
        )

        joints_after_rigid = _transform_points(sampled_hand["joints_world"], rigid_transform)
        joints_after_placement = _transform_points(joints_after_rigid, placement_transform)
        world2cam = np.linalg.inv(np.asarray(camera_pose, dtype=np.float32)).astype(np.float32)
        joints_blender_cam = _transform_points(joints_after_placement, world2cam)
        joints_cam = _transform_points(joints_blender_cam, BLENDER_CAM_TO_OPENCV_CAM)
        pose_tensor = torch.from_numpy(pose_mano[-1].copy()).unsqueeze(0)
        _, zero_joints_cam = mano_layer(pose_tensor, th_betas=betas_tensor)
        zero_joints_cam = zero_joints_cam[0].detach().cpu().numpy().astype(np.float32) * MANO_TO_WORLD_SCALE
        transl_cam = _hand_translation_cam_from_zero_joints(
            zero_joints_cam=zero_joints_cam,
            direct_joints_cam=joints_cam,
        )
        hand_transl_cam.append(transl_cam.astype(np.float32))
        hand_joints_3d_cam.append(joints_cam.astype(np.float32))

    return {
        "hand_pose_mano": np.stack(pose_mano, axis=0).astype(np.float32),
        "hand_transl_cam": np.stack(hand_transl_cam, axis=0).astype(np.float32),
        "hand_joints_3d_cam": np.stack(hand_joints_3d_cam, axis=0).astype(np.float32),
        "hand_mano_betas": ZERO_MANO_BETAS.copy(),
        "mano_side": handedness,
    }


def _build_camera_space_object_annotations(
    *,
    clip: dict,
    placement_transform: np.ndarray,
    camera_pose: np.ndarray,
) -> np.ndarray:
    poses = [
        _object_pose_obj2cam(object_pose, placement_transform, camera_pose)
        for object_pose in clip["object_poses"]
    ]
    return np.stack(poses, axis=0).astype(np.float32)


def _load_mask_valid_flags(mask_paths: list[Path]) -> np.ndarray:
    values = []
    for path in mask_paths:
        with Image.open(path) as image:
            mask = np.asarray(image)
        values.append(bool(mask.any()))
    return np.asarray(values, dtype=bool)


def _check_mask_quality(render_dir: Path) -> tuple[bool, str]:
    """Return (ok, detail) where ok is True if >=80% of frames have non-empty hand and object masks."""
    mask_dir = render_dir / "mask"
    if not mask_dir.is_dir():
        return False, "mask directory missing"

    mask_paths = sorted(mask_dir.glob("frame_*.png"))
    total = len(mask_paths)
    if total == 0:
        return False, "no mask frames found"

    valid_hand = 0
    valid_object = 0
    for mp in mask_paths:
        try:
            merged = np.asarray(Image.open(mp))
        except Exception:
            continue
        if (merged >= 127).any():
            valid_hand += 1
        if (merged == 255).any():
            valid_object += 1

    threshold = 0.8 * total
    if valid_hand < threshold and valid_object < threshold:
        return False, f"hand_valid={valid_hand}/{total} object_valid={valid_object}/{total} (threshold={threshold:.0f})"
    if valid_hand < threshold:
        return False, f"hand_valid={valid_hand}/{total} (threshold={threshold:.0f})"
    if valid_object < threshold:
        return False, f"object_valid={valid_object}/{total} (threshold={threshold:.0f})"

    return True, f"hand_valid={valid_hand}/{total} object_valid={valid_object}/{total}"


def _export_sequence(
    *,
    shard_dir: Path,
    cache_dir: Path,
    render_dir: Path,
    output_root: Path,
    copy_assets: bool,
) -> dict:
    clip = load_cached_forehoi_clip(cache_dir)
    render_bundle = _load_render_bundle(render_dir)
    if int(clip["frame_count"]) != int(render_bundle["frame_count"]):
        raise RuntimeError(
            f"Frame count mismatch for {shard_dir.name}: cache={clip['frame_count']} render={render_bundle['frame_count']}"
        )

    sequence_dir = Path(output_root) / shard_dir.name
    for subdir in ("rgb", "depth", "mask", "meta"):
        (sequence_dir / subdir).mkdir(parents=True, exist_ok=True)

    for key, out_subdir in (
        ("rgb", "rgb"),
        ("depth", "depth"),
        ("mask", "mask"),
    ):
        for src_path in render_bundle["frame_paths"][key]:
            _copy_or_link(src_path, sequence_dir / out_subdir / src_path.name, copy_assets=copy_assets)

    camera_intrinsics = render_bundle["camera_intrinsics"]
    camera_pose = render_bundle["camera_pose"]
    placement_transform = render_bundle["placement_transform"]
    hand_ann = _build_camera_space_hand_annotations(
        shard_dir=shard_dir,
        clip=clip,
        placement_transform=placement_transform,
        camera_pose=camera_pose,
    )
    object_pose_obj2cam = _build_camera_space_object_annotations(
        clip=clip,
        placement_transform=placement_transform,
        camera_pose=camera_pose,
    )
    object_key, _ = load_object_data(shard_dir)
    merged_masks = render_bundle["frame_paths"]["mask"]
    hand_valid_list = []
    object_valid_list = []
    for p in merged_masks:
        try:
            m = np.asarray(Image.open(p))
            hand_valid_list.append((m >= 127).any())
            object_valid_list.append((m == 255).any())
        except Exception:
            hand_valid_list.append(False)
            object_valid_list.append(False)
    hand_valid_np = np.asarray(hand_valid_list, dtype=bool)
    object_valid_np = np.asarray(object_valid_list, dtype=bool)

    np.savez(
        sequence_dir / "meta" / "meta.npz",
        camera_intrinsics=camera_intrinsics.astype(np.float32),
        camera_pose=camera_pose.astype(np.float32),
        sampled_frame_indices=np.asarray(clip["sampled_frame_indices"], dtype=np.int32),
        hand_pose_mano=hand_ann["hand_pose_mano"],
        hand_transl_cam=hand_ann["hand_transl_cam"],
        hand_joints_3d_cam=hand_ann["hand_joints_3d_cam"],
        hand_mano_betas=hand_ann["hand_mano_betas"],
        object_pose_obj2cam=object_pose_obj2cam,
        hand_valid=hand_valid_np,
        object_valid=object_valid_np,
    )

    cache_meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    object_scale_info = cache_meta.get("object_scale_info")

    object_parts_root = cache_meta.get("object_parts_root") or str(cache_dir / "object_parts")
    object_parts_key = cache_meta.get("object_parts_key") or object_key

    sequence_meta = {
        "sequence_name": shard_dir.name,
        "source_shard_dir": str(shard_dir),
        "cache_dir": str(cache_dir),
        "render_dir": str(render_dir),
        "frame_count": int(clip["frame_count"]),
        "mano_side": hand_ann["mano_side"],
        "objaverse_asset_key": object_key,
        "image_width": int(camera_intrinsics[0, 2] * 2.0),
        "image_height": int(camera_intrinsics[1, 2] * 2.0),
        "object_parts_root": object_parts_root,
        "object_parts_key": object_parts_key,
        "object_scale_info": object_scale_info,
    }
    (sequence_dir / "meta" / "sequence_meta.json").write_text(json.dumps(sequence_meta, indent=2), encoding="utf-8")
    return sequence_meta


def _infer_triplets(
    *,
    graspxl_root: Path,
    cache_root: Path,
    render_root: Path,
    max_shards: int | None,
) -> list[tuple[Path, Path, Path]]:
    triplets = []
    for shard_dir in _list_shard_dirs(graspxl_root, max_shards=max_shards):
        cache_dir = Path(cache_root) / shard_dir.name
        render_dir = Path(render_root) / shard_dir.name
        if cache_dir.is_dir() and render_dir.is_dir():
            triplets.append((shard_dir, cache_dir, render_dir))
    return triplets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert rendered ForeHOI sequences into raw Pi3X-style dataset folders.")
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--render-dir", type=Path, default=None)
    parser.add_argument("--graspxl-root", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--render-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--copy-assets", action="store_true", help="Copy frame assets instead of symlinking them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.shard_dir is not None:
        if args.cache_dir is None or args.render_dir is None:
            raise SystemExit("--cache-dir and --render-dir are required when --shard-dir is provided")
        triplets = [(Path(args.shard_dir), Path(args.cache_dir), Path(args.render_dir))]
    else:
        if args.graspxl_root is None or args.cache_root is None or args.render_root is None:
            raise SystemExit(
                "Batch mode requires --graspxl-root, --cache-root, and --render-root"
            )
        triplets = _infer_triplets(
            graspxl_root=Path(args.graspxl_root),
            cache_root=Path(args.cache_root),
            render_root=Path(args.render_root),
            max_shards=args.max_shards,
        )

    exported = []
    skipped = []
    for shard_dir, cache_dir, render_dir in triplets:
        mask_ok, detail = _check_mask_quality(render_dir)
        if not mask_ok:
            print(f"[SKIP] {shard_dir.name}: {detail}")
            skipped.append({"sequence_name": shard_dir.name, "reason": detail})
            continue

        try:
            exported.append(
                _export_sequence(
                    shard_dir=shard_dir,
                    cache_dir=cache_dir,
                    render_dir=render_dir,
                    output_root=output_root,
                    copy_assets=bool(args.copy_assets),
                )
            )
        except RuntimeError as exc:
            print(f"[SKIP] {shard_dir.name}: {exc}")
            skipped.append({"sequence_name": shard_dir.name, "reason": str(exc)})

    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"sequences": exported, "skipped": skipped}, indent=2), encoding="utf-8"
    )
    print(f"exported_sequence_count {len(exported)}")
    print(f"skipped_sequence_count {len(skipped)}")
    print(f"manifest_path {manifest_path}")


if __name__ == "__main__":
    main()
