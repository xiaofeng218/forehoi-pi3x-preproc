#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hand_io import MANO_TO_WORLD_SCALE, get_mano_layer
from textured_mesh_io import (
    DEFAULT_HAND_TEXTURE_MAX_SIZE,
    choose_hand_texture,
    expand_hand_vertices_for_template,
    get_hand_template_obj,
    load_hand_template_mesh,
    load_image_array,
)


def _set_frame_time(rr, frame_idx: int) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time("frame", sequence=int(frame_idx))
        return
    rr.set_time_sequence("frame", int(frame_idx))


def _load_sequence_bundle(sequence_dir: Path) -> dict:
    sequence_dir = Path(sequence_dir)
    meta_dir = sequence_dir / "meta"
    sequence_meta = json.loads((meta_dir / "sequence_meta.json").read_text(encoding="utf-8"))
    rgb_paths = sorted((sequence_dir / "rgb").glob("frame_*.png"))
    depth_paths = sorted((sequence_dir / "depth").glob("frame_*.npy"))
    mask_paths = sorted((sequence_dir / "mask").glob("frame_*.png"))
    frame_count = len(rgb_paths)
    if len(depth_paths) != frame_count:
        raise RuntimeError(f"Inconsistent frame counts: depth={len(depth_paths)} vs rgb={frame_count}")
    if len(mask_paths) != frame_count:
        raise RuntimeError(f"Inconsistent frame counts: mask={len(mask_paths)} vs rgb={frame_count}")

    meta = np.load(meta_dir / "meta.npz")

    return {
        "sequence_dir": sequence_dir,
        "sequence_meta": sequence_meta,
        "frame_count": frame_count,
        "rgb_paths": rgb_paths,
        "depth_paths": depth_paths,
        "mask_paths": mask_paths,
        "camera_intrinsics": meta["camera_intrinsics"].astype(np.float32),
        "camera_pose": meta["camera_pose"].astype(np.float32),
        "hand_pose_mano": meta["hand_pose_mano"].astype(np.float32),
        "hand_transl_cam": meta["hand_transl_cam"].astype(np.float32),
        "hand_joints_3d_cam": meta["hand_joints_3d_cam"].astype(np.float32),
        "hand_mano_betas": meta["hand_mano_betas"].astype(np.float32),
        "object_pose_obj2cam": meta["object_pose_obj2cam"].astype(np.float32),
        "hand_valid": meta["hand_valid"].astype(bool),
        "object_valid": meta["object_valid"].astype(bool),
    }


def _load_object_meshes_from_cache(object_parts_root: Path, object_key: str) -> list[dict]:
    parts_dir = object_parts_root / object_key
    if not parts_dir.is_dir():
        raise FileNotFoundError(f"Object parts directory not found: {parts_dir}")
    manifest = json.loads((parts_dir / "manifest.json").read_text(encoding="utf-8"))
    parts = manifest["parts"] if isinstance(manifest, dict) and "parts" in manifest else manifest
    meshes = []
    for part_meta in parts:
        part_dir = parts_dir / part_meta["key"]
        uvs = np.load(part_dir / "vertex_texcoords.npy").astype(np.float32)
        uvs[:, 1] = 1.0 - uvs[:, 1]  # flip v: GLB uses OpenGL convention, rerun uses top-left origin
        meshes.append({
            "name": part_meta["name"],
            "vertex_positions_local": np.load(part_dir / "vertex_positions_local.npy").astype(np.float32),
            "triangle_indices": np.load(part_dir / "triangle_indices.npy").astype(np.int32),
            "vertex_texcoords": uvs,
            "albedo_texture": np.asarray(Image.open(part_dir / part_meta["texture_file"]).convert("RGBA")),
        })
    return meshes


def _backproject_depth_rgb(depth: np.ndarray, rgb: np.ndarray, intrinsics: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    depth = np.asarray(depth, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    sampled_depth = depth[::stride, ::stride]
    sampled_rgb = rgb[::stride, ::stride]
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0.0) & (sampled_depth < 1e9)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    v_coords, u_coords = np.indices(sampled_depth.shape, dtype=np.float32)
    u_coords = u_coords * float(stride)
    v_coords = v_coords * float(stride)
    depth_valid = sampled_depth[valid]
    x = (u_coords[valid] - intrinsics[0, 2]) * depth_valid / intrinsics[0, 0]
    y = (v_coords[valid] - intrinsics[1, 2]) * depth_valid / intrinsics[1, 1]
    z = depth_valid
    points = np.stack([x, y, z], axis=-1).astype(np.float32)
    colors = sampled_rgb[valid].reshape(-1, 3).astype(np.uint8)
    return points, colors


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image) > 0


def _reconstruct_hand_vertices_cam(
    *,
    pose_mano: np.ndarray,
    transl_cam: np.ndarray,
    mano_betas: np.ndarray,
    mano_side: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    mano_layer = get_mano_layer(side=mano_side)
    pose_tensor = torch.from_numpy(np.asarray(pose_mano, dtype=np.float32)).unsqueeze(0)
    betas_tensor = torch.from_numpy(np.asarray(mano_betas, dtype=np.float32)).unsqueeze(0)
    verts, joints = mano_layer(pose_tensor, th_betas=betas_tensor)
    verts_cam = verts[0].detach().cpu().numpy().astype(np.float32) * MANO_TO_WORLD_SCALE
    joints_cam = joints[0].detach().cpu().numpy().astype(np.float32) * MANO_TO_WORLD_SCALE
    transl_cam = np.asarray(transl_cam, dtype=np.float32).reshape(1, 3)
    return (verts_cam + transl_cam).astype(np.float32), (joints_cam + transl_cam).astype(np.float32)


def _log_static_object_meshes(rr, object_meshes: list[dict]) -> None:
    for mesh in object_meshes:
        rr.log(
            f"camera/object/{mesh['name']}",
            rr.Mesh3D(
                vertex_positions=mesh["vertex_positions_local"],
                triangle_indices=mesh["triangle_indices"],
                vertex_texcoords=mesh["vertex_texcoords"],
                albedo_texture=mesh["albedo_texture"],
            ),
            static=True,
        )


def export_sequence_to_rrd(
    *,
    sequence_dir: Path,
    objaverse_root: Path,
    output_rrd: Path,
    max_frames: int | None = None,
    hand_texture_seed: int | None = None,
    hand_texture_max_size: int | None = DEFAULT_HAND_TEXTURE_MAX_SIZE,
    point_stride: int = 2,
) -> dict:
    import rerun as rr

    bundle = _load_sequence_bundle(sequence_dir)
    frame_count = bundle["frame_count"] if max_frames is None else min(bundle["frame_count"], int(max_frames))
    sequence_meta = bundle["sequence_meta"]
    mano_side = str(sequence_meta["mano_side"])
    hand_template = load_hand_template_mesh(get_hand_template_obj(mano_side))
    hand_texture_path = choose_hand_texture(random_seed=hand_texture_seed)
    hand_texture = load_image_array(hand_texture_path, max_size=hand_texture_max_size)

    cache_dir = Path(sequence_meta["cache_dir"])
    default_parts_root = cache_dir.parents[1] / "object_parts"
    object_parts_root = Path(sequence_meta.get("object_parts_root", default_parts_root))
    object_key = str(sequence_meta["objaverse_asset_key"])
    object_meshes = _load_object_meshes_from_cache(object_parts_root, object_key)

    rr.init(f"pi3x_raw_{sequence_dir.name}", spawn=False)
    rr.save(str(output_rrd))
    _log_static_object_meshes(rr, object_meshes)

    for frame_idx in range(frame_count):
        _set_frame_time(rr, frame_idx)
        rgb = _load_rgb(bundle["rgb_paths"][frame_idx])
        depth = np.load(bundle["depth_paths"][frame_idx]).astype(np.float32)
        merged = _load_mask(bundle["mask_paths"][frame_idx])
        hand_mask = ((merged >= 127) & (merged < 255)).astype(np.uint8) * 255
        object_mask = (merged == 255).astype(np.uint8) * 255
        points, colors = _backproject_depth_rgb(
            depth=depth,
            rgb=rgb,
            intrinsics=bundle["camera_intrinsics"],
            stride=point_stride,
        )
        if points.shape[0] > 0:
            rr.log("camera/points", rr.Points3D(positions=points, colors=colors))
        else:
            rr.log("camera/points", rr.Clear(recursive=False))

        rr.log("frames/rgb", rr.Image(rgb))
        rr.log("frames/hand_mask", rr.SegmentationImage(hand_mask.astype(np.uint8)))
        rr.log("frames/object_mask", rr.SegmentationImage(object_mask.astype(np.uint8)))

        if bool(bundle["hand_valid"][frame_idx]):
            hand_vertices_cam, hand_joints_cam = _reconstruct_hand_vertices_cam(
                pose_mano=bundle["hand_pose_mano"][frame_idx],
                transl_cam=bundle["hand_transl_cam"][frame_idx],
                mano_betas=bundle["hand_mano_betas"],
                mano_side=mano_side,
            )
            hand_mesh_vertices = expand_hand_vertices_for_template(hand_vertices_cam, hand_template)
            rr.log(
                "camera/hand",
                rr.Mesh3D(
                    vertex_positions=hand_mesh_vertices,
                    triangle_indices=hand_template["triangle_indices"],
                    vertex_texcoords=hand_template["vertex_texcoords"],
                    albedo_texture=hand_texture,
                ),
            )
            rr.log("camera/hand_joints", rr.Points3D(positions=hand_joints_cam))
        else:
            rr.log("camera/hand", rr.Clear(recursive=False))
            rr.log("camera/hand_joints", rr.Clear(recursive=False))

        if bool(bundle["object_valid"][frame_idx]):
            pose_obj2cam = np.asarray(bundle["object_pose_obj2cam"][frame_idx], dtype=np.float32)
            rotation = pose_obj2cam[:3, :3].astype(np.float32)
            translation = pose_obj2cam[:3, 3].astype(np.float32)
            for mesh in object_meshes:
                rr.log(
                    f"camera/object/{mesh['name']}",
                    rr.Transform3D(mat3x3=rotation.tolist(), translation=translation.tolist()),
                )
        else:
            for mesh in object_meshes:
                rr.log(f"camera/object/{mesh['name']}", rr.Clear(recursive=False))

    return {
        "sequence_dir": str(sequence_dir),
        "output_rrd": str(output_rrd),
        "frame_count": int(frame_count),
        "hand_texture_path": str(hand_texture_path),
        "object_mesh_count": len(object_meshes),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a Pi3X raw sequence as an .rrd file.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--objaverse-root", type=Path, default=SCRIPT_DIR.parent / "objaverse_assets")
    parser.add_argument("--output-rrd", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument("--hand-texture-seed", type=int, default=None)
    parser.add_argument("--hand-texture-max-size", type=int, default=DEFAULT_HAND_TEXTURE_MAX_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_sequence_to_rrd(
        sequence_dir=args.sequence_dir,
        objaverse_root=args.objaverse_root,
        output_rrd=args.output_rrd,
        max_frames=args.max_frames,
        hand_texture_seed=args.hand_texture_seed,
        hand_texture_max_size=args.hand_texture_max_size,
        point_stride=args.point_stride,
    )


if __name__ == "__main__":
    main()
