#!/usr/bin/env python3
import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import rerun as rr
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
DART_ROOT = ROOT_DIR / "DART"
for path in (ROOT_DIR, DART_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preprocess.forehoi_mano_bridge import load_hand_motion, mirror_axis_angle
from preprocess.reconstruct_forehoi_hand import reconstruct_hand_frame
from preprocess.reconstruct_forehoi_object import (
    load_obj_geometry,
    load_object_data,
    mirror_world_points,
    map_object_points_to_pose_basis,
    object_pose_from_metadata,
    reconstruct_object_frame,
)

HAND_TEMPLATE_DIR = DART_ROOT / "postprocess" / "extra_data" / "hand_mesh"
HAND_TEMPLATE_OBJ = HAND_TEMPLATE_DIR / "hand.obj"
HAND_TEXTURE_CANDIDATES = sorted(
    p for p in (DART_ROOT / "texture&accessories" / "basic").rglob("*.png")
    if "_demo" not in p.name
)
DEFAULT_HAND_TEXTURE_MAX_SIZE = 1024


def load_image_array(image_path: Path, max_size: int | None = None) -> np.ndarray:
    image = Image.open(image_path).convert("RGBA")
    if max_size is not None:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return np.asarray(image)


def choose_hand_texture(random_seed: int | None = None) -> Path:
    if not HAND_TEXTURE_CANDIDATES:
        raise FileNotFoundError(f"No hand textures found in {HAND_TEMPLATE_DIR}")
    rng = random.Random(random_seed)
    return rng.choice(HAND_TEXTURE_CANDIDATES)


def get_hand_template_obj(handedness: str) -> Path:
    if handedness in {"right", "left"}:
        return HAND_TEMPLATE_OBJ
    raise ValueError(f"Unsupported handedness: {handedness}")


def load_hand_template_mesh(template_obj: Path) -> dict:
    positions = []
    texcoords = []
    triangles = []
    expanded_pos_indices = []
    expanded_texcoords = []

    with template_obj.open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                positions.append((float(x), float(y), float(z)))
            elif line.startswith("vt "):
                _, u, v = line.split()[:3]
                texcoords.append((float(u), 1.0 - float(v)))
            elif line.startswith("f "):
                face = []
                for token in line.split()[1:4]:
                    parts = token.split("/")
                    pos_idx = int(parts[0]) - 1
                    tex_idx = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else pos_idx
                    expanded_pos_indices.append(pos_idx)
                    expanded_texcoords.append(texcoords[tex_idx])
                    face.append(len(expanded_pos_indices) - 1)
                triangles.append(tuple(face))

    return {
        "pos_indices": np.asarray(expanded_pos_indices, dtype=np.int32),
        "vertex_texcoords": np.asarray(expanded_texcoords, dtype=np.float32),
        "triangle_indices": np.asarray(triangles, dtype=np.uint32),
        "vertex_count": len(positions),
    }


def build_textured_hand_mesh(
    shard_dir: Path,
    frame_idx: int,
    hand_texture_image: np.ndarray,
    template: dict,
    handedness: str = "right",
) -> dict:
    hand = reconstruct_hand_frame(shard_dir, frame_idx, handedness=handedness)
    if hand["verts"].shape[0] != template["vertex_count"]:
        raise ValueError(
            f"Hand vertex count mismatch: {hand['verts'].shape[0]} vs {template['vertex_count']}"
        )
    expanded_positions = hand["verts_world"][template["pos_indices"]]
    return {
        "vertex_positions": expanded_positions.astype(np.float32),
        "triangle_indices": template["triangle_indices"],
        "vertex_texcoords": template["vertex_texcoords"],
        "albedo_texture": hand_texture_image,
    }


def make_flat_texture_from_rgba(color: np.ndarray) -> np.ndarray:
    return np.asarray(color, dtype=np.uint8).reshape(1, 1, 4)


def compute_bbox_transform(source_vertices: np.ndarray, target_vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_min = source_vertices.min(axis=0)
    source_max = source_vertices.max(axis=0)
    target_min = target_vertices.min(axis=0)
    target_max = target_vertices.max(axis=0)
    source_center = (source_min + source_max) * 0.5
    target_center = (target_min + target_max) * 0.5
    source_extent = source_max - source_min
    target_extent = target_max - target_min
    scale = float(np.mean(target_extent / source_extent))
    return source_center.astype(np.float32), (target_center.astype(np.float32), scale)


def load_objaverse_textured_meshes(
    objaverse_asset_path: Path,
    target_object_mesh_path: Path,
    handedness: str = "right",
) -> list[dict]:
    scene = trimesh.load(objaverse_asset_path, force="scene")
    target_vertices, _ = load_obj_geometry(target_object_mesh_path)

    source_mesh_vertices = []
    per_node_geometry = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        local_vertices = np.asarray(geometry.vertices, dtype=np.float32)
        transform = np.asarray(transform, dtype=np.float32)
        transformed = (
            np.c_[local_vertices, np.ones(len(local_vertices), dtype=np.float32)] @ transform.T
        )[:, :3]
        source_mesh_vertices.append(transformed)
        per_node_geometry.append((node_name, geometry_name, geometry, transformed))

    source_vertices = np.vstack(source_mesh_vertices)
    source_center, (target_center, scale) = compute_bbox_transform(source_vertices, target_vertices)

    meshes = []
    for node_name, geometry_name, geometry, transformed in per_node_geometry:
        aligned_vertices = ((transformed - source_center) * scale + target_center).astype(np.float32)
        aligned_vertices = map_object_points_to_pose_basis(aligned_vertices)
        if handedness == "left":
            aligned_vertices = mirror_world_points(aligned_vertices)
        visual = geometry.visual
        material = getattr(visual, "material", None)
        color = getattr(material, "main_color", None)
        if color is None:
            color = getattr(material, "baseColorFactor", [200, 200, 200, 255])
        uv = getattr(visual, "uv", None)
        if uv is None:
            uv = np.zeros((len(aligned_vertices), 2), dtype=np.float32)
        meshes.append(
            {
                "name": f"{node_name}_{geometry_name}",
                "vertex_positions_local": aligned_vertices,
                "triangle_indices": np.asarray(geometry.faces, dtype=np.uint32),
                "vertex_texcoords": np.asarray(uv, dtype=np.float32),
                "albedo_texture": make_flat_texture_from_rgba(np.asarray(color, dtype=np.uint8)),
            }
        )
    return meshes


def export_textured_shard_to_rrd(
    shard_dir: Path,
    objaverse_asset_path: Path,
    out_path: Path,
    max_frames: int | None = None,
    random_seed: int | None = None,
    hand_texture_max_size: int | None = DEFAULT_HAND_TEXTURE_MAX_SIZE,
    handedness: str = "right",
) -> dict:
    _, object_data = load_object_data(shard_dir)
    frame_count = int(object_data["trans"].shape[0])
    if max_frames is not None:
        frame_count = min(frame_count, max_frames)

    hand_template = load_hand_template_mesh(get_hand_template_obj(handedness))
    hand_texture_path = choose_hand_texture(random_seed=random_seed)
    hand_texture_image = load_image_array(hand_texture_path, max_size=hand_texture_max_size)
    object_meshes = load_objaverse_textured_meshes(
        objaverse_asset_path,
        shard_dir / "object_mesh.obj",
        handedness=handedness,
    )

    recording = rr.RecordingStream("forehoi_textured_hand_object")
    recording.save(out_path)

    for mesh in object_meshes:
        rr.log(
            f"world/object/{mesh['name']}",
            rr.Mesh3D(
                vertex_positions=mesh["vertex_positions_local"],
                triangle_indices=mesh["triangle_indices"],
                vertex_texcoords=mesh["vertex_texcoords"],
                albedo_texture=mesh["albedo_texture"],
            ),
            static=True,
            recording=recording,
        )

    for frame_idx in range(frame_count):
        rr.set_time("frame", sequence=frame_idx, recording=recording)
        hand_mesh = build_textured_hand_mesh(
            shard_dir=shard_dir,
            frame_idx=frame_idx,
            hand_texture_image=hand_texture_image,
            template=hand_template,
            handedness=handedness,
        )
        rr.log(
            "world/hand",
            rr.Mesh3D(
                vertex_positions=hand_mesh["vertex_positions"],
                triangle_indices=hand_mesh["triangle_indices"],
                vertex_texcoords=hand_mesh["vertex_texcoords"],
                albedo_texture=hand_mesh["albedo_texture"],
            ),
            recording=recording,
        )

        pose = object_pose_from_metadata(
            object_data["rot"][frame_idx],
            object_data["trans"][frame_idx],
            handedness=handedness,
        )
        rotation = pose[:3, :3].astype(np.float32)
        translation = pose[:3, 3].astype(np.float32)
        for mesh in object_meshes:
            rr.log(
                f"world/object/{mesh['name']}",
                rr.Transform3D(mat3x3=rotation, translation=translation),
                recording=recording,
            )

    return {
        "hand_texture_path": hand_texture_path,
        "hand_texture_size": tuple(hand_texture_image.shape[:2]),
        "hand_mesh_static": False,
        "object_mesh_count": len(object_meshes),
        "object_meshes_static": True,
        "handedness": handedness,
        "out_path": out_path,
    }


def export_shard_to_rrd(
    shard_dir: Path,
    out_path: Path,
    max_frames: int | None = None,
    handedness: str = "right",
) -> dict:
    _, object_data = load_object_data(shard_dir)
    frame_count = int(object_data["trans"].shape[0])
    if max_frames is not None:
        frame_count = min(frame_count, max_frames)

    recording = rr.RecordingStream("forehoi_hand_object")
    recording.save(out_path)
    for frame_idx in range(frame_count):
        rr.set_time("frame", sequence=frame_idx, recording=recording)

        hand = reconstruct_hand_frame(shard_dir, frame_idx, handedness=handedness)
        obj = reconstruct_object_frame(shard_dir, frame_idx, handedness=handedness)
        rr.log(
            "world/hand",
            rr.Mesh3D(vertex_positions=hand["verts_world"], triangle_indices=hand["faces"]),
            recording=recording,
        )
        rr.log(
            "world/object",
            rr.Mesh3D(vertex_positions=obj["verts"], triangle_indices=obj["faces"]),
            recording=recording,
        )

    return {"out_path": out_path, "frame_count": frame_count, "handedness": handedness}


def export_training_targets(
    shard_dir: Path,
    out_path: Path,
    max_frames: int | None = None,
    handedness: str = "right",
) -> dict:
    hand_motion = load_hand_motion(shard_dir, handedness=handedness)
    _, object_data = load_object_data(shard_dir)

    frame_count = int(min(hand_motion["trans"].shape[0], object_data["trans"].shape[0]))
    if max_frames is not None:
        frame_count = min(frame_count, max_frames)

    object_rot = object_data["rot"][:frame_count].astype(np.float32).copy()
    object_trans = object_data["trans"][:frame_count].astype(np.float32).copy()
    if handedness == "left":
        object_rot = np.stack([mirror_axis_angle(rot) for rot in object_rot]).astype(np.float32)
        object_trans[:, 0] *= -1.0

    payload = {
        "handedness": np.asarray(handedness),
        "global_rot": hand_motion["global_rot"][:frame_count].astype(np.float32),
        "hand_pose": hand_motion["hand_pose"][:frame_count].astype(np.float32),
        "trans": hand_motion["trans"][:frame_count].astype(np.float32),
        "object_rot": object_rot,
        "object_trans": object_trans,
    }
    np.savez(out_path, **payload)
    return {"out_path": out_path, "frame_count": frame_count, "handedness": handedness}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("textured_rrd", "rrd", "training_targets"), default="textured_rrd")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--objaverse-asset", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--hand-texture-max-size", type=int, default=DEFAULT_HAND_TEXTURE_MAX_SIZE)
    parser.add_argument("--handedness", choices=("right", "left"), default="right")
    args = parser.parse_args()

    if args.mode == "textured_rrd":
        if args.objaverse_asset is None:
            raise SystemExit("--objaverse-asset is required for --mode textured_rrd")
        result = export_textured_shard_to_rrd(
            shard_dir=args.shard_dir,
            objaverse_asset_path=args.objaverse_asset,
            out_path=args.out,
            max_frames=args.max_frames,
            random_seed=args.random_seed,
            hand_texture_max_size=args.hand_texture_max_size,
            handedness=args.handedness,
        )
    elif args.mode == "rrd":
        result = export_shard_to_rrd(
            shard_dir=args.shard_dir,
            out_path=args.out,
            max_frames=args.max_frames,
            handedness=args.handedness,
        )
    else:
        result = export_training_targets(
            shard_dir=args.shard_dir,
            out_path=args.out,
            max_frames=args.max_frames,
            handedness=args.handedness,
        )

    print(f"wrote {result['out_path']}")
    print(f"handedness {result['handedness']}")
    if "frame_count" in result:
        print(f"frame_count {result['frame_count']}")
    if "hand_texture_path" in result:
        print(f"hand_texture_path {result['hand_texture_path']}")
        print(f"hand_texture_size {result['hand_texture_size']}")
        print(f"hand_mesh_static {result['hand_mesh_static']}")
        print(f"object_mesh_count {result['object_mesh_count']}")
        print(f"object_meshes_static {result['object_meshes_static']}")


if __name__ == "__main__":
    main()
