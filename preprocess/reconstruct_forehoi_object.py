import argparse
from pathlib import Path

import cv2
import numpy as np

OBJECT_LOCAL_TO_POSE_BASIS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)
WORLD_REFLECTION_MATRIX = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)


def load_object_data(shard_dir: Path) -> tuple[str, dict]:
    metadata = np.load(shard_dir / "metadata.npy", allow_pickle=True).item()
    object_keys = sorted(key for key in metadata.keys() if key != "right_hand")
    if len(object_keys) != 1:
        raise ValueError(f"Expected exactly one object key, found {object_keys}")
    object_key = object_keys[0]
    return object_key, metadata[object_key]


def load_obj_geometry(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
    with obj_path.open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                verts.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                tri = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:4]]
                faces.append(tuple(tri))
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def object_pose_from_metadata(rot: np.ndarray, trans: np.ndarray, handedness: str = "right") -> np.ndarray:
    if handedness not in {"right", "left"}:
        raise ValueError(f"Unsupported handedness: {handedness}")
    pose = np.eye(4, dtype=np.float32)
    rotation = cv2.Rodrigues(rot.astype(np.float32))[0].astype(np.float32)
    if handedness == "left":
        rotation = WORLD_REFLECTION_MATRIX @ rotation @ WORLD_REFLECTION_MATRIX
        trans = trans.astype(np.float32).copy()
        trans[0] *= -1.0
    pose[:3, :3] = rotation
    pose[:3, 3] = np.array([trans[0], -trans[2], trans[1]], dtype=np.float32)
    return pose


def map_object_points_to_pose_basis(verts: np.ndarray) -> np.ndarray:
    return (verts @ OBJECT_LOCAL_TO_POSE_BASIS.T).astype(np.float32)


def mirror_world_points(points: np.ndarray) -> np.ndarray:
    mirrored = points.astype(np.float32).copy()
    mirrored[:, 0] *= -1.0
    return mirrored


def apply_pose(verts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return (verts @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def reconstruct_object_frame(shard_dir: Path, frame_idx: int, handedness: str = "right") -> dict:
    object_key, object_data = load_object_data(shard_dir)
    verts, faces = load_obj_geometry(shard_dir / "object_mesh.obj")
    verts = map_object_points_to_pose_basis(verts)
    if handedness == "left":
        verts = mirror_world_points(verts)
    pose = object_pose_from_metadata(
        object_data["rot"][frame_idx],
        object_data["trans"][frame_idx],
        handedness=handedness,
    )
    transformed = apply_pose(verts, pose)
    return {
        "object_key": object_key,
        "verts": transformed,
        "faces": faces,
        "pose": pose,
        "handedness": handedness,
    }


def write_obj(obj_path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    with obj_path.open("w") as handle:
        for x, y, z in verts:
            handle.write(f"v {x} {y} {z}\n")
        for a, b, c in faces:
            handle.write(f"f {a + 1} {b + 1} {c + 1}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out-obj", type=Path, default=None)
    parser.add_argument("--handedness", choices=("right", "left"), default="right")
    args = parser.parse_args()
    obj = reconstruct_object_frame(args.shard_dir, args.frame, handedness=args.handedness)
    print("verts", obj["verts"].shape)
    print("faces", obj["faces"].shape)
    print("translation", obj["pose"][:3, 3].tolist())
    if args.out_obj is not None:
        write_obj(args.out_obj, obj["verts"], obj["faces"])
        print(f"wrote {args.out_obj}")


if __name__ == "__main__":
    main()
