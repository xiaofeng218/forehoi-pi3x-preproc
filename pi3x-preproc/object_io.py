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
    metadata = np.load(Path(shard_dir) / "metadata.npy", allow_pickle=True).item()
    object_keys = sorted(key for key in metadata.keys() if key != "right_hand")
    if len(object_keys) != 1:
        raise ValueError(f"Expected exactly one object key, found {object_keys}")
    object_key = object_keys[0]
    return object_key, metadata[object_key]


def load_obj_geometry(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
    with Path(obj_path).open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                verts.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                tri = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:4]]
                faces.append(tuple(tri))
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def map_object_points_to_pose_basis(verts: np.ndarray) -> np.ndarray:
    return (np.asarray(verts, dtype=np.float32) @ OBJECT_LOCAL_TO_POSE_BASIS.T).astype(np.float32)


def mirror_world_points(points: np.ndarray) -> np.ndarray:
    mirrored = np.asarray(points, dtype=np.float32).copy()
    mirrored[:, 0] *= -1.0
    return mirrored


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
