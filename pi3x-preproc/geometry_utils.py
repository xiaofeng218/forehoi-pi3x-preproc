import numpy as np


def make_transform(translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(translation, dtype=np.float32)
    return transform


def make_z_rotation(yaw_rad: float) -> np.ndarray:
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return transform


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def compute_global_bbox(vertex_sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not vertex_sets:
        raise ValueError("vertex_sets must not be empty")
    merged = np.concatenate([verts.astype(np.float32) for verts in vertex_sets], axis=0)
    return merged.min(axis=0).astype(np.float32), merged.max(axis=0).astype(np.float32)
