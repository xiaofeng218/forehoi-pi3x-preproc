from pathlib import Path

import cv2
import numpy as np

REFLECTION_MATRIX = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(axis_angle.astype(np.float32))[0].astype(np.float32)


def matrix_to_axis_angle(matrix: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(matrix.astype(np.float32))[0].reshape(3).astype(np.float32)


def mirror_axis_angle(axis_angle: np.ndarray) -> np.ndarray:
    rotation = axis_angle_to_matrix(axis_angle)
    mirrored = REFLECTION_MATRIX @ rotation @ REFLECTION_MATRIX
    return matrix_to_axis_angle(mirrored)


def mirror_hand_pose(hand_pose: np.ndarray) -> np.ndarray:
    mirrored_joints = [
        mirror_axis_angle(hand_pose[i : i + 3])
        for i in range(0, int(hand_pose.shape[0]), 3)
    ]
    return np.concatenate(mirrored_joints, axis=0).astype(np.float32)


def mirror_raw_translation(trans: np.ndarray) -> np.ndarray:
    mirrored = trans.astype(np.float32).copy()
    mirrored[0] *= -1.0
    return mirrored


def load_hand_motion(shard_dir: Path, handedness: str = "right") -> dict:
    if handedness not in {"right", "left"}:
        raise ValueError(f"Unsupported handedness: {handedness}")
    metadata = np.load(shard_dir / "metadata.npy", allow_pickle=True).item()
    hand = metadata["right_hand"]
    right_motion = {
        "global_rot": hand["rot"].astype(np.float32),
        "hand_pose": hand["pose"].astype(np.float32),
        "trans": hand["trans"].astype(np.float32),
        "handedness": "right",
    }
    if handedness == "right":
        return right_motion

    return {
        "global_rot": np.stack([mirror_axis_angle(rot) for rot in right_motion["global_rot"]]).astype(np.float32),
        "hand_pose": np.stack([mirror_hand_pose(pose) for pose in right_motion["hand_pose"]]).astype(np.float32),
        "trans": np.stack([mirror_raw_translation(trans) for trans in right_motion["trans"]]).astype(np.float32),
        "handedness": "left",
    }
