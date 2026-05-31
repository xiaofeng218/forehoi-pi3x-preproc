from pathlib import Path

import cv2
import numpy as np
import torch

from manopth.manolayer import ManoLayer


REPO_ROOT = Path(__file__).resolve().parent.parent
MANO_TO_WORLD_SCALE = 0.001
HAND_LOCAL_TO_WORLD_BASIS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)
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
    metadata = np.load(Path(shard_dir) / "metadata.npy", allow_pickle=True).item()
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


def build_mano_pose(global_rot: np.ndarray, hand_pose: np.ndarray) -> np.ndarray:
    return np.concatenate([global_rot, hand_pose], axis=0).astype(np.float32)


def get_mano_layer(side: str = "right") -> ManoLayer:
    return ManoLayer(
        mano_root=str(REPO_ROOT / "manopth" / "mano"),
        use_pca=False,
        side=side,
        flat_hand_mean=False,
    )


def map_translation_to_world(trans: np.ndarray) -> np.ndarray:
    return np.array([trans[0], -trans[2], trans[1]], dtype=np.float32)


def map_hand_points_to_world_basis(points: np.ndarray) -> np.ndarray:
    return (points @ HAND_LOCAL_TO_WORLD_BASIS.T).astype(np.float32)


def reconstruct_hand_frame(shard_dir: Path, frame_idx: int, handedness: str = "right") -> dict:
    motion = load_hand_motion(shard_dir, handedness=handedness)
    mano_pose = build_mano_pose(
        motion["global_rot"][frame_idx],
        motion["hand_pose"][frame_idx],
    )
    mano_layer = get_mano_layer(side=handedness)
    pose_tensor = torch.from_numpy(mano_pose).unsqueeze(0)
    verts, joints = mano_layer(pose_tensor)
    verts_local = verts[0].detach().cpu().numpy().astype(np.float32) * MANO_TO_WORLD_SCALE
    joints_local = joints[0].detach().cpu().numpy().astype(np.float32) * MANO_TO_WORLD_SCALE
    verts_local = map_hand_points_to_world_basis(verts_local)
    joints_local = map_hand_points_to_world_basis(joints_local)
    world_trans = map_translation_to_world(motion["trans"][frame_idx])
    return {
        "verts": verts_local,
        "joints": joints_local,
        "verts_world": verts_local + world_trans,
        "joints_world": joints_local + world_trans,
        "faces": mano_layer.th_faces.detach().cpu().numpy().astype(np.int32),
        "trans": motion["trans"][frame_idx].copy(),
        "world_trans": world_trans,
        "mano_pose": mano_pose,
        "global_rot": motion["global_rot"][frame_idx].copy(),
        "hand_pose": motion["hand_pose"][frame_idx].copy(),
        "handedness": handedness,
    }
