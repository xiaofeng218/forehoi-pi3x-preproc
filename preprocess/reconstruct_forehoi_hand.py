import sys
import argparse
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (REPO_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preprocess.forehoi_mano_bridge import load_hand_motion

from manopth.manolayer import ManoLayer  # noqa: E402

MANO_TO_WORLD_SCALE = 0.001
HAND_LOCAL_TO_WORLD_BASIS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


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

    hand = reconstruct_hand_frame(args.shard_dir, args.frame, handedness=args.handedness)
    print("verts", hand["verts"].shape)
    print("joints", hand["joints"].shape)
    if args.out_obj is not None:
        write_obj(args.out_obj, hand["verts"], hand["faces"])
        print(f"wrote {args.out_obj}")


if __name__ == "__main__":
    main()
