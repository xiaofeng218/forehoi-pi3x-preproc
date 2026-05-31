import argparse
import shutil
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (REPO_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preprocess.reconstruct_forehoi_hand import reconstruct_hand_frame

TEMPLATE_DIR = REPO_ROOT / "DART" / "postprocess" / "extra_data" / "hand_mesh"
TEMPLATE_OBJ = TEMPLATE_DIR / "hand.obj"
TEMPLATE_MTL = TEMPLATE_DIR / "hand.mtl"
TEMPLATE_TEXTURE = TEMPLATE_DIR / "hand_texture.png"


def replace_vertex_positions(template_obj: Path, verts, out_obj: Path) -> None:
    vert_index = 0
    lines = []
    with template_obj.open("r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                x, y, z = verts[vert_index]
                lines.append(f"v {x} {y} {z}\n")
                vert_index += 1
            elif line.startswith("mtllib "):
                lines.append("mtllib hand.mtl\n")
            else:
                lines.append(line)
    if vert_index != len(verts):
        raise ValueError(f"Expected {len(verts)} template vertices, wrote {vert_index}")
    out_obj.write_text("".join(lines))


def export_textured_hand_frame(
    shard_dir: Path,
    frame_idx: int,
    out_dir: Path,
    handedness: str = "right",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    hand = reconstruct_hand_frame(shard_dir, frame_idx, handedness=handedness)
    obj_path = out_dir / "hand.obj"
    mtl_path = out_dir / "hand.mtl"
    texture_path = out_dir / "hand_texture.png"

    replace_vertex_positions(TEMPLATE_OBJ, hand["verts"], obj_path)
    shutil.copyfile(TEMPLATE_MTL, mtl_path)
    shutil.copyfile(TEMPLATE_TEXTURE, texture_path)
    return {
        "obj_path": obj_path,
        "mtl_path": mtl_path,
        "texture_path": texture_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--handedness", choices=("right", "left"), default="right")
    args = parser.parse_args()
    outputs = export_textured_hand_frame(args.shard_dir, args.frame, args.out_dir, handedness=args.handedness)
    for key, value in outputs.items():
        print(key, value)


if __name__ == "__main__":
    main()
