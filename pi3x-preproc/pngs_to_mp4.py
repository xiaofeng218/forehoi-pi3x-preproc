#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a directory of PNG frames into an MP4 video.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing PNG frames.")
    parser.add_argument("--output", type=Path, required=True, help="Output MP4 file path.")
    parser.add_argument("--fps", type=int, default=24, help="Output frames per second.")
    return parser.parse_args(argv)


def collect_png_paths(input_dir: Path) -> list[Path]:
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    paths = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png")
    if not paths:
        raise ValueError(f"No PNG files found in {input_dir}")
    return paths


def load_frames(paths: list[Path]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    expected_size: tuple[int, int] | None = None
    for path in paths:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
            if expected_size is None:
                expected_size = rgb_image.size
            elif rgb_image.size != expected_size:
                raise ValueError("All PNG frames must have the same dimensions.")
            frames.append(np.asarray(rgb_image, dtype=np.uint8))
    return frames


def write_mp4(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    if output_path.suffix.lower() != ".mp4":
        raise ValueError(f"Output path must end with .mp4: {output_path}")
    if fps <= 0:
        raise ValueError(f"FPS must be a positive integer, got {fps}")
    if not frames:
        raise ValueError("At least one frame is required to write a video.")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to write MP4 output. Install cv2 first.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    try:
        for frame in frames:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr_frame)
    finally:
        writer.release()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frame_paths = collect_png_paths(args.input_dir)
    frames = load_frames(frame_paths)
    write_mp4(frames, args.output, args.fps)


if __name__ == "__main__":
    main()
