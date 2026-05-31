import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "pngs_to_mp4.py"
    spec = importlib.util.spec_from_file_location("pngs_to_mp4", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_args_accepts_input_dir_output_and_fps(tmp_path):
    module = _load_module()

    args = module.parse_args(
        [
            "--input-dir",
            str(tmp_path / "frames"),
            "--output",
            str(tmp_path / "video.mp4"),
            "--fps",
            "12",
        ]
    )

    assert args.input_dir == tmp_path / "frames"
    assert args.output == tmp_path / "video.mp4"
    assert args.fps == 12


def test_collect_png_paths_sorts_pngs_and_ignores_other_files(tmp_path):
    module = _load_module()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "frame_10.png").write_bytes(b"x")
    (frames_dir / "frame_02.png").write_bytes(b"x")
    (frames_dir / "frame_01.png").write_bytes(b"x")
    (frames_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    paths = module.collect_png_paths(frames_dir)

    assert [path.name for path in paths] == ["frame_01.png", "frame_02.png", "frame_10.png"]


def test_collect_png_paths_raises_when_no_png_exists(tmp_path):
    module = _load_module()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    with pytest.raises(ValueError, match="No PNG files found"):
        module.collect_png_paths(frames_dir)


def test_load_frames_raises_for_mixed_image_sizes(tmp_path):
    module = _load_module()
    first = tmp_path / "frame_01.png"
    second = tmp_path / "frame_02.png"
    Image.new("RGB", (32, 24), color=(255, 0, 0)).save(first)
    Image.new("RGB", (64, 24), color=(0, 255, 0)).save(second)

    with pytest.raises(ValueError, match="same dimensions"):
        module.load_frames([first, second])


def test_write_mp4_uses_cv2_writer_for_mp4(tmp_path, monkeypatch):
    module = _load_module()
    frames = [np.zeros((8, 10, 3), dtype=np.uint8) for _ in range(2)]
    output_path = tmp_path / "video.mp4"
    captured = {}

    class FakeWriter:
        def __init__(self, path, fourcc, fps, frame_size):
            captured["path"] = path
            captured["fourcc"] = fourcc
            captured["fps"] = fps
            captured["frame_size"] = frame_size
            captured["frames"] = []

        def isOpened(self):
            return True

        def write(self, frame):
            captured["frames"].append(frame.copy())

        def release(self):
            captured["released"] = True

    class FakeCV2:
        COLOR_RGB2BGR = 99

        @staticmethod
        def VideoWriter_fourcc(*chars):
            return "".join(chars)

        @staticmethod
        def VideoWriter(path, fourcc, fps, frame_size):
            return FakeWriter(path, fourcc, fps, frame_size)

        @staticmethod
        def cvtColor(frame, code):
            captured["color_code"] = code
            return frame[..., ::-1]

    monkeypatch.setitem(sys.modules, "cv2", FakeCV2)

    module.write_mp4(frames, output_path, 3)

    assert captured["path"] == str(output_path)
    assert captured["fourcc"] == "mp4v"
    assert captured["fps"] == 3
    assert captured["frame_size"] == (10, 8)
    assert len(captured["frames"]) == 2
    assert captured["released"] is True
