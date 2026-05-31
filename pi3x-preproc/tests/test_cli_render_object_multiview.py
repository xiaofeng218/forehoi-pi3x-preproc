import importlib.util
from pathlib import Path


def _load_cli_module():
    module_path = Path(__file__).resolve().parents[1] / "cli.py"
    spec = importlib.util.spec_from_file_location("pi3x_cli", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_args_supports_render_object_multiview(tmp_path):
    module = _load_cli_module()

    args = module.parse_args(
        [
            "render-object-multiview",
            "--objaverse-root",
            str(tmp_path / "objaverse_assets"),
            "--output-root",
            str(tmp_path / "out"),
            "--blender-path",
            str(tmp_path / "blender"),
            "--max-objects",
            "3",
        ]
    )

    assert args.command == "render-object-multiview"
    assert args.max_objects == 3
    assert str(args.blender_path).endswith("blender")
