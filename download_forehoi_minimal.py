#!/usr/bin/env python3
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

try:
    import httpx

    HfReadTimeout = httpx.ReadTimeout
except ImportError:  # pragma: no cover
    class HfReadTimeout(Exception):
        pass


REQUIRED_GRASPXL_FILENAMES = {
    "metadata.npy",
    "object_mesh.obj",
    "transforms.json",
}


def build_required_graspxl_file_list(repo_files: list[str]) -> list[str]:
    required = []
    for path in repo_files:
        if not path.startswith("graspxl_renders/"):
            continue
        if path.rsplit("/", 1)[-1] not in REQUIRED_GRASPXL_FILENAMES:
            continue
        required.append(path)
    return sorted(required)


def collect_unique_objaverse_uids(graspxl_root: Path) -> list[str]:
    uids = set()
    for metadata_path in sorted(graspxl_root.glob("*/metadata.npy")):
        metadata = np.load(metadata_path, allow_pickle=True).item()
        object_keys = sorted(key for key in metadata.keys() if key != "right_hand")
        if len(object_keys) != 1:
            raise ValueError(f"Expected exactly one object key in {metadata_path}, found {object_keys}")
        uids.add(object_keys[0])
    return sorted(uids)


def read_uid_list(uid_list_path: Path) -> list[str]:
    uid_list_path = Path(uid_list_path)
    lines = [line.strip() for line in uid_list_path.read_text(encoding="utf-8").splitlines()]
    return sorted({line for line in lines if line})


def require_download_deps():
    try:
        import objaverse  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Missing dependency: objaverse. Install with `pip install objaverse`.") from exc

    try:
        from huggingface_hub import HfApi, hf_hub_download  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: huggingface_hub. Install with `pip install huggingface_hub`."
        ) from exc

    try:
        from tqdm.auto import tqdm  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Missing dependency: tqdm. Install with `pip install tqdm`.") from exc


def write_failed_uid_reports(
    failed_uids: list[str],
    json_path: Path,
    txt_path: Path,
) -> None:
    ordered_uids = sorted(set(failed_uids))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(ordered_uids, indent=2), encoding="utf-8")
    txt_path.write_text("".join(f"{uid}\n" for uid in ordered_uids), encoding="utf-8")


def list_required_graspxl_files(api, repo_id: str) -> list[str]:
    repo_entries = api.list_repo_tree(
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo="graspxl_renders",
        recursive=True,
    )
    repo_files = [entry.path for entry in repo_entries]
    return build_required_graspxl_file_list(repo_files)


def download_required_graspxl_files(
    repo_id: str,
    root_dir: Path,
    force: bool = False,
    max_retries: int = 3,
    retry_sleep_seconds: float = 2.0,
) -> tuple[list[Path], list[str]]:
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm.auto import tqdm

    api = HfApi()
    print("Listing graspxl_renders files from Hugging Face...")
    required_files = list_required_graspxl_files(api, repo_id)

    downloaded_paths = []
    failed_files = []
    progress = tqdm(required_files, desc="ForeHOI files", unit="file")
    for remote_path in progress:
        local_path = root_dir / remote_path
        if local_path.exists() and not force:
            downloaded_paths.append(local_path)
            progress.set_postfix_str("skip")
            continue

        local_path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, max_retries + 1):
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=remote_path,
                    local_dir=root_dir,
                    force_download=force,
                )
                break
            except HfReadTimeout:
                if attempt == max_retries:
                    failed_files.append(remote_path)
                    progress.set_postfix_str("failed")
                    break
                progress.set_postfix_str(f"retry {attempt}/{max_retries}")
                time.sleep(retry_sleep_seconds)
        else:  # pragma: no cover
            failed_files.append(remote_path)
            progress.set_postfix_str("failed")
            continue

        if remote_path in failed_files:
            continue
        downloaded_paths.append(local_path)
        progress.set_postfix_str("download")

    return downloaded_paths, failed_files


def download_objaverse_assets(
    graspxl_root: Path,
    objaverse_dir: Path,
    force: bool = False,
    failed_json_path: Path | None = None,
    failed_txt_path: Path | None = None,
    only_uids: list[str] | None = None,
    max_retries: int = 3,
    retry_sleep_seconds: float = 2.0,
) -> tuple[list[Path], list[str]]:
    import objaverse
    from tqdm.auto import tqdm

    objaverse_dir.mkdir(parents=True, exist_ok=True)
    uids = sorted(set(only_uids)) if only_uids is not None else collect_unique_objaverse_uids(graspxl_root)

    saved_paths = []
    failed_uids = []
    progress = tqdm(uids, desc="Objaverse assets", unit="obj")
    for uid in progress:
        existing = sorted(objaverse_dir.glob(f"{uid}.*"))
        if existing and not force:
            saved_paths.append(existing[0])
            progress.set_postfix_str("skip")
            continue

        source_path = None
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                objects = objaverse.load_objects([uid])
                source_path = objects.get(uid)
                if source_path is None:
                    raise RuntimeError(f"Objaverse download returned no path for UID: {uid}")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == max_retries:
                    failed_uids.append(uid)
                    progress.set_postfix_str("failed")
                else:
                    progress.set_postfix_str(f"retry {attempt}/{max_retries}")
                    time.sleep(retry_sleep_seconds)
        if source_path is None:
            if last_error is not None:
                print(f"Objaverse download failed for {uid}: {type(last_error).__name__}: {last_error}")
            continue

        source_path = Path(source_path)
        target_path = objaverse_dir / f"{uid}{source_path.suffix}"
        shutil.copy2(source_path, target_path)
        saved_paths.append(target_path)
        progress.set_postfix_str("download")

    if failed_json_path is not None and failed_txt_path is not None:
        write_failed_uid_reports(failed_uids, json_path=failed_json_path, txt_path=failed_txt_path)

    return saved_paths, failed_uids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="YuantaoChen/ForeHOI")
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-forehoi", action="store_true")
    parser.add_argument("--skip-objaverse", action="store_true")
    parser.add_argument("--failed-uids-json", type=Path, default=None)
    parser.add_argument("--failed-uids-txt", type=Path, default=None)
    parser.add_argument("--only-uids-txt", type=Path, default=None)
    parser.add_argument("--objaverse-max-retries", type=int, default=5)
    parser.add_argument("--objaverse-retry-sleep-seconds", type=float, default=5.0)
    args = parser.parse_args()

    require_download_deps()

    root_dir = args.root_dir.resolve()
    graspxl_root = root_dir / "graspxl_renders"
    objaverse_dir = root_dir / "objaverse_assets"
    failed_json_path = (args.failed_uids_json or (root_dir / "objaverse_failed_uids.json")).resolve()
    failed_txt_path = (args.failed_uids_txt or (root_dir / "objaverse_failed_uids.txt")).resolve()

    if not args.skip_forehoi:
        downloaded, failed_files = download_required_graspxl_files(
            repo_id=args.repo_id,
            root_dir=root_dir,
            force=args.force,
        )
        print(f"ForeHOI required files ready: {len(downloaded)}")
        if failed_files:
            print(f"ForeHOI file failures: {len(failed_files)}")

    if not args.skip_objaverse:
        only_uids = read_uid_list(args.only_uids_txt) if args.only_uids_txt is not None else None
        assets, failed_uids = download_objaverse_assets(
            graspxl_root=graspxl_root,
            objaverse_dir=objaverse_dir,
            force=args.force,
            failed_json_path=failed_json_path,
            failed_txt_path=failed_txt_path,
            only_uids=only_uids,
            max_retries=args.objaverse_max_retries,
            retry_sleep_seconds=args.objaverse_retry_sleep_seconds,
        )
        print(f"Objaverse assets ready: {len(assets)}")
        print(f"Failed UID reports: {failed_json_path}, {failed_txt_path}")
        if failed_uids:
            print(f"Objaverse asset failures: {len(failed_uids)}")


if __name__ == "__main__":
    main()
