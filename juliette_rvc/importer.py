from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import gdown

from .validation import sha256_file, validate_checkpoint_header, validate_json_bytes


class DriveImporter:
    def __init__(self, folder_url: str, cache_dir: Path, max_file_bytes: int, max_total_bytes: int, max_files: int):
        self.folder_url = folder_url
        self.cache_dir = cache_dir
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_files = max_files

    def import_folder(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="juliette-drive-") as temp:
            staging = Path(temp) / "drive"
            downloaded = gdown.download_folder(
                url=self.folder_url,
                output=str(staging),
                quiet=True,
                use_cookies=False,
                remaining_ok=True,
            )
            if not downloaded:
                raise RuntimeError("Google Drive folder returned no downloadable files")
            root = staging.resolve()
            files = []
            total = 0
            for candidate in staging.rglob("*"):
                if candidate.is_symlink():
                    raise ValueError("symbolic links are not accepted in imported folders")
                if not candidate.is_file():
                    continue
                resolved = candidate.resolve()
                if root not in resolved.parents:
                    raise ValueError("downloaded path escaped the staging directory")
                size = candidate.stat().st_size
                if size > self.max_file_bytes:
                    raise ValueError(f"file exceeds size limit: {candidate.name}")
                total += size
                if total > self.max_total_bytes:
                    raise ValueError("Drive folder exceeds total import size limit")
                files.append(candidate)
                if len(files) > self.max_files:
                    raise ValueError("Drive folder contains too many files")

            for path in files:
                if path.suffix.lower() == ".json":
                    validate_json_bytes(path.read_bytes())
            checkpoints = [p for p in files if p.suffix.lower() in {".pth", ".pt"}]
            indexes = [p for p in files if p.suffix.lower() == ".index"]
            records = []
            for checkpoint in checkpoints:
                checkpoint_inspection = validate_checkpoint_header(checkpoint)
                digest = sha256_file(checkpoint)
                same_stem = [idx for idx in indexes if idx.stem.casefold() == checkpoint.stem.casefold()]
                matched_index = same_stem[0] if len(same_stem) == 1 else None
                target_dir = self.cache_dir / digest[:16]
                target_dir.mkdir(parents=True, exist_ok=True)
                target_checkpoint = target_dir / checkpoint.name
                if not target_checkpoint.exists():
                    shutil.copy2(checkpoint, target_checkpoint)
                target_index = None
                index_hash = None
                if matched_index is not None:
                    index_hash = sha256_file(matched_index)
                    target_index = target_dir / matched_index.name
                    if not target_index.exists():
                        shutil.copy2(matched_index, target_index)
                records.append({
                    "id": f"rvc-{digest[:12]}",
                    "name": checkpoint.stem,
                    "format": checkpoint.suffix.lower(),
                    "checkpoint_path": str(target_checkpoint.resolve()),
                    "checkpoint_sha256": digest,
                    "index_path": str(target_index.resolve()) if target_index else None,
                    "index_sha256": index_hash,
                    "active": False,
                    "source": "google_drive_shared_folder",
                    "backend_compatibility": "unverified",
                    "checkpoint_inspection": checkpoint_inspection,
                    "verification": {
                        "structure": "container_and_pickle_allowlist",
                        "loader_accepted": False,
                        "conversion_verified": False,
                    },
                })
            return records
