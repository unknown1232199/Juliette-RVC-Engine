from __future__ import annotations

import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import gdown

from .faiss_index import inspect_faiss_ivf_flat_header
from .validation import sha256_file, validate_checkpoint_header, validate_json_bytes


class DriveImporter:
    def __init__(self, folder_url: str, cache_dir: Path, max_file_bytes: int, max_total_bytes: int, max_files: int):
        self.folder_url = folder_url
        self.cache_dir = cache_dir
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_files = max_files

    @staticmethod
    def _validate_model_id(model_id: str | None) -> None:
        if model_id is not None:
            import re
            if not isinstance(model_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", model_id):
                raise ValueError("model_id must contain only letters, numbers, underscores, or hyphens")

    @staticmethod
    def _validate_folder_url(url: str) -> None:
        parsed = urlparse(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname not in {"drive.google.com", "www.drive.google.com"}
            or "/folders/" not in parsed.path
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Drive import requires a shared HTTPS Google Drive folder URL")

    def import_folder(self, model_id: str | None = None):
        self._validate_folder_url(self.folder_url)
        self._validate_model_id(model_id)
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

            archives = sorted(path for path in staging.rglob("*.zip") if path.is_file())
            for archive_path in archives:
                relative = archive_path.relative_to(staging).with_suffix("")
                destination = staging / "__extracted__" / relative
                self._extract_zip(archive_path, destination)
                archive_path.unlink()

            return self._collect_and_store(staging, "google_drive_shared_folder", model_id)

    def import_zip(self, zip_path: Path, model_id: str | None = None):
        self._validate_model_id(model_id)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="juliette-model-zip-") as temp:
            staging = Path(temp) / "package"
            staging.mkdir(parents=True, exist_ok=True)
            self._extract_zip(zip_path, staging)
            return self._collect_and_store(staging, "uploaded_model_zip", model_id)

    def _extract_zip(self, zip_path: Path, destination: Path) -> None:
        try:
            archive = zipfile.ZipFile(zip_path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise ValueError("model package is not a valid ZIP file") from exc

        destination.mkdir(parents=True, exist_ok=True)
        with archive:
            members = archive.infolist()
            files = [item for item in members if not item.is_dir()]
            if not files or len(files) > self.max_files:
                raise ValueError("model ZIP contains no files or exceeds the file-count limit")
            total = 0
            seen = set()
            for item in members:
                name = item.filename
                relative = PurePosixPath(name)
                mode = item.external_attr >> 16
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or chr(92) in name
                    or any(":" in part or "\x00" in part for part in relative.parts)
                ):
                    raise ValueError("model ZIP contains an unsafe member path")
                normalized = relative.as_posix()
                if normalized in seen:
                    raise ValueError("model ZIP contains duplicate member paths")
                seen.add(normalized)
                if stat.S_ISLNK(mode):
                    raise ValueError("symbolic links are not accepted in model ZIPs")
                if item.is_dir():
                    continue
                if item.flag_bits & 0x1:
                    raise ValueError("encrypted model ZIP members are not supported")
                if item.file_size > self.max_file_bytes:
                    raise ValueError(f"model ZIP member exceeds size limit: {name}")
                if item.compress_size and item.file_size / item.compress_size > 1000:
                    raise ValueError(f"model ZIP member exceeds compression-ratio limit: {name}")
                total += item.file_size
                if total > self.max_total_bytes:
                    raise ValueError("model ZIP exceeds the total uncompressed size limit")
                target = destination.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                resolved = target.resolve()
                if destination.resolve() not in resolved.parents:
                    raise ValueError("model ZIP path escaped the staging directory")
                with archive.open(item, "r") as source, target.open("xb") as output:
                    copied = 0
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        copied += len(chunk)
                        if copied > self.max_file_bytes:
                            raise ValueError(f"model ZIP member exceeds size limit: {name}")
                        output.write(chunk)
                if copied != item.file_size:
                    raise ValueError(f"model ZIP member size mismatch: {name}")
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"model ZIP CRC check failed: {bad_member}")

    def _collect_and_store(self, staging: Path, source: str, model_id: str | None = None):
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
                raise ValueError("imported path escaped the staging directory")
            size = candidate.stat().st_size
            if size > self.max_file_bytes:
                raise ValueError(f"file exceeds size limit: {candidate.name}")
            total += size
            if total > self.max_total_bytes:
                raise ValueError("model import exceeds total size limit")
            files.append(candidate)
            if len(files) > self.max_files:
                raise ValueError("model import contains too many files")

        json_metadata = []
        for path in files:
            if path.suffix.lower() == ".json":
                parsed = validate_json_bytes(path.read_bytes())
                if path.name.casefold() == "metadata.json" and isinstance(parsed, dict):
                    json_metadata.append(parsed)

        checkpoints = [p for p in files if p.suffix.lower() in {".pth", ".pt"}]
        indexes = [p for p in files if p.suffix.lower() == ".index"]
        if model_id is not None and len(checkpoints) != 1:
            raise ValueError("an explicit model_id can only be assigned when the import contains exactly one checkpoint")

        records = []
        for checkpoint in checkpoints:
            checkpoint_inspection = validate_checkpoint_header(checkpoint)
            digest = sha256_file(checkpoint)
            same_stem = [idx for idx in indexes if idx.stem.casefold() == checkpoint.stem.casefold()]
            if len(same_stem) == 1:
                matched_index = same_stem[0]
                index_pairing = "exact_basename"
            elif not same_stem and len(checkpoints) == 1 and len(indexes) == 1:
                matched_index = indexes[0]
                index_pairing = "unique_single_pair"
            else:
                matched_index = None
                index_pairing = "unmatched_or_ambiguous"

            target_dir = self.cache_dir / digest[:16]
            target_dir.mkdir(parents=True, exist_ok=True)
            target_checkpoint = target_dir / checkpoint.name
            if not target_checkpoint.exists():
                shutil.copy2(checkpoint, target_checkpoint)

            target_index = None
            index_hash = None
            index_inspection = {"status": "not_present"}
            if matched_index is not None:
                index_hash = sha256_file(matched_index)
                target_index = target_dir / matched_index.name
                if not target_index.exists():
                    shutil.copy2(matched_index, target_index)
                try:
                    index_inspection = {
                        "status": "header_inspected",
                        **inspect_faiss_ivf_flat_header(matched_index),
                    }
                except (OSError, ValueError) as exc:
                    index_inspection = {
                        "status": "unsupported_or_unreadable",
                        "reason": str(exc),
                        "inspection_level": "none",
                    }

            checkpoint_tensor_info = checkpoint_inspection.get("tensor_inspection", {})
            checkpoint_dimension = checkpoint_tensor_info.get("phone_embedding_dimension")
            index_dimension = index_inspection.get("dimension")
            if checkpoint_dimension is None or index_dimension is None:
                dimension_comparison = "unavailable"
            elif checkpoint_dimension == index_dimension:
                dimension_comparison = "match_header_only"
            else:
                dimension_comparison = "mismatch"

            record = {
                "id": model_id or f"rvc-{digest[:12]}",
                "name": checkpoint.stem,
                "format": checkpoint.suffix.lower(),
                "checkpoint_path": str(target_checkpoint.resolve()),
                "checkpoint_sha256": digest,
                "index_path": str(target_index.resolve()) if target_index else None,
                "index_sha256": index_hash,
                "index_pairing": index_pairing,
                "index_inspection": index_inspection,
                "index_dimension_comparison": dimension_comparison,
                "index_validation": "unverified" if target_index else "not_present",
                "active": False,
                "source": source,
                "backend_compatibility": "unverified",
                "checkpoint_inspection": checkpoint_inspection,
                "verification": {
                    "structure": "container_and_pickle_allowlist",
                    "loader_accepted": False,
                    "conversion_verified": False,
                },
            }
            if len(json_metadata) == 1:
                record["source_metadata"] = json_metadata[0]
            records.append(record)
        return records
