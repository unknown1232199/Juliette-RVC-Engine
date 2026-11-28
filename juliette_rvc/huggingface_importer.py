from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

import httpx

from .validation import sha256_file, validate_checkpoint_header
from .faiss_index import inspect_faiss_ivf_flat_header


class HuggingFaceImporter:
    """Import a public RVC inference checkpoint from a Hugging Face model repo."""

    def __init__(
        self,
        repo_id: str,
        checkpoint_file: str,
        index_file: str | None,
        cache_dir: Path,
        max_file_bytes: int,
        max_total_bytes: int,
    ):
        self.repo_id = repo_id
        self.checkpoint_file = checkpoint_file
        self.index_file = index_file
        self.cache_dir = cache_dir
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes

    def _validate(self, model_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.repo_id):
            raise ValueError("repo_id must be a public Hugging Face owner/repository ID")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.pth", self.checkpoint_file):
            raise ValueError("checkpoint_file must be a .pth filename without folders")
        if self.index_file is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+\.index", self.index_file):
            raise ValueError("index_file must be an .index filename without folders")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", model_id):
            raise ValueError("model_id must contain only letters, numbers, underscores, or hyphens")

    def _download(self, filename: str, destination: Path, client: httpx.Client) -> None:
        url = f"https://huggingface.co/{self.repo_id}/resolve/main/{quote(filename, safe='')}"
        with client.stream("GET", url) as response:
            if response.status_code == 404:
                raise ValueError(f"Hugging Face file not found: {filename}")
            response.raise_for_status()
            declared = response.headers.get("content-length")
            if declared and int(declared) > self.max_file_bytes:
                raise ValueError(f"Hugging Face file exceeds size limit: {filename}")
            written = 0
            with destination.open("wb") as output:
                for chunk in response.iter_bytes(1024 * 1024):
                    written += len(chunk)
                    if written > self.max_file_bytes:
                        raise ValueError(f"Hugging Face file exceeds size limit: {filename}")
                    output.write(chunk)
        if written == 0:
            raise ValueError(f"Hugging Face file is empty: {filename}")

    def import_model(self, model_id: str) -> dict:
        self._validate(model_id)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="juliette-hf-rvc-") as temp:
            staging = Path(temp)
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                checkpoint = staging / self.checkpoint_file
                self._download(self.checkpoint_file, checkpoint, client)
                index = None
                if self.index_file:
                    index = staging / self.index_file
                    self._download(self.index_file, index, client)

            total = checkpoint.stat().st_size + (index.stat().st_size if index else 0)
            if total > self.max_total_bytes:
                raise ValueError("Hugging Face model package exceeds total size limit")

            inspection = validate_checkpoint_header(checkpoint)
            digest = sha256_file(checkpoint)
            target_dir = self.cache_dir / digest[:16]
            target_dir.mkdir(parents=True, exist_ok=True)
            target_checkpoint = target_dir / checkpoint.name
            if not target_checkpoint.exists():
                shutil.copy2(checkpoint, target_checkpoint)

            target_index = None
            index_hash = None
            index_inspection = {"status": "not_present"}
            index_validation = "unverified" if index is not None else "not_present"
            dimension_comparison = "unavailable"
            if index is not None:
                index_hash = sha256_file(index)
                target_index = target_dir / index.name
                if not target_index.exists():
                    shutil.copy2(index, target_index)
                try:
                    index_inspection = {
                        "status": "header_inspected",
                        **inspect_faiss_ivf_flat_header(index),
                    }
                    checkpoint_dimension = (inspection.get("tensor_inspection") or {}).get("phone_embedding_dimension")
                    index_dimension = index_inspection.get("dimension")
                    if checkpoint_dimension is not None and index_dimension is not None:
                        dimension_comparison = "match_header_only" if checkpoint_dimension == index_dimension else "mismatch"
                except (OSError, ValueError) as exc:
                    index_inspection = {"status": "unsupported_or_unreadable", "reason": str(exc), "inspection_level": "none"}

            return {
                "id": model_id,
                "name": f"{self.repo_id}/{self.checkpoint_file}",
                "format": ".pth",
                "checkpoint_path": str(target_checkpoint.resolve()),
                "checkpoint_sha256": digest,
                "index_path": str(target_index.resolve()) if target_index else None,
                "index_sha256": index_hash,
                "index_pairing": "explicit_huggingface_file" if target_index else "not_present",
                "index_inspection": index_inspection,
                "index_dimension_comparison": dimension_comparison,
                "index_validation": index_validation,
                "active": False,
                "source": f"huggingface:{self.repo_id}",
                "backend_compatibility": "unverified",
                "checkpoint_inspection": inspection,
                "verification": {
                    "structure": "container_and_pickle_allowlist",
                    "loader_accepted": False,
                    "conversion_verified": False,
                },
            }
