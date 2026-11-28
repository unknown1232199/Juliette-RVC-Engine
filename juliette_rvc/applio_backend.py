from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from .validation import sha256_file, validate_wav


class ApplioBackend:
    """Optional subprocess adapter for an independently installed Applio checkout.

    Applio and its ML dependencies are deliberately not installed by this project.
    The operator supplies an Applio checkout and Python environment separately.
    """

    def __init__(
        self,
        root: Path,
        python: str,
        timeout_seconds: int,
        max_upload_bytes: int,
        max_audio_seconds: int,
    ):
        self.root = root
        self.python = python
        self.timeout_seconds = timeout_seconds
        self.max_upload_bytes = max_upload_bytes
        self.max_audio_seconds = max_audio_seconds
        self.entrypoint = root / "core.py"

    def health_checks(self) -> dict[str, bool]:
        return {
            "applio_root_exists": self.root.is_dir(),
            "applio_entrypoint_exists": self.entrypoint.is_file(),
            "applio_python_available": bool(self.python),
        }

    async def convert(
        self,
        model: dict,
        wav_bytes: bytes,
        semitone_shift: int = 0,
        retrieval_blend: float = 0.0,
        speaker_id: int = 0,
        output_sample_rate: int = 0,
        rms_mix_rate: float = 0.25,
        unvoiced_protection: float = 0.33,
        pitch_filter_radius: int = 3,
    ) -> bytes:
        if not self.entrypoint.is_file():
            raise RuntimeError("Applio core.py is missing; configure APPLIO_ROOT")
        if not self.python:
            raise RuntimeError("Applio Python executable is not configured")
        checkpoint = Path(model["checkpoint_path"])
        if not checkpoint.is_file():
            raise RuntimeError("activated checkpoint is missing from the model cache")
        expected_hash = model.get("checkpoint_sha256")
        if not expected_hash or sha256_file(checkpoint) != expected_hash:
            raise RuntimeError("activated checkpoint failed SHA-256 integrity verification")
        if not -24 <= semitone_shift <= 24:
            raise ValueError("semitone_shift must be between -24 and 24")
        if not 0 <= speaker_id <= 255:
            raise ValueError("speaker_id must be between 0 and 255")
        if not 0.0 <= retrieval_blend <= 1.0:
            raise ValueError("retrieval_blend must be between 0 and 1")
        index_path = Path(model["index_path"]) if model.get("index_path") else None
        if retrieval_blend > 0:
            if index_path is None or not index_path.is_file():
                raise ValueError("retrieval blend requires a paired .index file")
            if model.get("index_validation") != "dimension_verified":
                raise ValueError("retrieval index has not passed feature-dimension validation")
            expected_index_hash = model.get("index_sha256")
            if not expected_index_hash or sha256_file(index_path) != expected_index_hash:
                raise RuntimeError("retrieval index failed SHA-256 integrity verification")
        validate_wav(wav_bytes, self.max_upload_bytes, self.max_audio_seconds)

        with tempfile.TemporaryDirectory(prefix="juliette-applio-job-") as temp:
            work = Path(temp)
            input_path = work / "input.wav"
            output_path = work / "output.wav"
            input_path.write_bytes(wav_bytes)
            command = [
                self.python, str(self.entrypoint), "infer",
                "--input-path", str(input_path),
                "--output-path", str(output_path),
                "--pth-path", str(checkpoint),
                "--pitch", str(int(semitone_shift)),
                "--f0-method", os.getenv("APPLIO_F0_METHOD", "rmvpe"),
                "--index-rate", f"{retrieval_blend:.3f}",
                "--embedder-model", os.getenv("APPLIO_EMBEDDER_MODEL", "contentvec"),
                "--export-format", "WAV",
            ]
            command.extend(["--index-path", str(index_path) if index_path else ""])
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.root),
            )
            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=self.timeout_seconds
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise RuntimeError("Applio conversion timed out")
            if process.returncode != 0:
                detail = stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"Applio conversion failed ({process.returncode}): {detail}")
            if not output_path.is_file():
                raise RuntimeError("Applio exited successfully without producing a WAV")
            result = output_path.read_bytes()
            validate_wav(
                result,
                max(self.max_upload_bytes, 50 * 1024 * 1024),
                self.max_audio_seconds,
            )
            return result
