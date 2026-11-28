from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from .validation import sha256_file, validate_wav


class ApplioBackend:
    """Optional subprocess adapter for an independently installed Applio checkout."""

    def __init__(
        self,
        root: Path,
        python: str,
        timeout_seconds: int,
        max_upload_bytes: int,
        max_audio_seconds: int,
    ):
        self.root = Path(root)
        self.python = python
        self.timeout_seconds = timeout_seconds
        self.max_upload_bytes = max_upload_bytes
        self.max_audio_seconds = max_audio_seconds
        self.entrypoint = self.root / "core.py"

    def health_checks(self) -> dict[str, bool]:
        python_path = Path(self.python)
        python_available = (
            python_path.is_file() if python_path.parent != Path(".")
            else shutil.which(self.python) is not None
        )
        return {
            "applio_root_exists": self.root.is_dir(),
            "applio_entrypoint_exists": self.entrypoint.is_file(),
            "applio_python_available": python_available,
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
        f0_method: str | None = None,
    ) -> bytes:
        if not self.entrypoint.is_file():
            raise RuntimeError("Applio core.py is missing; configure APPLIO_ROOT")
        if not self.python:
            raise RuntimeError("Applio Python executable is not configured")
        checkpoint = Path(model["checkpoint_path"])
        if not checkpoint.is_file():
            raise RuntimeError("activated checkpoint is missing from the model cache")
        expected_hash = model.get("checkpoint_sha256")
        actual_hash = await asyncio.to_thread(sha256_file, checkpoint)
        if not expected_hash or actual_hash != expected_hash:
            raise RuntimeError("activated checkpoint failed SHA-256 integrity verification")
        if not -24 <= semitone_shift <= 24:
            raise ValueError("semitone_shift must be between -24 and 24")
        if not 0 <= speaker_id <= 255:
            raise ValueError("speaker_id must be between 0 and 255")
        if not 0.0 <= retrieval_blend <= 1.0:
            raise ValueError("retrieval_blend must be between 0 and 1")
        if not 0.0 <= rms_mix_rate <= 1.0:
            raise ValueError("rms_mix_rate must be between 0 and 1")
        if not 0.0 <= unvoiced_protection <= 0.5:
            raise ValueError("unvoiced_protection must be between 0 and 0.5")
        if output_sample_rate != 0:
            raise ValueError("Applio CLI does not expose output_sample_rate; use 0")
        if pitch_filter_radius != 3:
            raise ValueError("Applio CLI does not expose pitch_filter_radius; use the default 3")

        f0_method = f0_method or os.getenv("APPLIO_F0_METHOD", "rmvpe")
        if f0_method not in {
            "crepe", "rmvpe", "fcpe", "hybrid[crepe+rmvpe]",
            "hybrid[crepe+fcpe]", "hybrid[rmvpe+fcpe]",
            "hybrid[crepe+rmvpe+fcpe]",
        }:
            raise ValueError("APPLIO_F0_METHOD is not supported by the Applio CLI")
        embedder_model = os.getenv("APPLIO_EMBEDDER_MODEL", "contentvec")
        if embedder_model not in {
            "contentvec", "spin", "spin-v2", "chinese-hubert-base",
            "japanese-hubert-base", "korean-hubert-base", "custom",
        }:
            raise ValueError("APPLIO_EMBEDDER_MODEL is not supported by the Applio CLI")
        if embedder_model == "custom":
            raise ValueError("custom embedder requires an explicit model path, which is not configured")

        index_path = None
        if retrieval_blend > 0:
            index_path = Path(model["index_path"]) if model.get("index_path") else None
            if index_path is None or not index_path.is_file():
                raise ValueError("retrieval blend requires a paired .index file")
            if model.get("index_validation") != "dimension_verified":
                raise ValueError("retrieval index has not passed feature-dimension validation")
            expected_index_hash = model.get("index_sha256")
            actual_index_hash = await asyncio.to_thread(sha256_file, index_path)
            if not expected_index_hash or actual_index_hash != expected_index_hash:
                raise RuntimeError("retrieval index failed SHA-256 integrity verification")

        validate_wav(wav_bytes, self.max_upload_bytes, self.max_audio_seconds)

        with tempfile.TemporaryDirectory(prefix="juliette-applio-job-") as temp:
            work = Path(temp)
            input_path = work / "input.wav"
            output_path = work / "output.wav"
            await asyncio.to_thread(input_path.write_bytes, wav_bytes)
            command = [
                self.python, str(self.entrypoint), "infer",
                "--input-path", str(input_path),
                "--output-path", str(output_path),
                "--pth-path", str(checkpoint),
                "--index-path", str(index_path) if index_path else "",
                "--pitch", str(int(semitone_shift)),
                "--sid", str(speaker_id),
                "--f0-method", f0_method,
                "--index-rate", f"{retrieval_blend:.3f}",
                "--volume-envelope", f"{rms_mix_rate:.3f}",
                "--protect", f"{unvoiced_protection:.3f}",
                "--embedder-model", embedder_model,
                "--export-format", "WAV",
            ]
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.DEVNULL,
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
            except asyncio.CancelledError:
                process.kill()
                await process.wait()
                raise

            if process.returncode != 0:
                detail = stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"Applio conversion failed ({process.returncode}): {detail}")
            if not output_path.is_file():
                raise RuntimeError("Applio exited successfully without producing a WAV")
            output_limit = max(self.max_upload_bytes, 50 * 1024 * 1024)
            if output_path.stat().st_size > output_limit:
                raise RuntimeError("Applio output exceeds the configured response size limit")
            result = await asyncio.to_thread(output_path.read_bytes)
            validate_wav(result, output_limit, self.max_audio_seconds)
            return result
