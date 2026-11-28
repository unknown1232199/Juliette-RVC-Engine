from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from .validation import sha256_file, validate_wav


AUDIOCPP_COMMIT = "4000f0c20421d9352a42d4848c52bbb5881c8777"


class AudioCppBackend:
    def __init__(self, binary: Path, base_model: Path, timeout_seconds: int, max_upload_bytes: int, max_audio_seconds: int):
        self.binary = binary
        self.base_model = base_model
        self.timeout_seconds = timeout_seconds
        self.max_upload_bytes = max_upload_bytes
        self.max_audio_seconds = max_audio_seconds

    async def convert(self, model: dict, wav_bytes: bytes, semitone_shift: int = 0, retrieval_blend: float = 0.0) -> bytes:
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise RuntimeError("audio.cpp CLI binary is not installed or executable")
        if not self.base_model.is_file():
            raise RuntimeError("RVC GGUF base model is not configured")
        checkpoint = Path(model["checkpoint_path"])
        if not checkpoint.is_file():
            raise RuntimeError("activated checkpoint is missing from the model cache")
        expected_hash = model.get("checkpoint_sha256")
        if not expected_hash or sha256_file(checkpoint) != expected_hash:
            raise RuntimeError("activated checkpoint failed SHA-256 integrity verification")
        index_path = Path(model["index_path"]) if model.get("index_path") else None
        if retrieval_blend > 0 and (index_path is None or not index_path.is_file()):
            raise ValueError("retrieval blend requires a conservatively matched .index file")
        if index_path is not None and model.get("index_sha256"):
            if not index_path.is_file() or sha256_file(index_path) != model["index_sha256"]:
                raise RuntimeError("retrieval index failed SHA-256 integrity verification")
        validate_wav(wav_bytes, self.max_upload_bytes, self.max_audio_seconds)

        with tempfile.TemporaryDirectory(prefix="juliette-rvc-job-") as temp:
            work = Path(temp)
            input_path = work / "input.wav"
            output_path = work / "output.wav"
            input_path.write_bytes(wav_bytes)
            command = [
                str(self.binary), "--task", "vc", "--family", "rvc",
                "--model", str(self.base_model), "--backend", "cpu",
                "--audio", str(input_path), "--out", str(output_path),
                "--request-option", f"voice_model_path={checkpoint}",
                "--request-option", f"semitone_shift={int(semitone_shift)}",
                "--session-option", "rvc.voice_cache_slots=1",
            ]
            if index_path is not None and retrieval_blend > 0:
                command.extend([
                    "--request-option", f"retrieval_index_file={index_path}",
                    "--request-option", f"retrieval_blend={retrieval_blend:.3f}",
                ])
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(work),
            )
            try:
                _, stderr = await asyncio.wait_for(process.communicate(), timeout=self.timeout_seconds)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise RuntimeError("audio.cpp conversion timed out")
            if process.returncode != 0:
                detail = stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"audio.cpp conversion failed ({process.returncode}): {detail}")
            if not output_path.is_file():
                raise RuntimeError("audio.cpp exited successfully without producing a WAV")
            result = output_path.read_bytes()
            validate_wav(result, max(self.max_upload_bytes, 50 * 1024 * 1024), self.max_audio_seconds)
            return result
