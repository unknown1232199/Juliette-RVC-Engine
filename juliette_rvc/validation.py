from __future__ import annotations

import hashlib
import io
import json
import wave
from dataclasses import dataclass


@dataclass(frozen=True)
class WavInfo:
    sample_rate: int
    channels: int
    sample_width: int
    frames: int
    duration: float


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_json_bytes(data: bytes, max_bytes: int = 1024 * 1024):
    if len(data) > max_bytes:
        raise ValueError("JSON file exceeds the configured size limit")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON") from exc
    if not isinstance(value, (dict, list)):
        raise ValueError("JSON root must be an object or array")
    return value


def validate_checkpoint_header(path) -> None:
    # audio.cpp's pinned RVC loader reads torch ZIP checkpoints. This is a
    # static container check only; no pickle or tensor deserialization occurs.
    with open(path, "rb") as stream:
        if stream.read(4) != b"PK\\x03\\x04":
            raise ValueError("checkpoint is not a supported ZIP-based .pth/.pt file")


def validate_wav(data: bytes, max_bytes: int, max_seconds: int) -> WavInfo:
    if not data or len(data) > max_bytes:
        raise ValueError("WAV is empty or exceeds the upload limit")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            duration = frames / float(sample_rate) if sample_rate else 0
            if wav.getcomptype() != "NONE":
                raise ValueError("compressed WAV is not supported")
            if channels not in (1, 2):
                raise ValueError("WAV must be mono or stereo")
            if sample_width not in (2, 4):
                raise ValueError("WAV must use 16-bit or 32-bit PCM")
            if not 16000 <= sample_rate <= 48000:
                raise ValueError("WAV sample rate must be between 16 kHz and 48 kHz")
            if frames <= 0 or duration <= 0 or duration > max_seconds:
                raise ValueError("WAV duration is invalid or exceeds the configured limit")
            expected = frames * channels * sample_width
            if expected > max_bytes:
                raise ValueError("decoded WAV payload exceeds the upload limit")
            return WavInfo(sample_rate, channels, sample_width, frames, duration)
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid PCM WAV file") from exc
