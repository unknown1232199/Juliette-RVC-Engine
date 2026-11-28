from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import httpx


class RVCClient:
    """Small async client for sending TTS-generated WAV audio to Juliette RVC Engine."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"X-API-Key": api_key},
            timeout=timeout,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "RVCClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

    async def convert_wav(
        self,
        model_id: str,
        wav_bytes: bytes,
        *,
        filename: str = "tts-input.wav",
        semitone_shift: int = 0,
        retrieval_blend: float = 0.0,
    ) -> bytes:
        if not model_id:
            raise ValueError("model_id is required")
        if not wav_bytes:
            raise ValueError("wav_bytes cannot be empty")
        response = await self._client.post(
            "/v1/rvc/convert",
            data={
                "model_id": model_id,
                "semitone_shift": str(semitone_shift),
                "retrieval_blend": str(retrieval_blend),
            },
            files={"file": (filename, wav_bytes, "audio/wav")},
        )
        response.raise_for_status()
        if not response.headers.get("content-type", "").lower().startswith("audio/wav"):
            raise RuntimeError("RVC API returned a non-WAV response")
        return response.content


async def synthesize_and_convert(
    text: str,
    synthesize: Callable[[str], Any],
    rvc: RVCClient,
    model_id: str,
    *,
    semitone_shift: int = 0,
    retrieval_blend: float = 0.0,
) -> bytes:
    """Run the existing TTS first, then convert its WAV output with RVC."""
    if not text.strip():
        raise ValueError("text cannot be empty")
    source_audio = synthesize(text)
    if inspect.isawaitable(source_audio):
        source_audio = await source_audio
    if not isinstance(source_audio, bytes):
        raise TypeError("TTS synthesize callback must return WAV bytes")
    return await rvc.convert_wav(
        model_id,
        source_audio,
        semitone_shift=semitone_shift,
        retrieval_blend=retrieval_blend,
    )
