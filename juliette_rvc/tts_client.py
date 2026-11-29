from __future__ import annotations

import httpx

from .config import Settings


class TTSProviderError(RuntimeError):
    pass


async def generate_speech(
    settings: Settings,
    *,
    model: str,
    voice: str,
    text: str,
    response_format: str = "wav",
) -> tuple[bytes, str]:
    if not settings.tts_base_url:
        raise TTSProviderError("TTS-WebUI is not configured")

    base_url = settings.tts_base_url.rstrip("/")
    endpoint = (
        base_url + "/audio/speech"
        if base_url.endswith("/v1")
        else base_url + "/v1/audio/speech"
    )
    headers = {}
    if settings.tts_api_key:
        headers["Authorization"] = f"Bearer {settings.tts_api_key}"

    try:
        async with httpx.AsyncClient(timeout=settings.tts_timeout_seconds) as client:
            response = await client.post(
                endpoint,
                headers=headers,
                json={"model": model, "voice": voice, "input": text, "response_format": response_format},
            )
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise TTSProviderError("TTS-WebUI request timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise TTSProviderError(
            f"TTS-WebUI returned HTTP {exc.response.status_code}"
        ) from exc
    except httpx.RequestError as exc:
        raise TTSProviderError("TTS-WebUI could not be reached") from exc

    media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if not (media_type.startswith("audio/") or media_type == "application/octet-stream"):
        raise TTSProviderError("TTS-WebUI returned a non-audio response")
    if not response.content:
        raise TTSProviderError("TTS-WebUI returned an empty audio response")
    if len(response.content) > 50 * 1024 * 1024:
        raise TTSProviderError("TTS-WebUI audio response exceeds the 50 MiB limit")

    if media_type == "application/octet-stream":
        media_type = "audio/mpeg"
    return response.content, media_type
