import asyncio

import httpx
import pytest

from juliette_rvc.client import RVCClient, synthesize_and_convert


def test_client_posts_wav_and_returns_converted_audio():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["key"] = request.headers.get("X-API-Key")
        seen["body"] = request.read()
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=b"converted")

    async def run():
        async with RVCClient(
            "https://rvc.example",
            "secret",
            transport=httpx.MockTransport(handler),
        ) as client:
            result = await client.convert_wav("teto", b"source-wav")
        assert result == b"converted"

    asyncio.run(run())
    assert seen["path"] == "/v1/rvc/convert"
    assert seen["key"] == "secret"
    assert b"name=\"model_id\"" in seen["body"]
    assert b"teto" in seen["body"]
    assert b"source-wav" in seen["body"]


def test_synthesize_and_convert_runs_tts_before_rvc():
    events = []

    def handler(request):
        events.append("rvc")
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=b"final-wav")

    async def run():
        async with RVCClient(
            "https://rvc.example",
            "secret",
            transport=httpx.MockTransport(handler),
        ) as client:
            async def synthesize(text):
                events.append(("tts", text))
                return b"tts-wav"

            result = await synthesize_and_convert("hello", synthesize, client, "voice-1")
            assert result == b"final-wav"

    asyncio.run(run())
    assert events == [("tts", "hello"), "rvc"]


def test_rejects_empty_text_and_non_wav_response():
    async def run():
        async with RVCClient(
            "https://rvc.example",
            "secret",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"no")
            ),
        ) as client:
            with pytest.raises(ValueError):
                await synthesize_and_convert(" ", lambda text: b"wav", client, "voice")
            with pytest.raises(RuntimeError):
                await client.convert_wav("voice", b"wav")

    asyncio.run(run())
