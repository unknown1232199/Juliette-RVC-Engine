# TTS to RVC integration

Juliette RVC Engine is a **voice-conversion stage**, not a text-to-speech engine. The bot keeps its existing TTS provider and sends the resulting WAV bytes to this service.

## Pipeline

1. The Discord command receives text.
2. The existing TTS provider synthesizes the text to PCM WAV bytes.
3. The bot calls `synthesize_and_convert(text, synthesize, rvc, model_id)`.
4. RVC returns a converted WAV, which the bot sends to Discord.

The TTS provider is injected as a callback. This keeps the engine independent of Loquendo, Piper, or another TTS provider and avoids duplicating TTS dependencies in the RVC service.

## Example

```python
from juliette_rvc.client import RVCClient, synthesize_and_convert

async def speak_with_rvc(text: str) -> bytes:
    # Existing bot TTS function; it must return WAV bytes.
    async def synthesize(text: str) -> bytes:
        return await loquendo_to_wav(text)

    async with RVCClient(
        base_url=RVC_API_URL,
        api_key=RVC_API_KEY,
        timeout=180,
    ) as rvc:
        return await synthesize_and_convert(
            text,
            synthesize,
            rvc,
            model_id="kasane-teto",
        )

# Send the returned bytes as a Discord WAV attachment.
```

For a long-running bot, create one `RVCClient` during startup and reuse it; close it during shutdown rather than creating a new HTTP client for every command.

## Requirements and limits

- Configure the API URL and secret on the bot side. Never hardcode or log the API key.
- The model must already be imported, explicitly activated, and pass backend readiness checks.
- The current conversion API accepts WAV, not raw text or MP3.
- The helper does not claim that a model is compatible. A real successful conversion is still required to mark inference as verified.
- This integration does not provision hosting, GPU resources, or paid services.
