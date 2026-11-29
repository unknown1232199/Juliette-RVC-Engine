# API contract

Base URL: HTTPS endpoint supplied by the operator. All endpoints except `GET /health` require `X-API-Key: <secret>`. Do not put the key in URLs or logs.

## Health

`GET /health`

Returns service and queue status for the selected backend. The default `audiocpp` checks its executable and RVC GGUF base model; `applio` checks its configured checkout and `core.py` entrypoint. Otherwise it returns `status: "degraded"` with non-sensitive checks. This endpoint intentionally exposes no model paths or secrets.

## Catalog

`GET /v1/models`

Returns `{"data":[...]}` with public model metadata, hashes, active state, and verification status. Local checkpoint/index paths and source metadata are not returned.

`GET /v1/models/{model_id}/readiness`

Returns an authenticated preflight report without exposing local paths. It checks that the model is active, the selected backend runtime is present, the checkpoint exists, and its SHA-256 matches the catalog. The response includes blockers, the static inspection level, index-validation state, and whether a real conversion has been verified.

`ready_to_attempt: true` means only that local prerequisites passed. It does **not** guarantee that audio.cpp accepts the checkpoint or that WAV inference succeeds. A model remains `inference_compatibility: unverified` until a real conversion has been verified.

`PUT /v1/models/{model_id}/activate`

Explicitly activates one imported model. Imported models start inactive.

`PUT /v1/models/{model_id}/deactivate`

Deactivates a model.

## Drive library import

`POST /v1/library/drive/import`

Authenticated with `X-API-Key`. Multipart form fields:
- `folder_url` (required): shared HTTPS Google Drive folder URL.
- `model_id` (optional): stable catalog ID; accepted only when the folder resolves to exactly one checkpoint.

The endpoint downloads the folder, safely extracts ZIP archives found inside it, statically inspects supported `.pth/.pt` checkpoints, hashes assets, stores them in the persistent model cache, and adds inactive records to the catalog. When importing the single Teto checkpoint, pass `model_id=kasane-teto-synthv-rvc-v2` so it matches the Discord bot's local model ID.

The endpoint never activates imported models. It returns the imported public records and `all_models_inactive: true`. Google Drive sharing/quota failures return an error; the folder must be accessible to the service host.

## Text-to-speech via TTS-WebUI

The optional TTS-WebUI provider is separate from the RVC conversion backend.

`GET /v1/tts/status`

Returns whether the provider URL and optional provider API key are configured. It does not claim that the remote service is reachable.

`POST /v1/tts/speech`

Authenticated with `X-API-Key`. JSON body:

```json
{
  "model": "hexgrad/Kokoro-82M",
  "voice": "af_heart",
  "input": "Hello from Juliette.",
  "response_format": "wav"
}
```

The `model` and `voice` values must match models and voices installed in TTS-WebUI. `response_format` accepts `wav` or `mp3` and defaults to `wav`; WAV is the recommended choice before RVC conversion. The endpoint proxies the request to TTS-WebUI's OpenAI-compatible `/v1/audio/speech` API and returns its audio response. Provider errors are returned without exposing credentials or local paths.

Configure `JULIETTE_TTS_BASE_URL` with the TTS-WebUI host (for example `http://tts-webui:7778`), and optionally `JULIETTE_TTS_API_KEY` if the provider API is protected. The engine does not install or host TTS-WebUI itself.

To produce converted speech, send the returned WAV audio to `POST /v1/rvc/convert` as a second request. This keeps model activation, pitch controls, retrieval validation, and RVC readiness checks inside Juliette RVC Engine. The TTS endpoint does not bypass the engine's RVC catalog.

## Convert

`POST /v1/rvc/convert`

Headers:
- `X-API-Key: <secret>`
- `Content-Type: multipart/form-data`

Fields:
- `model_id` (required): catalog model ID.
- `file` (required): PCM WAV file, mono/stereo, 16/32-bit, 16–48 kHz.
- `semitone_shift` (optional integer): -24 to 24; default 0.
- `retrieval_blend` (optional float): 0 to 1; default 0. A positive value requires a conservatively paired index.

Success: `audio/wav` attachment named `converted.wav`.

Errors:
- `401`: missing or invalid API key.
- `409`: model is inactive.
- `413/422`: upload, audio, or backend validation failure.
- `429`: bounded conversion queue is full.
- `503`: backend binary/base model unavailable or inference failed.

The worker invokes the selected backend using argument arrays (never a shell). The default audio.cpp adapter remains unchanged; Applio is an optional, separately installed subprocess runtime. Optional index arguments are included only when a validated paired index is available and retrieval blending is requested.

## Hugging Face ZeroGPU

The optional Phase 0 probe lives in `deploy/hf-zerogpu`. It is a separate Gradio Space, not part of this FastAPI process. It currently checks GPU allocation only and does not expose an audio-conversion endpoint. Do not connect the Discord bot until a real inference adapter and WAV acceptance tests have been added.
