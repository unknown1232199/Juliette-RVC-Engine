# API contract

Base URL: HTTPS endpoint supplied by the operator. All endpoints except `GET /health` require `X-API-Key: <secret>`. Do not put the key in URLs or logs.

## Health

`GET /health`

Returns service and queue status. This endpoint intentionally exposes no model paths or secrets.

## Catalog

`GET /v1/models`

Returns `{"data":[...]}` with model IDs, names, hashes, active state, and local cache paths. Treat this response as private operational data.

`GET /v1/models/{model_id}/readiness`

Returns an authenticated preflight report without exposing local paths. It checks that the model is active, the audio.cpp CLI exists and is executable, the RVC GGUF base model exists, the checkpoint exists, and its SHA-256 matches the catalog. The response includes blockers, the static inspection level, index-validation state, and whether a real conversion has been verified.

`ready_to_attempt: true` means only that local prerequisites passed. It does **not** guarantee that audio.cpp accepts the checkpoint or that WAV inference succeeds. A model remains `inference_compatibility: unverified` until a real conversion has been verified.

`PUT /v1/models/{model_id}/activate`

Explicitly activates one imported model. Imported models start inactive.

`PUT /v1/models/{model_id}/deactivate`

Deactivates a model.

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
- `413/422`: upload or audio validation failure.
- `429`: bounded conversion queue is full.
- `503`: backend binary/base model unavailable or inference failed.

The worker invokes the pinned CLI using argument arrays (never a shell):
`--task vc --family rvc --model BASE.gguf --backend cpu --audio input.wav --out output.wav --request-option voice_model_path=MODEL.pth`.
Optional index arguments are included only when an exact-basename index was imported and retrieval blending is requested.
