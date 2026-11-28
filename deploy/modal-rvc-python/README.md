# Juliette RVC on Modal (experimental)

This is an isolated GPU service for the Discord bot. It does not change Wispbyte, loquendo.py, or the existing audio.cpp/Applio backends.

## What it does

- Python 3.10 runtime, required by the upstream rvc-python project.
- Modal T4 GPU.
- Loads the Kasane Teto RVC v2 checkpoint and optional FAISS .index from a persistent Modal Volume.
- Accepts WAV audio from the existing TTS stage and returns converted WAV audio.
- Uses RMVPE, zero semitone shift, pitch filter radius 3, RMS mix 0.25, consonant protection 0.5, and index blend 0.5 when an index is present.
- Serializes conversion calls because RVCInference.set_params() mutates shared inference state.

This service does not generate TTS. The existing bot continues to generate its base WAV using its current TTS provider.

## Important limitations

- This is a deployment candidate, not a verified live service. It must be deployed and tested with the actual Kasane Teto files before connecting Wispbyte.
- rvc-python loads .pth checkpoints through its PyTorch inference stack. Only upload model files from a source you trust.
- The upstream package documents Python 3.10 and GPU installation with PyTorch 2.1.1 + CUDA 11.8. Dependency installation may need adjustment if upstream wheels or build dependencies change.
- Modal GPU time is metered. A T4 is selected for the first compatibility test; this is not a promise of permanently free hosting.
- The model upload endpoint has a 2 GiB checkpoint/index cap. Large uploads may also encounter the hosting platform's request-size limits. For those, use modal volume put from a computer with the Modal CLI.
- This service assumes the Teto checkpoint is RVC v2. A successful real WAV conversion is required to confirm compatibility.

## Deploy

Install the Modal CLI in a Python 3.10+ environment and authenticate:

    pip install modal
    modal setup

Create the API secret (choose a long random value and keep it private):

    modal secret create juliette-rvc-api JULIETTE_API_KEY=YOUR_LONG_RANDOM_SECRET

From the repository root, deploy:

    modal deploy deploy/modal-rvc-python/modal_app.py

Modal creates the persistent Volume juliette-rvc-models automatically.

## Upload the Teto model

The authenticated upload endpoint is intended for the first test:

- POST https://YOUR-MODAL-APP-URL/admin/model
- Header: X-API-Key: YOUR_LONG_RANDOM_SECRET
- Multipart field checkpoint: the Kasane Teto .pth
- Optional multipart field index: the matching .index

The endpoint stores them as /models/kasane_teto.pth and /models/kasane_teto.index, commits the Volume, and loads the model. If no index is supplied, retrieval is disabled rather than using an unrelated index.

For a large model, use the Modal Volume CLI instead:

    modal volume put juliette-rvc-models ./kasane_teto.pth /kasane_teto.pth
    modal volume put juliette-rvc-models ./kasane_teto.index /kasane_teto.index

Then restart/redeploy the app so the new container loads the Volume contents.

## API

Health check (no key):

    GET /health

Conversion:

    POST /v1/rvc/convert
    X-API-Key: YOUR_LONG_RANDOM_SECRET
    Content-Type: multipart/form-data

Fields:
- model_id=kasane-teto-synthv-rvc-v2
- file: PCM WAV from the bot's existing TTS stage
- semitone_shift=0
- retrieval_blend=0.5 (automatically becomes 0 when no index is loaded)
- f0method=rmvpe
- rms_mix_rate=0.25
- unvoiced_protection=0.5
- pitch_filter_radius=3

Success returns audio/wav.

The route matches the existing RVCClient contract in juliette_rvc/client.py, so the worker can use it without changing the TTS pipeline. The current client already sends model_id, file, semitone_shift, and retrieval_blend.

## Test before connecting Discord

1. Deploy the service.
2. Upload the real Teto checkpoint and its matching index (if available).
3. Check /health and confirm status: ok.
4. Send a short clean WAV to /v1/rvc/convert.
5. Listen for pitch jumps, metallic artifacts, and consonant damage.
6. Only after a successful test, configure the worker with the Modal base URL and the same API key.

Do not put the API key in GitHub, source code, URLs, or Discord messages.
