# Hugging Face Docker Space (CPU-only, experimental)

This profile is an experimental deployment recipe for the Juliette RVC Engine API. It is **not** a live Space and does not create or configure a Hugging Face resource automatically.

## What it does

- Runs the existing FastAPI service on port 8000.
- Builds the pinned `audio.cpp` CPU CLI at container startup.
- Downloads the pinned RVC F16 GGUF base package.
- Keeps API authentication enabled through the existing `JULIETTE_API_KEY` setting.

The startup build can take a long time and may exceed free Space startup/resource limits. It uses CPU only; it does not use ZeroGPU. Free CPU Spaces can sleep, have limited compute, and do not provide persistent storage by default. Without persistent storage, the downloaded runtime, imported catalog, and model cache may be lost when the container is recreated. This is not a reliable always-on production host.

## Create the Space

1. Create a new Hugging Face Space and select **Docker**.
2. Use a repository copy that contains the full Juliette-RVC-Engine source tree.
3. Configure the Space Dockerfile path as `deploy/hf-cpu/Dockerfile` (the build context must remain the repository root).
4. Set a Space secret named `JULIETTE_API_KEY` to a long random value. Never put it in source files or the README.
5. Set the Space port to `8000` if the UI asks for it, then build the Space.

The Space must have enough CPU, memory, disk, and startup time to compile audio.cpp and download its base model. If the build or startup is terminated for resource limits, this free-host approach is not viable for that account.

## After it starts

Check `/health` first. Then import the shared Drive library through the authenticated `POST /v1/library/drive/import` endpoint, supplying the Drive folder URL and the stable model ID `kasane-teto-synthv-rvc-v2` only if the folder contains exactly one checkpoint.

Imported voice models remain inactive. Review the catalog and explicitly activate only after the checkpoint has been inspected. A healthy API or successful import does **not** prove that Kasane Teto can be loaded or converted. The actual RVC WAV conversion must be tested before connecting this service to the Discord bot.

## Important limitations

- CPU-only; no GPU acceleration.
- Free Spaces may sleep and have limited resources.
- No persistent storage is included by default.
- The runtime is compiled at startup, not baked into a prebuilt image.
- Kasane Teto loader compatibility and real conversion are unverified.
- Do not expose the API without HTTPS and a strong secret.

See [the runtime installation guide](../../docs/RUNTIME_INSTALL.md), [operations guide](../../docs/OPERATIONS.md), and [API reference](../../docs/API.md).
