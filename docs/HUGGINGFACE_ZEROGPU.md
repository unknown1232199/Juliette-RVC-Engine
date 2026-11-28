# Hugging Face ZeroGPU integration status

## Current status

The main Juliette RVC Engine is a FastAPI service around the pinned CPU-first `audio.cpp` CLI. Hugging Face ZeroGPU is a separate Gradio execution environment; it is not something that can be installed into Wispbyte or enabled by adding a GitHub dependency.

The initial integration is deliberately split into two phases:

1. **Phase 0 probe** (`deploy/hf-zerogpu`): checks authenticated ZeroGPU allocation and PyTorch CUDA visibility. It performs no RVC inference.
2. **Phase 1 inference adapter** (not implemented): must load a supported RVC model safely, execute a real WAV conversion, and return a WAV through an authenticated Gradio API before Wispbyte is connected.

## Deploy the Phase 0 probe

Follow `deploy/hf-zerogpu/README.md`. Create a Gradio Space, select ZeroGPU hardware in Space settings, and store `JULIETTE_API_KEY` as a Space secret. Copy only the files in that directory into the Space root.

Do not deploy the current FastAPI Docker image as a ZeroGPU Space. ZeroGPU Spaces use the Gradio SDK and the `spaces.GPU` decorator; the existing Dockerfile and CPU CLI installer are a different runtime.

## Required acceptance tests before bot integration

- Authenticated request receives a ZeroGPU allocation.
- Unauthenticated request is rejected.
- Cold-start and queued-call latency are measured.
- Current daily quota and account eligibility are confirmed.
- A real WAV is converted with at least two distinct RVC model families/variants.
- Output WAV is valid, finite, audible, and has expected duration/sample rate.
- The Space returns an explicit quota/unavailable error when GPU capacity cannot be acquired.

Until all inference tests pass, the Space must report `rvc_inference_ready: false`. Do not configure Wispbyte to call it as a converter.

## API hardening in this change

- The FastAPI catalog no longer returns local checkpoint/index filesystem paths.
- `/health` reports `degraded` when the local audio.cpp binary or base GGUF is missing, rather than claiming the runtime is ready.
- Backend validation failures are mapped to HTTP 422 instead of leaking as generic 500 errors.
