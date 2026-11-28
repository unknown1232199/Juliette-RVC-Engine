---
title: Juliette RVC ZeroGPU Probe
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
python_version: "3.10"
suggested_hardware: zero
---

# Juliette RVC - ZeroGPU feasibility probe

This Space is a **Phase 0 hardware/API probe only**. It verifies that an authenticated caller can trigger a short ZeroGPU allocation and that PyTorch can see the assigned CUDA device.

It does **not** load RVC checkpoints, download voice models, or convert audio. A successful probe is not evidence of RVC compatibility.

## Configure the Space

1. Create a new Hugging Face Space using the Gradio SDK.
2. Select ZeroGPU hardware in the Space settings (if the account is eligible).
3. Add a Space secret named `JULIETTE_API_KEY` with a long random value.
4. Copy `app.py` and `requirements.txt` from this directory to the Space root.
5. Wait for the build, then call the `gpu_probe` Gradio API endpoint with the same API key in the `X-API-Key` request header.

Do not put the API key in the Space README, source code, URL, or a public Gradio textbox. Store it only as a Space secret and in the private Wispbyte environment when/if the integration is approved.

## Result interpretation

- `gpu_allocated: true`: ZeroGPU assigned a CUDA device to this short function.
- `gpu_allocated: false`: the request did not receive a usable CUDA device.
- `rvc_inference_ready: false`: always false in this probe; the RVC inference adapter has not been implemented here.

This probe intentionally does not offer a fake `/v1/audio/convert` endpoint. The next implementation stage must add a tested RVC inference adapter and a real WAV conversion test before exposing conversion to the bot.

## Limits

ZeroGPU is shared, quota-limited compute, not a permanent 24/7 host. A successful probe does not guarantee daily capacity, latency, cold-start time, or sustained Discord traffic. Re-check current Hugging Face account eligibility, hardware availability, and quota before deployment.
