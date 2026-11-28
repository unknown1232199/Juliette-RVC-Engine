from __future__ import annotations

import hmac
import os

import gradio as gr
import spaces
import torch


def _authorized(request: gr.Request) -> bool:
    expected = os.getenv("JULIETTE_API_KEY", "")
    supplied = request.headers.get("x-api-key", "") if request else ""
    return bool(expected and supplied and hmac.compare_digest(supplied, expected))


@spaces.GPU(duration=30)
def _allocated_gpu_probe():
    if not torch.cuda.is_available():
        return {
            "ok": False,
            "error": "ZeroGPU function ran without a visible CUDA device",
            "gpu_allocated": False,
            "rvc_inference_ready": False,
        }

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    return {
        "ok": True,
        "gpu_allocated": True,
        "device_name": properties.name,
        "device_total_memory_bytes": properties.total_memory,
        "torch_version": torch.__version__,
        "rvc_inference_ready": False,
        "note": "GPU allocation verified only; no RVC model was loaded and no audio was converted.",
    }


def gpu_probe(request: gr.Request):
    # Authenticate before entering the GPU-decorated function so invalid calls
    # do not consume shared ZeroGPU allocation time.
    if not _authorized(request):
        return {
            "ok": False,
            "error": "unauthorized",
            "gpu_allocated": False,
            "rvc_inference_ready": False,
        }
    return _allocated_gpu_probe()


with gr.Blocks(title="Juliette RVC ZeroGPU Probe") as demo:
    gr.Markdown(
        "# Juliette RVC - ZeroGPU probe\n"
        "Authenticated Phase 0 check. This verifies GPU allocation only; "
        "it does not perform RVC inference."
    )
    result = gr.JSON(label="Probe result")
    run = gr.Button("Check ZeroGPU allocation")
    run.click(fn=gpu_probe, inputs=None, outputs=result, api_name="gpu_probe")

if __name__ == "__main__":
    demo.queue().launch()
