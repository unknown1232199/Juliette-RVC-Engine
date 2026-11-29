# Juliette RVC Engine

Modular, CPU-first RVC v2 service scaffold for Juliette. This repository contains the API, a bounded conversion queue, a conservative model catalog/importer, with a pinned `audio.cpp` CLI by default and an optional Applio subprocess adapter.

**Inference is intentionally gated.** No model is active after import. Conversion stays unavailable until an operator explicitly activates a model and provides a compatible audio.cpp RVC GGUF base package and CLI binary. Kasane Teto compatibility has not been demonstrated.

## Backend audit

Backend: [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp), pinned to commit `4000f0c20421d9352a42d4848c52bbb5881c8777`.

At that exact commit, the RVC model spec and docs declare:
- `--task vc --family rvc --model <RVC GGUF> --backend cpu --audio <wav> --out <wav>`
- user checkpoint: `--request-option voice_model_path=<file.pth>`
- optional FAISS index: `--request-option retrieval_index_file=<file.index>` and `--request-option retrieval_blend=<0..1>`
- native HuBERT content features and RMVPE pitch extraction; offline conversion only.
- a packaged F16 GGUF base model is required. A standalone `.pth` plus `.index` is not the complete runtime package.

The upstream C++ `.pth` loader uses a restricted ZIP/pickle tensor reader (allowlisted globals/opcodes), not Python `torch.load`. This project never deserializes checkpoints. The exact Kasane Teto checkpoint has not been tested; RVC v2 label alone is not proof of compatibility. Upstream RVC is marked experimental.

## Quick start

1. Install Python 3.11 and the pinned dependencies: `pip install -r requirements.txt`.
2. Set `JULIETTE_API_KEY` to a long random secret.
3. Provide a compatible audio.cpp build and RVC GGUF base package using `AUDIOCPP_BIN` and `RVC_BASE_MODEL`. See [the reproducible runtime installer](docs/RUNTIME_INSTALL.md).
4. Run the API behind a TLS reverse proxy, or provide TLS certificate paths to the included launcher.
5. Import the shared Drive folder using the CLI command in [docs/OPERATIONS.md](docs/OPERATIONS.md).
6. Review the catalog and explicitly activate a model before conversion.

The Docker image packages the Python service only. Mount the separately built audio.cpp CLI and RVC GGUF model; no GPU, cloud deployment, or paid service is provisioned by this repository.

## Optional TTS-WebUI provider

The engine can proxy text-to-speech requests to a separately hosted TTS-WebUI instance through its OpenAI-compatible API. Configure `JULIETTE_TTS_BASE_URL` and, if enabled upstream, `JULIETTE_TTS_API_KEY`. This adds `POST /v1/tts/speech` without replacing the existing RVC backend. Send the returned audio to `POST /v1/rvc/convert` to apply a catalog-managed RVC model and its pitch controls. TTS-WebUI and its model extensions must be installed and hosted separately.

## API

See [docs/API.md](docs/API.md) and [docs/OPERATIONS.md](docs/OPERATIONS.md). The default API contract is `POST /v1/rvc/convert` with multipart WAV input and an `X-API-Key` header. The result is a WAV file.

## Safety and limitations

- No pickle execution and no `torch.load` use in this project.
- Imported models are inactive by default.
- Checkpoint ZIPs receive static container/pickle-allowlist inspection plus a limited symbolic tensor metadata pass. Supported tensor rebuild records expose shapes, strides, storage dtypes, and storage byte-size checks; RVC version is reported only as a candidate from the phone embedding dimension. Unsupported pickle constructs fail closed. FAISS `IndexIVFFlat` headers can be read without deserializing the index, but the inverted lists and full index structure are not verified. Header inspection never enables retrieval; `index_validation` remains unverified. Checkpoint/index matching uses exact basenames or a unique single pair within one package; ambiguous or unmatched indexes are not attached.
- The conversion API exposes speaker selection and core pitch/output controls, but the pinned CLI must still be smoke-tested to confirm every option is accepted.
- Upload size, WAV format, duration, import file size, catalog JSON, and queue depth are bounded.
- The service does not download the audio.cpp binary or GGUF base model automatically; the optional installer prepares both outside Git history.
- HTTPS requires TLS termination at a reverse proxy or configured certificate/key files.
- No real inference or Kasane Teto conversion is claimed by the initial scaffold.

## License

Project code: MIT. The audio.cpp backend remains a separate Apache-2.0 third-party dependency; see `THIRD_PARTY_NOTICES.md`. Model weights retain their own licenses.