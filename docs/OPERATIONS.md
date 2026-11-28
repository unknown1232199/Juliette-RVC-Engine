# Operations

## Environment

| Variable | Default | Purpose |
|---|---|---|
| `JULIETTE_API_KEY` | empty | Required secret for protected routes |
| `JULIETTE_DATA_DIR` | `/data` | Persistent catalog and model cache |
| `AUDIOCPP_BIN` | `/opt/audio.cpp/build/bin/audiocpp_cli` | Executable from the pinned audio.cpp build |
| `RVC_BASE_MODEL` | `/models/RVC-GGUF/rvc-f16.gguf` | RVC GGUF base package |
| `MAX_UPLOAD_BYTES` | 20 MiB | WAV upload limit |
| `MAX_AUDIO_SECONDS` | 120 | Maximum input/output duration |
| `CONVERSION_QUEUE_SIZE` | 4 | Maximum waiting jobs |
| `CONVERSION_TIMEOUT_SECONDS` | 180 | Per-conversion timeout |
| `MAX_MODEL_FILE_BYTES` | 2 GiB | Per-file Drive import limit |
| `MAX_IMPORT_TOTAL_BYTES` | 8 GiB | Total Drive import limit |
| `MAX_IMPORT_FILES` | 100 | Maximum downloaded files |
| `TLS_CERTFILE`, `TLS_KEYFILE` | unset | Optional direct TLS certificate/key |

Use a strong randomly generated API key. Keep the data directory on persistent storage with restrictive filesystem permissions.

## Import from a shared Drive folder

Install the pinned dependencies, then run:

```sh
python -m juliette_rvc.cli import-drive --url "https://drive.google.com/drive/folders/SHARED_FOLDER_ID"
```

The importer downloads into a temporary staging directory, rejects symlinks/path escapes, checks file-count and size limits, validates JSON syntax without executing it, computes SHA-256 hashes, and copies accepted assets into a persistent content-addressed cache.

A `.pth` / `.pt` checkpoint must be a ZIP-based PyTorch checkpoint, matching the supported container path in the pinned audio.cpp loader. This is only a header/container check; this service does not unpickle it, import it as Python, or call `torch.load`.

A `.index` is paired only when exactly one index has the same case-insensitive basename as the checkpoint. If zero or multiple candidates exist, no index is attached. The importer does not infer pairing from fuzzy names.

Every imported record is inactive. Review the catalog, inspect provenance and licensing, and activate explicitly through the authenticated API before use.

**Import note:** the Drive folder downloader obtains the folder contents before post-download file-size accounting. Run imports only against a folder you control and keep its contents within the configured limits. Do not treat these limits as a hard network-transfer cap.

## audio.cpp backend

The backend source is pinned to commit `4000f0c20421d9352a42d4848c52bbb5881c8777`. The project does not clone or build it automatically. Build/install the CPU CLI separately and provide:
- executable path in `AUDIOCPP_BIN`;
- compatible RVC GGUF base package path in `RVC_BASE_MODEL`.

The adapter uses only documented RVC arguments at the pinned commit. It sets `--backend cpu`, `--task vc`, `--family rvc`, the model GGUF path, the WAV paths, and `voice_model_path`; it adds `retrieval_index_file` only for an imported matching index.

RVC is marked experimental upstream. The exact Kasane Teto checkpoint has not been verified or converted. No compatibility claim should be made until the actual model files are inspected by the backend and a real WAV conversion completes successfully. The C++ loader uses a restricted parser for supported checkpoint structures; it is not a promise that every arbitrary PyTorch checkpoint is supported.

## HTTPS

For production, terminate TLS at a trusted reverse proxy and forward traffic to the service over a private network. Alternatively set both `TLS_CERTFILE` and `TLS_KEYFILE` to valid PEM files. Do not expose the unauthenticated health route to an untrusted public network if queue status is sensitive.

## Resource limits

The queue has one worker and a bounded waiting capacity. Keep CPU threads conservative on small hosts. The service does not enable GPU. Do not expose this API to the public internet without TLS, firewall restrictions, and a strong API key.

## Test

```sh
python -m pytest -q
```

The tests cover validation, API key enforcement, inactive-model gating, catalog activation, and queue behavior. They do not run audio.cpp inference or validate Kasane Teto.
