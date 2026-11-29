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
| `JULIETTE_TTS_BASE_URL` | empty | Optional TTS-WebUI host, such as `http://tts-webui:7778` |
| `JULIETTE_TTS_API_KEY` | empty | Optional Bearer key configured in the TTS-WebUI OpenAI TTS API extension |
| `JULIETTE_TTS_TIMEOUT_SECONDS` | 180 | TTS request timeout |

Use a strong randomly generated API key. Keep the data directory on persistent storage with restrictive filesystem permissions.

## Import from a shared Drive folder

Install the pinned dependencies, then run:

```sh
python -m juliette_rvc.cli import-drive --url "https://drive.google.com/drive/folders/SHARED_FOLDER_ID"

# Assign the bot-compatible ID when the folder contains exactly one checkpoint:
python -m juliette_rvc.cli import-drive --url "https://drive.google.com/drive/folders/SHARED_FOLDER_ID" --model-id kasane-teto-synthv-rvc-v2

# Or import a local ZIP package containing a .pth/.pt and optional .index:
python -m juliette_rvc.cli import-zip --path "/path/to/model-package.zip"
```

The importer downloads into a temporary staging directory, rejects symlinks/path escapes, checks file-count and size limits, validates JSON syntax without executing it, computes SHA-256 hashes, and copies accepted assets into a persistent content-addressed cache. ZIP imports use the same staging/cache flow and additionally reject unsafe paths, duplicate entries, symlinks, encrypted entries, excessive compression ratios, and oversized uncompressed contents. ZIP archives found inside a Drive folder are extracted into isolated staging subdirectories before checkpoint discovery. An optional explicit model ID is accepted only when the import contains exactly one checkpoint.

A `.pth` / `.pt` checkpoint must be a ZIP-based PyTorch checkpoint containing exactly one `data.pkl`. The importer checks ZIP paths, duplicate entries, encryption, uncompressed size, compression ratio, CRCs, and scans pickle opcodes plus referenced globals against a narrow allowlist. It does not execute pickle, import checkpoint globals, call `torch.load`, or deserialize tensors. The static inspector symbolically interprets a deliberately small subset of pickle opcodes without executing them. For supported PyTorch tensor rebuild records, it extracts tensor names, shapes, strides, storage dtypes, and verifies each referenced storage entry's byte length against its declared element count. It reports a candidate RVC version from `enc_p.emb_phone.weight` (256 = v1, 768 = v2) and whether an `enc_p.emb_pitch.weight` tensor exists. Unsupported pickle constructs fail closed to `unsupported_static_pickle_subset`; the inspector still does not establish sample rate, vocoder, embedder, or loader compatibility. Architecture detection is a static structural clue, not proof of inference compatibility.

A `.index` is paired by exact basename, or as the only checkpoint/index pair in a single imported package. For FAISS `IndexIVFFlat` files, the importer reads only the fixed header (`IwFl`) and reports the feature dimension, vector count, IVF list count, and probe count. It does not deserialize the index or inspect the quantizer, inverted lists, vector payload, or complete-file consistency. Other FAISS index types are reported as unsupported/unreadable by this narrow inspector. This is a header observation, not a compatibility verdict: `index_validation` remains `unverified`, and the backend refuses nonzero `retrieval_blend` until the full index structure and checkpoint feature dimensions have both been validated. Filename or package co-location is not proof that an index matches a checkpoint.

Every imported record is inactive. Review the catalog, inspect provenance and licensing, and activate explicitly through the authenticated API before use. The authenticated `POST /v1/library/drive/import` endpoint performs the same Drive import on the running service and can assign a stable ID when exactly one checkpoint is present.

**Import note:** the Drive folder downloader obtains the folder contents before post-download file-size accounting. Run imports only against a folder you control and keep its contents within the configured limits. Do not treat these limits as a hard network-transfer cap.

## audio.cpp backend

The backend source is pinned to commit `4000f0c20421d9352a42d4848c52bbb5881c8777`. The project does not clone or build it automatically. Build/install the CPU CLI separately and provide:
- executable path in `AUDIOCPP_BIN`;
- compatible RVC GGUF base package path in `RVC_BASE_MODEL`.

The adapter sets `--backend cpu`, `--task vc`, `--family rvc`, the model GGUF path, WAV paths, and `voice_model_path`. The conversion API exposes `semitone_shift`, `speaker_id`, `output_sample_rate`, `rms_mix_rate`, `unvoiced_protection`, and `pitch_filter_radius`. It adds `retrieval_index_file` and `retrieval_blend` only when retrieval is requested and an index has been attached. These option names still require a smoke test against the pinned binary; exposing an option is not proof that the binary accepts it.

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


## Verification states

Imported models remain inactive and have `backend_compatibility=unverified`. The catalog records `container_and_pickle_allowlist` separately from backend loader acceptance and a successful real WAV conversion. Passing unit tests or recognizing a ZIP container is not evidence of inference compatibility. Do not manually mark a model conversion-verified without a recorded successful conversion against the configured pinned runtime.
