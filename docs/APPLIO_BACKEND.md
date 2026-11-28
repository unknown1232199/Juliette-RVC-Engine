# Optional Applio backend

Applio is an optional, separately installed inference runtime. The default backend remains
`audio.cpp`. This repository does not install PyTorch, Applio, or their model dependencies
into the API environment.

## Configure

Set these environment variables on the API host:

- `JULIETTE_RVC_BACKEND=applio`
- `APPLIO_ROOT=/opt/Applio` (directory containing `core.py`)
- `APPLIO_PYTHON=/opt/applio-venv/bin/python` (Python executable from Applio's own environment)
- `CONVERSION_TIMEOUT_SECONDS=180` (or an appropriate value for the host)

Optional inference defaults:

- `APPLIO_F0_METHOD=rmvpe`
- `APPLIO_EMBEDDER_MODEL=contentvec`

Restart the API after changing its environment. To return to the default backend, set
`JULIETTE_RVC_BACKEND=audiocpp` or remove the variable.

## API behavior

The existing `POST /v1/rvc/convert` contract is retained. WAV input and output, API-key
authentication, catalog activation, checkpoint SHA-256 verification, bounded queue, and
conversion timeout remain in place. A positive `retrieval_blend` requires an imported index
whose pairing and feature dimension have already been validated by the catalog.

The adapter invokes the Applio CLI as a subprocess with an argument array, never through a
shell. It does not download Applio or execute model files during import/static inspection.
The model is loaded by the separately installed Applio runtime during conversion.

## Important limitations

- Applio CLI flags and model support can vary by release. Install and pin a tested Applio
  revision in its own environment before selecting this backend.
- This adapter has not been validated against a real Applio installation or WAV conversion.
  A successful health check only confirms that the configured checkout and entrypoint exist.
- No claim is made that any particular RVC checkpoint or FAISS index is compatible. Verify
  with a short WAV inference before enabling the backend for users.
- Applio/PyTorch is not suitable for the constrained Wispbyte bot container. Keep inference
  on a separate host with adequate RAM/CPU/GPU.
- Model weights and third-party dependencies may have separate licenses. Check them before use.
