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

## CLI mapping

The adapter uses Applio's `core.py infer` command and its documented CLI options:

- `semitone_shift` maps to `--pitch`.
- `speaker_id` maps to `--sid`.
- `retrieval_blend` maps to `--index-rate`; `--index-path` is always supplied because
  Applio marks it required, using an empty value when retrieval is disabled.
- `rms_mix_rate` maps to `--volume-envelope`.
- `unvoiced_protection` maps to `--protect`.
- `APPLIO_F0_METHOD`, `APPLIO_EMBEDDER_MODEL`, and WAV export map to
  `--f0-method`, `--embedder-model`, and `--export-format WAV`.

Applio's current CLI does not expose the API's `output_sample_rate` or
`pitch_filter_radius` controls. The adapter therefore rejects non-default values for those
fields rather than silently ignoring them. Other backends may support them.

## API behavior and resource handling

The existing `POST /v1/rvc/convert` contract is retained. WAV input and output, API-key
authentication, catalog activation, checkpoint SHA-256 verification, bounded queue, and
conversion timeout remain in place. A positive `retrieval_blend` requires an imported index
whose pairing and feature dimension have already been validated by the catalog.

The adapter invokes Applio as a subprocess with an argument array, never through a shell.
It discards stdout, captures stderr for failures, hashes large model files off the event loop,
kills the child process on timeout or cancellation, and checks the output file size before
reading it into memory. It does not download Applio or execute model files during static
inspection. The model is loaded by the separately installed Applio runtime during conversion.

## Important limitations

- CLI options can vary by Applio revision. Pin a specific revision and verify its
  `core.py infer --help` output before deployment.
- Automated tests use a small fake CLI process to verify argument mapping and WAV handling;
  they do not run Applio, PyTorch, a GPU, or a real RVC model.
- This adapter has not been validated against a real Applio installation or real WAV
  conversion. A successful health check only confirms that the configured checkout,
  entrypoint, and Python executable exist.
- No claim is made that any particular RVC checkpoint or FAISS index is compatible. Verify
  with a short WAV inference before enabling the backend for users.
- Applio/PyTorch is not suitable for the constrained Wispbyte bot container. Keep inference
  on a separate host with adequate RAM/CPU/GPU.
- Model weights and third-party dependencies may have separate licenses. Check them before use.
