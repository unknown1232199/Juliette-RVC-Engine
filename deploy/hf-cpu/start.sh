#!/usr/bin/env bash
set -Eeuo pipefail

export JULIETTE_RUNTIME_ROOT="${JULIETTE_RUNTIME_ROOT:-/data/runtime}"
export JULIETTE_DATA_DIR="${JULIETTE_DATA_DIR:-/data}"

echo "Preparing the pinned CPU-only audio.cpp RVC runtime..."
/app/install_audio_cpp_runtime.sh

export AUDIOCPP_BIN="${JULIETTE_RUNTIME_ROOT}/src/audio.cpp/build/linux-cpu-release/bin/audiocpp_cli"
export RVC_BASE_MODEL="${JULIETTE_RUNTIME_ROOT}/models/RVC-GGUF/rvc-f16.gguf"

test -x "$AUDIOCPP_BIN"
test -s "$RVC_BASE_MODEL"

echo "Starting Juliette RVC API on port 8000."
exec python -m juliette_rvc.run
