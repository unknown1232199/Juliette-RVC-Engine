#!/usr/bin/env bash
set -Eeuo pipefail

AUDIOCPP_COMMIT="4000f0c20421d9352a42d4848c52bbb5881c8777"
GGUF_REVISION="96367c9cb9d7484206d629ba92a8745af03499c6"
REPO_URL="https://github.com/0xShug0/audio.cpp.git"
GGUF_URL="https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/${GGUF_REVISION}/RVC-GGUF/rvc-f16.gguf"
ROOT="${JULIETTE_RUNTIME_ROOT:-/data/runtime}"
SOURCE_DIR="${ROOT}/src/audio.cpp"
MODEL_DIR="${ROOT}/models/RVC-GGUF"
BINARY="${SOURCE_DIR}/build/linux-cpu-release/bin/audiocpp_cli"
MODEL="${MODEL_DIR}/rvc-f16.gguf"

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
for tool in git cmake curl sha256sum od; do
  command -v "$tool" >/dev/null 2>&1 || fail "Missing required tool: $tool"
done
command -v gcc >/dev/null 2>&1 || fail "GCC is required (GCC 13+ recommended by audio.cpp)."
command -v g++ >/dev/null 2>&1 || fail "G++ is required (GCC 13+ recommended by audio.cpp)."

mkdir -p "$ROOT" "$MODEL_DIR"

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  mkdir -p "$(dirname "$SOURCE_DIR")"
  git clone --filter=blob:none "$REPO_URL" "$SOURCE_DIR"
fi
git -C "$SOURCE_DIR" fetch --tags origin
git -C "$SOURCE_DIR" checkout --detach "$AUDIOCPP_COMMIT"
git -C "$SOURCE_DIR" submodule update --init --recursive

if [[ ! -x "$SOURCE_DIR/scripts/build_linux.sh" ]]; then
  fail "Pinned audio.cpp checkout does not contain scripts/build_linux.sh"
fi

(
  cd "$SOURCE_DIR"
  ./scripts/build_linux.sh --backend cpu --model-set custom --models rvc --deployment-build --target audiocpp_cli
)

[[ -x "$BINARY" ]] || fail "Build finished but expected CLI was not found at $BINARY"
"$BINARY" --help >/dev/null || fail "The built audio.cpp CLI failed its --help smoke check"

if [[ ! -s "$MODEL" ]]; then
  tmp="${MODEL}.part"
  rm -f "$tmp"
  curl --fail --location --retry 3 --retry-delay 2 "$GGUF_URL" --output "$tmp"
  magic="$(od -An -tc -N4 "$tmp" | tr -d ' \n')"
  [[ "$magic" == "GGUF" ]] || { rm -f "$tmp"; fail "Downloaded base model does not have GGUF magic"; }
  mv "$tmp" "$MODEL"
fi

magic="$(od -An -tc -N4 "$MODEL" | tr -d ' \n')"
[[ "$magic" == "GGUF" ]] || fail "Existing base model is not a GGUF file"
printf 'audio.cpp CLI: %s\n' "$BINARY"
printf 'RVC base model: %s\n' "$MODEL"
printf 'Base model SHA-256: '
sha256sum "$MODEL"
printf '\nSet these environment variables for Juliette-RVC-Engine:\n'
printf 'AUDIOCPP_BIN=%s\n' "$BINARY"
printf 'RVC_BASE_MODEL=%s\n' "$MODEL"
