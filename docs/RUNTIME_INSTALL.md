# Installing the audio.cpp RVC runtime

This installs the two runtime prerequisites outside the Git repository:

- the `audiocpp_cli` binary, built from the exact audio.cpp commit pinned by Juliette-RVC-Engine;
- the official `RVC-GGUF/rvc-f16.gguf` base package from an immutable Hugging Face revision.

The installer does not download or activate a user voice, change Wispbyte, deploy a service, or spend money. It only prepares files on the machine where you run it. The CPU build requires a Linux x64/arm64 build environment with Git, CMake, curl, GCC/G++, and the dependencies listed by the upstream audio.cpp Linux build guide. GCC 13 or newer is recommended upstream.

## Run

From the repository root:

```bash
chmod +x scripts/install_audio_cpp_runtime.sh
JULIETTE_RUNTIME_ROOT=/data/runtime ./scripts/install_audio_cpp_runtime.sh
```

The build is intentionally CPU-only. It builds the RVC family from source at commit `4000f0c20421d9352a42d4848c52bbb5881c8777`; it does not substitute a newer prebuilt release whose source revision differs from the pinned commit.

The base GGUF is fetched from Hugging Face revision `96367c9cb9d7484206d629ba92a8745af03499c6`. The installer checks the GGUF magic and prints its SHA-256 after download. It does not claim a cryptographically verified upstream checksum.

## Configure the service

Set the environment variables printed by the installer:

- `AUDIOCPP_BIN`: path to the generated `audiocpp_cli`.
- `RVC_BASE_MODEL`: path to `rvc-f16.gguf`.

These correspond to the service's existing configuration variables. The repository deliberately does not commit compiled binaries or model weights; they are large, platform-specific runtime artifacts and should live in the runtime data volume, not Git history.

## What this does not prove

A successful build and `--help` smoke check prove only that the CLI executable was built and starts. They do not prove that a particular user `.pth` checkpoint is accepted or that conversion produces a valid WAV. The actual Kasane Teto conversion test remains a separate step.

## Upstream references

- audio.cpp source and build instructions: https://github.com/0xShug0/audio.cpp
- pinned audio.cpp source commit: https://github.com/0xShug0/audio.cpp/commit/4000f0c20421d9352a42d4848c52bbb5881c8777
- official RVC GGUF package: https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/96367c9cb9d7484206d629ba92a8745af03499c6/RVC-GGUF
- audio.cpp GGUF package license table: https://huggingface.co/audio-cpp/audio.cpp-gguf
