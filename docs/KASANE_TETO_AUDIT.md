# Kasane Teto RVC compatibility audit

This procedure is for an offline, read-only inspection of a user-supplied RVC voice checkpoint and its optional FAISS index before any model is activated in Juliette-RVC-Engine.

## Target runtime

- Engine: `0xShug0/audio.cpp`
- Audited upstream revision: `4000f0c20421d9352a42d4848c52bbb5881c8777`
- RVC family status in that revision: experimental
- Custom voice checkpoint option: `voice_model_path=<file.pth>` (also accepts `.pt`)
- Optional retrieval index: `retrieval_index_file=<file.index>`
- Retrieval blending: `retrieval_blend=<0..1>`
- Packaged base model: `RVC-GGUF/rvc-f16.gguf` from the upstream `audio-cpp/audio.cpp-gguf` package.

Important: the RVC GGUF is the runtime base package. The user's Teto `.pth` is still supplied separately as the custom voice checkpoint. Do not attempt to convert the Teto checkpoint to GGUF unless upstream documentation changes.

## Audit instructions

Inspect the exact user-provided files without modifying them.

1. Identify the checkpoint container and metadata safely. Do not execute pickle, do not use Python `torch.load`, and do not run arbitrary code embedded in the checkpoint.
2. Determine whether the checkpoint appears to be RVC v1 or v2, whether it uses F0, its sample rate, speaker count, and relevant architecture dimensions, only where these can be established from safe metadata inspection.
3. Check whether the pinned audio.cpp loader supports the checkpoint's container layout and tensor names/shapes. Distinguish verified facts from guesses.
4. Inspect the `.index` format, dimensions, vector count, and feature dimension using a safe parser. Do not assume that matching filenames prove the index belongs to the checkpoint.
5. Compare the index feature dimension and expected feature representation with the checkpoint and the pinned audio.cpp retrieval implementation.
6. Identify missing files, unsupported structures, incompatible dimensions, or unsupported training variants.
7. Do not activate the model, upload it elsewhere, rewrite it, or change the original files.

## Required report

Return:
- Exact filenames, sizes, and SHA-256 hashes inspected.
- Checkpoint format/container assessment.
- RVC version, F0 status, sample rate, speaker count, and architecture details, with evidence and confidence.
- Index format and dimensions, and whether it can be paired with this checkpoint.
- Compatibility verdict for the pinned audio.cpp revision: compatible, incompatible, or inconclusive.
- Exact errors or blockers and the minimum changes needed.
- A clear statement whether a real conversion test is still required.

Do not claim that a model works based only on its filename, a JSON catalog entry, or the fact that it is labeled RVC v2. A successful real WAV conversion is the only final proof of inference compatibility.
