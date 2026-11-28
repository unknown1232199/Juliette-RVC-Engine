# Hugging Face RVC model import

The Engine can import a public RVC inference checkpoint directly from the Hugging Face Hub. It downloads explicitly named .pth and optional .index files, checks size limits, inspects the checkpoint, and keeps the model inactive until an operator activates it.

## Reference model for a first test

- Repository: YukiKaze1337/DaFeiYu_rvc_v2_40k
- Checkpoint: dafeiyu.pth
- Index: added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index
- Format: RVC v2, 40 kHz, F0-enabled; model card identifies MIT license.
- Start with semitone_shift=0 to avoid intentionally transposing the source.

This is a test voice model, not a TTS model and not a replacement for a user's own voice model. Review the model card and usage terms before use.

## Import

Send an authenticated multipart request:

```bash
curl -X POST "$JULIETTE_RVC_URL/v1/library/huggingface/import" \
  -H "X-API-Key: $JULIETTE_API_KEY" \
  -F "repo_id=YukiKaze1337/DaFeiYu_rvc_v2_40k" \
  -F "checkpoint_file=dafeiyu.pth" \
  -F "index_file=added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index" \
  -F "model_id=hf-dafeiyu-rvc-v2"
```

The response reports the model as inactive. Inspect readiness, then activate it explicitly. Importing does not prove loader compatibility or successful conversion; run a short WAV conversion first.

## Pitch guidance

- Keep semitone_shift=0 when preserving source pitch.
- For the Applio backend, f0_method=rmvpe is the default pitch extractor and can be overridden per request.
- unvoiced_protection is limited to 0.0–0.5.
- Keep retrieval blend at 0 until the index passes feature-dimension validation.
