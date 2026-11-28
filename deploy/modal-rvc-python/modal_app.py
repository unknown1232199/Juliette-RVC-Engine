from __future__ import annotations

import asyncio
import hmac
import io
import os
import tempfile
import threading
import wave
from pathlib import Path

import modal

APP_NAME = "juliette-rvc-python"
MODEL_DIR = "/models"
MODEL_IDS = {"kasane-teto", "kasane-teto-synthv-rvc-v2"}
MODEL_ID = "kasane-teto-synthv-rvc-v2"
CHECKPOINT_PATH = Path(MODEL_DIR) / "kasane_teto.pth"
INDEX_PATH = Path(MODEL_DIR) / "kasane_teto.index"
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "libsndfile1", "build-essential")
    .pip_install(
        "Cython<3",
        "numpy==1.23.5",
        "torch==2.1.1+cu118",
        "torchaudio==2.1.1+cu118",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu118",
    )
    .pip_install(
        "rvc-python==0.1.5",
        "fastapi==0.115.12",
        "python-multipart==0.0.20",
    )
)

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name("juliette-rvc-models", create_if_missing=True)
api_secret = modal.Secret.from_name("juliette-rvc-api")


def _validate_wav(data: bytes) -> None:
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise ValueError("WAV is empty or exceeds the 20 MiB limit")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getcomptype() != "NONE":
                raise ValueError("WAV must use uncompressed PCM")
            if wav.getnchannels() not in (1, 2):
                raise ValueError("WAV must be mono or stereo")
            if wav.getsampwidth() not in (2, 4):
                raise ValueError("WAV must use 16-bit or 32-bit PCM")
            if not 16000 <= wav.getframerate() <= 48000:
                raise ValueError("WAV sample rate must be between 16 and 48 kHz")
            duration = wav.getnframes() / float(wav.getframerate())
            if duration <= 0 or duration > MAX_AUDIO_SECONDS:
                raise ValueError("WAV duration must be between 0 and 120 seconds")
    except wave.Error as exc:
        raise ValueError("Invalid WAV file") from exc


@app.cls(
    image=image,
    gpu="T4",
    volumes={MODEL_DIR: model_volume},
    secrets=[api_secret],
    scaledown_window=300,
    timeout=600,
)
class RVCService:
    @modal.enter()
    def load_runtime(self) -> None:
        from rvc_python.infer import RVCInference

        self.api_key = os.environ.get("JULIETTE_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("JULIETTE_API_KEY is missing from the Modal secret")

        self.lock = threading.Lock()
        self.rvc = RVCInference(models_dir=MODEL_DIR, device="cuda:0")
        self.model_loaded = False

        if CHECKPOINT_PATH.is_file():
            self._load_checkpoint()

    def _set_quality_defaults(self) -> None:
        self.rvc.set_params(
            f0method="rmvpe",
            f0up_key=0,
            index_rate=0.5 if INDEX_PATH.is_file() else 0.0,
            filter_radius=3,
            resample_sr=0,
            rms_mix_rate=0.25,
            protect=0.5,
        )

    def _load_checkpoint(self) -> None:
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError("Kasane Teto checkpoint is not uploaded")
        index = str(INDEX_PATH) if INDEX_PATH.is_file() else ""
        self.rvc.load_model(
            str(CHECKPOINT_PATH),
            version="v2",
            index_path=index,
        )
        self._set_quality_defaults()
        self.model_loaded = True

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
        from fastapi.responses import Response

        api = FastAPI(title="Juliette RVC API", version="0.1.0")

        def authorize(value: str | None) -> None:
            if not value or not hmac.compare_digest(value, self.api_key):
                raise HTTPException(status_code=401, detail="Invalid API key")

        @api.get("/health")
        async def health():
            return {
                "status": "ok" if self.model_loaded else "model_required",
                "engine": "rvc-python",
                "device": "cuda:0",
                "model_id": MODEL_ID if self.model_loaded else None,
                "index_loaded": INDEX_PATH.is_file(),
            }

        @api.post("/admin/model")
        async def upload_model(
            checkpoint: UploadFile = File(...),
            index: UploadFile | None = File(default=None),
            x_api_key: str | None = Header(default=None),
        ):
            authorize(x_api_key)
            if Path(checkpoint.filename or "").suffix.lower() not in {".pth", ".pt"}:
                raise HTTPException(status_code=422, detail="Checkpoint must be .pth or .pt")
            if index is not None and Path(index.filename or "").suffix.lower() != ".index":
                raise HTTPException(status_code=422, detail="Index must use .index extension")

            temp_checkpoint = CHECKPOINT_PATH.with_suffix(".uploading")
            temp_index = INDEX_PATH.with_suffix(".uploading")
            try:
                total = 0
                with temp_checkpoint.open("wb") as target:
                    while chunk := await checkpoint.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_MODEL_BYTES:
                            raise HTTPException(status_code=413, detail="Checkpoint exceeds 2 GiB")
                        target.write(chunk)
                if total == 0:
                    raise HTTPException(status_code=422, detail="Checkpoint is empty")

                if index is not None:
                    total_index = 0
                    with temp_index.open("wb") as target:
                        while chunk := await index.read(1024 * 1024):
                            total_index += len(chunk)
                            if total_index > MAX_MODEL_BYTES:
                                raise HTTPException(status_code=413, detail="Index exceeds 2 GiB")
                            target.write(chunk)
                    if total_index == 0:
                        raise HTTPException(status_code=422, detail="Index is empty")

                temp_checkpoint.replace(CHECKPOINT_PATH)
                if index is not None:
                    temp_index.replace(INDEX_PATH)
                elif INDEX_PATH.exists():
                    INDEX_PATH.unlink()

                model_volume.commit()
                with self.lock:
                    self.model_loaded = False
                    self._load_checkpoint()
                return {
                    "status": "loaded",
                    "model_id": MODEL_ID,
                    "index_loaded": INDEX_PATH.is_file(),
                    "f0method": "rmvpe",
                    "pitch_shift": 0,
                }
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Model load failed: {type(exc).__name__}") from exc
            finally:
                temp_checkpoint.unlink(missing_ok=True)
                temp_index.unlink(missing_ok=True)

        @api.post("/v1/rvc/convert")
        async def convert(
            model_id: str = Form(...),
            file: UploadFile = File(...),
            semitone_shift: int = Form(0),
            retrieval_blend: float = Form(0.5),
            f0method: str = Form("rmvpe"),
            rms_mix_rate: float = Form(0.25),
            unvoiced_protection: float = Form(0.5),
            pitch_filter_radius: int = Form(3),
            x_api_key: str | None = Header(default=None),
        ):
            authorize(x_api_key)
            if model_id not in MODEL_IDS:
                raise HTTPException(status_code=404, detail="Unknown model_id")
            if not self.model_loaded:
                raise HTTPException(status_code=503, detail="Kasane Teto model is not loaded")
            if not -24 <= semitone_shift <= 24:
                raise HTTPException(status_code=422, detail="semitone_shift must be between -24 and 24")
            if not 0.0 <= retrieval_blend <= 1.0:
                raise HTTPException(status_code=422, detail="retrieval_blend must be between 0 and 1")
            if not INDEX_PATH.is_file() and retrieval_blend > 0:
                retrieval_blend = 0.0
            if f0method not in {"rmvpe", "harvest", "crepe", "pm"}:
                raise HTTPException(status_code=422, detail="Unsupported f0method")
            if not 0.0 <= rms_mix_rate <= 1.0 or not 0.0 <= unvoiced_protection <= 1.0:
                raise HTTPException(status_code=422, detail="Audio mix and protection values must be between 0 and 1")
            if not 0 <= pitch_filter_radius <= 7:
                raise HTTPException(status_code=422, detail="pitch_filter_radius must be between 0 and 7")

            wav_bytes = await file.read(MAX_AUDIO_BYTES + 1)
            try:
                _validate_wav(wav_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            try:
                converted = await asyncio.to_thread(
                    self._convert_sync,
                    wav_bytes,
                    semitone_shift,
                    retrieval_blend,
                    f0method,
                    rms_mix_rate,
                    unvoiced_protection,
                    pitch_filter_radius,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"RVC conversion failed: {type(exc).__name__}") from exc

            return Response(
                content=converted,
                media_type="audio/wav",
                headers={"Content-Disposition": 'attachment; filename="converted.wav"'},
            )

        return api

    def _convert_sync(
        self,
        wav_bytes: bytes,
        semitone_shift: int,
        retrieval_blend: float,
        f0method: str,
        rms_mix_rate: float,
        unvoiced_protection: float,
        pitch_filter_radius: int,
    ) -> bytes:
        with self.lock:
            if not self.model_loaded:
                raise RuntimeError("RVC model is not loaded")
            self.rvc.set_params(
                f0method=f0method,
                f0up_key=semitone_shift,
                index_rate=retrieval_blend,
                filter_radius=pitch_filter_radius,
                resample_sr=0,
                rms_mix_rate=rms_mix_rate,
                protect=unvoiced_protection,
            )
            with tempfile.TemporaryDirectory(prefix="juliette-rvc-") as temp:
                source = Path(temp) / "input.wav"
                target = Path(temp) / "converted.wav"
                source.write_bytes(wav_bytes)
                self.rvc.infer_file(str(source), str(target))
                result = target.read_bytes()
                _validate_wav(result)
                return result
