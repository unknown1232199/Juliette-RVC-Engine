from __future__ import annotations

import asyncio
import hmac
import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from typing import Literal
from fastapi.responses import Response

from .backend import AudioCppBackend
from .applio_backend import ApplioBackend
from .catalog import ModelCatalog
from .config import Settings
from .importer import DriveImporter
from .huggingface_importer import HuggingFaceImporter
from .queue import ConversionQueue
from .validation import sha256_file, validate_wav
from .tts_client import TTSProviderError, generate_speech


def _public_model_record(model: dict) -> dict:
    # Never expose server-local filesystem paths through the catalog API.
    fields = (
        "id", "name", "format", "active", "checkpoint_sha256", "index_sha256",
        "index_pairing", "index_dimension_comparison", "index_validation",
        "backend_compatibility", "verification", "checkpoint_inspection",
    )
    return {key: model[key] for key in fields if key in model}


class SpeechRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    voice: str = Field(min_length=1, max_length=200)
    input: str = Field(min_length=1, max_length=10000)
    response_format: Literal["wav", "mp3"] = "wav"


def create_app(settings: Settings | None = None, backend=None, catalog=None) -> FastAPI:
    settings = settings or Settings.from_env()
    if backend is None:
        if settings.rvc_backend == "applio":
            backend = ApplioBackend(
                settings.applio_root, settings.applio_python, settings.worker_timeout_seconds,
                settings.max_upload_bytes, settings.max_audio_seconds,
            )
        else:
            backend = AudioCppBackend(
                settings.audio_cpp_bin, settings.rvc_base_model, settings.worker_timeout_seconds,
                settings.max_upload_bytes, settings.max_audio_seconds,
            )
    queue = ConversionQueue(backend, maxsize=settings.queue_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal catalog
        if catalog is None:
            catalog = ModelCatalog(settings.data_dir / "catalog.json")
        app.state.catalog = catalog
        await queue.start()
        try:
            yield
        finally:
            await queue.close()

    app = FastAPI(title="Juliette RVC Engine", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.queue = queue

    @app.get("/")
    async def service_info():
        return {
            "service": "Juliette RVC Engine",
            "status": "running",
            "deployment_probe": "obiente-github-sync-2026-11-29",
            "api_docs": "/docs",
            "health": "/health",
        }

    async def require_api_key(x_api_key: str | None = Header(default=None)):
        if not settings.api_key:
            raise HTTPException(status_code=503, detail="API key is not configured")
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.get("/health")
    async def health():
        if settings.rvc_backend == "applio":
            checks = backend.health_checks()
            backend_ready = all(checks.values())
            backend_label = "applio-subprocess"
        else:
            binary_exists = settings.audio_cpp_bin.is_file()
            binary_executable = binary_exists and os.access(settings.audio_cpp_bin, os.X_OK)
            base_model_exists = settings.rvc_base_model.is_file()
            checks = {
                "audio_cpp_binary_executable": binary_executable,
                "rvc_base_model_exists": base_model_exists,
            }
            backend_ready = all(checks.values())
            backend_label = "audio.cpp-cpu"
        return {
            "status": "ok" if backend_ready else "degraded",
            "queue_depth": queue.queue.qsize(),
            "backend": backend_label,
            "checks": checks,
        }

    @app.get("/v1/tts/status", dependencies=[Depends(require_api_key)])
    async def tts_status():
        return {
            "provider": "tts-webui",
            "configured": bool(settings.tts_base_url),
            "api_key_configured": bool(settings.tts_api_key),
        }

    @app.post("/v1/tts/speech", dependencies=[Depends(require_api_key)])
    async def tts_speech(request: SpeechRequest):
        try:
            audio, media_type = await generate_speech(
                settings,
                model=request.model,
                voice=request.voice,
                text=request.input,
                response_format=request.response_format,
            )
        except TTSProviderError as exc:
            status_code = 504 if "timed out" in str(exc) else 503
            if "HTTP " in str(exc):
                status_code = 502
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        extension = "wav" if media_type == "audio/wav" else "mp3"
        return Response(
            content=audio,
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename=speech.{extension}"},
        )

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def models():
        return {"data": [_public_model_record(item) for item in catalog.list_models()]}

    @app.get("/v1/models/{model_id}/readiness", dependencies=[Depends(require_api_key)])
    async def model_readiness(model_id: str):
        model = catalog.get(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="model not found")

        checkpoint_value = model.get("checkpoint_path")
        checkpoint = Path(checkpoint_value) if checkpoint_value else None
        checkpoint_exists = bool(checkpoint and checkpoint.is_file())
        expected_hash = model.get("checkpoint_sha256")
        hash_matches = False
        if checkpoint_exists and expected_hash:
            try:
                actual_hash = await asyncio.to_thread(sha256_file, checkpoint)
                hash_matches = actual_hash == expected_hash
            except OSError:
                hash_matches = False

        checks = {"model_active": bool(model.get("active", False))}
        if settings.rvc_backend == "applio":
            checks.update(backend.health_checks())
        else:
            binary_exists = settings.audio_cpp_bin.is_file()
            binary_executable = binary_exists and os.access(settings.audio_cpp_bin, os.X_OK)
            base_model_exists = settings.rvc_base_model.is_file()
            checks.update({
                "audio_cpp_binary_exists": binary_exists,
                "audio_cpp_binary_executable": binary_executable,
                "rvc_base_model_exists": base_model_exists,
            })
        checks.update({
            "checkpoint_exists": checkpoint_exists,
            "checkpoint_hash_matches": hash_matches,
        })
        blockers = [name for name, passed in checks.items() if not passed]
        verification = model.get("verification") or {}
        tensor_inspection = (model.get("checkpoint_inspection") or {}).get("tensor_inspection") or {}
        conversion_verified = bool(verification.get("conversion_verified", False))
        return {
            "model_id": model_id,
            "ready_to_attempt": not blockers,
            "checks": checks,
            "blockers": blockers,
            "inspection_level": tensor_inspection.get("inspection_level", "unavailable"),
            "conversion_verified": conversion_verified,
            "inference_compatibility": "verified" if conversion_verified else "unverified",
            "index_validation": model.get("index_validation", "not_present"),
            "note": "ready_to_attempt means local prerequisites passed; it does not guarantee model-loader acceptance or successful WAV conversion.",
        }

    @app.put("/v1/models/{model_id}/activate", dependencies=[Depends(require_api_key)])
    async def activate(model_id: str):
        model = catalog.activate(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="model not found")
        return {"data": _public_model_record(model)}

    @app.put("/v1/models/{model_id}/deactivate", dependencies=[Depends(require_api_key)])
    async def deactivate(model_id: str):
        model = catalog.deactivate(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="model not found")
        return {"data": _public_model_record(model)}

    @app.post("/v1/library/drive/import", dependencies=[Depends(require_api_key)])
    async def import_drive_library(
        folder_url: str = Form(...),
        model_id: str | None = Form(default=None),
    ):
        importer = DriveImporter(
            folder_url,
            settings.data_dir / "models",
            settings.max_model_file_bytes,
            settings.max_import_total_bytes,
            settings.max_import_files,
        )
        try:
            records = await asyncio.to_thread(importer.import_folder, model_id)
            if not records:
                raise HTTPException(status_code=422, detail="Drive folder contains no supported RVC checkpoints")
            catalog.add_many(records)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "imported": len(records),
            "data": [_public_model_record(item) for item in records],
            "all_models_inactive": True,
        }

    @app.post("/v1/library/huggingface/import", dependencies=[Depends(require_api_key)])
    async def import_huggingface_model(
        repo_id: str = Form(...),
        checkpoint_file: str = Form(...),
        index_file: str | None = Form(default=None),
        model_id: str = Form(...),
    ):
        importer = HuggingFaceImporter(
            repo_id,
            checkpoint_file,
            index_file,
            settings.data_dir / "models",
            settings.max_model_file_bytes,
            settings.max_import_total_bytes,
        )
        try:
            record = await asyncio.to_thread(importer.import_model, model_id)
            catalog.add_many([record])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "imported": 1,
            "data": [_public_model_record(record)],
            "all_models_inactive": True,
        }

    @app.post("/v1/rvc/convert", dependencies=[Depends(require_api_key)])
    async def convert(
        model_id: str = Form(...),
        file: UploadFile = File(...),
        semitone_shift: int = Form(0),
        retrieval_blend: float = Form(0.0),
        speaker_id: int = Form(0),
        output_sample_rate: int = Form(0),
        rms_mix_rate: float = Form(0.25),
        unvoiced_protection: float = Form(0.33),
        pitch_filter_radius: int = Form(3),
        f0_method: str | None = Form(default=None),
    ):
        if not -24 <= semitone_shift <= 24:
            raise HTTPException(status_code=422, detail="semitone_shift must be between -24 and 24")
        if not 0.0 <= retrieval_blend <= 1.0:
            raise HTTPException(status_code=422, detail="retrieval_blend must be between 0 and 1")
        if not 0 <= speaker_id <= 255:
            raise HTTPException(status_code=422, detail="speaker_id must be between 0 and 255")
        if output_sample_rate != 0 and not 16000 <= output_sample_rate <= 48000:
            raise HTTPException(status_code=422, detail="output_sample_rate must be 0 or between 16000 and 48000")
        if not 0.0 <= rms_mix_rate <= 1.0:
            raise HTTPException(status_code=422, detail="rms_mix_rate must be between 0 and 1")
        if not 0.0 <= unvoiced_protection <= 0.5:
            raise HTTPException(status_code=422, detail="unvoiced_protection must be between 0 and 0.5")
        if f0_method is not None:
            if settings.rvc_backend != "applio":
                raise HTTPException(status_code=422, detail="f0_method is configurable only with the Applio backend")
            if f0_method not in {"crepe", "rmvpe", "fcpe", "hybrid[crepe+rmvpe]", "hybrid[crepe+fcpe]", "hybrid[rmvpe+fcpe]", "hybrid[crepe+rmvpe+fcpe]"}:
                raise HTTPException(status_code=422, detail="unsupported f0_method")
        if not 0 <= pitch_filter_radius <= 7:
            raise HTTPException(status_code=422, detail="pitch_filter_radius must be between 0 and 7")
        model = catalog.get(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="model not found")
        if not model.get("active", False):
            raise HTTPException(status_code=409, detail="model is inactive; activate it explicitly first")
        wav_bytes = await file.read(settings.max_upload_bytes + 1)
        try:
            validate_wav(wav_bytes, settings.max_upload_bytes, settings.max_audio_seconds)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            result = await queue.submit(
                model, wav_bytes, semitone_shift, retrieval_blend,
                speaker_id=speaker_id,
                output_sample_rate=output_sample_rate,
                rms_mix_rate=rms_mix_rate,
                unvoiced_protection=unvoiced_protection,
                pitch_filter_radius=pitch_filter_radius,
                **({"f0_method": f0_method} if f0_method is not None else {}),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            if "queue is full" in str(exc):
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(
            content=result,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=converted.wav"},
        )

    return app


app = create_app()
