import asyncio
import io
import wave
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from juliette_rvc.api import create_app
from juliette_rvc.catalog import ModelCatalog
from juliette_rvc.config import Settings
from juliette_rvc.faiss_index import inspect_faiss_ivf_flat_header
from juliette_rvc.queue import ConversionQueue
from juliette_rvc.validation import validate_checkpoint_header, validate_json_bytes, validate_wav


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buffer.getvalue()


def settings(tmp_path):
    return Settings(
        api_key="test-secret",
        data_dir=tmp_path,
        audio_cpp_bin=tmp_path / "missing-cli",
        rvc_base_model=tmp_path / "missing.gguf",
        max_upload_bytes=1024 * 1024,
        max_audio_seconds=10,
        queue_size=1,
        worker_timeout_seconds=5,
        max_model_file_bytes=1024,
        max_import_total_bytes=2048,
        max_import_files=10,
        tls_certfile=None,
        tls_keyfile=None,
    )


def test_json_static_validation():
    assert validate_json_bytes(b'{"version": 1}') == {"version": 1}


def test_json_rejects_scalar_and_oversize():
    for payload in (b"null", b"x" * 20):
        try:
            validate_json_bytes(payload, max_bytes=10)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid JSON input was accepted")


def test_wav_validation():
    info = validate_wav(wav_bytes(), 1024 * 1024, 10)
    assert info.sample_rate == 16000
    assert info.duration == 0.1


def test_catalog_inactive_by_default_and_activation(tmp_path):
    catalog = ModelCatalog(tmp_path / "catalog.json")
    catalog.add_many([{"id": "teto", "name": "Kasane Teto"}])
    assert catalog.get("teto")["active"] is False
    assert catalog.activate("teto")["active"] is True
    assert catalog.deactivate("teto")["active"] is False


def test_api_auth_and_inactive_gate(tmp_path):
    cfg = settings(tmp_path)
    catalog = ModelCatalog(tmp_path / "catalog.json")
    catalog.add_many([{"id": "voice-a", "name": "voice-a", "checkpoint_path": "/not-used"}])
    app = create_app(cfg, backend=object(), catalog=catalog)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").status_code == 401
        headers = {"X-API-Key": "test-secret"}
        assert client.get("/v1/models", headers=headers).status_code == 200
        response = client.post(
            "/v1/rvc/convert",
            headers=headers,
            data={"model_id": "voice-a"},
            files={"file": ("in.wav", wav_bytes(), "audio/wav")},
        )
        assert response.status_code == 409


class FakeBackend:
    async def convert(self, model, audio, semitone_shift, retrieval_blend, **conversion_options):
        await asyncio.sleep(0)
        return audio


def test_bounded_queue_runs_job():
    async def run():
        queue = ConversionQueue(FakeBackend(), maxsize=1)
        await queue.start()
        try:
            result = await queue.submit({"id": "m"}, b"payload", speaker_id=0, output_sample_rate=0)
            assert result == b"payload"
        finally:
            await queue.close()
    asyncio.run(run())



def test_checkpoint_container_static_inspection(tmp_path):
    path = tmp_path / "voice.pth"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("voice/data.pkl", bytes.fromhex("80027d71002e"))
        archive.writestr("voice/byteorder", b"little")
    report = validate_checkpoint_header(path)
    assert report["container"] == "pytorch_zip"
    assert report["inspection_level"] == "container_and_pickle_allowlist"
    assert report["architecture_verified"] is False


def test_checkpoint_rejects_unsafe_pickle_global(tmp_path):
    path = tmp_path / "bad.pth"
    payload = bytes.fromhex("800263706f7369780a73797374656d0a2e")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("bad/data.pkl", payload)
    try:
        validate_checkpoint_header(path)
    except ValueError as exc:
        assert "non-allowlisted global" in str(exc)
    else:
        raise AssertionError("unsafe pickle global was accepted")


def test_checkpoint_rejects_zip_slip_member(tmp_path):
    path = tmp_path / "slip.pth"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("../escape", b"x")
        archive.writestr("slip/data.pkl", bytes.fromhex("80027d71002e"))
    try:
        validate_checkpoint_header(path)
    except ValueError as exc:
        assert "unsafe member path" in str(exc)
    else:
        raise AssertionError("unsafe ZIP member path was accepted")



def test_import_zip_package_keeps_index_unverified(tmp_path):
    from juliette_rvc.importer import DriveImporter

    package = tmp_path / "voice-package.zip"
    checkpoint_buffer = io.BytesIO()
    with zipfile.ZipFile(checkpoint_buffer, "w", compression=zipfile.ZIP_STORED) as checkpoint_zip:
        checkpoint_zip.writestr("voice/data.pkl", bytes.fromhex("80027d71002e"))
    metadata = b'{"files":[{"name":"model.pth"},{"name":"model.index"}]}'
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("model.pth", checkpoint_buffer.getvalue())
        archive.writestr("model.index", b"index-candidate")
        archive.writestr("metadata.json", metadata)
    importer = DriveImporter("", tmp_path / "cache", 1024 * 1024, 2 * 1024 * 1024, 10)
    records = importer.import_zip(package)
    assert len(records) == 1
    assert records[0]["index_path"] is not None
    assert records[0]["index_validation"] == "unverified"
    assert records[0]["active"] is False
    assert records[0]["verification"]["conversion_verified"] is False


def test_import_zip_rejects_path_traversal(tmp_path):
    from juliette_rvc.importer import DriveImporter

    package = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("../escape.pth", b"not-a-model")
    importer = DriveImporter("", tmp_path / "cache", 1024 * 1024, 2 * 1024 * 1024, 10)
    try:
        importer.import_zip(package)
    except ValueError as exc:
        assert "unsafe member path" in str(exc)
    else:
        raise AssertionError("unsafe ZIP path was accepted")



def test_faiss_ivf_flat_header_is_read_without_deserialization(tmp_path):
    import struct

    path = tmp_path / "voice.index"
    header = b"IwFl" + struct.pack("<iqqq?i", 768, 5221, 1 << 20, 1 << 20, True, 1)
    header += struct.pack("<Qi", 133, 1)
    path.write_bytes(header + b"unparsed-index-body")
    report = inspect_faiss_ivf_flat_header(path)
    assert report["format"] == "faiss_indexivfflat"
    assert report["dimension"] == 768
    assert report["vector_count"] == 5221
    assert report["nlist"] == 133
    assert report["inspection_level"] == "fixed_header_only"
    assert report["complete_index_verified"] is False


def test_faiss_header_rejects_unknown_or_truncated_index(tmp_path):
    path = tmp_path / "bad.index"
    path.write_bytes(b"not-faiss" + b"\x00" * 64)
    try:
        inspect_faiss_ivf_flat_header(path)
    except ValueError as exc:
        assert "unsupported FAISS index type" in str(exc)
    else:
        raise AssertionError("unknown FAISS index type was accepted")


def test_static_tensor_pickle_metadata_and_storage_size():
    from juliette_rvc.pickle_static import inspect_checkpoint_tensors

    raw = (
        b"\x80\x02}"
        b"("
        b"U\x06weight"
        b"ctorch._utils\n_rebuild_tensor\n"
        b"("
        b"("
        b"U\x07storage"
        b"ctorch\nFloatStorage\n"
        b"U\x010"
        b"U\x03cpu"
        b"K\x04"
        b"tQ"
        b"K\x00"
        b"K\x02K\x02\x86"
        b"K\x02K\x01\x86"
        b"tR"
        b"u."
    )
    report = inspect_checkpoint_tensors(
        raw,
        {"model/data.pkl": len(raw), "model/data/0": 16},
        "model/data.pkl",
    )
    assert report["tensor_count"] == 1
    assert report["tensors"][0]["shape"] == [2, 2]
    assert report["tensors"][0]["dtype"] == "FloatStorage"
    assert report["storage_sizes_verified"] is True


def test_static_tensor_pickle_rejects_storage_size_mismatch():
    from juliette_rvc.pickle_static import inspect_checkpoint_tensors

    raw = (
        b"\x80\x02}"
        b"("
        b"U\x06weight"
        b"ctorch._utils\n_rebuild_tensor\n"
        b"("
        b"("
        b"U\x07storage"
        b"ctorch\nFloatStorage\n"
        b"U\x010"
        b"U\x03cpu"
        b"K\x04"
        b"tQ"
        b"K\x00"
        b"K\x02K\x02\x86"
        b"K\x02K\x01\x86"
        b"tR"
        b"u."
    )
    try:
        inspect_checkpoint_tensors(
            raw,
            {"model/data.pkl": len(raw), "model/data/0": 12},
            "model/data.pkl",
        )
    except ValueError as exc:
        assert "byte size" in str(exc)
    else:
        raise AssertionError("mismatched tensor storage size was accepted")


def test_model_readiness_reports_local_prerequisites_and_hash(tmp_path):
    from juliette_rvc.validation import sha256_file

    cfg = settings(tmp_path)
    cfg.audio_cpp_bin.write_bytes(b"cli")
    cfg.audio_cpp_bin.chmod(0o755)
    cfg.rvc_base_model.write_bytes(b"base")
    checkpoint = tmp_path / "voice.pth"
    checkpoint.write_bytes(b"checkpoint")

    catalog = ModelCatalog(tmp_path / "catalog.json")
    catalog.add_many([{
        "id": "voice-ready",
        "name": "voice-ready",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "verification": {"conversion_verified": False},
        "checkpoint_inspection": {
            "tensor_inspection": {"inspection_level": "symbolic_tensor_metadata"}
        },
        "index_validation": "unverified",
    }])
    catalog.activate("voice-ready")
    app = create_app(cfg, backend=object(), catalog=catalog)

    with TestClient(app) as client:
        headers = {"X-API-Key": "test-secret"}
        response = client.get("/v1/models/voice-ready/readiness", headers=headers)
        assert response.status_code == 200
        report = response.json()
        assert report["ready_to_attempt"] is True
        assert report["blockers"] == []
        assert report["checks"]["checkpoint_hash_matches"] is True
        assert report["conversion_verified"] is False
        assert report["inference_compatibility"] == "unverified"

        checkpoint.write_bytes(b"changed")
        response = client.get("/v1/models/voice-ready/readiness", headers=headers)
        report = response.json()
        assert report["ready_to_attempt"] is False
        assert "checkpoint_hash_matches" in report["blockers"]


def test_model_readiness_requires_api_key_and_known_model(tmp_path):
    cfg = settings(tmp_path)
    catalog = ModelCatalog(tmp_path / "catalog.json")
    app = create_app(cfg, backend=object(), catalog=catalog)

    with TestClient(app) as client:
        assert client.get("/v1/models/missing/readiness").status_code == 401
        assert client.get(
            "/v1/models/missing/readiness",
            headers={"X-API-Key": "test-secret"},
        ).status_code == 404


def test_catalog_api_does_not_expose_local_model_paths(tmp_path):
    cfg = settings(tmp_path)
    catalog = ModelCatalog(tmp_path / "catalog.json")
    catalog.add_many([{
        "id": "private-path-model",
        "name": "private-path-model",
        "checkpoint_path": "/srv/private/models/voice.pth",
        "index_path": "/srv/private/models/voice.index",
        "checkpoint_sha256": "a" * 64,
        "index_validation": "unverified",
    }])
    app = create_app(cfg, backend=object(), catalog=catalog)

    with TestClient(app) as client:
        response = client.get("/v1/models", headers={"X-API-Key": "test-secret"})
        assert response.status_code == 200
        body = response.json()
        assert body["data"][0]["id"] == "private-path-model"
        assert "checkpoint_path" not in body["data"][0]
        assert "index_path" not in body["data"][0]
        assert "/srv/private" not in response.text


def test_health_reports_degraded_when_runtime_is_missing(tmp_path):
    cfg = settings(tmp_path)
    app = create_app(cfg, backend=object(), catalog=ModelCatalog(tmp_path / "catalog.json"))

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"


def test_api_maps_backend_validation_errors_to_422(tmp_path):
    cfg = settings(tmp_path)

    class InvalidBackend:
        async def convert(self, *args, **kwargs):
            raise ValueError("retrieval index has not passed feature-dimension validation")

    catalog = ModelCatalog(tmp_path / "catalog.json")
    catalog.add_many([{
        "id": "active-model",
        "name": "active-model",
        "checkpoint_path": "/not-used",
    }])
    catalog.activate("active-model")
    app = create_app(cfg, backend=InvalidBackend(), catalog=catalog)

    with TestClient(app) as client:
        response = client.post(
            "/v1/rvc/convert",
            headers={"X-API-Key": "test-secret"},
            data={"model_id": "active-model"},
            files={"file": ("in.wav", wav_bytes(), "audio/wav")},
        )
        assert response.status_code == 422
        assert "feature-dimension" in response.json()["detail"]


def test_drive_folder_import_extracts_zip_and_assigns_stable_id(tmp_path, monkeypatch):
    import shutil
    from juliette_rvc.importer import DriveImporter

    checkpoint = io.BytesIO()
    with zipfile.ZipFile(checkpoint, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("voice/data.pkl", bytes.fromhex("80027d71002e"))

    package = tmp_path / "teto-package.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("Kasane Teto.pth", checkpoint.getvalue())

    def fake_download_folder(url, output, **kwargs):
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(package, output_path / package.name)
        return [str(output_path / package.name)]

    monkeypatch.setattr("juliette_rvc.importer.gdown.download_folder", fake_download_folder)
    importer = DriveImporter(
        "https://drive.google.com/drive/folders/abcdefghijk",
        tmp_path / "cache",
        1024 * 1024,
        2 * 1024 * 1024,
        10,
    )
    records = importer.import_folder("kasane-teto-synthv-rvc-v2")

    assert len(records) == 1
    assert records[0]["id"] == "kasane-teto-synthv-rvc-v2"
    assert records[0]["active"] is False
    assert records[0]["verification"]["conversion_verified"] is False
    assert Path(records[0]["checkpoint_path"]).is_file()


def test_drive_import_api_is_authenticated_and_keeps_models_inactive(tmp_path, monkeypatch):
    from juliette_rvc import api as api_module

    cfg = settings(tmp_path)
    catalog = ModelCatalog(tmp_path / "catalog.json")

    class FakeDriveImporter:
        def __init__(self, folder_url, cache_dir, max_file_bytes, max_total_bytes, max_files):
            assert folder_url == "https://drive.google.com/drive/folders/abcdefghijk"

        def import_folder(self, model_id=None):
            assert model_id == "kasane-teto-synthv-rvc-v2"
            return [{
                "id": model_id,
                "name": "Kasane Teto",
                "format": ".pth",
                "active": False,
                "checkpoint_sha256": "a" * 64,
                "verification": {"conversion_verified": False},
                "backend_compatibility": "unverified",
            }]

    monkeypatch.setattr(api_module, "DriveImporter", FakeDriveImporter)
    app = create_app(cfg, backend=object(), catalog=catalog)

    with TestClient(app) as client:
        url = "https://drive.google.com/drive/folders/abcdefghijk"
        assert client.post(
            "/v1/library/drive/import",
            data={"folder_url": url, "model_id": "kasane-teto-synthv-rvc-v2"},
        ).status_code == 401

        response = client.post(
            "/v1/library/drive/import",
            headers={"X-API-Key": "test-secret"},
            data={"folder_url": url, "model_id": "kasane-teto-synthv-rvc-v2"},
        )
        assert response.status_code == 200
        assert response.json()["imported"] == 1
        assert response.json()["all_models_inactive"] is True
        assert catalog.get("kasane-teto-synthv-rvc-v2")["active"] is False
