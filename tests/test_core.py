import asyncio
import io
import wave
import zipfile

from fastapi.testclient import TestClient

from juliette_rvc.api import create_app
from juliette_rvc.catalog import ModelCatalog
from juliette_rvc.config import Settings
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
