import hashlib
import sys
import wave
from pathlib import Path

import pytest

from juliette_rvc.applio_backend import ApplioBackend


def _wav_bytes() -> bytes:
    import io

    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\\x00\\x00" * 160)
    return output.getvalue()


def _backend(root: Path, python: str = sys.executable) -> ApplioBackend:
    return ApplioBackend(
        root=root,
        python=python,
        timeout_seconds=10,
        max_upload_bytes=1024 * 1024,
        max_audio_seconds=10,
    )


def test_health_checks_report_missing_applio_checkout(tmp_path: Path):
    backend = _backend(tmp_path / "not-installed")

    assert backend.health_checks() == {
        "applio_root_exists": False,
        "applio_entrypoint_exists": False,
        "applio_python_available": True,
    }


def test_health_checks_detect_core_entrypoint(tmp_path: Path):
    (tmp_path / "core.py").write_text("# fake Applio entrypoint", encoding="utf-8")
    backend = _backend(tmp_path)

    assert backend.health_checks() == {
        "applio_root_exists": True,
        "applio_entrypoint_exists": True,
        "applio_python_available": True,
    }


@pytest.mark.asyncio
async def test_convert_maps_api_options_to_supported_applio_cli(tmp_path: Path, monkeypatch):
    root = tmp_path / "applio"
    root.mkdir()
    args_file = tmp_path / "args.txt"
    (root / "core.py").write_text(
        "import pathlib, sys, wave\\n"
        "args = sys.argv[1:]\\n"
        "pathlib.Path(" + repr(str(args_file)) + ").write_text('\\n'.join(args))\\n"
        "out = args[args.index('--output-path') + 1]\\n"
        "with wave.open(out, 'wb') as wav:\\n"
        "    wav.setnchannels(1)\\n"
        "    wav.setsampwidth(2)\\n"
        "    wav.setframerate(16000)\\n"
        "    wav.writeframes(b'\\\\x00\\\\x00' * 160)\\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "voice.pth"
    checkpoint.write_bytes(b"test-checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setenv("APPLIO_F0_METHOD", "rmvpe")
    monkeypatch.setenv("APPLIO_EMBEDDER_MODEL", "contentvec")

    result = await _backend(root).convert(
        {"checkpoint_path": str(checkpoint), "checkpoint_sha256": digest},
        _wav_bytes(),
        semitone_shift=-2,
        retrieval_blend=0.0,
        speaker_id=2,
        rms_mix_rate=0.8,
        unvoiced_protection=0.2,
    )

    assert result.startswith(b"RIFF")
    args = args_file.read_text(encoding="utf-8").splitlines()
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--pitch"] == "-2"
    assert pairs["--sid"] == "2"
    assert pairs["--volume-envelope"] == "0.800"
    assert pairs["--protect"] == "0.200"
    assert pairs["--f0-method"] == "rmvpe"
    assert pairs["--embedder-model"] == "contentvec"
    assert "--index-path" in args
    assert pairs["--index-path"] == ""
    assert "--output-sample-rate" not in args
    assert "--pitch-filter-radius" not in args


@pytest.mark.asyncio
async def test_convert_rejects_options_not_supported_by_applio(tmp_path: Path):
    root = tmp_path / "applio"
    root.mkdir()
    (root / "core.py").write_text("# fake", encoding="utf-8")
    checkpoint = tmp_path / "voice.pth"
    checkpoint.write_bytes(b"test-checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="output_sample_rate"):
        await _backend(root).convert(
            {"checkpoint_path": str(checkpoint), "checkpoint_sha256": digest},
            _wav_bytes(),
            output_sample_rate=40000,
        )

    with pytest.raises(ValueError, match="pitch_filter_radius"):
        await _backend(root).convert(
            {"checkpoint_path": str(checkpoint), "checkpoint_sha256": digest},
            _wav_bytes(),
            pitch_filter_radius=2,
        )
