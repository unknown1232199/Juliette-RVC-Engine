import asyncio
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
        wav.writeframes(bytes(320))
    return output.getvalue()


def _backend(root: Path, python: str = sys.executable) -> ApplioBackend:
    return ApplioBackend(
        root=root,
        python=python,
        timeout_seconds=10,
        max_upload_bytes=1024 * 1024,
        max_audio_seconds=10,
    )


def _model(tmp_path: Path) -> dict:
    checkpoint = tmp_path / "voice.pth"
    checkpoint.write_bytes(b"test-checkpoint")
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }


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


def test_convert_maps_api_options_to_supported_applio_cli(tmp_path: Path, monkeypatch):
    root = tmp_path / "applio"
    root.mkdir()
    args_file = tmp_path / "args.txt"
    script = f"""import pathlib
import sys
import wave

args = sys.argv[1:]
pathlib.Path({str(args_file)!r}).write_text("\\n".join(args))
out = args[args.index("--output-path") + 1]
with wave.open(out, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(bytes(320))
"""
    (root / "core.py").write_text(script, encoding="utf-8")
    monkeypatch.setenv("APPLIO_F0_METHOD", "rmvpe")
    monkeypatch.setenv("APPLIO_EMBEDDER_MODEL", "contentvec")

    result = asyncio.run(
        _backend(root).convert(
            _model(tmp_path),
            _wav_bytes(),
            semitone_shift=-2,
            retrieval_blend=0.0,
            speaker_id=2,
            rms_mix_rate=0.8,
            unvoiced_protection=0.2,
        )
    )

    assert result.startswith(b"RIFF")
    args = args_file.read_text(encoding="utf-8").splitlines()
    pairs = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    assert pairs["--pitch"] == "-2"
    assert pairs["--sid"] == "2"
    assert pairs["--volume-envelope"] == "0.800"
    assert pairs["--protect"] == "0.200"
    assert pairs["--f0-method"] == "rmvpe"
    assert pairs["--embedder-model"] == "contentvec"
    assert pairs["--index-path"] == ""
    assert "--output-sample-rate" not in args
    assert "--pitch-filter-radius" not in args


def test_convert_rejects_options_not_supported_by_applio(tmp_path: Path):
    root = tmp_path / "applio"
    root.mkdir()
    (root / "core.py").write_text("# fake", encoding="utf-8")

    with pytest.raises(ValueError, match="output_sample_rate"):
        asyncio.run(
            _backend(root).convert(
                _model(tmp_path), _wav_bytes(), output_sample_rate=40000
            )
        )

    with pytest.raises(ValueError, match="pitch_filter_radius"):
        asyncio.run(
            _backend(root).convert(
                _model(tmp_path), _wav_bytes(), pitch_filter_radius=2
            )
        )
