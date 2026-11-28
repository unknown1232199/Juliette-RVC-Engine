from pathlib import Path

from juliette_rvc.applio_backend import ApplioBackend


def test_health_checks_report_missing_applio_checkout(tmp_path: Path):
    backend = ApplioBackend(
        root=tmp_path / "not-installed",
        python="python",
        timeout_seconds=10,
        max_upload_bytes=1024,
        max_audio_seconds=10,
    )

    assert backend.health_checks() == {
        "applio_root_exists": False,
        "applio_entrypoint_exists": False,
        "applio_python_available": True,
    }


def test_health_checks_detect_core_entrypoint(tmp_path: Path):
    (tmp_path / "core.py").write_text("# external Applio entrypoint", encoding="utf-8")
    backend = ApplioBackend(
        root=tmp_path,
        python="python",
        timeout_seconds=10,
        max_upload_bytes=1024,
        max_audio_seconds=10,
    )

    assert backend.health_checks() == {
        "applio_root_exists": True,
        "applio_entrypoint_exists": True,
        "applio_python_available": True,
    }
