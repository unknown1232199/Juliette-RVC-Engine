from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    api_key: str
    data_dir: Path
    audio_cpp_bin: Path
    rvc_base_model: Path
    max_upload_bytes: int
    max_audio_seconds: int
    queue_size: int
    worker_timeout_seconds: int
    max_model_file_bytes: int
    max_import_total_bytes: int
    max_import_files: int
    tls_certfile: str | None
    tls_keyfile: str | None
    rvc_backend: str = "audiocpp"
    applio_root: Path = Path("/opt/Applio")
    applio_python: str = ""
    tts_base_url: str = ""
    tts_api_key: str = ""
    tts_timeout_seconds: int = 180

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.getenv("JULIETTE_RVC_BACKEND", "audiocpp").strip().lower()
        if backend not in {"audiocpp", "applio"}:
            raise ValueError("JULIETTE_RVC_BACKEND must be 'audiocpp' or 'applio'")
        return cls(
            api_key=os.getenv("JULIETTE_API_KEY", ""),
            data_dir=Path(os.getenv("JULIETTE_DATA_DIR", "/data")),
            audio_cpp_bin=Path(os.getenv("AUDIOCPP_BIN", "/opt/audio.cpp/build/bin/audiocpp_cli")),
            rvc_base_model=Path(os.getenv("RVC_BASE_MODEL", "/models/RVC-GGUF/rvc-f16.gguf")),
            rvc_backend=backend,
            applio_root=Path(os.getenv("APPLIO_ROOT", "/opt/Applio")),
            applio_python=os.getenv("APPLIO_PYTHON", ""),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
            max_audio_seconds=int(os.getenv("MAX_AUDIO_SECONDS", "120")),
            queue_size=int(os.getenv("CONVERSION_QUEUE_SIZE", "4")),
            worker_timeout_seconds=int(os.getenv("CONVERSION_TIMEOUT_SECONDS", "180")),
            max_model_file_bytes=int(os.getenv("MAX_MODEL_FILE_BYTES", str(2 * 1024 * 1024 * 1024))),
            max_import_total_bytes=int(os.getenv("MAX_IMPORT_TOTAL_BYTES", str(8 * 1024 * 1024 * 1024))),
            max_import_files=int(os.getenv("MAX_IMPORT_FILES", "100")),
            tls_certfile=os.getenv("TLS_CERTFILE") or None,
            tls_keyfile=os.getenv("TLS_KEYFILE") or None,
            tts_base_url=os.getenv("JULIETTE_TTS_BASE_URL", "").rstrip("/"),
            tts_api_key=os.getenv("JULIETTE_TTS_API_KEY", ""),
            tts_timeout_seconds=int(os.getenv("JULIETTE_TTS_TIMEOUT_SECONDS", "180")),
        )
