import uvicorn

from .config import Settings


def main():
    settings = Settings.from_env()
    uvicorn.run(
        "juliette_rvc.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        ssl_certfile=settings.tls_certfile,
        ssl_keyfile=settings.tls_keyfile,
    )


if __name__ == "__main__":
    main()
