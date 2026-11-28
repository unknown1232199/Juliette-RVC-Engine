from __future__ import annotations

import argparse
import json
from pathlib import Path

from .catalog import ModelCatalog
from .config import Settings
from .importer import DriveImporter


def main():
    parser = argparse.ArgumentParser(prog="juliette-rvc")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-drive")
    imp.add_argument("--url", required=True)
    imp.add_argument("--model-id", help="Assign a stable ID when the folder contains exactly one checkpoint")
    zip_imp = sub.add_parser("import-zip")
    zip_imp.add_argument("--path", required=True, type=Path)
    zip_imp.add_argument("--model-id", help="Assign a stable ID when the ZIP contains exactly one checkpoint")
    args = parser.parse_args()
    settings = Settings.from_env()
    importer = DriveImporter(
        args.url if args.command == "import-drive" else "", settings.data_dir / "models",
        settings.max_model_file_bytes, settings.max_import_total_bytes, settings.max_import_files,
    )
    records = (
        importer.import_zip(args.path, args.model_id)
        if args.command == "import-zip"
        else importer.import_folder(args.model_id)
    )
    catalog = ModelCatalog(settings.data_dir / "catalog.json")
    catalog.add_many(records)
    print(json.dumps({"imported": len(records), "models": records}, indent=2))


if __name__ == "__main__":
    main()
