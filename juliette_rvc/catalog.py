from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock


class ModelCatalog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        if not self.path.exists():
            self._write({"schema_version": 1, "models": []})

    def _read(self):
        try:
            raw = self.path.read_text("utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("model catalog is unreadable") from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("models"), list):
            raise RuntimeError("model catalog schema is invalid")
        return data

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="catalog-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def list_models(self):
        with self._lock:
            return [dict(item) for item in self._read()["models"]]

    def get(self, model_id: str):
        with self._lock:
            for item in self._read()["models"]:
                if item.get("id") == model_id:
                    return dict(item)
        return None

    def add_many(self, models):
        with self._lock:
            data = self._read()
            by_id = {item["id"]: item for item in data["models"]}
            for model in models:
                record = dict(model)
                record["active"] = False
                by_id[record["id"]] = record
            data["models"] = list(by_id.values())
            self._write(data)

    def activate(self, model_id: str):
        with self._lock:
            data = self._read()
            found = False
            for item in data["models"]:
                if item["id"] == model_id:
                    item["active"] = True
                    found = True
            if not found:
                return None
            self._write(data)
            return next(dict(x) for x in data["models"] if x["id"] == model_id)

    def deactivate(self, model_id: str):
        with self._lock:
            data = self._read()
            found = False
            for item in data["models"]:
                if item["id"] == model_id:
                    item["active"] = False
                    found = True
            if not found:
                return None
            self._write(data)
            return next(dict(x) for x in data["models"] if x["id"] == model_id)
