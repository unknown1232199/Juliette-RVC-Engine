from __future__ import annotations

import pickletools
import re
import zipfile
from pathlib import PurePosixPath


_ALLOWED_GLOBALS = {
    "collections.OrderedDict",
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter",
    "torch._utils._rebuild_device_tensor_from_numpy",
}
_STORAGE_GLOBAL = re.compile("^torch[.][A-Za-z0-9_.]*Storage$")
_FORBIDDEN_OPCODES = {"EXT1", "EXT2", "EXT4", "PERSID", "NEXT_BUFFER", "READONLY_BUFFER"}


def inspect_checkpoint_container(path, max_entries: int = 10000, max_uncompressed_bytes: int = 8 * 1024**3, max_ratio: int = 1000, max_pickle_bytes: int = 64 * 1024**2) -> dict:
    """Inspect a PyTorch ZIP checkpoint without unpickling or importing checkpoint globals.

    This is a container/safety inspection only. It does not establish RVC architecture
    compatibility or deserialize tensor values.
    """
    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("checkpoint is not a readable ZIP-based PyTorch file") from exc

    with archive:
        members = archive.infolist()
        if not members or len(members) > max_entries:
            raise ValueError("checkpoint ZIP has an invalid or excessive entry count")
        names = set()
        total_size = 0
        data_pickle = []
        for member in members:
            name = member.filename
            posix = PurePosixPath(name)
            if posix.is_absolute() or ".." in posix.parts or chr(92) in name:
                raise ValueError("checkpoint ZIP contains an unsafe member path")
            if name in names:
                raise ValueError("checkpoint ZIP contains duplicate member names")
            names.add(name)
            if member.flag_bits & 0x1:
                raise ValueError("encrypted checkpoint ZIP members are not supported")
            if member.file_size < 0 or member.compress_size < 0:
                raise ValueError("checkpoint ZIP contains invalid member sizes")
            total_size += member.file_size
            if total_size > max_uncompressed_bytes:
                raise ValueError("checkpoint ZIP exceeds the uncompressed size limit")
            if member.file_size > 0 and member.compress_size == 0:
                raise ValueError("checkpoint ZIP contains an invalid compression ratio")
            if member.compress_size and member.file_size / member.compress_size > max_ratio:
                raise ValueError("checkpoint ZIP exceeds the compression-ratio limit")
            if name.endswith("/data.pkl") or name == "data.pkl":
                data_pickle.append(name)

        if len(data_pickle) != 1:
            raise ValueError("checkpoint ZIP must contain exactly one data.pkl")

        try:
            with archive.open(data_pickle[0], "r") as stream:
                raw_pickle = stream.read(max_pickle_bytes + 1)
            if len(raw_pickle) > max_pickle_bytes:
                raise ValueError("checkpoint data.pkl exceeds the static inspection limit")
            globals_seen = set()
            for opcode, argument, _position in pickletools.genops(raw_pickle):
                if opcode.name in _FORBIDDEN_OPCODES:
                    raise ValueError(f"checkpoint pickle uses unsupported opcode: {opcode.name}")
                if opcode.name == "GLOBAL":
                    parts = str(argument).split(" ", 1)
                    if len(parts) != 2:
                        raise ValueError("checkpoint pickle contains a malformed GLOBAL")
                    global_name = parts[0] + "." + parts[1]
                    if global_name not in _ALLOWED_GLOBALS and not _STORAGE_GLOBAL.fullmatch(global_name):
                        raise ValueError(f"checkpoint pickle references a non-allowlisted global: {global_name}")
                    globals_seen.add(global_name)
        except ValueError as exc:
            raise ValueError(f"checkpoint pickle failed static inspection: {exc}") from exc

        from .pickle_static import inspect_checkpoint_tensors

        try:
            tensor_inspection = inspect_checkpoint_tensors(
                raw_pickle,
                {member.filename: member.file_size for member in members},
                data_pickle[0],
            )
            for global_name in tensor_inspection.get("pickle_globals", []):
                if global_name not in _ALLOWED_GLOBALS and not _STORAGE_GLOBAL.fullmatch(global_name):
                    raise ValueError(f"checkpoint pickle references a non-allowlisted global: {global_name}")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            tensor_inspection = {
                "inspection_level": "unsupported_static_pickle_subset",
                "architecture_verified": False,
                "storage_sizes_verified": False,
                "reason": str(exc),
            }

        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"checkpoint ZIP CRC check failed: {bad_member}")

        return {
            "container": "pytorch_zip",
            "entries": len(members),
            "uncompressed_bytes": total_size,
            "data_pickle": data_pickle[0],
            "pickle_globals": sorted(globals_seen),
            "inspection_level": "container_and_pickle_allowlist",
            "architecture_verified": tensor_inspection.get("architecture_verified", False),
            "tensor_inspection": tensor_inspection,
        }
