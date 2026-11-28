from __future__ import annotations

import struct
from pathlib import Path


_MAX_INDEX_BYTES = 8 * 1024**3
_MAX_DIMENSION = 1 << 20
_MAX_LISTS = 10_000_000


def inspect_faiss_ivf_flat_header(path: Path, max_bytes: int = _MAX_INDEX_BYTES) -> dict:
    """Read only the fixed FAISS IndexIVFFlat header; never deserialize the index.

    This intentionally does not verify the quantizer, inverted lists, vector payload,
    or complete-file consistency. Its result must never enable retrieval by itself.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < 49 or size > max_bytes:
        raise ValueError("FAISS index size is outside the inspection limits")

    with path.open("rb") as stream:
        if stream.read(4) != b"IwFl":
            raise ValueError("unsupported FAISS index type; expected IndexIVFFlat (IwFl)")

        raw = stream.read(33)
        if len(raw) != 33:
            raise ValueError("truncated FAISS index header")
        dimension, ntotal, _dummy_a, _dummy_b, trained, metric_type = struct.unpack(
            "<iqqq?i", raw
        )
        if dimension <= 0 or dimension > _MAX_DIMENSION:
            raise ValueError("FAISS index has an invalid feature dimension")
        if ntotal < 0:
            raise ValueError("FAISS index has an invalid vector count")
        if metric_type > 1:
            metric_arg = stream.read(4)
            if len(metric_arg) != 4:
                raise ValueError("truncated FAISS metric argument")

        raw_ivf = stream.read(12)
        if len(raw_ivf) != 12:
            raise ValueError("truncated FAISS IVF header")
        nlist, nprobe = struct.unpack("<Qi", raw_ivf)
        if nlist <= 0 or nlist > _MAX_LISTS:
            raise ValueError("FAISS index has an invalid IVF list count")
        if nprobe <= 0:
            raise ValueError("FAISS index has an invalid nprobe value")

    return {
        "format": "faiss_indexivfflat",
        "magic": "IwFl",
        "dimension": dimension,
        "vector_count": ntotal,
        "nlist": nlist,
        "nprobe": nprobe,
        "trained": trained,
        "metric_type": metric_type,
        "inspection_level": "fixed_header_only",
        "complete_index_verified": False,
    }
