from __future__ import annotations

import pickletools
from dataclasses import dataclass


@dataclass(frozen=True)
class _Global:
    name: str


@dataclass(frozen=True)
class _Storage:
    key: str
    dtype: str
    elements: int


@dataclass(frozen=True)
class _Tensor:
    storage: _Storage
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


_MARK = object()
_STORAGE_BYTES = {
    "ByteStorage": 1, "CharStorage": 1, "BoolStorage": 1,
    "ShortStorage": 2, "HalfStorage": 2, "BFloat16Storage": 2,
    "IntStorage": 4, "FloatStorage": 4,
    "LongStorage": 8, "DoubleStorage": 8,
}
_REBUILD = {
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter",
}


class _UnsupportedPickle(ValueError):
    pass


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise _UnsupportedPickle("tensor metadata contains a non-integer dimension")
    return value


def _tuple_items(stack):
    try:
        marker = len(stack) - 1 - stack[::-1].index(_MARK)
    except ValueError as exc:
        raise _UnsupportedPickle("pickle MARK stack is malformed") from exc
    values = tuple(stack[marker + 1:])
    del stack[marker:]
    return values


def _static_value(raw: bytes):
    """Evaluate a deliberately small pickle subset into inert symbolic values."""
    stack = []
    memo = {}
    next_memo = 0
    globals_seen = set()

    for opcode, arg, _pos in pickletools.genops(raw):
        name = opcode.name
        if name in {"PROTO", "FRAME"}:
            continue
        if name == "STOP":
            if len(stack) != 1:
                raise _UnsupportedPickle("pickle STOP has an invalid stack")
            return stack[0], globals_seen
        if name == "MARK":
            stack.append(_MARK)
        elif name == "POP":
            stack.pop()
        elif name == "POP_MARK":
            _tuple_items(stack)
        elif name == "DUP":
            stack.append(stack[-1])
        elif name in {"NONE"}:
            stack.append(None)
        elif name == "NEWTRUE":
            stack.append(True)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}:
            stack.append(int(arg))
        elif name in {"FLOAT", "BINFLOAT"}:
            stack.append(float(arg))
        elif name in {"STRING", "BINSTRING", "SHORT_BINSTRING", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}:
            stack.append(arg.decode("utf-8", "replace") if isinstance(arg, bytes) else str(arg))
        elif name in {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}:
            stack.append(bytes(arg))
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "TUPLE":
            stack.append(_tuple_items(stack))
        elif name == "TUPLE1":
            a = stack.pop(); stack.append((a,))
        elif name == "TUPLE2":
            b = stack.pop(); a = stack.pop(); stack.append((a, b))
        elif name == "TUPLE3":
            c = stack.pop(); b = stack.pop(); a = stack.pop(); stack.append((a, b, c))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "LIST":
            stack.append(list(_tuple_items(stack)))
        elif name == "APPEND":
            item = stack.pop(); stack[-1].append(item)
        elif name == "APPENDS":
            items = _tuple_items(stack); stack[-1].extend(items)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "DICT":
            items = _tuple_items(stack)
            if len(items) % 2:
                raise _UnsupportedPickle("pickle DICT has an odd item count")
            stack.append(dict(zip(items[::2], items[1::2])))
        elif name == "SETITEM":
            value = stack.pop(); key = stack.pop(); stack[-1][key] = value
        elif name == "SETITEMS":
            items = _tuple_items(stack)
            if len(items) % 2:
                raise _UnsupportedPickle("pickle SETITEMS has an odd item count")
            target = stack[-1]
            for key, value in zip(items[::2], items[1::2]):
                target[key] = value
        elif name == "GLOBAL":
            module, symbol = str(arg).split(" ", 1)
            ref = _Global(module + "." + symbol)
            stack.append(ref); globals_seen.add(ref.name)
        elif name == "STACK_GLOBAL":
            symbol = stack.pop(); module = stack.pop()
            if not isinstance(module, str) or not isinstance(symbol, str):
                raise _UnsupportedPickle("STACK_GLOBAL operands are not literal strings")
            ref = _Global(module + "." + symbol)
            stack.append(ref); globals_seen.add(ref.name)
        elif name in {"BINPUT", "LONG_BINPUT", "PUT"}:
            memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            next_memo = len(memo)
            memo[next_memo] = stack[-1]
            next_memo += 1
        elif name in {"BINGET", "LONG_BINGET", "GET"}:
            stack.append(memo[int(arg)])
        elif name == "BINPERSID":
            persistent = stack.pop()
            if not isinstance(persistent, tuple) or len(persistent) < 5 or persistent[0] != "storage":
                raise _UnsupportedPickle("unsupported persistent pickle reference")
            storage_type = persistent[1]
            if not isinstance(storage_type, _Global):
                raise _UnsupportedPickle("storage type is not a static global")
            dtype = storage_type.name.rsplit(".", 1)[-1]
            if dtype not in _STORAGE_BYTES:
                raise _UnsupportedPickle("unsupported PyTorch storage dtype: " + dtype)
            key = str(persistent[2])
            elements = _integer(persistent[4])
            if elements < 0:
                raise _UnsupportedPickle("negative storage length")
            stack.append(_Storage(key, dtype, elements))
        elif name == "REDUCE":
            args = stack.pop(); callable_ref = stack.pop()
            if not isinstance(callable_ref, _Global) or not isinstance(args, tuple):
                raise _UnsupportedPickle("unsupported REDUCE target or arguments")
            if callable_ref.name == "collections.OrderedDict":
                stack.append({})
            elif callable_ref.name == "torch._utils._rebuild_parameter":
                if not args or not isinstance(args[0], _Tensor):
                    raise _UnsupportedPickle("parameter rebuild arguments are unsupported")
                stack.append(args[0])
            elif callable_ref.name in _REBUILD:
                if len(args) < 4 or not isinstance(args[0], _Storage):
                    raise _UnsupportedPickle("tensor rebuild arguments are unsupported")
                storage = args[0]
                offset = _integer(args[1])
                shape = tuple(_integer(x) for x in args[2])
                stride = tuple(_integer(x) for x in args[3])
                if len(shape) != len(stride) or any(x < 0 for x in shape + stride) or offset < 0:
                    raise _UnsupportedPickle("tensor shape, stride, or offset is invalid")
                stack.append(_Tensor(storage, offset, shape, stride))
            else:
                raise _UnsupportedPickle("unsupported pickle reducer: " + callable_ref.name)
        elif name == "BUILD":
            state = stack.pop()
            # Tensor rebuild objects are immutable descriptors here; metadata state is ignored.
            if not stack:
                raise _UnsupportedPickle("BUILD has no target")
        else:
            raise _UnsupportedPickle("unsupported pickle opcode: " + name)

    raise _UnsupportedPickle("pickle stream has no STOP opcode")


def inspect_checkpoint_tensors(raw_pickle: bytes, zip_names: dict[str, int], data_pickle_name: str) -> dict:
    """Extract tensor metadata symbolically; no pickle execution or tensor allocation."""
    root, globals_seen = _static_value(raw_pickle)
    prefix = data_pickle_name.rsplit("/", 1)[0] if "/" in data_pickle_name else ""
    storage_sizes = dict(zip_names)
    tensors = []

    def walk(value, path, depth=0):
        if depth > 64:
            raise _UnsupportedPickle("checkpoint metadata nesting is too deep")
        if isinstance(value, _Tensor):
            itemsize = _STORAGE_BYTES[value.storage.dtype]
            max_element = value.offset
            if any(dim == 0 for dim in value.shape):
                required_elements = 0
            else:
                for dim, stride in zip(value.shape, value.stride):
                    max_element += (dim - 1) * stride
                required_elements = max_element + 1
            if required_elements > value.storage.elements:
                raise _UnsupportedPickle("tensor view exceeds its declared storage")
            storage_path = (prefix + "/" if prefix else "") + "data/" + value.storage.key
            if storage_path not in storage_sizes:
                raise _UnsupportedPickle("tensor storage entry is missing from checkpoint ZIP")
            declared_bytes = value.storage.elements * itemsize
            if storage_sizes[storage_path] != declared_bytes:
                raise _UnsupportedPickle("tensor storage byte size does not match its declared element count")
            tensors.append({
                "name": path,
                "shape": list(value.shape),
                "stride": list(value.stride),
                "dtype": value.storage.dtype,
                "storage_key": value.storage.key,
                "storage_bytes_required": required_elements * itemsize,
                "storage_bytes_declared": declared_bytes,
            })
        elif isinstance(value, dict):
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else str(key), depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]", depth + 1)

    walk(root, "")
    if not tensors:
        raise _UnsupportedPickle("no tensor rebuild records found in checkpoint metadata")

    phone_candidates = [
        tensor for tensor in tensors
        if tensor["name"].endswith("enc_p.emb_phone.weight")
    ]
    phone_dims = sorted({tensor["shape"][-1] for tensor in phone_candidates if tensor["shape"]})
    if len(phone_dims) > 1:
        raise _UnsupportedPickle("checkpoint contains conflicting phone embedding dimensions")
    phone_dimension = phone_dims[0] if phone_dims else None
    pitch_present = any(t["name"].endswith("enc_p.emb_pitch.weight") for t in tensors)

    return {
        "tensor_count": len(tensors),
        "phone_embedding_dimension": phone_dimension,
        "rvc_version_candidate": "v1" if phone_dimension == 256 else "v2" if phone_dimension == 768 else None,
        "f0_embedding_present": pitch_present,
        "storage_sizes_verified": True,
        "inspection_level": "symbolic_tensor_metadata",
        "architecture_verified": phone_dimension in {256, 768},
        "tensors": tensors,
        "pickle_globals": sorted(globals_seen),
    }
