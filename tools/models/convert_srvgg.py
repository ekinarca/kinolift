#!/usr/bin/env python3
# Copyright Kinolift contributors. SPDX-License-Identifier: Apache-2.0
"""Convert a Real-ESRGAN SRVGGNetCompact checkpoint (.pth) into an ncnn model and its Kinolift sidecar.

    python3 -I tools/models/convert_srvgg.py MODEL.pth OUT_DIR --name NAME [options]
    python3 -I tools/models/convert_srvgg.py --self-test

Python 3.9 or newer, standard library only. Run it with -I (isolated mode) so nothing from the
current directory or the user's site-packages can be imported.

SRVGGNetCompact (realesrgan/archs/srvgg_arch.py, upstream Real-ESRGAN) is

    conv3x3(in -> F) -> PReLU -> num_conv x [conv3x3(F -> F) -> PReLU] -> conv3x3(F -> out*s*s)
    -> PixelShuffle(s) -> + nearest-neighbour s-times upsampled input

with every convolution 3x3, stride 1, zero padding 1, so the receptive radius is num_conv + 2
input pixels. realesr-general-x4v3 and its weak-denoise twin realesr-general-wdn-x4v3 are
F=64, num_conv=32, s=4 (34 convolutions); realesr-animevideov3 is the same net with num_conv=16.

Outputs, each a byte-for-byte deterministic function of the checkpoint and the arguments:

  NAME.param  ncnn text description. Layer types, names and blob names follow the official
              realesr-animevideov3-x4.param from Real-ESRGAN-ncnn-vulkan (ONNX node names, numeric
              blob names, input 'data', output 'output'): a Split feeds the input to the first
              convolution and to a nearest 4x Interp, and the final BinaryOp adds that to the
              PixelShuffle (DepthToSpace, CRD order) output. --self-test checks that the generator
              reproduces the official num_conv=16 file byte for byte.
  NAME.bin    fp32 weights in layer order. Each Convolution: the 4-byte storage tag 0x00000000
              (ncnn ModelBin::load type 0: raw float32 follows), the OIHW weights, then the bias
              without a tag (type 1). Each PReLU: its slopes without a tag (type 1).
  NAME.json   Kinolift ModelSpec sidecar (crates/kinolift-ncnn/src/spec.rs).

Two .bin files written by this tool for the same architecture have identical layouts and every tag
is 0.0 as a float, so Real-ESRGAN's deep network interpolation (DNI, its "denoise strength" s:
weights = s * A + (1 - s) * B) is an elementwise float32 blend of the two files.
--denoise-weak B (on A's conversion) records the pairing in A's sidecar as
"denoise": {"weak": B, "default": s}; Kinolift then blends B.bin into A.bin at load time.

The checkpoint is untrusted data. It is read as a zip (stored members only, sizes bounded, every
member name checked against the PyTorch layout) and data.pkl is unpickled by a restricted unpickler:
the only globals it resolves are the few a plain state dict needs (collections.OrderedDict,
torch._utils._rebuild_tensor_v2, torch._utils._rebuild_parameter and torch.*Storage dtype markers),
each mapped to a local stand-in; storages are resolved by persistent_load from the archive's
data/<key> members. Any other global, and any pickle opcode outside the set PyTorch emits, is an
error. Nothing from the file is executed.
"""

from __future__ import annotations

import argparse
import array
import collections
import hashlib
import io
import json
import math
import os
import pickle
import pickletools
import re
import struct
import sys
import zipfile

# Bounds on the untrusted input. Real-ESRGAN checkpoints are a few MB; these leave ample room.
MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024
MAX_MEMBERS = 4096
MAX_PICKLE_BYTES = 16 * 1024 * 1024
MAX_PICKLE_OPS = 2_000_000
MAX_MEMO_INDEX = 1_000_000
MAX_STORAGE_ELEMENTS = 64 * 1024 * 1024

# SHA-256 of the official realesr-animevideov3-x4.param (Real-ESRGAN v0.2.5.0 ncnn bundle,
# realesrgan-ncnn-vulkan-20220424, models/realesr-animevideov3-x4.param). The self-test regenerates
# it from (num_feat=64, num_conv=16, scale=4).
ANIMEVIDEOV3_X4_PARAM_SHA256 = "850a248e7c14c27e5bd8cf7265113a9441036a7db63963bb8aa5169d788a435e"

# Field order of ModelSpec's sidecars (as in tools/models/ncnn-dev/*.json); ModelSpec denies
# others. denoise, license, source and notes are optional.
SIDECAR_FIELDS = (
    "schema", "name", "param", "bin", "param_sha256", "bin_sha256", "scale", "input_blob",
    "output_blob", "channel_order", "input_range", "output_range", "align", "pad", "context",
    "denoise", "license", "source", "notes",
)

# Real-ESRGAN's default denoise strength (inference_realesrgan.py --denoise_strength).
DEFAULT_DENOISE_STRENGTH = 0.5

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class ConversionError(Exception):
    """The checkpoint is unusable or does not match the expected architecture."""


# ------------------------------------------------------------------------------------------------
# Restricted unpickling
# ------------------------------------------------------------------------------------------------


class _StorageType:
    """Stand-in for a torch.*Storage class: only a dtype marker inside a persistent id."""

    __slots__ = ("name", "itemsize", "fmt")

    def __init__(self, name: str, itemsize: int, fmt: str) -> None:
        self.name = name
        self.itemsize = itemsize
        self.fmt = fmt

    def __setstate__(self, state):  # pragma: no cover - only reached by hostile pickles
        raise ConversionError("unexpected BUILD on a storage type")

    def __repr__(self) -> str:
        return f"torch.{self.name}"


# float32 is copied bit for bit; float16 is widened exactly (every half is a float32).
_STORAGE_TYPES = {
    "FloatStorage": _StorageType("FloatStorage", 4, "f"),
    "HalfStorage": _StorageType("HalfStorage", 2, "e"),
}


class _Storage:
    """A storage resolved from the archive's data/<key> member."""

    __slots__ = ("stype", "key", "numel", "data")

    def __init__(self, stype: _StorageType, key: str, numel: int, data: bytes) -> None:
        self.stype = stype
        self.key = key
        self.numel = numel
        self.data = data

    def __setstate__(self, state):
        raise ConversionError("unexpected BUILD on a storage")


class _Tensor:
    """A contiguous float tensor as little-endian float32 bytes."""

    __slots__ = ("shape", "data", "storage_key")

    def __init__(self, shape: tuple, data: bytes, storage_key: str) -> None:
        self.shape = shape
        self.data = data
        self.storage_key = storage_key

    def __setstate__(self, state):
        raise ConversionError("unexpected BUILD on a tensor")


class _Dict(dict):
    """Stand-in for collections.OrderedDict (a plain dict keeps insertion order).

    torch state dicts are OrderedDicts that carry their per-module version numbers as the instance
    attribute _metadata, which pickle restores with BUILD. That state is checked for shape and
    dropped; nothing else may be set on the object.
    """

    def __setstate__(self, state):
        if not isinstance(state, dict) or set(state) - {"_metadata"}:
            raise ConversionError("unexpected instance state on an OrderedDict")
        meta = state.get("_metadata")
        if meta is not None and not isinstance(meta, dict):
            raise ConversionError("OrderedDict _metadata is not a dict")


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_empty_mapping(value) -> bool:
    return value is None or (isinstance(value, dict) and not value)


def _contiguous_strides(shape: tuple) -> tuple:
    strides = []
    step = 1
    for dim in reversed(shape):
        strides.append(step)
        step *= dim
    return tuple(reversed(strides))


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False,
                       backward_hooks=None, metadata=None):
    """Stand-in for torch._utils._rebuild_tensor_v2: a validated, contiguous float32 tensor."""
    if not isinstance(storage, _Storage):
        raise ConversionError("tensor storage is not a resolved archive storage")
    if not _is_count(storage_offset):
        raise ConversionError("bad tensor storage offset")
    for name, seq in (("size", size), ("stride", stride)):
        if not isinstance(seq, tuple) or len(seq) > 8 or not all(_is_count(v) for v in seq):
            raise ConversionError(f"bad tensor {name}: {seq!r:.80}")
    if len(size) != len(stride):
        raise ConversionError("tensor size and stride differ in length")
    if not isinstance(requires_grad, bool):
        raise ConversionError("bad requires_grad")
    if not _is_empty_mapping(backward_hooks):
        raise ConversionError("tensor has backward hooks")
    if not _is_empty_mapping(metadata):
        raise ConversionError("tensor has Python attributes")
    numel = 1
    for dim in size:
        numel *= dim
    # Strides of size-1 dimensions are irrelevant (PyTorch leaves them arbitrary).
    expected = _contiguous_strides(size)
    if any(s != e for s, e, d in zip(stride, expected, size) if d != 1):
        raise ConversionError(f"tensor of size {size} is not contiguous (stride {stride})")
    if storage_offset + numel > storage.numel:
        raise ConversionError("tensor extends past its storage")
    item = storage.stype.itemsize
    raw = storage.data[storage_offset * item:(storage_offset + numel) * item]
    if storage.stype.fmt != "f":
        values = struct.unpack("<%d%s" % (numel, storage.stype.fmt), raw)
        raw = struct.pack("<%df" % numel, *values)
    return _Tensor(tuple(size), bytes(raw), storage.key)


def _rebuild_parameter(data, requires_grad, backward_hooks):
    """Stand-in for torch._utils._rebuild_parameter: an nn.Parameter is just its tensor here."""
    if not isinstance(data, _Tensor):
        raise ConversionError("parameter data is not a tensor")
    if not isinstance(requires_grad, bool):
        raise ConversionError("bad requires_grad")
    if not _is_empty_mapping(backward_hooks):
        raise ConversionError("parameter has backward hooks")
    return data


class _Global:
    """What find_class hands out for an allowed function: callable by REDUCE, immutable otherwise.

    A plain function would let a hostile BUILD opcode set attributes on it (pickle falls back to
    __dict__.update and setattr when an object has no __setstate__), for instance replacing its
    __defaults__. This wrapper has no attributes to set and refuses BUILD outright.
    """

    __slots__ = ("_fn",)

    def __init__(self, fn) -> None:
        object.__setattr__(self, "_fn", fn)

    def __call__(self, *args):
        return self._fn(*args)

    def __setattr__(self, name, value):
        raise ConversionError("unexpected attribute assignment on a global")

    def __setstate__(self, state):
        raise ConversionError("unexpected BUILD on a global")

    def __repr__(self) -> str:
        return f"<restricted {self._fn.__name__}>"


_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"): _Dict,
    ("torch._utils", "_rebuild_tensor_v2"): _Global(_rebuild_tensor_v2),
    ("torch._utils", "_rebuild_parameter"): _Global(_rebuild_parameter),
}

# Every opcode a protocol 2..5 torch.save of a plain state dict can contain. Anything that builds
# objects other than through find_class (INST, OBJ, NEWOBJ*, EXT*), text persistent ids and out-of-
# band buffers are rejected before unpickling starts.
_ALLOWED_OPCODES = frozenset("""
    PROTO FRAME STOP MARK POP POP_MARK DUP
    EMPTY_DICT EMPTY_LIST EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3 LIST DICT
    APPEND APPENDS SETITEM SETITEMS
    BINPUT LONG_BINPUT MEMOIZE BINGET LONG_BINGET
    BININT BININT1 BININT2 LONG1 NEWTRUE NEWFALSE NONE BINFLOAT
    BINUNICODE SHORT_BINUNICODE SHORT_BINBYTES BINBYTES
    GLOBAL STACK_GLOBAL REDUCE BUILD BINPERSID
""".split())


def _prescan_pickle(data: bytes) -> None:
    """Reject opcodes outside the allowlist and absurd memo indices, without executing anything."""
    count = 0
    try:
        for op, arg, _pos in pickletools.genops(data):
            count += 1
            if count > MAX_PICKLE_OPS:
                raise ConversionError("data.pkl has too many opcodes")
            if op.name not in _ALLOWED_OPCODES:
                raise ConversionError(f"data.pkl uses the pickle opcode {op.name}, which a state dict never needs")
            if op.name in ("BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET") and arg > MAX_MEMO_INDEX:
                raise ConversionError("data.pkl uses an absurd memo index")
    except ValueError as e:  # genops reports truncated or malformed streams this way
        raise ConversionError(f"data.pkl is not a valid pickle: {e}") from None


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, data: bytes, archive: "_Archive") -> None:
        super().__init__(io.BytesIO(data), fix_imports=False, encoding="ascii", errors="strict")
        self._archive = archive
        self._storages = {}

    def find_class(self, module, name):
        target = _ALLOWED_GLOBALS.get((module, name))
        if target is not None:
            return target
        if module == "torch" and name in _STORAGE_TYPES:
            return _STORAGE_TYPES[name]
        raise ConversionError(f"refusing global {module}.{name}: not part of a plain state dict")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise ConversionError(f"unsupported persistent id {pid!r:.80}")
        _, stype, key, location, numel = pid
        if not isinstance(stype, _StorageType):
            raise ConversionError("persistent id does not name a supported storage type")
        if not (isinstance(key, str) and re.fullmatch(r"[0-9]{1,10}", key)):
            raise ConversionError(f"bad storage key {key!r:.40}")
        if not (isinstance(location, str) and len(location) <= 64):
            raise ConversionError("bad storage location")
        if not (_is_count(numel) and numel <= MAX_STORAGE_ELEMENTS):
            raise ConversionError(f"bad storage size {numel!r:.40}")
        known = self._storages.get(key)
        if known is not None:
            if known.stype is not stype or known.numel != numel:
                raise ConversionError(f"storage {key} is referenced with two different types or sizes")
            return known
        data = self._archive.read_storage(key, numel * stype.itemsize)
        storage = _Storage(stype, key, numel, data)
        self._storages[key] = storage
        return storage


class _Archive:
    """A PyTorch zip checkpoint, validated member by member before anything is read."""

    _RECORD = re.compile(
        r"(?:data\.pkl|version|byteorder|\.data/version|\.data/serialization_id|\.format_version"
        r"|\.storage_alignment|data/(?P<key>[0-9]{1,10}))\Z")

    def __init__(self, fileobj) -> None:
        try:
            self._zip = zipfile.ZipFile(fileobj)
            infos = self._zip.infolist()
        except (zipfile.BadZipFile, OSError, ValueError, EOFError) as e:
            raise ConversionError(f"not a PyTorch zip checkpoint ({e}); legacy torch.save files are not supported") from None
        if not infos or len(infos) > MAX_MEMBERS:
            raise ConversionError(f"checkpoint has {len(infos)} members")
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise ConversionError("checkpoint has duplicate member names")
        pickles = [n for n in names if n.endswith("/data.pkl") and n.count("/") == 1]
        if len(pickles) != 1:
            raise ConversionError("checkpoint must contain exactly one <prefix>/data.pkl")
        self.prefix = pickles[0][: -len("/data.pkl")]
        if self.prefix in ("", ".", "..") or "\\" in self.prefix:
            raise ConversionError("bad archive prefix")
        self._storage_info = {}
        total = 0
        for info in infos:
            if not info.filename.startswith(self.prefix + "/"):
                raise ConversionError(f"member {info.filename!r:.80} is outside {self.prefix}/")
            rest = info.filename[len(self.prefix) + 1:]
            m = self._RECORD.match(rest)
            if m is None:
                raise ConversionError(f"unexpected member {info.filename!r:.80}")
            if info.compress_type != zipfile.ZIP_STORED or info.file_size != info.compress_size:
                raise ConversionError(f"member {info.filename!r:.80} is compressed; PyTorch stores members uncompressed")
            if info.flag_bits & 0x1:
                raise ConversionError("checkpoint is encrypted")
            total += info.file_size
            if total > MAX_CHECKPOINT_BYTES:
                raise ConversionError("checkpoint members are too large")
            if m.group("key") is not None:
                self._storage_info[m.group("key")] = info
        self._pickle_info = self._zip.getinfo(pickles[0])
        if self._pickle_info.file_size > MAX_PICKLE_BYTES:
            raise ConversionError("data.pkl is too large")
        byteorder = self.prefix + "/byteorder"
        if byteorder in names:
            if self._zip.getinfo(byteorder).file_size > 16:
                raise ConversionError("byteorder record is too large")
            order = self._zip.read(byteorder)
            if order.strip() != b"little":
                raise ConversionError(f"unsupported byte order {order[:16]!r}")
        self.referenced = set()

    def read_pickle(self) -> bytes:
        return self._zip.read(self._pickle_info)

    def read_storage(self, key: str, nbytes: int) -> bytes:
        info = self._storage_info.get(key)
        if info is None:
            raise ConversionError(f"storage {key} is missing from the archive")
        if info.file_size != nbytes:
            raise ConversionError(f"storage {key} has {info.file_size} bytes, the pickle expects {nbytes}")
        self.referenced.add(key)
        return self._zip.read(info)  # zipfile verifies the member's CRC-32

    def unreferenced(self) -> list:
        return sorted(set(self._storage_info) - self.referenced, key=int)


def load_checkpoint(fileobj) -> dict:
    """Unpickle a PyTorch zip checkpoint with the restricted unpickler; return the top object."""
    archive = _Archive(fileobj)
    data = archive.read_pickle()
    _prescan_pickle(data)
    try:
        obj = _RestrictedUnpickler(data, archive).load()
    except ConversionError:
        raise
    except Exception as e:  # anything else a hostile or corrupt pickle can provoke
        raise ConversionError(f"cannot unpickle data.pkl: {type(e).__name__}: {e}") from None
    extra = archive.unreferenced()
    if extra:
        raise ConversionError(f"archive storages {extra[:5]} are not used by data.pkl")
    return obj


def select_state_dict(obj, key: str = "auto"):
    """The state dict inside a checkpoint: Real-ESRGAN's 'params_ema', else 'params', else the object."""
    if not isinstance(obj, dict):
        raise ConversionError("checkpoint does not hold a dict")
    if key == "auto":
        for candidate in ("params_ema", "params"):
            if candidate in obj:
                key = candidate
                break
        else:
            key = "none"
    if key == "none":
        chosen, sd = None, obj
    elif key in obj:
        chosen, sd = key, obj[key]
    else:
        raise ConversionError(f"checkpoint has no {key!r}; keys: {sorted(map(str, obj))[:10]}")
    if not isinstance(sd, dict) or not sd:
        raise ConversionError("the state dict is empty or not a dict")
    for k, v in sd.items():
        if not isinstance(k, str) or not isinstance(v, _Tensor):
            raise ConversionError(f"state dict entry {k!r:.60} is not a named tensor")
    return chosen, sd


# ------------------------------------------------------------------------------------------------
# Architecture
# ------------------------------------------------------------------------------------------------


class Arch:
    """SRVGGNetCompact hyper-parameters (act_type 'prelu')."""

    def __init__(self, num_in: int = 3, num_feat: int = 64, num_conv: int = 32, num_out: int = 3,
                 scale: int = 4) -> None:
        for name, value, lo, hi in (("num_in", num_in, 1, 4), ("num_feat", num_feat, 1, 1024),
                                    ("num_conv", num_conv, 0, 256), ("num_out", num_out, 1, 4),
                                    ("scale", scale, 1, 16)):
            if not lo <= value <= hi:
                raise ConversionError(f"{name} must be {lo}..{hi}")
        self.num_in, self.num_feat, self.num_conv = num_in, num_feat, num_conv
        self.num_out, self.scale = num_out, scale

    @property
    def num_convs(self) -> int:
        return self.num_conv + 2

    @property
    def receptive_radius(self) -> int:
        return self.num_convs

    def conv_shape(self, k: int) -> tuple:
        cin = self.num_in if k == 0 else self.num_feat
        cout = self.num_out * self.scale * self.scale if k == self.num_convs - 1 else self.num_feat
        return (cout, cin, 3, 3)

    def tensors(self) -> list:
        """(state-dict name, shape) in layer order."""
        out = []
        for k in range(self.num_convs):
            shape = self.conv_shape(k)
            out.append((f"body.{2 * k}.weight", shape))
            out.append((f"body.{2 * k}.bias", (shape[0],)))
            if k < self.num_convs - 1:
                out.append((f"body.{2 * k + 1}.weight", (self.num_feat,)))
        return out

    def __str__(self) -> str:
        return (f"SRVGGNetCompact(num_in_ch={self.num_in}, num_out_ch={self.num_out}, num_feat={self.num_feat}, "
                f"num_conv={self.num_conv}, upscale={self.scale}, act_type='prelu')")


def describe_state_dict(sd: dict) -> str:
    """Best-effort description of what a state dict looks like, for error messages."""
    convs = sorted(int(m.group(1)) for m in (re.fullmatch(r"body\.(\d+)\.bias", k) for k in sd) if m)
    if not convs or "body.0.weight" not in sd:
        return f"not an SRVGGNetCompact state dict (first keys: {list(sd)[:4]})"
    first = sd["body.0.weight"].shape
    last = sd.get(f"body.{convs[-1]}.weight")
    return (f"{len(convs)} convolutions (num_conv={len(convs) - 2}), num_feat={first[0]}, "
            f"in={first[1] if len(first) > 1 else '?'}, last conv out={last.shape[0] if last else '?'}")


def check_state_dict(sd: dict, arch: Arch) -> None:
    """Exactly the tensors and shapes of `arch`, all finite."""
    expected = dict(arch.tensors())
    missing = [k for k in expected if k not in sd]
    unexpected = [k for k in sd if k not in expected]
    wrong = [(k, sd[k].shape, s) for k, s in expected.items() if k in sd and sd[k].shape != s]
    if missing or unexpected or wrong:
        detail = []
        if missing:
            detail.append(f"missing {missing[:4]}")
        if unexpected:
            detail.append(f"unexpected {unexpected[:4]}")
        if wrong:
            detail.append("shape " + ", ".join(f"{k} {got} != {want}" for k, got, want in wrong[:4]))
        raise ConversionError(f"state dict does not match {arch}: {'; '.join(detail)}. "
                              f"It looks like {describe_state_dict(sd)}")
    for name, tensor in sd.items():
        values = array.array("f")
        values.frombytes(tensor.data)
        if sys.byteorder != "little":
            values.byteswap()
        if not all(math.isfinite(v) for v in values):
            raise ConversionError(f"{name} contains NaN or infinity")


# ------------------------------------------------------------------------------------------------
# ncnn output
# ------------------------------------------------------------------------------------------------


def ncnn_param(arch: Arch) -> str:
    """The .param text, mirroring realesr-animevideov3-x4.param's layers, names and blob numbering.

    That file is onnx2ncnn output of a PyTorch ONNX export: node names are <OnnxOp>_<node index>
    and blob names are the exporter's value numbers, which start after the model's parameters
    (one per convolution weight, convolution bias and PReLU slope) and advance by 3 per
    Conv+PRelu pair (the PReLU slope's Unsqueeze takes one number), by 1 for the last Conv and the
    DepthToSpace, and by 5 for the Resize (its constant inputs). Only 'data' and 'output' are
    part of the interface; the rest keeps the files diffable against the official ones.
    """
    rows = [
        ("Input", "input.1", [], ["data"], ""),
        ("Split", "splitncnn_input0", ["data"], ["input.1_splitncnn_0", "input.1_splitncnn_1"], ""),
    ]
    num_params = 2 * arch.num_convs + (arch.num_convs - 1)
    blob = num_params + 1
    node = 0
    prev = "input.1_splitncnn_1"
    for k in range(arch.num_convs):
        cout, cin, kh, kw = arch.conv_shape(k)
        out = str(blob)
        rows.append(("Convolution", f"Conv_{node}", [prev], [out],
                     f"0={cout} 1=3 4=1 5=1 6={cout * cin * kh * kw}"))
        node += 1
        if k < arch.num_convs - 1:
            act = str(blob + 2)
            rows.append(("PReLU", f"PRelu_{node}", [out], [act], f"0={arch.num_feat}"))
            node += 1
            blob += 3
            prev = act
        else:
            blob += 1
            prev = out
    shuffled = str(blob)
    rows.append(("PixelShuffle", f"DepthToSpace_{node}", [prev], [shuffled], f"0={arch.scale}"))
    node += 2  # the Resize's Constant node
    blob += 5
    upsampled = str(blob)
    rows.append(("Interp", f"Resize_{node}", ["input.1_splitncnn_0"], [upsampled],
                 "0=1 1=%e 2=%e" % (arch.scale, arch.scale)))
    node += 1
    rows.append(("BinaryOp", f"Add_{node}", [shuffled, upsampled], ["output"], ""))

    blobs = set()
    for _, _, bottoms, tops, _ in rows:
        blobs.update(bottoms)
        blobs.update(tops)
    lines = ["7767517", f"{len(rows)} {len(blobs)}"]
    for kind, name, bottoms, tops, params in rows:
        line = "%-24s %-24s %d %d %s" % (kind, name, len(bottoms), len(tops), " ".join(bottoms + tops))
        lines.append(line + (" " + params if params else ""))
    return "\n".join(lines) + "\n"


TAG_FP32 = b"\x00\x00\x00\x00"


def ncnn_bin(sd: dict, arch: Arch) -> bytes:
    """fp32 weights in layer order; see the module docstring for the layout."""
    out = bytearray()
    for k in range(arch.num_convs):
        out += TAG_FP32
        out += sd[f"body.{2 * k}.weight"].data
        out += sd[f"body.{2 * k}.bias"].data
        if k < arch.num_convs - 1:
            out += sd[f"body.{2 * k + 1}.weight"].data
    floats = sum(math.prod(shape) for _, shape in arch.tensors())
    if len(out) != 4 * (arch.num_convs + floats):
        raise ConversionError("internal error: .bin size does not match the architecture")
    return bytes(out)


def denoise_field(name: str, weak, default):
    """The sidecar's optional denoise field, (weak, default) or None, from --denoise-weak and
    --denoise-default. ModelSpec applies the same rules when it loads the sidecar."""
    if weak is None:
        if default is not None:
            raise ConversionError("--denoise-default needs --denoise-weak")
        return None
    if not NAME_RE.match(weak) or weak == name:
        raise ConversionError("--denoise-weak must name another model, its sidecar's file name stem "
                              "([A-Za-z0-9._-], at most 128 characters)")
    strength = DEFAULT_DENOISE_STRENGTH if default is None else float(default)
    if not 0.0 <= strength <= 1.0:  # also rejects NaN
        raise ConversionError("--denoise-default must be between 0 and 1")
    return weak, strength


def sidecar_json(name: str, param_sha256: str, bin_sha256: str, arch: Arch, pad: int, context: int,
                 license_id, source, notes, denoise=None) -> str:
    spec = collections.OrderedDict()
    spec["schema"] = 1
    spec["name"] = name
    spec["param"] = name + ".param"
    spec["bin"] = name + ".bin"
    spec["param_sha256"] = param_sha256
    spec["bin_sha256"] = bin_sha256
    spec["scale"] = arch.scale
    spec["input_blob"] = "data"
    spec["output_blob"] = "output"
    spec["channel_order"] = "rgb"
    spec["input_range"] = "unit"
    spec["output_range"] = "unit"
    spec["align"] = 1
    spec["pad"] = pad
    spec["context"] = context
    if denoise is not None:
        weak, strength = denoise
        spec["denoise"] = collections.OrderedDict((("weak", weak), ("default", strength)))
    for key, value in (("license", license_id), ("source", source), ("notes", notes)):
        if value is not None:
            spec[key] = value
    assert tuple(k for k in SIDECAR_FIELDS if k in spec) == tuple(spec)
    return json.dumps(spec, indent=2, ensure_ascii=True) + "\n"


def raw_dump(sd: dict, arch: Arch, name: str):
    """(manifest JSON, payload): the state dict's tensors in layer order as raw float32, for
    independent reference implementations. Offsets are in float32 elements."""
    manifest = collections.OrderedDict(name=name, arch=collections.OrderedDict(
        num_in=arch.num_in, num_feat=arch.num_feat, num_conv=arch.num_conv, num_out=arch.num_out,
        scale=arch.scale), dtype="float32-le", tensors=[])
    payload = bytearray()
    for tensor_name, shape in arch.tensors():
        t = sd[tensor_name]
        manifest["tensors"].append(collections.OrderedDict(
            name=tensor_name, shape=list(shape), offset=len(payload) // 4, numel=len(t.data) // 4,
            storage_key=t.storage_key))
        payload += t.data
    return json.dumps(manifest, indent=1) + "\n", bytes(payload)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------------------------------------


def _write(path: str, data: bytes, force: bool) -> None:
    if os.path.lexists(path) and not force:
        raise ConversionError(f"{path} exists; pass --force to replace it")
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def convert(args) -> dict:
    if not NAME_RE.match(args.name):
        raise ConversionError("--name must be a plain file name stem ([A-Za-z0-9._-], at most 128 characters)")
    arch = Arch(num_in=3, num_feat=args.num_feat, num_conv=args.num_conv, num_out=3, scale=args.scale)
    context = arch.receptive_radius if args.context is None else args.context
    if not 0 <= args.pad <= 256 or not 0 <= context <= 512:
        raise ConversionError("--pad must be 0..256 and --context 0..512 (ModelSpec limits)")
    denoise = denoise_field(args.name, args.denoise_weak, args.denoise_default)
    if not os.path.isdir(args.out_dir):
        raise ConversionError(f"output directory {args.out_dir} does not exist")
    size = os.path.getsize(args.checkpoint)
    if size > MAX_CHECKPOINT_BYTES:
        raise ConversionError(f"{args.checkpoint} is {size} bytes; refusing anything over {MAX_CHECKPOINT_BYTES}")
    with open(args.checkpoint, "rb") as f:
        blob = f.read()
    digest = sha256_hex(blob)
    if args.expect_sha256 and digest != args.expect_sha256.lower():
        raise ConversionError(f"{args.checkpoint} has SHA-256 {digest}, expected {args.expect_sha256}")
    obj = load_checkpoint(io.BytesIO(blob))
    key, sd = select_state_dict(obj, args.state_dict_key)
    check_state_dict(sd, arch)

    param = ncnn_param(arch).encode("ascii")
    weights = ncnn_bin(sd, arch)
    sidecar = sidecar_json(args.name, sha256_hex(param), sha256_hex(weights), arch, args.pad, context,
                           args.license, args.source, args.notes, denoise).encode("ascii")
    stem = os.path.join(args.out_dir, args.name)
    _write(stem + ".param", param, args.force)
    _write(stem + ".bin", weights, args.force)
    _write(stem + ".json", sidecar, args.force)
    summary = collections.OrderedDict(
        checkpoint=os.path.basename(args.checkpoint), checkpoint_sha256=digest, state_dict_key=key,
        arch=str(arch), tensors=len(sd), parameters=sum(len(t.data) // 4 for t in sd.values()),
        outputs=collections.OrderedDict(
            (os.path.basename(stem + ext), sha256_hex(data))
            for ext, data in ((".param", param), (".bin", weights), (".json", sidecar))))
    if args.dump_raw:
        manifest, payload = raw_dump(sd, arch, args.name)
        base = os.path.join(args.dump_raw, args.name)
        _write(base + ".tensors.json", manifest.encode("ascii"), args.force)
        _write(base + ".tensors.f32", payload, args.force)
        summary["raw_dump"] = [base + ".tensors.json", base + ".tensors.f32"]
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Real-ESRGAN SRVGGNetCompact .pth into ncnn .param/.bin plus a Kinolift sidecar.")
    parser.add_argument("checkpoint", nargs="?", help="PyTorch checkpoint (.pth, zip format)")
    parser.add_argument("out_dir", nargs="?", help="existing directory for NAME.param, NAME.bin and NAME.json")
    parser.add_argument("--name", help="model name; also the output file stem")
    parser.add_argument("--num-feat", type=int, default=64, help="expected num_feat (default 64)")
    parser.add_argument("--num-conv", type=int, default=32, help="expected num_conv (default 32)")
    parser.add_argument("--scale", type=int, default=4, help="expected upscale factor (default 4)")
    parser.add_argument("--state-dict-key", default="auto", choices=("auto", "params_ema", "params", "none"),
                        help="checkpoint entry holding the weights (auto: params_ema, else params, else the top level)")
    parser.add_argument("--expect-sha256", help="fail unless the checkpoint has this SHA-256")
    parser.add_argument("--pad", type=int, default=10, help="sidecar pad (reflect prepadding; default 10)")
    parser.add_argument("--context", type=int, help="sidecar context (default: the receptive radius, num_conv + 2)")
    parser.add_argument("--denoise-weak", metavar="NAME",
                        help="sidecar denoise.weak: the weak-denoise twin (same architecture, sidecar "
                             "NAME.json in the same directory) whose weights blend with these")
    parser.add_argument("--denoise-default", metavar="S", type=float,
                        help="sidecar denoise.default: the denoise strength used when none is "
                             "requested, 0..1 (default 0.5; needs --denoise-weak)")
    parser.add_argument("--license", help="sidecar licence (SPDX)")
    parser.add_argument("--source", help="sidecar source URL")
    parser.add_argument("--notes", help="sidecar notes")
    parser.add_argument("--dump-raw", metavar="DIR",
                        help="also write NAME.tensors.json and NAME.tensors.f32 (raw weights) into DIR")
    parser.add_argument("--force", action="store_true", help="replace existing output files")
    parser.add_argument("--self-test", action="store_true", help="run the built-in tests and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if not (args.checkpoint and args.out_dir and args.name):
        parser.error("CHECKPOINT, OUT_DIR and --name are required")
    try:
        summary = convert(args)
    except ConversionError as e:
        print(f"convert_srvgg: error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"convert_srvgg: error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


# ------------------------------------------------------------------------------------------------
# Self-test (in memory; writes nothing)
# ------------------------------------------------------------------------------------------------


class _PickleWriter:
    """Emits the protocol-2 opcodes torch.save uses, so the tests need no torch."""

    def __init__(self) -> None:
        self.out = bytearray(b"\x80\x02")

    def raw(self, b: bytes) -> "_PickleWriter":
        self.out += b
        return self

    def text(self, s: str) -> "_PickleWriter":
        b = s.encode("utf-8")
        return self.raw(b"X" + struct.pack("<I", len(b)) + b)

    def int(self, i: int) -> "_PickleWriter":
        return self.raw(b"J" + struct.pack("<i", i))

    def glob(self, module: str, name: str) -> "_PickleWriter":
        return self.raw(b"c" + module.encode() + b"\n" + name.encode() + b"\n")

    def ints(self, values) -> "_PickleWriter":
        self.raw(b"(")
        for v in values:
            self.int(v)
        return self.raw(b"t")


def _synthetic_checkpoint(tensors, wrapper="params", storage="FloatStorage", tweak=None,
                          after_first_tensor=b"") -> bytes:
    """A torch-format zip checkpoint holding `tensors` [(name, shape, float values)], laid out the
    way torch.save writes a BasicSR checkpoint: {wrapper: OrderedDict(name -> tensor)}."""
    w = _PickleWriter()
    if wrapper:
        w.raw(b"}").text(wrapper)
    w.glob("collections", "OrderedDict").raw(b")R(")  # OrderedDict(), then MARK for SETITEMS
    members = {}
    for key, (name, shape, values) in enumerate(tensors):
        w.text(name).glob("torch._utils", "_rebuild_tensor_v2").raw(b"((")
        w.text("storage").glob("torch", storage).text(str(key)).text("cpu").int(len(values)).raw(b"tQ")
        w.int(0).ints(shape).ints(_contiguous_strides(shape)).raw(b"\x89")
        w.glob("collections", "OrderedDict").raw(b")Rt")  # empty backward hooks; close the args
        w.raw(b"R")
        if key == 0:
            w.raw(after_first_tensor)
        fmt = "<%d%s" % (len(values), "e" if storage == "HalfStorage" else "f")
        members[f"archive/data/{key}"] = struct.pack(fmt, *values)
    w.raw(b"u")
    if wrapper:
        w.raw(b"s")
    if tweak:
        tweak(w, members)
    w.raw(b".")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", bytes(w.out))
        for name, data in members.items():
            z.writestr(name, data)
        z.writestr("archive/version", b"3\n")
    return buf.getvalue()


def _tiny_tensors(arch: Arch):
    tensors = []
    counter = 0
    for name, shape in arch.tensors():
        n = math.prod(shape)
        values = [((counter + i) % 97 - 48) / 64.0 for i in range(n)]  # exact in float16 and float32
        counter += n
        tensors.append((name, shape, values))
    return tensors


def self_test() -> int:
    failures = []

    def check(name, condition):
        print(("ok   " if condition else "FAIL ") + name)
        if not condition:
            failures.append(name)

    def raises(name, fn):
        try:
            fn()
        except ConversionError as e:
            print(f"ok   {name} ({str(e)[:90]})")
            return
        except Exception as e:  # noqa: BLE001 - any other exception type is a test failure
            print(f"FAIL {name}: raised {type(e).__name__}: {e}")
            failures.append(name)
            return
        print(f"FAIL {name}: accepted")
        failures.append(name)

    # 1. The generator reproduces the official animevideov3 x4 description byte for byte.
    official = ncnn_param(Arch(num_feat=64, num_conv=16, scale=4))
    check("param generator reproduces realesr-animevideov3-x4.param",
          sha256_hex(official.encode("ascii")) == ANIMEVIDEOV3_X4_PARAM_SHA256)
    general = ncnn_param(Arch(num_feat=64, num_conv=32, scale=4)).splitlines()
    check("num_conv=32 description has 72 layers and 73 blobs", general[1] == "72 73" and len(general) == 74)

    # 2. A tiny SRVGGNetCompact round-trips through the full path with an exact .bin layout.
    arch = Arch(num_feat=4, num_conv=2, scale=2)
    tensors = _tiny_tensors(arch)
    for storage in ("FloatStorage", "HalfStorage"):
        obj = load_checkpoint(io.BytesIO(_synthetic_checkpoint(tensors, storage=storage)))
        key, sd = select_state_dict(obj)
        check_state_dict(sd, arch)
        expected = bytearray()
        by_name = {n: v for n, _, v in tensors}
        for k in range(arch.num_convs):
            expected += TAG_FP32 + struct.pack("<%df" % len(by_name[f"body.{2 * k}.weight"]), *by_name[f"body.{2 * k}.weight"])
            expected += struct.pack("<%df" % len(by_name[f"body.{2 * k}.bias"]), *by_name[f"body.{2 * k}.bias"])
            if k < arch.num_convs - 1:
                expected += struct.pack("<%df" % arch.num_feat, *by_name[f"body.{2 * k + 1}.weight"])
        check(f"{storage}: key 'params' and exact .bin layout", key == "params" and ncnn_bin(sd, arch) == bytes(expected))
    plain = select_state_dict(load_checkpoint(io.BytesIO(_synthetic_checkpoint(tensors, wrapper=None))))
    check("a bare state dict is accepted", plain[0] is None and len(plain[1]) == len(tensors))
    spec = json.loads(sidecar_json("t", "0" * 64, "1" * 64, arch, 10, 4, "BSD-3-Clause", "s", "n",
                                   denoise_field("t", "t-wdn", None)))
    check("sidecar has the ModelSpec fields in order", tuple(spec) == SIDECAR_FIELDS)
    check("denoise defaults to Real-ESRGAN's 0.5", spec["denoise"] == {"weak": "t-wdn", "default": 0.5})
    plain = json.loads(sidecar_json("t", "0" * 64, "1" * 64, arch, 10, 4, None, None, None))
    check("optional fields are left out", tuple(plain) == tuple(
        k for k in SIDECAR_FIELDS if k not in ("denoise", "license", "source", "notes")))
    check("an explicit strength is kept", denoise_field("t", "w", 0.25) == ("w", 0.25)
          and denoise_field("t", "w", 1) == ("w", 1.0) and denoise_field("t", None, None) is None)
    raises("denoise strength above 1", lambda: denoise_field("t", "w", 1.5))
    raises("denoise strength NaN", lambda: denoise_field("t", "w", float("nan")))
    raises("denoise twin is the model itself", lambda: denoise_field("t", "t", None))
    raises("denoise twin is a path", lambda: denoise_field("t", "../w", None))
    raises("denoise strength without a twin", lambda: denoise_field("t", None, 0.5))

    # 3. Wrong checkpoints are rejected with an explanation.
    def load_sd(data):
        return select_state_dict(load_checkpoint(io.BytesIO(data)))[1]

    raises("wrong architecture", lambda: check_state_dict(load_sd(_synthetic_checkpoint(tensors)), Arch(num_feat=4, num_conv=3, scale=2)))
    raises("missing tensor", lambda: check_state_dict(load_sd(_synthetic_checkpoint(tensors[:-1])), arch))
    raises("extra tensor", lambda: check_state_dict(load_sd(_synthetic_checkpoint(tensors + [("extra", (1,), [0.0])])), arch))
    nan = [(n, s, [float("nan")] + v[1:]) if n == "body.2.weight" else (n, s, v) for n, s, v in tensors]
    raises("NaN weight", lambda: check_state_dict(load_sd(_synthetic_checkpoint(nan)), arch))

    # 4. Hostile pickles never reach a real global, and the archive is checked.
    def hostile(payload: bytes) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            z.writestr("archive/data.pkl", payload)
        return buf.getvalue()

    for module, name in (("os", "system"), ("posix", "system"), ("nt", "system"), ("builtins", "eval"),
                         ("__builtin__", "eval"), ("subprocess", "Popen"), ("torch", "load"),
                         ("torch._utils", "_rebuild_device_tensor_from_numpy"), ("collections", "defaultdict"),
                         ("numpy.core.multiarray", "_reconstruct"), ("copyreg", "_reconstructor")):
        payload = _PickleWriter().glob(module, name).text("echo pwned").raw(b"\x85R.").out
        raises(f"GLOBAL {module}.{name}", lambda p=payload: load_checkpoint(io.BytesIO(hostile(bytes(p)))))
    stack_global = b"\x80\x04\x8c\x02os\x94\x8c\x06system\x94\x93\x94."
    raises("STACK_GLOBAL os.system", lambda: load_checkpoint(io.BytesIO(hostile(stack_global))))
    raises("INST opcode", lambda: load_checkpoint(io.BytesIO(hostile(b"(ios\nsystem\nS'x'\n."))))
    raises("BUILD on a tensor", lambda: load_checkpoint(io.BytesIO(_synthetic_checkpoint(
        tensors, after_first_tensor=b"}(X\x05\x00\x00\x00shapeJ\x00\x00\x00\x00ub"))))
    raises("unknown memo reference", lambda: load_checkpoint(io.BytesIO(_synthetic_checkpoint(
        tensors, tweak=lambda w, m: w.raw(b"h\x07")))))
    # BUILD with (dict state, slot state) on an allowed function must not reach setattr.
    build_on_global = (_PickleWriter().glob("torch._utils", "_rebuild_tensor_v2")
                       .raw(b"N}").text("__defaults__").raw(b"Ns\x86b0}.").out)
    raises("BUILD on an allowed function", lambda: load_checkpoint(io.BytesIO(hostile(bytes(build_on_global)))))
    build_on_class = _PickleWriter().glob("collections", "OrderedDict").raw(b"}b0}.").out
    raises("BUILD on the OrderedDict class", lambda: load_checkpoint(io.BytesIO(hostile(bytes(build_on_class)))))

    def bad_key(w, members):
        w.out = bytearray(w.out.replace(b"X\x01\x00\x00\x000", b"X\x05\x00\x00\x00../x0", 1))
    raises("path-like storage key", lambda: load_checkpoint(io.BytesIO(_synthetic_checkpoint(tensors, tweak=bad_key))))

    def compressed():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("archive/data.pkl", b"\x80\x02}.")
        return buf.getvalue()
    raises("compressed member", lambda: load_checkpoint(io.BytesIO(compressed())))
    raises("not a zip", lambda: load_checkpoint(io.BytesIO(b"\x80\x02}.")))

    def unexpected_member():
        data = io.BytesIO(_synthetic_checkpoint(tensors))
        with zipfile.ZipFile(data, "a") as z:
            z.writestr("archive/payload.py", b"print('hi')")
        return data.getvalue()
    raises("unexpected archive member", lambda: load_checkpoint(io.BytesIO(unexpected_member())))

    print(f"{'all tests passed' if not failures else str(len(failures)) + ' FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
