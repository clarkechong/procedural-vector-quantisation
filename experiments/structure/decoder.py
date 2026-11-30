"""Standalone byte-only decoder. No checkpoint, encoder, fitted cache, or original access."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
from scipy.fft import dctn, idctn
from scipy.linalg import hadamard


MAGIC = b"S32C"


def frame(metadata, sections):
    meta = dict(metadata, lengths=[len(s) for s in sections])
    header = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return MAGIC+struct.pack("<I", len(header))+header+b"".join(sections)


def unframe(payload):
    if len(payload) < 8 or payload[:4] != MAGIC:
        raise ValueError("invalid stream magic/header")
    length, = struct.unpack("<I", payload[4:8])
    if length > len(payload)-8:
        raise ValueError("truncated header")
    meta = json.loads(payload[8:8+length])
    start = 8+length
    sections = []
    for size in meta.pop("lengths"):
        if not isinstance(size, int) or size < 0 or start+size > len(payload):
            raise ValueError("truncated or invalid section")
        sections.append(payload[start:start+size])
        start += size
    if start != len(payload):
        raise ValueError("trailing bytes")
    return meta, sections, 8+length


def pack_indices(indices, bits):
    values = np.asarray(indices, dtype=np.uint64).ravel()
    if bits == 0:
        if np.any(values):
            raise ValueError("zero-bit nonzero index")
        return b""
    if not 1 <= bits <= 16 or np.any(values >= 1 << bits):
        raise ValueError("index outside field")
    binary = ((values[:, None] >> np.arange(bits-1, -1, -1, dtype=np.uint64)) & 1).astype(np.uint8)
    return np.packbits(binary.ravel(), bitorder="big").tobytes()


def indices(payload, count, bits):
    if len(payload) != (count*bits+7)//8:
        raise ValueError("wrong index byte count")
    raw = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")
    if np.any(raw[count*bits:]):
        raise ValueError("nonzero padding")
    if bits == 0:
        return np.zeros(count, dtype=np.int32)
    return (raw[:count*bits].reshape(count, bits).astype(np.int32) @
            (1 << np.arange(bits-1, -1, -1, dtype=np.int32)))


def transform(x, kind, inverse=False):
    """Fixed bilateral orthogonal transforms on actual 16x16 coordinate tiles."""
    if kind == "native":
        return np.asarray(x, dtype=np.float32).copy()
    x = np.asarray(x, dtype=np.float32)
    m, n = x.shape
    if m % 16 or n % 16:
        raise ValueError("fixed transform requires dimensions divisible by 16; no implicit padding")
    blocks = x.reshape(m//16, 16, n//16, 16).transpose(0, 2, 1, 3)
    if kind == "dct16":
        result = (idctn if inverse else dctn)(blocks, axes=(-2, -1), norm="ortho")
    elif kind == "rht16":
        rng = np.random.default_rng(320016)
        left = hadamard(16).astype(np.float32)/4 * rng.choice([-1., 1.], 16).astype(np.float32)
        right = hadamard(16).astype(np.float32)/4 * rng.choice([-1., 1.], 16).astype(np.float32)
        result = (left.T @ blocks @ right) if inverse else (left @ blocks @ right.T)
    else:
        raise ValueError(kind)
    return result.transpose(0, 2, 1, 3).reshape(m, n).astype(np.float32)


def state_map(spec):
    # Fixed program is supplied in bytes for discovered maps, never obtained from a run directory.
    from experiments.synthesis.computational import Program, execute, references
    states = np.arange(65536, dtype=np.uint32)
    if isinstance(spec, dict):
        program = Program.from_dict(spec)
    else:
        if spec not in ("1mad", "3inst-raw", "3inst-normalized"):
            raise ValueError("unknown fixed map")
        program = references()["qtip-1mad" if spec == "1mad" else "qtip-3inst"]
    values = execute(program, states)
    if spec == "3inst-normalized":
        values = values / np.float32(np.sqrt(np.mean(values.astype(np.float64)**2)))
    return values


def circular_states(payload, length, stride, state_bits=16):
    """Direct bit addressing, independent of path packing/unpacking implementation."""
    if len(payload)*8 != length*stride:
        raise ValueError("circular payload length")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")
    windows = (np.arange(length)[:, None]*stride+np.arange(state_bits)) % len(bits)
    return bits[windows].astype(np.int32) @ (1 << np.arange(state_bits-1, -1, -1))


def decode(payload):
    meta, chunks, _ = unframe(payload)
    shape = tuple(meta["shape"])
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("invalid shape")
    count = int(np.prod(shape))
    method = meta["codec"]
    if method == "identity":
        expected = count*np.dtype(meta["dtype"]).itemsize
        if len(chunks) != 1 or len(chunks[0]) != expected:
            raise ValueError("identity byte count")
        if meta["dtype"] == "<u2":
            result = (np.frombuffer(chunks[0], "<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            result = np.frombuffer(chunks[0], meta["dtype"]).astype(np.float32)
        return result.reshape(shape).copy()
    if method == "zero":
        if chunks:
            raise ValueError("zero has no sections")
        return np.zeros(shape, dtype=np.float16)
    if method == "scalar":
        group = meta["group"]
        groups = (count+group-1)//group
        levels = np.frombuffer(chunks[0], "<f2").astype(np.float32)
        scales = np.frombuffer(chunks[1], "<f2").astype(np.float32)
        if len(levels) != 1 << meta["bits"] or len(scales) != groups:
            raise ValueError("scalar descriptor size")
        ids = indices(chunks[2], groups*group, meta["bits"]).reshape(groups, group)
        result = (levels[ids]*scales[:, None]).ravel()[:count].reshape(shape)
    elif method == "vq":
        d, k = meta["d"], meta["k"]
        if len(chunks[0]) != k*d*2:
            raise ValueError("dictionary size")
        table = np.frombuffer(chunks[0], "<f2").astype(np.float32).reshape(k, d)
        ids = indices(chunks[1], (count+d-1)//d, int(np.log2(k)))
        result = table[ids].ravel()[:count].reshape(shape)
    elif method == "allocated":
        d, allocation = meta["d"], meta["allocation"]
        if count % d or len(allocation) != d or len(chunks) != d+2:
            raise ValueError("allocation shape")
        scales = np.frombuffer(chunks[0], "<f2").astype(np.float32)
        table = np.frombuffer(chunks[1], "<f2").astype(np.float32)
        result = np.empty((count//d, d), dtype=np.float32)
        offset = 0
        for j, bits in enumerate(allocation):
            levels = table[offset:offset+(1 << bits)]
            result[:, j] = levels[indices(chunks[j+2], count//d, bits)]*scales[j]
            offset += 1 << bits
        if offset != len(table) or len(scales) != d:
            raise ValueError("allocation descriptors")
        result = result.reshape(shape)
    elif method == "trellis":
        length = 256
        groups = (count+255)//256
        scales = np.frombuffer(chunks[0], "<f2").astype(np.float32)
        if len(scales) != groups:
            raise ValueError("trellis scales")
        mixed = meta.get("mixed", False)
        strides = np.frombuffer(chunks[1], np.uint8) if mixed else np.full(groups, meta["stride"])
        if len(strides) != groups or np.any((strides < 1) | (strides > 4)):
            raise ValueError("trellis stride")
        stream = chunks[2] if mixed else chunks[1]
        values = state_map(meta["map"])
        result = np.empty((groups, 256), dtype=np.float32)
        if not mixed:
            stride = int(meta["stride"])
            size = 32*stride
            if len(stream) != groups*size:
                raise ValueError("trellis byte count")
            data = np.frombuffer(stream, np.uint8).reshape(groups, size)
            bit = np.arange(256)*stride
            byte, shift = bit//8, 8-bit % 8
            for start in range(0, groups, 4096):
                block = data[start:start+4096]
                states = ((block[:, byte].astype(np.uint32) << 16) |
                          (block[:, (byte+1) % size].astype(np.uint32) << 8) |
                          block[:, (byte+2) % size].astype(np.uint32))
                states = (states >> shift.astype(np.uint32)) & 65535
                result[start:start+len(block)] = values[states]*scales[start:start+len(block), None]
        else:
            offset = 0
            for i, stride in enumerate(strides):
                stride = int(stride)
                size = 32*stride
                states = circular_states(stream[offset:offset+size], 256, stride)
                result[i] = values[states]*scales[i]
                offset += size
            if offset != len(stream):
                raise ValueError("trellis byte count")
        result = result.ravel()[:count].reshape(shape)
    elif method == "lowrank":
        rank = meta["rank"]
        m, n = shape
        if len(chunks[0]) != m*rank*2 or len(chunks[1]) != rank*n*2:
            raise ValueError("factor size")
        a = np.frombuffer(chunks[0], "<f2").astype(np.float32).reshape(m, rank)
        b = np.frombuffer(chunks[1], "<f2").astype(np.float32).reshape(rank, n)
        result = a@b + decode(chunks[2]).astype(np.float32)
    elif method == "predict":
        reset, alpha = meta["reset"], np.float32(meta["alpha"])
        if count % 256 or len(chunks) != 1:
            raise ValueError("predict stream shape")
        result = np.empty((count//256, 256), dtype=np.float32)
        residuals = decode(chunks[0]).astype(np.float32).reshape(-1, 256)
        for start in range(0, len(result), reset):
            previous = np.zeros(256, dtype=np.float32)
            for j, residual in enumerate(residuals[start:start+reset]):
                # Deployed decoder rounding is part of the recurrence.
                previous = (alpha*previous+residual).astype(np.float16).astype(np.float32)
                result[start+j] = previous
        result = result.reshape(shape)
    elif method == "klt":
        d = meta["d"]
        basis = np.frombuffer(chunks[0], "<f4").reshape(d, d)
        mean = np.frombuffer(chunks[1], "<f4")
        transformed = decode(chunks[2]).astype(np.float32).reshape(-1, d)
        result = (transformed@basis.T+mean).reshape(shape)
    elif method == "gf16":
        # Independently implement GF(16) multiply by x, rather than importing generator.
        uv = indices(chunks[0], count//2, 4).reshape(-1, 2)
        u, v = uv.T
        av = ((v << 1) ^ np.where(v & 8, 0x13, 0)) & 15
        result = (np.stack([u, v, u ^ v, u ^ av], 1).astype(np.float32)-7.5).reshape(shape)
    elif method == "tilecopy":
        base = indices(chunks[0], count//2, 4).reshape(-1, 256)
        result = (np.repeat(base, 2, axis=0).astype(np.float32)-7.5).reshape(shape)
    elif method == "int-factors":
        m, n = shape
        r = meta["rank"]
        a = np.frombuffer(chunks[0], np.int8).astype(np.int32).reshape(m, r)
        b = np.frombuffer(chunks[1], np.int8).astype(np.int32).reshape(r, n)
        return (a@b).astype(np.float32)
    else:
        raise ValueError(method)
    result = transform(result, meta.get("geometry", "native"), inverse=True)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite decoded values")
    return result.astype(np.float16)


def ledger(payload):
    meta, chunks, header = unframe(payload)
    names = dict(scalar=["dictionary", "scale", "payload"], vq=["dictionary", "payload"],
                 trellis=(["scale", "stride-descriptors", "payload"] if meta.get("mixed") else ["scale", "payload"]),
                 lowrank=["factor-a", "factor-b", "residual-stream"],
                 klt=["basis", "mean", "residual-stream"])
    if meta["codec"] == "allocated":
        labels = ["scale", "dictionary", *[f"payload-coordinate-{i}" for i in range(len(chunks)-2)]]
    else:
        labels = names.get(meta["codec"], [f"section-{i}" for i in range(len(chunks))])
    parts = dict(header=header)
    for i, (name, chunk) in enumerate(zip(labels, chunks)):
        if name == "residual-stream" or meta["codec"] == "predict":
            for subname, size in ledger(chunk)["bytes_by_category"].items():
                parts[f"{name}.{subname}"] = size
        else:
            parts[name] = len(chunk)
    if sum(parts.values()) != len(payload):
        raise AssertionError("ledger mismatch")
    return dict(total_bytes=len(payload), total_bpw=8*len(payload)/np.prod(meta["shape"]),
                bytes_by_category=parts, metadata=meta)


def main():
    from experiments.structure.storage import read_stream
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    np.save(args.output, decode(read_stream(args.stream)), allow_pickle=False)


if __name__ == "__main__":
    main()
