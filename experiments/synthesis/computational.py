"""Typed straight-line numerical maps for a fixed overlapping trellis window.

All integer arithmetic wraps at 32 bits. Logical grammar operations are NOT
hardware instruction counts. Half additions round once to IEEE binary16.
There is no index input, lookup table, or per-vector fitted scale.
"""

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class Op:
    code: str
    args: tuple


# Input and result types; literals are typed by their operand position.
SIGNATURES = {
    **{op: (("u32", "u32"), "u32") for op in
       ("ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SHR", "ROTL")},
    "MAD": (("u32", "u32", "u32"), "u32"),
    **{op: (("u32",), "u32") for op in ("NOT", "POPCOUNT", "BYTESUM", "HALFSUM")},
    "BFE": (("u32", "u32", "u32"), "u32"),
    "UTOF": (("u32",), "f32"), "ITOF": (("u32",), "f32"),
    "I8TOF": (("u32",), "f32"),
    "BITCAST_F16X2": (("u32",), "f16x2"),
    "HADD": (("f16x2",), "f32"),
    "F16LO": (("u32",), "f32"), "F16HI": (("u32",), "f32"),
    **{op: (("f32", "f32"), "f32") for op in ("FADD", "FSUB", "FMUL", "FDIV")},
}


@dataclass(frozen=True)
class Program:
    ops: tuple
    label: str = ""

    def validate(self):
        types = {"s": "u32"}
        for i, op in enumerate(self.ops):
            expected, result = SIGNATURES[op.code]
            if len(op.args) != len(expected):
                raise ValueError(f"wrong arity at {i}: {op}")
            for arg, dtype in zip(op.args, expected):
                if isinstance(arg, str):
                    if types.get(arg) != dtype:
                        raise ValueError(f"type or forward reference at {i}: {arg}")
                elif dtype == "f16x2" or (dtype == "u32" and
                        (not isinstance(arg, (int, np.integer)) or not 0 <= arg <= 0xffffffff)):
                    raise ValueError(f"invalid literal {arg} for {dtype}")
            types[f"r{i}"] = result
        if not self.ops or types[f"r{len(self.ops)-1}"] != "f32":
            raise ValueError("program must return f32")
        return self

    def to_dict(self):
        return dict(label=self.label, ops=[asdict(op) for op in self.ops])

    @classmethod
    def from_dict(cls, obj):
        return cls(tuple(Op(op["code"], tuple(op["args"])) for op in obj["ops"]),
                   obj.get("label", "")).validate()

    @property
    def key(self):
        raw = json.dumps([asdict(op) for op in self.ops], sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


def execute(program, states):
    """NumPy oracle, with explicit uint32 and fp16 rounding semantics."""
    values = {"s": np.asarray(states, dtype=np.uint32)}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i, op in enumerate(program.ops):
            types, result = SIGNATURES[op.code]
            args = [values[a] if isinstance(a, str) else
                    (np.uint32(a) if t == "u32" else np.float32(a))
                    for a, t in zip(op.args, types)]
            x = args[0]
            match op.code:
                case "ADD": y = x + args[1]
                case "SUB": y = x - args[1]
                case "MUL": y = x * args[1]
                case "MAD": y = x * args[1] + args[2]
                case "AND": y = x & args[1]
                case "OR": y = x | args[1]
                case "XOR": y = x ^ args[1]
                case "NOT": y = ~x
                case "SHL": y = x << (args[1] & np.uint32(31))
                case "SHR": y = x >> (args[1] & np.uint32(31))
                case "ROTL":
                    shift = args[1] & np.uint32(31)
                    y = (x << shift) | (x >> ((np.uint32(32) - shift) & np.uint32(31)))
                case "BFE":
                    width = args[2] & np.uint32(31)
                    y = (x >> (args[1] & np.uint32(31))) & ((np.uint32(1) << width) - np.uint32(1))
                case "POPCOUNT": y = np.bitwise_count(x).astype(np.uint32)
                case "BYTESUM":
                    y = sum((x >> np.uint32(b)) & np.uint32(255) for b in (0, 8, 16, 24))
                case "HALFSUM": y = (x & np.uint32(65535)) + (x >> np.uint32(16))
                case "UTOF": y = x.astype(np.float32)
                case "ITOF": y = np.asarray(x, dtype=np.uint32).view(np.int32).astype(np.float32)
                case "I8TOF": y = np.asarray(x, dtype=np.uint8).view(np.int8).astype(np.float32)
                case "BITCAST_F16X2": y = x  # Keep packed bits until the horizontal add.
                case "F16LO": y = (x & np.uint32(65535)).astype(np.uint16).view(np.float16).astype(np.float32)
                case "F16HI": y = (x >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
                case "HADD":
                    lo = (x & np.uint32(65535)).astype(np.uint16).view(np.float16)
                    hi = (x >> np.uint32(16)).astype(np.uint16).view(np.float16)
                    y = (lo + hi).astype(np.float32)
                case "FADD": y = x + args[1]
                case "FSUB": y = x - args[1]
                case "FMUL": y = x * args[1]
                case "FDIV": y = x / args[1]
            values[f"r{i}"] = np.asarray(y, dtype=np.uint32 if result in ("u32", "f16x2") else np.float32)
    return np.broadcast_to(values[f"r{len(program.ops)-1}"], np.shape(states))


def byte_mad(a, b, label=""):
    return Program((Op("MAD", ("s", int(a), int(b))), Op("BYTESUM", ("r0",)),
                    Op("UTOF", ("r1",)), Op("FSUB", ("r2", 510.0)),
                    Op("FDIV", ("r3", 147.800537109375))), label).validate()


def references():
    return {
        "qtip-1mad": byte_mad(34038481, 76625530, "qtip-1mad"),
        "qtip-3inst": Program((Op("MAD", ("s", 89226354, 64248484)),
            Op("AND", ("r0", 0x8fff8fff)), Op("XOR", ("r1", 996162400)),
            Op("BITCAST_F16X2", ("r2",)), Op("HADD", ("r3",))), "qtip-3inst").validate(),
        "mul120": Program((Op("MUL", ("s", 120)), Op("I8TOF", ("r0",)),
            Op("FMUL", ("r1", 1 / np.sqrt(5472.0)))), "mul120").validate(),
    }


def standardize(program, states=None):
    """Global all-state centering/scaling stored as two shared FP32 literals."""
    if states is None:
        states = np.arange(65536, dtype=np.uint32)
    values = execute(program, states).astype(np.float64)
    if not np.isfinite(values).all() or np.std(values) < 1e-8:
        return None
    n = len(program.ops)
    mean, std = float(np.mean(values)), float(np.std(values))
    return Program((*program.ops, Op("FSUB", (f"r{n-1}", mean)),
                    Op("FMUL", (f"r{n}", 1 / std))), program.label).validate()


def prune(program):
    """Remove unused instructions while preserving reference order and types."""
    live = {f"r{len(program.ops)-1}"}
    selected = []
    for i in range(len(program.ops)-1, -1, -1):
        if f"r{i}" in live:
            selected.append(i)
            live.update(a for a in program.ops[i].args if isinstance(a, str))
    renames = {f"r{i}": f"r{j}" for j, i in enumerate(reversed(selected))}
    return Program(tuple(Op(program.ops[i].code, tuple(renames.get(a, a) for a in program.ops[i].args))
                         for i in reversed(selected)), program.label).validate()
