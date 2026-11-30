import triton
import triton.language as tl

@triton.jit
def numerical(s):
    r0 = (s * tl.full((), 2741443579, tl.uint32) + tl.full((), 324001885, tl.uint32)).to(tl.uint32)
    r1 = (r0 & tl.full((), 2414579700, tl.uint32)).to(tl.uint32)
    r2 = (r1 ^ tl.full((), 719203459, tl.uint32)).to(tl.uint32)
    r3 = r2
    r4 = (r3.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) + (r3 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)).to(tl.float16).to(tl.float32)
    r5 = (r4 - tl.full((), 0.00016660615801811218, tl.float32))
    r6 = (r5 * tl.full((), 13.010786056518555, tl.float32))
    return r6

@triton.jit
def decode_kernel(states, output, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(states + i, i < N, 0).to(tl.uint32)
    value = numerical(s)
    tl.store(output + i, value, i < N)


@triton.jit
def chain_kernel(states, output, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    s = tl.load(states + i).to(tl.uint32)
    for j in range(STEPS):
        value = numerical(s)
        s = value.to(tl.uint32, bitcast=True) & 65535
    tl.store(output + i, s)


@triton.jit
def fused_kernel(payload, activation, output, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + ks
        tile = k // 256
        byte = (k % 256) // 4
        base = rows[:, None] * (K // 4) + tile[None, :] * 64
        valid = (rows[:, None] < M) & (k[None, :] < K)
        b0 = tl.load(payload + base + byte[None, :], valid, 0).to(tl.uint32)
        b1 = tl.load(payload + base + ((byte[None, :] + 1) % 64), valid, 0).to(tl.uint32)
        b2 = tl.load(payload + base + ((byte[None, :] + 2) % 64), valid, 0).to(tl.uint32)
        s = (((b0 << 16) | (b1 << 8) | b2) >> (8 - 2 * (k[None, :] % 4))) & 65535
        weight = numerical(s).to(tl.float16)
        x = tl.load(activation + k[:, None] * N + cols[None, :],
                    (k[:, None] < K) & (cols[None, :] < N), 0)
        acc += tl.dot(weight, x)
    tl.store(output + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))
