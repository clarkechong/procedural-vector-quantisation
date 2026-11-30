"""Fused steps of the unchanged QTIP two-pass DP, checked against torch/CPU.

This accelerates offline encoding. It changes no map, transitions, tie-breaking,
FP16 target cast, FP32 accumulated objective or midpoint boundary heuristic.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def initialize(rows, mapping, cost, overlap, LENGTH: tl.constexpr, STATES: tl.constexpr,
               STRIDE: tl.constexpr, ROLL: tl.constexpr, CONSTRAINED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    state = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    target = tl.load(rows+row*LENGTH+ROLL).to(tl.float16).to(tl.float32)
    value = tl.load(mapping+state, state < STATES, 0)
    delta = value-target
    result = delta*delta
    if CONSTRAINED:
        allowed = tl.load(overlap+row)
        result = tl.where(state >> STRIDE == allowed, result, float("inf"))
    tl.store(cost+row*STATES+state, result, state < STATES)


@triton.jit(do_not_specialize=["POSITION"])
def advance(rows, mapping, previous, following, history, LENGTH: tl.constexpr, STATES: tl.constexpr,
            STRIDE: tl.constexpr, BATCH: tl.constexpr, POSITION, ROLL: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(1)
    state = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    group = state >> STRIDE
    groups: tl.constexpr = STATES >> STRIDE
    best = tl.load(previous+row*STATES+group, state < STATES, float("inf"))
    choice = tl.full((BLOCK,), 0, tl.int32)
    for candidate in tl.static_range(1, 1 << STRIDE):
        other = tl.load(previous+row*STATES+group+candidate*groups, state < STATES, float("inf"))
        take = other < best
        best = tl.where(take, other, best)
        choice = tl.where(take, candidate, choice)
    target = tl.load(rows+row*LENGTH+(POSITION+ROLL) % LENGTH).to(tl.float16).to(tl.float32)
    delta = tl.load(mapping+state, state < STATES, 0)-target
    cost = best+delta*delta
    tl.store(following+row*STATES+state, cost, state < STATES)
    offset = (POSITION.to(tl.int64)-1)*BATCH*groups+row.to(tl.int64)*groups+group
    tl.store(history+offset, choice.to(tl.uint8), (state < STATES) & ((state & ((1 << STRIDE)-1)) == 0))


@triton.jit
def traceback(history, last, path, LENGTH: tl.constexpr, GROUPS: tl.constexpr,
              BATCH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    state = tl.load(last+row, row < BATCH, 0).to(tl.int32)
    tl.store(path+row*LENGTH+LENGTH-1, state, row < BATCH)
    for step in tl.range(0, LENGTH-1, loop_unroll_factor=1):
        position = LENGTH-2-step
        group = state >> STRIDE
        offset = position.to(tl.int64)*BATCH*GROUPS+row.to(tl.int64)*GROUPS+group
        choice = tl.load(history+offset, row < BATCH, 0).to(tl.int32)
        state = group+choice*GROUPS
        tl.store(path+row*LENGTH+position, state, row < BATCH)


@torch.no_grad()
def viterbi(rows, mapping, overlap=None, state_bits=16, stride=2, roll=0):
    batch, length = rows.shape
    states, groups = 1 << state_bits, 1 << (state_bits-stride)
    previous = torch.empty((batch, states), device=rows.device, dtype=torch.float32)
    following = torch.empty_like(previous)
    history = torch.empty((length-1, batch, groups), device=rows.device, dtype=torch.uint8)
    dummy = previous if overlap is None else overlap
    grid = (triton.cdiv(states, 1024), batch)
    initialize[grid](rows, mapping, previous, dummy, length, states, stride, roll,
                     overlap is not None, 1024, enable_fp_fusion=False)
    for position in range(1, length):
        advance[grid](rows, mapping, previous, following, history, length, states, stride,
                      batch, position, roll, 1024, enable_fp_fusion=False)
        previous, following = following, previous
    if overlap is not None:
        state = torch.arange(states, device=rows.device)
        previous.masked_fill_((state[None] & (groups-1)) != overlap[:, None], torch.inf)
    last = previous.argmin(1)
    path = torch.empty((batch, length), device=rows.device, dtype=torch.int32)
    traceback[(triton.cdiv(batch, 128),)](history, last, path, length, groups, batch, stride, 128,
                                        enable_fp_fusion=False)
    return path


@torch.no_grad()
def quantize(rows, mapping, state_bits=16, stride=2):
    if rows.device.type != "cuda" or mapping.shape != (1 << state_bits,) or rows.ndim != 2:
        raise ValueError("GPU [batch,length] targets and one shared state map required")
    if rows.shape[1] % 2 or not 0 < stride < state_bits or stride > 4:
        raise ValueError("invalid length/stride")
    rows, mapping = rows.contiguous(), mapping.contiguous()
    first = viterbi(rows, mapping, state_bits=state_bits, stride=stride, roll=rows.shape[1]//2)
    overlap = first[:, rows.shape[1]//2].long() >> stride
    path = viterbi(rows, mapping, overlap, state_bits=state_bits, stride=stride)
    return mapping[path.long()], path
