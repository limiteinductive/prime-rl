"""SM90 CuTeDSL kernels for the prefix-credit admission scan.

Prefill is a parallel-chunked scan over ``PREFILL_CHUNK_SIZE``-token chunks: every chunk tabulates where it takes
each group's balance for every starting balance (a LUT, hence ``b_max <= 127``), the LUTs compose per group, and
every chunk then replays its tokens from its true starting balance to emit admissions. Decode scans one token per
sequence with two warps per CTA."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import NamedTuple

import torch
from torch import Tensor

from prime_rl.trainer.models.layers.prefix_credit.clock import MAX_CLOCK_DENOM

try:
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
except (ImportError, OSError):
    cute = None

PREFILL_CHUNK_SIZE = 64
LOG2_WARP_SIZE = 5
WARP_SIZE = 1 << LOG2_WARP_SIZE
DECODE_GROUPS_PER_TILE = 8
# Below every absolute residue encoding (>= -MAX_CLOCK_DENOM), so it marks invalid tokens unambiguously.
INVALID_CLOCK = -(MAX_CLOCK_DENOM + 1)
MAX_CUTEDSL_CACHE_ENTRIES = 64


class ScanRule(NamedTuple):
    """The admission scan's compile-time constants."""

    b_max: int
    cap: int  # admissions per token and group
    base_refill: int
    p: int  # refill clock numerator P
    q: int  # refill clock denominator Q
    top_k: int
    num_groups: int


def check_cutedsl_device(device: torch.device, backend: str) -> None:
    """Fails closed unless CuTeDSL is installed and ``device`` is an SM90+ GPU."""
    if not (device.type == "cuda" and cute is not None and torch.cuda.get_device_capability(device)[0] >= 9):
        raise RuntimeError(
            f"prefix_credit backend={backend!r} on CUDA requires NVIDIA SM90+ with nvidia-cutlass-dsl "
            "installed (set backend='reference' to explicitly run the pure-PyTorch scan on non-SM90 GPUs)."
        )


# Layouts are marked dynamic along batch/sequence/chunk dimensions, so one prefill and one decode compilation
# cover every (B, T) length without JIT misses on packed variable-length RL micro-batches.
_CUTEDSL_CACHE: OrderedDict[tuple, object] = OrderedDict()
_CUTEDSL_LOCK = Lock()

if cute is not None:

    @cute.jit
    def _mod32(x, q: cutlass.Constexpr):
        """``x mod q`` for a 32-bit ``x`` read as unsigned."""
        return cutlass.Int32(cutlass.Uint32(x) % cutlass.Uint32(q))

    @cute.jit
    def _signed_residue(x, q: cutlass.Constexpr):
        """``x mod q`` in ``[0, q)`` for any signed 64-bit ``x``, from two 32-bit unsigned remainders."""
        rem = cutlass.Int32(0)
        if cutlass.const_expr((q & (q - 1)) == 0):
            rem = cutlass.Int32(x) & (q - 1)
        else:
            wide = cutlass.Int64(x)
            hi = _mod32(wide >> 32, q)
            lo = _mod32(wide, q)
            # A negative x reads as x + 2**64 when unsigned, so subtract 2**64 mod q back out.
            correction = cutlass.Int32(wide < 0) * ((1 << 64) % q)
            rem = _mod32(hi * ((1 << 32) % q) + lo + q - correction, q)
        return rem

    @cute.jit
    def _wrap(x, q: cutlass.Constexpr):
        """``x mod q`` for ``x`` in ``[0, 2q)``."""
        return cutlass.select_(x >= q, x - q, x)

    @cute.jit
    def _group_phase(g, q: cutlass.Constexpr, groups: cutlass.Constexpr):
        """Group ``g``'s clock offset ``g * q // groups``, as in ``RefillClock.phases``."""
        if cutlass.const_expr(groups * q <= 2**32):
            offset = cutlass.Uint32(g) * cutlass.Uint32(q) // cutlass.Uint32(groups)
        else:
            offset = cutlass.Uint64(g) * cutlass.Uint64(q) // cutlass.Uint64(groups)
        return cutlass.Int32(offset)

    @cute.jit
    def _owner(ids, mapping, b, t, r):
        """Expert group of route ``r`` of token ``(b, t)``, or -1 for a dropped or out-of-range expert."""
        eid = ids[b, t, r]
        group = cutlass.Int32(-1)
        if (eid >= 0) & (eid < mapping.shape[0]):
            group = mapping[eid]
        return group

    # A token span's effect on the document position, packed in one Int32 so warps can shuffle-scan it:
    #   s >= 0 "advance by s" (the span has s live tokens and no BOS),
    #   s < 0  "reset to n" with n = -s - 1 (the span has a BOS, then n live tokens counting the BOS).
    # Combining left-then-right: a reset on the right wins; otherwise right's advance adds onto left.
    @cute.jit
    def _encode_reset(n):
        return -n - 1

    @cute.jit
    def _decode_reset(s):
        return -s - 1

    @cute.jit
    def _is_reset(s):
        return s < 0

    @cute.jit
    def _combine_doc_summary(left, right):
        advanced = cutlass.select_(_is_reset(left), _encode_reset(_decode_reset(left) + right), left + right)
        return cutlass.select_(_is_reset(right), right, advanced)

    @cute.jit
    def _advance_position(pos, summary):
        """The document position after a span with ``summary``, starting from ``pos``."""
        return cutlass.select_(_is_reset(summary), cutlass.Int64(_decode_reset(summary)), pos + cutlass.Int64(summary))

    @cute.jit
    def _warp_prefix(summary, lane):
        """Inclusive warp scan of document summaries (Hillis-Steele over the lanes)."""
        for i in cutlass.range_constexpr(LOG2_WARP_SIZE):
            prev = cute.arch.shuffle_sync_up(summary, 1 << i)
            if lane >= 1 << i:
                summary = _combine_doc_summary(prev, summary)
        return summary

    # clock[b, t] holds token t's clock residue (doc position * P + seq_phase) mod Q, in one of three states:
    #   INVALID_CLOCK            the token is invalid and leaves every balance unchanged,
    #   r >= 0                   relative to the chunk's start: add the residue of the doc position before the chunk,
    #   _encode_abs_residue(r)   absolute (< 0): a BOS earlier in the chunk already fixed the doc position.
    @cute.jit
    def _encode_abs_residue(r):
        return -r - 1

    @cute.jit
    def _decode_abs_residue(entry):
        return -entry - 1

    @cute.jit
    def _clock_entry(summary, phase, p: cutlass.Constexpr, q: cutlass.Constexpr):
        """Encodes a live token's clock entry from the chunk-inclusive document summary up to that token."""
        absolute = _is_reset(summary)
        offset = cutlass.select_(absolute, _decode_reset(summary), summary)
        residue = _mod32(_mod32(offset, q) * p + _signed_residue(phase, q), q)
        return cutlass.select_(absolute, _encode_abs_residue(residue), residue)

    @cute.jit
    def _token_residue(entry, chunk_start_residue, q: cutlass.Constexpr):
        """Decodes a live token's clock entry into its residue in ``[0, q)``."""
        return cutlass.select_(entry < 0, _decode_abs_residue(entry), _wrap(chunk_start_residue + entry, q))

    @cute.jit
    def _token_refill(residue, group_phase, rule: cutlass.Constexpr):
        """Group refill ``base_refill + [the clock crosses a multiple of q]``, as in ``RefillClock.refill``."""
        return rule.base_refill + cutlass.Int32(_wrap(residue + group_phase, rule.q) >= rule.q - rule.p)

    @cute.jit
    def _credit(balance, refill, reset, b0, b_max: cutlass.Constexpr):
        """Refills a live token's balance, restarting from ``b0`` at a BOS, capped at ``b_max``."""
        return cutlass.min(cutlass.select_(reset, b0, balance) + refill, b_max)

    @cute.jit
    def _scan_chunk(b, g, c, balance, chunk_inputs, rule: cutlass.Constexpr, mask=None):
        """Runs group ``g``'s balance through chunk ``c`` of row ``b`` and returns the final balance and the
        admission count; with ``mask``, also writes the chunk's admissions on ``g``."""
        groups, clock, bos, b0, table, chunk_start_residue = chunk_inputs
        group_phase = _group_phase(g, rule.q, rule.num_groups)
        start_residue = chunk_start_residue[b, c]
        admitted = cutlass.Int32(0)
        t0 = c * PREFILL_CHUNK_SIZE
        for t in range(t0, cutlass.min(t0 + PREFILL_CHUNK_SIZE, clock.shape[1])):
            entry = clock[b, t]
            if entry != INVALID_CLOCK:
                refill = _token_refill(_token_residue(entry, start_residue, rule.q), group_phase, rule)
                balance = _credit(balance, refill, bos[b, t] != 0, b0[g], rule.b_max)
                admitted_on_g = cutlass.Int32(0)
                for r in cutlass.range_constexpr(rule.top_k):
                    present = groups[b, t, r] == g
                    take = present & (admitted_on_g < rule.cap) & (balance >= table[r])
                    admitted_on_g = admitted_on_g + cutlass.Int32(take)
                    balance = balance - cutlass.Int32(take)
                    if cutlass.const_expr(mask is not None):
                        if present:
                            mask[b, t, r] = cutlass.Uint8(take)
                admitted = admitted + admitted_on_g
        return balance, admitted

    @cute.kernel
    def _prefill_prepare_chunk(ids, valid, bos, mapping, phase, groups, clock, summaries, rule: cutlass.Constexpr):
        """One warp per (row b, chunk c): resolves route groups, encodes clock entries and the chunk's summary."""
        b, c, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        carried = cutlass.Int32(0)
        for half in cutlass.range_constexpr(PREFILL_CHUNK_SIZE // WARP_SIZE):
            t = c * PREFILL_CHUNK_SIZE + half * WARP_SIZE + lane
            live = cutlass.Boolean(False)
            reset = cutlass.Boolean(False)
            if t < ids.shape[1]:
                live = valid[b, t] != 0
                reset = live & (bos[b, t] != 0)
            token = cutlass.select_(reset, _encode_reset(1), cutlass.Int32(live))
            summary = _combine_doc_summary(carried, _warp_prefix(token, lane))
            if t < ids.shape[1]:
                if live:
                    clock[b, t] = _clock_entry(summary, phase[b, t], rule.p, rule.q)
                else:
                    clock[b, t] = INVALID_CLOCK
                for r in cutlass.range_constexpr(rule.top_k):
                    groups[b, t, r] = _owner(ids, mapping, b, t, r)
            carried = cute.arch.shuffle_sync(summary, WARP_SIZE - 1)
        if lane == 0:
            summaries[b, c] = carried

    @cute.kernel
    def _prefill_clock_starts(summaries, pos_in, chunk_start_residue, pos_out, rule: cutlass.Constexpr):
        """One warp per row b scans the chunk summaries into every chunk's starting residue and the final position."""
        b, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        chunks = summaries.shape[1]
        pos = pos_in[b]
        for tile in cutlass.range((chunks + WARP_SIZE - 1) // WARP_SIZE, unroll=1):
            c = tile * WARP_SIZE + lane
            s = summaries[b, c] if c < chunks else cutlass.Int32(0)
            inclusive = _warp_prefix(s, lane)
            exclusive = cute.arch.shuffle_sync_up(inclusive, 1)
            if lane == 0:
                exclusive = cutlass.Int32(0)
            if c < chunks:
                position = _advance_position(pos, exclusive)
                chunk_start_residue[b, c] = _mod32(_signed_residue(position, rule.q) * rule.p, rule.q)
            pos = _advance_position(pos, cute.arch.shuffle_sync(inclusive, WARP_SIZE - 1))
        if lane == 0:
            pos_out[b] = pos

    @cute.kernel
    def _prefill_chunk_lut(chunk_inputs, lut, rule: cutlass.Constexpr):
        """Thread ``s`` of CTA (b, g, c), one per starting balance, records where chunk c takes group g from ``s``."""
        b, g, c = cute.arch.block_idx()
        start, _, _ = cute.arch.thread_idx()
        end, _ = _scan_chunk(b, g, c, cutlass.Int32(start), chunk_inputs, rule)
        lut[b, g, c, start] = cutlass.Uint8(end)

    @cute.kernel
    def _prefill_chunk_compose(bal_in, lut, chunk_start_balance, bal_out, rule: cutlass.Constexpr):
        """Scalar CTA per (b, g): chains the chunk LUTs from ``bal_in``, recording every chunk's starting balance."""
        b, g, _ = cute.arch.block_idx()
        # Clamped on device so an out-of-range incoming balance can never index outside its LUT row.
        balance = cutlass.min(cutlass.max(bal_in[b, g], 0), rule.b_max)
        for c in range(lut.shape[2]):
            chunk_start_balance[b, g, c] = cutlass.Uint8(balance)
            balance = cutlass.Int32(lut[b, g, c, balance])
        bal_out[b, g] = balance

    @cute.kernel
    def _prefill_chunk_emit(chunk_inputs, chunk_start_balance, mask, chunk_counts, rule: cutlass.Constexpr):
        """Scalar CTA per (b, g, c): replays chunk c from its true starting balance and writes g's admissions."""
        b, g, c = cute.arch.block_idx()
        start = cutlass.Int32(chunk_start_balance[b, g, c])
        _, admitted = _scan_chunk(b, g, c, start, chunk_inputs, rule, mask=mask)
        chunk_counts[b, g, c] = admitted

    @cute.kernel
    def _reduce_counts(chunk_counts, counts):
        """One warp per (b, g) sums the per-chunk admission counts."""
        b, g, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        chunks = chunk_counts.shape[2]
        total = cutlass.Int64(0)
        for tile in cutlass.range((chunks + WARP_SIZE - 1) // WARP_SIZE, unroll=1):
            c = tile * WARP_SIZE + lane
            if c < chunks:
                total = total + cutlass.Int64(chunk_counts[b, g, c])
        for i in cutlass.range_constexpr(LOG2_WARP_SIZE):
            total = total + cute.arch.shuffle_sync_bfly(total, 1 << i)
        if lane == 0:
            counts[b, g] = total

    @cute.kernel
    def _decode_scan(io, rule: cutlass.Constexpr):
        """One decode token per row b; CTA (b, tile) runs two warps that each scan the token's K routes:
        warp 0 (group state): lane i owns group tile * DECODE_GROUPS_PER_TILE + i and writes its balance and count;
        warp 1 (candidate admission masks, tile 0 only): lane r replays the group of route r and writes mask[b, 0, r].
        Lanes past the groups or routes still run on a clamped group, since shuffle_sync needs all 32 lanes."""
        ids, valid, bos, mapping, b0, table, bal_in, pos_in, phase, mask, bal_out, pos_out, counts = io
        b, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        num_groups = rule.num_groups
        if (warp == 0) | (tile == 0):
            owner = cutlass.Int32(-1)
            threshold = cutlass.Int32(1)
            if lane < rule.top_k:
                owner = _owner(ids, mapping, b, 0, lane)
                threshold = table[lane]
            g = cutlass.select_(warp == 0, tile * DECODE_GROUPS_PER_TILE + lane, owner)
            safe_g = cutlass.min(cutlass.max(g, 0), num_groups - 1)
            live = valid[b, 0] != 0
            reset = live & (bos[b, 0] != 0)
            pos = cutlass.select_(reset, cutlass.Int64(1), pos_in[b] + cutlass.Int64(live))
            q = rule.q
            residue = _mod32(_signed_residue(pos, q) * rule.p + _signed_residue(phase[b, 0], q), q)
            refill = _token_refill(residue, _group_phase(safe_g, q, num_groups), rule)
            credited = _credit(bal_in[b, safe_g], refill, reset, b0[safe_g], rule.b_max)
            balance = cutlass.select_(live, credited, bal_in[b, safe_g])
            admitted_on_g = cutlass.Int32(0)
            lane_route_admitted = cutlass.Boolean(False)
            for r in cutlass.range_constexpr(rule.top_k):
                route_group = cute.arch.shuffle_sync(owner, r)
                route_threshold = cute.arch.shuffle_sync(threshold, r)
                present = live & (route_group == g) & (g >= 0)
                take = present & (admitted_on_g < rule.cap) & (balance >= route_threshold)
                admitted_on_g = admitted_on_g + cutlass.Int32(take)
                balance = balance - cutlass.Int32(take)
                if (warp == 1) & (lane == r):
                    lane_route_admitted = take
            if (warp == 0) & (lane < DECODE_GROUPS_PER_TILE) & (g < num_groups):
                bal_out[b, g] = balance
                counts[b, g] = cutlass.Int64(admitted_on_g)
            if (warp == 1) & (lane < rule.top_k):
                mask[b, 0, lane] = cutlass.Uint8(lane_route_admitted)
            if (tile == 0) & (tid == 0):
                pos_out[b] = pos

    @cute.jit
    def _launch_decode_mask(io, rule: cutlass.Constexpr, stream: cuda_driver.CUstream):
        ids = io[0]
        tiles = (rule.num_groups + DECODE_GROUPS_PER_TILE - 1) // DECODE_GROUPS_PER_TILE
        grid = (ids.shape[0], tiles, 1)
        _decode_scan(io, rule).launch(grid=grid, block=(2 * WARP_SIZE, 1, 1), stream=stream)

    @cute.jit
    def _launch_prefill_mask(io, scratch, rule: cutlass.Constexpr, stream: cuda_driver.CUstream):
        ids, valid, bos, mapping, b0, table, bal_in, pos_in, phase, mask, bal_out, pos_out, counts = io
        groups, clock, summaries, chunk_start_residue, lut, chunk_start_balance, chunk_counts = scratch
        chunk_inputs = (groups, clock, bos, b0, table, chunk_start_residue)
        B = ids.shape[0]
        G = rule.num_groups
        C = summaries.shape[1]
        warp, scalar = (WARP_SIZE, 1, 1), (1, 1, 1)
        _prefill_prepare_chunk(ids, valid, bos, mapping, phase, groups, clock, summaries, rule).launch(
            grid=(B, C, 1), block=warp, stream=stream
        )
        _prefill_clock_starts(summaries, pos_in, chunk_start_residue, pos_out, rule).launch(
            grid=(B, 1, 1), block=warp, stream=stream
        )
        _prefill_chunk_lut(chunk_inputs, lut, rule).launch(grid=(B, G, C), block=(rule.b_max + 1, 1, 1), stream=stream)
        _prefill_chunk_compose(bal_in, lut, chunk_start_balance, bal_out, rule).launch(
            grid=(B, G, 1), block=scalar, stream=stream
        )
        _prefill_chunk_emit(chunk_inputs, chunk_start_balance, mask, chunk_counts, rule).launch(
            grid=(B, G, C), block=scalar, stream=stream
        )
        _reduce_counts(chunk_counts, counts).launch(grid=(B, G, 1), block=warp, stream=stream)


def run_cutedsl_mask(
    ids: Tensor,
    expert_to_group: Tensor,
    initial: Tensor,
    thresholds: Tensor,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    b_max: int,
    per_token_shard_cap: int,
    base_refill: int,
    clock_p: int,
    clock_q: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    B, T, K = ids.shape
    G = initial.shape[0]
    if (T > 1 and b_max > 127) or (T == 1 and K > WARP_SIZE):
        raise RuntimeError(
            f"prefix_credit backend='cutedsl' does not support shape {(B, T, K)} with b_max={b_max} "
            f"(prefill requires b_max <= 127, decode requires K <= {WARP_SIZE})."
        )
    if not (1 <= clock_q <= MAX_CLOCK_DENOM and 0 <= clock_p < clock_q):
        raise ValueError(f"prefix_credit clock P/Q = {clock_p}/{clock_q} needs 0 <= P < Q <= {MAX_CLOCK_DENOM}")
    mask = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
    bal_out = torch.empty(bal_in.shape, dtype=bal_in.dtype, device=bal_in.device)
    pos_out = torch.empty(t_doc_in.shape, dtype=t_doc_in.dtype, device=t_doc_in.device)
    counts = torch.empty(bal_in.shape, dtype=torch.int64, device=bal_in.device)
    phase = seq_phase[:, None].expand(B, T) if seq_phase.ndim == 1 else seq_phase
    rule = ScanRule(b_max, min(K, per_token_shard_cap), base_refill, clock_p, clock_q, K, G)

    def _unit_inner_stride(x: Tensor) -> Tensor:
        if x.stride(-1) == 1:
            return x
        # PyTorch's .contiguous() preserves non-unit strides on size-1 dims (e.g. (1, 0) or (2,));
        # explicit empty+copy_ guarantees stride(-1) == 1 for mark_layout_dynamic(leading_dim=x.ndim - 1).
        return torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)

    io = tuple(
        _unit_inner_stride(x)
        for x in (
            ids,
            _unit_inner_stride(is_valid).view(torch.uint8),
            _unit_inner_stride(is_bos).view(torch.uint8),
            expert_to_group,
            initial,
            thresholds,
            bal_in,
            t_doc_in,
            phase,
            mask.view(torch.uint8),
            bal_out,
            pos_out,
            counts,
        )
    )
    fast_decode = T == 1
    scratch: tuple[Tensor, ...] = ()
    if not fast_decode:
        C = (T + PREFILL_CHUNK_SIZE - 1) // PREFILL_CHUNK_SIZE
        scratch = (
            ids.new_empty(ids.shape, dtype=torch.int32),  # groups: each route's expert group
            ids.new_empty((B, T), dtype=torch.int32),  # clock: each token's encoded clock entry
            ids.new_empty((B, C), dtype=torch.int32),  # summaries: each chunk's document summary
            ids.new_empty((B, C), dtype=torch.int32),  # chunk_start_residue
            ids.new_empty((B, G, C, b_max + 1), dtype=torch.uint8),  # lut: end balance per start balance
            ids.new_empty((B, G, C), dtype=torch.uint8),  # chunk_start_balance
            ids.new_empty((B, G, C), dtype=torch.int32),  # chunk_counts
        )
    with torch.cuda.device(ids.device):

        def _view(x: Tensor):
            return from_dlpack(x.detach(), assumed_align=x.element_size()).mark_layout_dynamic(leading_dim=x.ndim - 1)

        io_views = tuple(_view(x) for x in io)
        args = (io_views,) if fast_decode else (io_views, tuple(_view(x) for x in scratch))
        entry = _launch_decode_mask if fast_decode else _launch_prefill_mask
        stream = cuda_driver.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
        key = (ids.device, tuple(x.dtype for x in io), rule, fast_decode)
        with _CUTEDSL_LOCK:
            compiled = _CUTEDSL_CACHE.get(key)
            if compiled is None:
                compiled = cute.compile(entry, *args, rule, stream)
                _CUTEDSL_CACHE[key] = compiled
                if len(_CUTEDSL_CACHE) > MAX_CUTEDSL_CACHE_ENTRIES:
                    _CUTEDSL_CACHE.popitem(last=False)
            else:
                _CUTEDSL_CACHE.move_to_end(key)
        compiled(*args, stream)
    return mask, bal_out, pos_out, counts
