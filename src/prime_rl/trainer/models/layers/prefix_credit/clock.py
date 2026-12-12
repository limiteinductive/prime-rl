"""The credit model of Causal Prefix-Credit Routing: the exact rational refill clock, the validated layer spec, its
constant tables and the mass-preserving rescale of the admitted routing weights."""

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple, Sequence

import torch
from torch import Tensor

MAX_CLOCK_DENOM = 1024


@dataclass(frozen=True)
class RefillClock:
    """Exact rational refill clock r = base_refill + P / Q with bounded int64 residue arithmetic."""

    num_groups: int
    base_refill: int
    P: int
    Q: int

    def __post_init__(self) -> None:
        if (
            self.num_groups < 1
            or self.Q < 1
            or not (0 <= self.P < self.Q)
            or self.base_refill < 0
            or (self.base_refill == 0 and self.P == 0)
        ):
            raise ValueError(f"Invalid RefillClock parameters: {self}")

    @classmethod
    def from_shard_rate(
        cls,
        num_groups: int,
        top_k: int,
        c_shard: float,
        max_denom: int = MAX_CLOCK_DENOM,
    ) -> "RefillClock":
        rate = c_shard * top_k / num_groups
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError(f"Invalid shard refill rate: {rate}")
        exact = Fraction(str(c_shard)) * top_k / num_groups
        frac = exact.limit_denominator(max_denom)
        if frac > exact:
            # Conservative floor approximation: largest p/q <= exact with q <= max_denom so
            # Proposition 1's configured c_shard upper bound can never be exceeded by rounding.
            frac = max(Fraction(math.floor(exact * q), q) for q in range(1, max_denom + 1))
        base = frac.numerator // frac.denominator
        rem = frac.numerator % frac.denominator
        if base == 0 and rem == 0:
            raise ValueError(
                f"Shard refill rate {rate} rounded to zero under max_denom={max_denom}; increase c_shard or max_denom."
            )
        return cls(num_groups=num_groups, base_refill=base, P=rem, Q=frac.denominator)

    def phases(self, device: torch.device | str = "cpu") -> Tensor:
        ids = torch.arange(self.num_groups, device=device, dtype=torch.int64)
        return (ids * self.Q // self.num_groups) % self.Q

    def refill(self, t: Tensor, seq_phase: Tensor | None = None) -> Tensor:
        """Return integer refills for 1-based document positions ``t`` of shape ``[...] -> [..., G]``."""
        if self.P == 0:
            return torch.full(
                (*t.shape, self.num_groups),
                self.base_refill,
                dtype=torch.int64,
                device=t.device,
            )
        residue = (t.to(torch.int64) % self.Q).unsqueeze(-1) * self.P
        if seq_phase is not None:
            sp = seq_phase.to(device=t.device, dtype=torch.int64) % self.Q
            while sp.ndim < t.ndim:
                sp = sp.unsqueeze(-1)
            residue = residue + sp.unsqueeze(-1)
        residue = (residue + self.phases(t.device)) % self.Q
        inc = (residue >= self.Q - self.P).to(torch.int64)
        return inc + self.base_refill if self.base_refill else inc


def initial_credits(num_groups: int, b_max: int, b_0: float, device: torch.device | str = "cpu") -> Tensor:
    """Deterministic initial balance per EP group at BOS reset, clamped to ``[0, b_max]``."""
    base = int(math.floor(b_0))
    frac = b_0 - base
    if frac <= 0.0:
        return torch.full((num_groups,), min(b_max, base), dtype=torch.int32, device=device)
    extra = int(round(frac * num_groups))
    out = torch.full((num_groups,), base, dtype=torch.int32, device=device)
    if extra > 0:
        idx = (torch.arange(extra, device=device, dtype=torch.int64) * num_groups) // extra
        out[idx] += 1
    return out.clamp(0, b_max)


def default_rank_thresholds(top_k: int, b_max: int) -> tuple[int, ...]:
    """Paper default two-rank linear reserve ladder when ``b_max >= 16``, else all ones."""
    if b_max < 16 or top_k <= 2:
        return (1,) * top_k
    step = max(1, b_max // 8)
    out = []
    for r in range(top_k):
        tier = r // 2
        thr = 1 if tier == 0 else min(b_max, tier * step)
        out.append(thr)
    return tuple(out)


@dataclass(frozen=True)
class PrefixCreditSpec:
    """Validated layer-level specification for Causal Prefix-Credit Routing.

    Resolves the rational refill clock and rank threshold tuple eagerly during initialization
    so traced / compiled forward passes never enter Python ``Fraction`` arithmetic.
    """

    num_experts: int
    num_groups: int
    top_k: int
    c_shard: float
    b_max: int = 64
    b_0: float = 32.0
    rank_thresholds: tuple[int, ...] | None = None
    per_token_shard_cap: int | None = None
    clock: RefillClock = field(init=False)
    resolved_thresholds: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.num_experts, self.num_groups, self.top_k, self.b_max)):
            raise ValueError("num_experts, num_groups, top_k, and b_max must be integers")
        if not (0 < self.num_groups <= self.num_experts and 0 < self.top_k <= self.num_experts):
            raise ValueError("Invalid num_experts, num_groups, or top_k")
        if not (1 <= self.b_max <= 2**31 - 1 and 0 <= self.b_0 <= self.b_max):
            raise ValueError("Invalid b_0 or b_max")
        if not (math.isfinite(self.c_shard) and 0 < self.c_shard * self.top_k <= self.num_groups * self.b_max):
            raise ValueError("Invalid c_shard refill rate")
        if self.rank_thresholds is not None:
            if len(self.rank_thresholds) != self.top_k or any(
                type(v) is not int or not 1 <= v <= self.b_max for v in self.rank_thresholds
            ):
                raise ValueError(f"Expected {self.top_k} integer rank_thresholds in [1, {self.b_max}]")
            if any(a > b for a, b in zip(self.rank_thresholds, self.rank_thresholds[1:])):
                raise ValueError("rank_thresholds must be nondecreasing")
        if self.per_token_shard_cap is not None and (
            type(self.per_token_shard_cap) is not int or self.per_token_shard_cap < 1
        ):
            raise ValueError("per_token_shard_cap must be a positive integer or None")
        clock = RefillClock.from_shard_rate(self.num_groups, self.top_k, self.c_shard)
        # Guard against int32 overflow during `balance + refill` in the SM90 kernel.
        if self.b_max + clock.base_refill + (1 if clock.P > 0 else 0) > 2**31 - 1:
            raise ValueError("b_max + max_refill exceeds int32 range")
        thresholds = (
            self.rank_thresholds
            if self.rank_thresholds is not None
            else default_rank_thresholds(self.top_k, self.b_max)
        )
        object.__setattr__(self, "clock", clock)
        object.__setattr__(self, "resolved_thresholds", thresholds)


@dataclass(frozen=True)
class CreditTables:
    """Immutable per-layer constant tensors on the active device."""

    spec: PrefixCreditSpec
    expert_to_group: Tensor  # [N] int32
    initial: Tensor  # [G] int32
    thresholds: Tensor  # [K] int32

    @classmethod
    def build(
        cls,
        spec: PrefixCreditSpec,
        device: torch.device | str,
        expert_to_group: Sequence[int] | Tensor | None = None,
    ) -> "CreditTables":
        if expert_to_group is None:
            mapping = (
                torch.arange(spec.num_experts, device=device, dtype=torch.int64) * spec.num_groups // spec.num_experts
            )
        else:
            mapping = torch.as_tensor(expert_to_group, device=device)
            if mapping.shape != (spec.num_experts,) or mapping.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Expected integer expert_to_group[{spec.num_experts}]")
            if bool(((mapping < 0) | (mapping >= spec.num_groups)).any()):
                raise ValueError("expert_to_group contains out-of-range group IDs")
        return cls(
            spec=spec,
            expert_to_group=mapping.to(device=device, dtype=torch.int32, copy=True),
            initial=initial_credits(spec.num_groups, spec.b_max, spec.b_0, device),
            thresholds=torch.tensor(spec.resolved_thresholds, device=device, dtype=torch.int32),
        )


class CreditResult(NamedTuple):
    admitted_mask: Tensor  # [B, T, K] bool
    weights: Tensor  # [B, T, K] float (mass-preservingly rescaled)
    bal_out: Tensor  # [B, G] int32
    t_doc_out: Tensor  # [B] int64
    group_counts: Tensor  # [B, G] int64


def _validate_inputs(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
) -> None:
    if ids.ndim != 3 or ids.shape[-1] != tables.spec.top_k or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected int32/int64 ids [B, T, {tables.spec.top_k}], got {ids.shape} {ids.dtype}")
    B, T, _ = ids.shape
    if weights.shape != ids.shape or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Expected float weights matching ids shape {ids.shape}, got {weights.shape} {weights.dtype}")
    for tensor, shape, dtype in (
        (is_valid, (B, T), torch.bool),
        (is_bos, (B, T), torch.bool),
        (bal_in, (B, tables.spec.num_groups), torch.int32),
        (t_doc_in, (B,), torch.int64),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, got {tensor.shape} {tensor.dtype}")
    if seq_phase.shape not in ((B,), (B, T)) or seq_phase.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected integer seq_phase[B] or [B, T], got {seq_phase.shape} {seq_phase.dtype}")
    if any(
        x.device != ids.device
        for x in (
            weights,
            is_valid,
            is_bos,
            bal_in,
            t_doc_in,
            seq_phase,
            tables.expert_to_group,
            tables.initial,
            tables.thresholds,
        )
    ):
        raise ValueError("All prefix-credit inputs and tables must reside on the same device")


def rescale_admitted_weights(
    weights: Tensor,
    admitted_mask: Tensor,
    *,
    preserve_mass: bool = True,
    target_mass: float | None = None,
    logits: Tensor | None = None,
) -> Tensor:
    """Zero blocked weights and rescale admitted weights with exact autograd.

    When ``logits`` (the pre-softmax candidate logits) are provided, normalizes admitted softmax
    candidates directly in logit space so extreme logit gaps (e.g., ``[-90, 0, -91, -92]`` where
    admitted probabilities are FP32 subnormals) keep exact O(1) gradients without FP32 overflow.
    Otherwise normalizes in float64 probability space with zero-mass guarding.
    """
    if not preserve_mass:
        return torch.where(admitted_mask, weights, 0.0)
    orig_mass = weights.double().sum(dim=-1, keepdim=True) if target_mass is None else float(target_mass)
    if logits is not None:
        if logits.shape != weights.shape or logits.device != weights.device:
            raise ValueError(
                f"logits shape/device {(tuple(logits.shape), logits.device)} must match "
                f"weights {(tuple(weights.shape), weights.device)}"
            )
        has_any = admitted_mask.any(dim=-1, keepdim=True)
        masked_logits = torch.where(admitted_mask, logits.double(), float("-inf"))
        safe_logits = torch.where(has_any, masked_logits, torch.zeros_like(masked_logits))
        admitted_probs = torch.where(admitted_mask, torch.softmax(safe_logits, dim=-1), 0.0)
        out = torch.where(has_any, admitted_probs * orig_mass, 0.0)
        return out.to(weights.dtype)
    admitted = torch.where(admitted_mask, weights.double(), 0.0)
    admitted_sum = admitted.sum(dim=-1, keepdim=True)
    has_mass = admitted_sum > 0.0
    safe_denom = torch.where(has_mass, admitted_sum, torch.ones_like(admitted_sum))
    out = torch.where(has_mass, (admitted / safe_denom) * orig_mass, 0.0)
    return out.to(weights.dtype)
