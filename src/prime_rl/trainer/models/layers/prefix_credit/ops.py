"""Prefix-credit admission: the `prime_rl::prefix_credit_admit` custom op over the SM90 CuTeDSL kernels or a
pure-PyTorch sequential reference scan, with its fake implementation, and the functional `prefix_credit_admit` that
rescales the admitted weights."""

from typing import Literal

import torch
from torch import Tensor

from prime_rl.trainer.models.layers.prefix_credit.clock import (
    CreditResult,
    CreditTables,
    RefillClock,
    _validate_inputs,
    rescale_admitted_weights,
)
from prime_rl.trainer.models.layers.prefix_credit.kernels import check_cutedsl_device, run_cutedsl_mask

Backend = Literal["auto", "cutedsl", "reference"]


def _admit_mask_reference(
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
    num_experts: int,
    num_groups: int,
    b_max: int,
    per_token_shard_cap: int,
    base_refill: int,
    clock_p: int,
    clock_q: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch sequential reference for admission masks and integer credit state."""
    B, T, K = ids.shape
    clock = RefillClock(num_groups=num_groups, base_refill=base_refill, P=clock_p, Q=clock_q)
    bal = bal_in.to(torch.int64).clone()
    pos = t_doc_in.to(torch.int64).clone()
    counts = torch.zeros((B, num_groups), dtype=torch.int64, device=ids.device)
    mask = torch.zeros((B, T, K), dtype=torch.bool, device=ids.device)

    present = (ids >= 0) & (ids < num_experts)
    groups = expert_to_group[ids.clamp(0, num_experts - 1)].to(torch.int64)
    init64 = initial.to(torch.int64).unsqueeze(0)
    thr64 = thresholds.to(torch.int64)

    for t in range(T):
        valid = is_valid[:, t]
        reset = valid & is_bos[:, t]
        pos = torch.where(reset, torch.ones_like(pos), pos + valid.to(torch.int64))
        phase_t = seq_phase if seq_phase.ndim == 1 else seq_phase[:, t]
        refill = clock.refill(pos, seq_phase=phase_t)
        base_bal = torch.where(reset.unsqueeze(-1), init64, bal)
        bal = torch.where(valid.unsqueeze(-1), (base_bal + refill).clamp_max(b_max), bal)
        admitted_on_g = torch.zeros_like(bal)
        for r in range(K):
            group = groups[:, t, r : r + 1]
            cand = (valid & present[:, t, r]).unsqueeze(-1)
            under_cap = admitted_on_g.gather(1, group) < per_token_shard_cap
            admit = cand & (bal.gather(1, group) >= thr64[r]) & under_cap
            admitted_on_g.scatter_add_(1, group, admit.to(torch.int64))
            bal.scatter_add_(1, group, -admit.to(torch.int64))
            counts.scatter_add_(1, group, admit.to(torch.int64))
            mask[:, t, r] = admit[:, 0]

    return mask, bal.to(torch.int32), pos, counts


@torch.library.custom_op("prime_rl::prefix_credit_admit", mutates_args=())
def _prefix_credit_admit_op(
    ids: Tensor,
    expert_to_group: Tensor,
    initial: Tensor,
    thresholds: Tensor,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    num_experts: int,
    num_groups: int,
    b_max: int,
    per_token_shard_cap: int,
    base_refill: int,
    clock_p: int,
    clock_q: int,
    backend: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Opaque admission custom op returning ``(admitted_mask, bal_out, t_doc_out, group_counts)``."""
    if backend == "cutedsl" or (backend == "auto" and ids.is_cuda):
        check_cutedsl_device(ids.device, backend)
        if ids.numel() > 0:
            return run_cutedsl_mask(
                ids,
                expert_to_group,
                initial,
                thresholds,
                is_valid,
                is_bos,
                bal_in,
                t_doc_in,
                seq_phase,
                b_max=b_max,
                per_token_shard_cap=per_token_shard_cap,
                base_refill=base_refill,
                clock_p=clock_p,
                clock_q=clock_q,
            )
    return _admit_mask_reference(
        ids,
        expert_to_group,
        initial,
        thresholds,
        is_valid,
        is_bos,
        bal_in,
        t_doc_in,
        seq_phase,
        num_experts=num_experts,
        num_groups=num_groups,
        b_max=b_max,
        per_token_shard_cap=per_token_shard_cap,
        base_refill=base_refill,
        clock_p=clock_p,
        clock_q=clock_q,
    )


@_prefix_credit_admit_op.register_fake
def _prefix_credit_admit_fake(
    ids: Tensor,
    expert_to_group: Tensor,
    initial: Tensor,
    thresholds: Tensor,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    num_experts: int,
    num_groups: int,
    b_max: int,
    per_token_shard_cap: int,
    base_refill: int,
    clock_p: int,
    clock_q: int,
    backend: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty(ids.shape, dtype=torch.bool, device=ids.device),
        torch.empty(bal_in.shape, dtype=bal_in.dtype, device=bal_in.device),
        torch.empty(t_doc_in.shape, dtype=t_doc_in.dtype, device=t_doc_in.device),
        torch.empty(bal_in.shape, dtype=torch.int64, device=bal_in.device),
    )


def prefix_credit_admit(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    renormalize: bool = True,
    target_mass: float | None = None,
    logits: Tensor | None = None,
    backend: Backend = "auto",
) -> CreditResult:
    """Functional causal prefix-credit admission with differentiable rescaled weights."""
    if backend not in ("auto", "cutedsl", "reference"):
        raise ValueError(f"Unknown prefix-credit backend: {backend}")
    _validate_inputs(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    spec = tables.spec
    cap = spec.per_token_shard_cap or spec.top_k
    mask, bal_out, pos_out, counts = _prefix_credit_admit_op(
        ids,
        tables.expert_to_group,
        tables.initial,
        tables.thresholds,
        is_valid,
        is_bos,
        bal_in,
        t_doc_in,
        seq_phase,
        spec.num_experts,
        spec.num_groups,
        spec.b_max,
        cap,
        spec.clock.base_refill,
        spec.clock.P,
        spec.clock.Q,
        backend,
    )
    out_weights = rescale_admitted_weights(
        weights, mask, preserve_mass=renormalize, target_mass=target_mass, logits=logits
    )
    return CreditResult(mask, out_weights, bal_out, pos_out, counts)


def prefix_credit_decode_step(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    renormalize: bool = True,
    target_mass: float | None = None,
    logits: Tensor | None = None,
    backend: Backend = "auto",
) -> CreditResult:
    if ids.ndim != 3 or ids.shape[1] != 1:
        raise ValueError("prefix_credit_decode_step requires ids of shape [B, 1, K]")
    return prefix_credit_admit(
        ids,
        weights,
        tables,
        is_valid,
        is_bos,
        bal_in,
        t_doc_in,
        seq_phase,
        renormalize=renormalize,
        target_mass=target_mass,
        logits=logits,
        backend=backend,
    )
