"""The trainer side of Causal Prefix-Credit Routing: the packed batch's document boundaries, which
`prefix_credit_batch_context` hands to the MoE layers, the `PrefixCreditAdmission` module a router runs, and the
runtime checks and wiring `configure_moe_runtime` delegates to.

Scope: the RL trainer with `enable_router_replay`, BF16 torch expert compute behind the per-expert torch dispatch,
and no context parallelism or token-chunked activation checkpointing. Every other configuration fails closed.
"""

from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import Tensor, nn

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.configs.components.trainer.moe import BF16MoEComputeConfig, PrefixCreditConfig, TorchMoEDispatchConfig
from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher, TorchTokenDispatcher
from prime_rl.trainer.models.layers.moe import MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.prefix_credit.clock import CreditTables, PrefixCreditSpec
from prime_rl.trainer.models.layers.prefix_credit.ops import Backend, prefix_credit_admit
from prime_rl.trainer.parallel_dims import ParallelDims


@dataclass(frozen=True)
class PrefixCreditBatchMetadata:
    is_valid: Tensor  # [B, T] bool
    is_bos: Tensor  # [B, T] bool
    seq_phase: Tensor  # [B] or [B, T] int64


_ACTIVE_METADATA: ContextVar[PrefixCreditBatchMetadata | None] = ContextVar("prime_rl_prefix_credit_meta", default=None)


def get_active_prefix_credit_metadata() -> PrefixCreditBatchMetadata:
    meta = _ACTIVE_METADATA.get()
    if meta is None:
        raise RuntimeError(
            "Prefix-Credit Routing reads the packed batch's document boundaries from prefix_credit_batch_context(...), "
            "which must cover the forward (the RL trainer sets it; SFT and pretraining do not support it yet)."
        )
    return meta


@contextmanager
def prefix_credit_batch_context(
    *,
    is_valid: Tensor,
    is_bos: Tensor,
    seq_phase: Tensor | None = None,
) -> Iterator[None]:
    """Supplies packed document boundaries and sequence phases to the MoE layers of the forward inside it.

    The forward alone needs it: compiled layers take the tensors as graph inputs, and admission saves its outputs
    for the backward under activation checkpointing (`prime_rl::prefix_credit_admit` is a mandatory save).
    """
    if is_valid.ndim != 2 or is_bos.shape != is_valid.shape:
        raise ValueError(f"Expected 2D bool tensors [B, T], got is_valid={is_valid.shape}, is_bos={is_bos.shape}")
    phase = (
        seq_phase
        if seq_phase is not None
        else torch.zeros(is_valid.shape[0], dtype=torch.int64, device=is_valid.device)
    )
    # Metadata reaches compiled layers via ContextVar rather than DYNAMIC_TENSOR_ARG_DIMS kwargs, so mark the
    # sequence dimension dynamic here to avoid per-length torch.compile recompiles when pad_to_seq_len=false.
    torch._dynamo.maybe_mark_dynamic(is_valid, 1)
    torch._dynamo.maybe_mark_dynamic(is_bos, 1)
    if phase.ndim == 2:
        torch._dynamo.maybe_mark_dynamic(phase, 1)
    token = _ACTIVE_METADATA.set(PrefixCreditBatchMetadata(is_valid=is_valid, is_bos=is_bos, seq_phase=phase))
    try:
        yield
    finally:
        _ACTIVE_METADATA.reset(token)


def build_packed_metadata(
    *,
    bs: int,
    slen: int,
    device: torch.device,
    seq_lens: Tensor | None = None,
    position_ids: Tensor | None = None,
    padding: int = 0,
    seq_phase: Tensor | None = None,
) -> PrefixCreditBatchMetadata:
    """Vectorized construction of ``(is_valid, is_bos, seq_phase)`` without host ``.tolist()`` syncs.

    Handles PrimeRL's ``pad_micro_batch`` contract: trailing ``padding`` tokens are marked invalid even
    though ``pad_micro_batch`` folds them into ``seq_lens[-1]`` and restarts ``position_ids`` at 0.
    """
    if padding < 0 or padding > slen:
        raise ValueError(f"Invalid padding={padding} for sequence length {slen}")
    if position_ids is not None and position_ids.ndim > 2:
        raise ValueError(
            f"Prefix-Credit Routing does not support multidimensional position_ids of shape {tuple(position_ids.shape)}"
        )

    valid_len = slen - padding
    if seq_lens is not None:
        if bs != 1:
            raise ValueError(f"PrimeRL packed seq_lens contract requires batch size 1, got bs={bs}")
        lengths = seq_lens.to(device=device, dtype=torch.int64).reshape(-1)
        pos_range = torch.arange(slen, device=device, dtype=torch.int64)
        total_len = lengths.sum().clamp(max=valid_len)
        is_valid_1d = pos_range < total_len
        starts = torch.cumsum(lengths, dim=0) - lengths
        in_bounds = (lengths > 0) & (starts < total_len)
        # Route zero-length or out-of-bounds entries to a discarded trash slot at index `slen` (no D2H sync).
        target = torch.where(in_bounds, starts, slen)
        is_bos_1d = torch.zeros(slen + 1, dtype=torch.bool, device=device)
        if lengths.numel() > 0:
            is_bos_1d.scatter_(0, target, True)
        is_bos_1d = is_bos_1d[:slen]
        is_valid = is_valid_1d.unsqueeze(0)
        is_bos = (is_bos_1d & is_valid_1d).unsqueeze(0)
    elif position_ids is not None:
        pos2d = position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids
        if pos2d.shape != (bs, slen):
            raise ValueError(f"position_ids shape {tuple(pos2d.shape)} does not match {(bs, slen)}")
        pos_idx = torch.arange(slen, device=device, dtype=torch.int64).unsqueeze(0)
        is_valid = (pos_idx < valid_len).expand(bs, slen)
        is_bos = (pos2d.to(device=device) == 0) & is_valid
    else:
        raise ValueError("build_packed_metadata requires seq_lens or position_ids")

    phase = seq_phase.to(device=device) if seq_phase is not None else torch.zeros(bs, dtype=torch.int64, device=device)
    return PrefixCreditBatchMetadata(is_valid=is_valid, is_bos=is_bos, seq_phase=phase)


def maybe_prefix_credit_context(
    config: PrefixCreditConfig | None,
    *,
    input_ids: Tensor,
    seq_lens: Tensor,
    position_ids: Tensor,
    padding: int,
) -> AbstractContextManager[None]:
    """`prefix_credit_batch_context` for a packed micro batch when Prefix-Credit Routing is on, else a no-op."""
    if config is None:
        return nullcontext()
    bs, slen = input_ids.shape
    meta = build_packed_metadata(
        bs=bs,
        slen=slen,
        device=input_ids.device,
        seq_lens=seq_lens,
        position_ids=position_ids,
        padding=padding,
    )
    return prefix_credit_batch_context(is_valid=meta.is_valid, is_bos=meta.is_bos, seq_phase=meta.seq_phase)


class PrefixCreditAdmission(nn.Module):
    """Prefix-credit admission of a router's ranked top-k routes: blocked routes get expert -1."""

    def __init__(
        self,
        spec: PrefixCreditSpec,
        *,
        backend: Backend = "auto",
        expert_to_group: Sequence[int] | Tensor | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.backend = backend
        tables = CreditTables.build(spec, device="cpu", expert_to_group=expert_to_group)
        self._expert_to_group_override: tuple[int, ...] | None = (
            tuple(tables.expert_to_group.tolist()) if expert_to_group is not None else None
        )
        self.register_buffer("expert_to_group", tables.expert_to_group, persistent=False)
        self.register_buffer("initial_balance", tables.initial, persistent=False)
        self.register_buffer("rank_thresholds", tables.thresholds, persistent=False)

    def reset_tables(self) -> None:
        """Reconstruct non-persistent lookup tables after ``model.to_empty(device=...)``."""
        device = self.expert_to_group.device
        if device.type == "meta":
            return
        tables = CreditTables.build(self.spec, device=device, expert_to_group=self._expert_to_group_override)
        self.expert_to_group.copy_(tables.expert_to_group)
        self.initial_balance.copy_(tables.initial)
        self.rank_thresholds.copy_(tables.thresholds)

    def tables(self, device: torch.device) -> CreditTables:
        e2g = self.expert_to_group if self.expert_to_group.device == device else self.expert_to_group.to(device)
        init = self.initial_balance if self.initial_balance.device == device else self.initial_balance.to(device)
        thr = self.rank_thresholds if self.rank_thresholds.device == device else self.rank_thresholds.to(device)
        return CreditTables(self.spec, e2g, init, thr)

    def forward(
        self,
        top_scores: Tensor,
        selected_experts_indices: Tensor,
        top_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Admits the ``(bs*slen, top_k)`` routes of the active batch, marking blocked slots with ``-1``.

        Preserves each token's proposed routed weight mass (``route_scale`` with ``route_norm=True``, the
        unnormalized sum otherwise) with no data-dependent Python branches. Given the softmax ``top_logits``,
        normalizes the admitted routes in logit space, which keeps gradients exact under extreme logit gaps.
        """
        meta = get_active_prefix_credit_metadata()
        bs, slen = meta.is_valid.shape
        if meta.is_bos.shape != (bs, slen) or selected_experts_indices.shape[0] != bs * slen:
            raise RuntimeError(
                f"Active prefix-credit metadata shape {(bs, slen)} does not match the "
                f"{selected_experts_indices.shape[0]} routed tokens."
            )
        device = selected_experts_indices.device
        K = self.spec.top_k
        ids_3d = selected_experts_indices.view(bs, slen, K)
        weights_3d = top_scores.view(bs, slen, K)
        logits_3d = top_logits.view(bs, slen, K) if top_logits is not None else None
        is_valid = meta.is_valid.to(device=device)
        is_bos = meta.is_bos.to(device=device)
        seq_phase = meta.seq_phase.to(device=device)

        tables = self.tables(device)
        bal_in = tables.initial.unsqueeze(0).expand(bs, -1).contiguous()
        t_doc_in = torch.zeros(bs, dtype=torch.int64, device=device)

        result = prefix_credit_admit(
            ids_3d,
            weights_3d,
            tables,
            is_valid,
            is_bos,
            bal_in,
            t_doc_in,
            seq_phase,
            renormalize=True,
            target_mass=None,
            logits=logits_3d,
            backend=self.backend,
        )
        admitted_mask = result.admitted_mask.reshape(bs * slen, K)
        admitted_scores = result.weights.reshape(bs * slen, K)
        masked_experts = torch.where(
            admitted_mask,
            selected_experts_indices,
            selected_experts_indices.new_full((), -1),
        )
        return admitted_scores, masked_experts


def validate_prefix_credit_runtime(config: TrainerModelConfig, parallel_dims: ParallelDims) -> int:
    """Fails closed on every runtime outside the supported scope; returns the number of credit groups."""
    cfg = config.moe.prefix_credit
    assert cfg is not None
    dispatch = config.moe.dispatch
    if parallel_dims.cp_enabled:
        raise ValueError(
            "model.moe.prefix_credit does not support context parallelism (model.cp > 1): "
            "cross-shard credit state propagation is not yet implemented."
        )
    if config.ac is not None and config.ac.token_chunk_size is not None:
        raise ValueError(
            "model.moe.prefix_credit is not compatible with model.ac.token_chunk_size "
            "(token-chunked checkpointing splits sequences mid-document)."
        )
    if config.ac is not None and config.compile is None:
        raise ValueError(
            "model.moe.prefix_credit with activation checkpointing requires model.compile to be enabled "
            "(eager CUDA checkpoint recomputation runs on an autograd worker thread without the caller's "
            "ContextVar)."
        )
    if config.debug.force_balanced_routing:
        raise ValueError("model.moe.prefix_credit is not compatible with debug.force_balanced_routing.")
    if not isinstance(dispatch, TorchMoEDispatchConfig) or dispatch.token_copies != "per_expert":
        raise ValueError(
            'model.moe.prefix_credit requires model.moe.dispatch.type = "torch" with token_copies = "per_expert".'
        )
    if dispatch.transport != "bf16":
        raise ValueError('model.moe.prefix_credit currently requires model.moe.dispatch.transport = "bf16".')
    if not (isinstance(config.moe.compute, BF16MoEComputeConfig) and config.moe.compute.backend == "torch"):
        raise ValueError(
            "model.moe.prefix_credit currently supports only BF16 torch expert compute "
            '(model.moe.compute.type = "bf16", backend = "torch").'
        )
    if parallel_dims.ep_enabled:
        if cfg.num_groups is not None and cfg.num_groups != parallel_dims.ep:
            raise ValueError(
                f"model.moe.prefix_credit.num_groups ({cfg.num_groups}) must match "
                f"model.ep ({parallel_dims.ep}) when expert parallelism is enabled."
            )
        return parallel_dims.ep
    if cfg.num_groups is None:
        raise ValueError(
            "model.moe.prefix_credit requires model.ep > 1 or an explicit model.moe.prefix_credit.num_groups."
        )
    return cfg.num_groups


def attach_prefix_credit(moe: MoE, config: PrefixCreditConfig, num_groups: int) -> None:
    """Puts admission on the MoE's router and lets its dispatcher skip the routes admission drops."""
    router = moe.router
    if type(router) is not TokenChoiceTopKRouter:
        raise ValueError(f"model.moe.prefix_credit requires TokenChoiceTopKRouter, got {type(router).__name__}.")
    if not router.topk_sorted:
        raise ValueError("model.moe.prefix_credit requires ranked candidates (router.topk_sorted=True).")
    if router.force_balanced:
        raise ValueError("model.moe.prefix_credit is not compatible with router.force_balanced=True.")
    if type(moe.token_dispatcher) not in (LocalTokenDispatcher, TorchTokenDispatcher):
        raise ValueError(
            f"model.moe.prefix_credit requires the per-expert torch dispatch, got {type(moe.token_dispatcher).__name__}."
        )
    num_experts = moe.experts.num_experts
    if num_experts % num_groups != 0:
        raise ValueError(f"MoE expert count {num_experts} must be divisible by prefix_credit.num_groups={num_groups}.")
    spec = PrefixCreditSpec(
        num_experts=num_experts,
        num_groups=num_groups,
        top_k=router.top_k,
        c_shard=config.c_shard,
        b_max=config.b_max,
        b_0=config.b_0,
        rank_thresholds=tuple(config.rank_thresholds) if config.rank_thresholds is not None else None,
        per_token_shard_cap=config.per_token_shard_cap,
    )
    moe.token_dispatcher.allow_dropped = True
    router.prefix_credit = PrefixCreditAdmission(spec, backend=config.backend)
