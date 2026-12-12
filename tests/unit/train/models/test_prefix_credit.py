"""Oracle, property, autograd, activation-checkpointing, and runtime tests for Causal Prefix-Credit Routing."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
import torch

from prime_rl.configs.components.trainer import TrainerSection
from prime_rl.configs.components.trainer.model import ActivationCheckpointConfig, TrainerModelConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerSection
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.models.layers.prefix_credit import (
    MAX_CLOCK_DENOM,
    CreditResult,
    CreditTables,
    PrefixCreditAdmission,
    PrefixCreditSpec,
    RefillClock,
    build_packed_metadata,
    prefix_credit_admit,
    prefix_credit_batch_context,
    prefix_credit_decode_step,
)
from prime_rl.trainer.models.layers.prefix_credit.kernels import _CUTEDSL_CACHE
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.parallel_dims import ParallelDims

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="the CuTeDSL kernels need an SM90+ GPU",
)


def _scalar_oracle(ids, weights, tables, is_valid, is_bos, bal_in, pos_in, seq_phase):
    """Independent floor-difference oracle on unbounded Python ints (Eq. 1 + Algorithm 1)."""
    spec = tables.spec
    p = spec.clock.base_refill * spec.clock.Q + spec.clock.P
    q = spec.clock.Q
    cap = spec.per_token_shard_cap or spec.top_k
    mask = torch.zeros_like(ids, dtype=torch.bool)
    counts = torch.zeros_like(bal_in, dtype=torch.int64)
    bal, pos = bal_in.clone(), pos_in.clone()
    for b, row in enumerate(ids.tolist()):
        n = int(pos[b])
        balance = bal[b].tolist()
        for t, ranks in enumerate(row):
            if not is_valid[b, t]:
                continue
            if is_bos[b, t]:
                n = 0
                balance = tables.initial.tolist()
            n += 1
            s = int(seq_phase[b] if seq_phase.ndim == 1 else seq_phase[b, t])
            for g in range(spec.num_groups):
                offset = g * q // spec.num_groups + s
                refill = ((n + 1) * p + offset) // q - (n * p + offset) // q
                balance[g] = min(spec.b_max, balance[g] + refill)
            admitted_on_g = [0] * spec.num_groups
            for r, eid in enumerate(ranks):
                if not 0 <= eid < spec.num_experts:
                    continue
                g = int(tables.expert_to_group[eid])
                if admitted_on_g[g] < cap and balance[g] >= int(tables.thresholds[r]):
                    mask[b, t, r] = True
                    balance[g] -= 1
                    admitted_on_g[g] += 1
                    counts[b, g] += 1
        bal[b] = torch.tensor(balance, dtype=torch.int32)
        pos[b] = n
    w = torch.where(mask, weights.double(), 0.0)
    orig_mass = weights.double().sum(-1, keepdim=True)
    w_sum = w.sum(-1, keepdim=True)
    has_mass = w_sum > 0.0
    safe_denom = torch.where(has_mass, w_sum, torch.ones_like(w_sum))
    rescaled = torch.where(has_mass, (w / safe_denom) * orig_mass, 0.0).to(weights.dtype)
    return mask, rescaled, bal, pos, counts


def _random_packed_case(T: int, seed: int, device: str = "cpu", c_shard: float = 1.75):
    """Packed rows with BOS resets, invalid tokens, unsorted expert groups and extreme starting positions."""
    spec = PrefixCreditSpec(24, 6, 4, c_shard, b_max=32, b_0=16.5, rank_thresholds=(1, 2, 8, 16), per_token_shard_cap=2)
    tables = CreditTables.build(spec, device, [(i * 5 + 1) % 6 for i in range(24)])
    gen = torch.Generator().manual_seed(seed)
    B = 5
    ids = torch.randint(0, 24, (B, T, 4), generator=gen)
    weights = torch.rand(ids.shape, generator=gen).clamp_min(0.05)
    is_valid = torch.rand((B, T), generator=gen) > 0.2
    is_valid[-1] = False
    is_bos = torch.zeros_like(is_valid)
    is_bos[0, ::6], is_bos[1, 3::7], is_bos[2, 0], is_bos[3, T // 2] = True, True, True, True
    phase = torch.where(is_bos & is_valid, torch.arange(T), -1).cummax(1).values - 11
    pos = torch.arange(B) + 2**51
    bal = torch.randint(0, spec.b_max + 1, (B, spec.num_groups), generator=gen, dtype=torch.int32)
    ids, weights, is_valid, is_bos, bal, pos, phase = (
        x.to(device) for x in (ids, weights, is_valid, is_bos, bal, pos, phase)
    )
    return ids, weights, tables, is_valid, is_bos, bal, pos, phase


def _rows(args, rows):
    return tuple(a if isinstance(a, CreditTables) else a[rows] for a in args)


def _decode_token_by_token(args, backend="reference"):
    """Runs the prefill inputs one token at a time, carrying the credit state, and stacks the per-token results."""
    ids, weights, tables, is_valid, is_bos, bal, pos, phase = args
    steps = []
    for t in range(ids.shape[1]):
        token = slice(t, t + 1)
        step = prefix_credit_decode_step(
            ids[:, token],
            weights[:, token],
            tables,
            is_valid[:, token],
            is_bos[:, token],
            bal,
            pos,
            phase[:, token],
            backend=backend,
        )
        bal, pos = step.bal_out, step.t_doc_out
        steps.append(step)
    counts = torch.stack([s.group_counts for s in steps]).sum(0)
    mask, out_weights = (torch.cat([getattr(s, f) for s in steps], dim=1) for f in ("admitted_mask", "weights"))
    return CreditResult(mask, out_weights, bal, pos, counts)


def _assert_same_admission(got, expected):
    for field, a, b in zip(CreditResult._fields, got, expected, strict=True):
        assert torch.equal(a, b), field


@pytest.mark.parametrize("c_shard", [0.4998, 0.3333, 1.2, 1.5, 1.75])
def test_refill_clock_rounds_down_to_the_closest_bounded_rate(c_shard):
    clock = RefillClock.from_shard_rate(num_groups=2, top_k=2, c_shard=c_shard)
    exact = Fraction(str(c_shard))
    rate = clock.base_refill + Fraction(clock.P, clock.Q)
    assert clock.Q <= MAX_CLOCK_DENOM
    assert 0 <= exact - rate < Fraction(1, MAX_CLOCK_DENOM)
    if exact.denominator <= MAX_CLOCK_DENOM:
        assert rate == exact


def test_refill_clock_rejects_zero_rates_and_int32_overflow():
    with pytest.raises(ValueError, match="rounded to zero"):
        RefillClock.from_shard_rate(num_groups=16, top_k=1, c_shard=1e-6)
    with pytest.raises(ValueError, match="int32"):
        PrefixCreditSpec(4, 2, 2, c_shard=1.5, b_max=2**31 - 1, b_0=0.0)


# Leaf values, whether they are softmax logits, carried balances, and the expected admissions. The c_shard=0.25
# clock refills only the last group on the first token, so group 0 (balance 0) blocks rank 0.
_MASS_CASES = [
    pytest.param([0.0, -24.0], True, [0, 1], [False, True], id="tiny-softmax"),
    pytest.param([1.0, 1e-11], False, [0, 1], [False, True], id="tiny-raw"),
    pytest.param([1.0, 1e-11, 3e-11], False, [0, 1, 1], [False, True, True], id="multi-tiny-raw"),
    pytest.param([1.0, 0.0], False, [0, 1], [False, True], id="zero-mass"),
]


@pytest.mark.parametrize(("values", "softmax", "balance", "expected_mask"), _MASS_CASES)
def test_rescaling_preserves_mass_with_exact_finite_gradients(values, softmax, balance, expected_mask):
    K = len(values)
    spec = PrefixCreditSpec(K, K, K, c_shard=0.25, b_max=2, b_0=0.0, rank_thresholds=(1,) * K, per_token_shard_cap=1)
    tables = CreditTables.build(spec, "cpu")
    ids = torch.arange(K).view(1, 1, K)
    leaf = torch.tensor([[values]], requires_grad=True)
    leaf64 = leaf.detach().double().requires_grad_()
    weights = leaf.softmax(-1) if softmax else leaf
    out = prefix_credit_admit(
        ids,
        weights,
        tables,
        torch.ones((1, 1), dtype=torch.bool),
        torch.zeros((1, 1), dtype=torch.bool),
        torch.tensor([balance], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        backend="reference",
    )
    assert out.admitted_mask.tolist() == [[expected_mask]]

    # Float64 closed form: admitted weights rescaled to the proposed mass, or zero when the admitted mass is zero.
    weights64 = leaf64.softmax(-1) if softmax else leaf64
    admitted = torch.where(out.admitted_mask, weights64, 0.0)
    admitted_mass = admitted.sum(-1, keepdim=True)
    expected = torch.where(
        admitted_mass > 0, admitted / admitted_mass.clamp_min(1e-300) * weights64.sum(-1, keepdim=True), 0.0
    )
    torch.testing.assert_close(out.weights, expected.float(), rtol=1e-6, atol=0)
    torch.testing.assert_close(out.weights.sum(), weights.sum() * (expected.sum() > 0), rtol=1e-6, atol=0)

    coeff = torch.arange(1.0, K + 1)
    (out.weights * coeff).sum().backward()
    (expected * coeff.double()).sum().backward()
    assert torch.isfinite(leaf.grad).all()
    torch.testing.assert_close(leaf.grad, leaf64.grad.float(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("score_func", ["softmax", "topk_softmax"])
@pytest.mark.parametrize("route_norm", [False, True])
def test_extreme_softmax_logit_gap_has_exact_finite_router_gradients(score_func, route_norm, monkeypatch):
    """Regression: FP32 logits [-90, 0, -91, -92] (G=4, K=3, c_shard=1, b_0=0) keep finite exact gradients."""
    _install_cpu_permute_stub(monkeypatch)
    moe = MoE.from_args(
        MoEArgs(num_experts=4, top_k=3, score_func=score_func, route_norm=route_norm, score_before_experts=False),
        dim=4,
        hidden_dim=4,
        shared_expert=None,
    )
    moe.init_weights(init_std=0.2, buffer_device=torch.device("cpu"))
    moe.experts.forward = lambda inp, counts: _scaled_square_experts(inp, counts)
    # Set gate so x=[1,0,0,0] produces exact logits [-90, 0, -91, -92].
    with torch.no_grad():
        moe.router.gate.weight.zero_()
        moe.router.gate.weight[:, 0] = torch.tensor([-90.0, 0.0, -91.0, -92.0])

    spec = PrefixCreditSpec(4, 4, 3, c_shard=1.0, b_max=4, b_0=0.0, rank_thresholds=(1, 1, 1), per_token_shard_cap=1)
    moe.router.prefix_credit = PrefixCreditAdmission(spec, backend="reference")
    moe.token_dispatcher = LocalTokenDispatcher(num_experts=4, top_k=3, token_group_alignment=1, allow_dropped=True)

    x = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, requires_grad=True)
    meta = build_packed_metadata(bs=1, slen=1, device=torch.device("cpu"), seq_lens=torch.tensor([1]))
    with prefix_credit_batch_context(is_valid=meta.is_valid, is_bos=meta.is_bos, seq_phase=meta.seq_phase):
        y = moe(x)
    # Expert 1 (rank 0, group 1) is blocked at BOS (refill=0); experts 0 and 2 (logits -90, -91) are admitted
    # with exact softmax([-90, -91]) weights [0.7310586, 0.2689414] -> non-zero output and exact finite grads.
    expected_w0 = float(torch.softmax(torch.tensor([-90.0, -91.0], dtype=torch.float64), dim=0)[0])
    expected_w2 = 1.0 - expected_w0
    # _scaled_square_experts scales expert e by (e + 1): e=0 -> 1, e=2 -> 3.
    expected_y0 = expected_w0 * 1.0 + expected_w2 * 3.0
    torch.testing.assert_close(y[0, 0, 0], torch.tensor(expected_y0), rtol=1e-5, atol=1e-5)
    # Admitted-traffic telemetry omits the blocked rank-0 route (expert 1) and counts only admitted experts (0 and 2).
    assert moe.tokens_per_expert.tolist() == [1.0, 0.0, 1.0, 0.0]

    y.sum().backward()
    gate_grad = moe.router.gate.weight.grad
    assert gate_grad is not None and torch.isfinite(gate_grad).all()
    # sum(y) = (w0 + 3 * w2) * sum(x^2) and only x_0 feeds the logits, through gate column 0 = [-90, 0, -91, -92].
    expected_x_grad0 = 2.0 * (expected_w0 + 3.0 * expected_w2) - 2.0 * expected_w0 * expected_w2
    torch.testing.assert_close(x.grad, torch.tensor([[[expected_x_grad0, 0.0, 0.0, 0.0]]]), rtol=1e-5, atol=1e-5)
    # d(expected_y0)/d(logit_0) = (1 - 3) * p0 * p2 = -2 * p0 * p2; d/d(logit_2) = +2 * p0 * p2.
    expected_g0 = -2.0 * expected_w0 * expected_w2
    torch.testing.assert_close(gate_grad[0, 0], torch.tensor(expected_g0), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gate_grad[2, 0], torch.tensor(-expected_g0), rtol=1e-5, atol=1e-5)
    assert gate_grad[1, 0].abs().item() < 1e-5
    assert gate_grad[3, 0].abs().item() < 1e-5


@pytest.mark.parametrize("rate", [0.75, 1.0, 1.5, 2.0])
def test_exhaustive_three_token_oracle_parity(rate):
    ids = torch.tensor(list(product(range(2), repeat=6))).reshape(-1, 3, 2).repeat(8, 1, 1)
    B, T, _ = ids.shape
    r = torch.arange(B)
    is_valid = torch.ones((B, T), dtype=torch.bool)
    is_valid[:, 1] = (r // 64 % 2).bool()
    is_bos = torch.zeros_like(is_valid)
    is_bos[:, 0], is_bos[:, 2] = (r // 128 % 2).bool(), (r // 256 % 2).bool()
    spec = PrefixCreditSpec(2, 2, 2, rate, b_max=7, b_0=3.5, rank_thresholds=(1, 3), per_token_shard_cap=2)
    tables = CreditTables.build(spec, "cpu", [1, 0])
    bal = torch.stack((r % 8, (r + 3) % 8), dim=1).int()
    weights = torch.tensor([0.75, 0.25]).expand_as(ids)
    args = (ids, weights, tables, is_valid, is_bos, bal, r + 2**54, r - 150)

    got = prefix_credit_admit(*args, backend="reference")
    expected = _scalar_oracle(*args)
    assert torch.equal(got.admitted_mask, expected[0])
    torch.testing.assert_close(got.weights, expected[1], rtol=0, atol=1e-6)
    assert torch.equal(got.bal_out, expected[2])
    assert torch.equal(got.t_doc_out, expected[3])
    assert torch.equal(got.group_counts, expected[4])


@pytest.mark.parametrize("seed", range(4))
def test_prefill_obeys_the_oracle_decode_causality_and_batch_laws(seed):
    gen = torch.Generator().manual_seed(seed)
    T = int(torch.randint(1, 40, (1,), generator=gen))
    args = _random_packed_case(T, seed, c_shard=(0.4998, 1.0, 1.75, 3.0)[seed])
    full = prefix_credit_admit(*args, backend="reference")

    # 1. Prefill matches the independent scalar oracle.
    _assert_same_admission(full, CreditResult(*_scalar_oracle(*args)))
    # 2. Prefill matches token-by-token decode with carried state.
    _assert_same_admission(_decode_token_by_token(args), full)
    # 3. Prefix causality: rewriting every input from t0 on leaves admissions and weights before t0 unchanged.
    t0 = int(torch.randint(0, T, (1,), generator=gen))
    ids, weights, tables, is_valid, is_bos, bal, pos, phase = (a.clone() if torch.is_tensor(a) else a for a in args)
    ids[:, t0:] = (ids[:, t0:] + 7) % 24
    weights[:, t0:] = weights[:, t0:].flip(-1)
    is_valid[:, t0:], is_bos[:, t0:], phase[:, t0:] = ~is_valid[:, t0:], ~is_bos[:, t0:], phase[:, t0:] + 5
    altered = prefix_credit_admit(ids, weights, tables, is_valid, is_bos, bal, pos, phase, backend="reference")
    assert torch.equal(altered.admitted_mask[:, :t0], full.admitted_mask[:, :t0])
    assert torch.equal(altered.weights[:, :t0], full.weights[:, :t0])
    # 4. Batch invariance: every row alone, and the batch permuted, admit bit-identically.
    batch = len(args[0])
    for b in range(batch):
        _assert_same_admission(prefix_credit_admit(*_rows(args, [b]), backend="reference"), _rows(full, [b]))
    perm = torch.randperm(batch, generator=gen)
    _assert_same_admission(prefix_credit_admit(*_rows(args, perm), backend="reference"), _rows(full, perm))


# (spec, sequences, tokens, experts per group, switch_every). Each token proposes all K routes on one group,
# switching every switch_every tokens (0 = stay on group 0 continuously so long-horizon upward clock rounding
# cannot hide behind saturation).
_PROPOSITION_ONE_CASES = [
    pytest.param(PrefixCreditSpec(32, 8, 4, 1.5, b_max=13, b_0=13.0), 7, 53, 4, 11, id="uncapped"),
    pytest.param(PrefixCreditSpec(32, 8, 4, 1.5, b_max=13, b_0=13.0, per_token_shard_cap=2), 7, 53, 4, 11, id="cap-2"),
    pytest.param(PrefixCreditSpec(32, 8, 4, 0.75, b_max=5, b_0=2.5, per_token_shard_cap=1), 7, 53, 4, 11, id="cap-1"),
    pytest.param(
        PrefixCreditSpec(2, 2, 2, 0.4998, b_max=1, b_0=0.0, rank_thresholds=(1, 1), per_token_shard_cap=2),
        1,
        16384,
        1,
        0,
        id="c0.4998-T16384",
    ),
]


@pytest.mark.parametrize(("spec", "S", "T", "experts_per_group", "switch_every"), _PROPOSITION_ONE_CASES)
def test_proposition_one_window_and_decode_cap_bounds(spec, S, T, experts_per_group, switch_every):
    tables = CreditTables.build(spec, "cpu")
    K = spec.top_k
    group = torch.arange(T) // switch_every % 2 if switch_every > 0 else torch.zeros(T, dtype=torch.int64)
    ids = (group[:, None] * experts_per_group + torch.arange(K) % experts_per_group).expand(S, T, K).contiguous()
    is_valid = torch.ones((S, T), dtype=torch.bool)
    is_bos = torch.zeros_like(is_valid)
    is_bos[:, 0] = True
    out = prefix_credit_admit(
        ids,
        torch.ones(ids.shape),
        tables,
        is_valid,
        is_bos,
        tables.initial.expand(S, -1),
        torch.zeros(S, dtype=torch.int64),
        torch.arange(S),
        backend="reference",
    )
    loads = torch.zeros(S, T, spec.num_groups, dtype=torch.int64)
    loads.scatter_add_(2, ids // experts_per_group, out.admitted_mask.long())
    # Decode: a token admits at most per_token_shard_cap routes on any group.
    assert loads.max() <= (spec.per_token_shard_cap or K)

    # Proposition 1 in exact integers: with rate = num / den, every window W admits at most b_max + 1 + W * rate
    # calls per group, and the first t tokens at most ceil(b_0) + 1 + t * rate.
    rate = Fraction(str(spec.c_shard)) * K / spec.num_groups
    prefix = torch.nn.functional.pad(loads.cumsum(1), (0, 0, 1, 0))
    slack = rate.denominator * prefix - rate.numerator * torch.arange(T + 1)[:, None]
    assert (slack - slack.cummin(1).values).max() <= rate.denominator * (spec.b_max + 1)
    assert slack.max() <= rate.denominator * (int(tables.initial.max()) + 1)


def _scaled_square_experts(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(x)
    scales = torch.repeat_interleave(torch.arange(1, len(counts) + 1, dtype=x.dtype), counts)
    output[: len(scales)] = x[: len(scales)].square() * scales.unsqueeze(1)
    return output


def _install_cpu_permute_stub(monkeypatch):
    from prime_rl.trainer.distributed import token_dispatcher as td

    def _cpu_permute(x, counts, *, experts_per_rank, num_ranks, alignment):
        n = x.shape[0]
        idx = torch.arange(n, device=x.device, dtype=torch.int32)
        state = td.PermutationState(input_shape=(n + 1, x.shape[-1]), permuted_indices=idx)
        return x, counts.view(num_ranks, experts_per_rank).sum(dim=0).to(torch.int32), state

    monkeypatch.setattr(td, "permute_for_grouped_gemm", _cpu_permute)
    monkeypatch.setattr(td, "unpermute_from_grouped_gemm", lambda x, state: x)


def test_meta_init_to_empty_and_reset_tables_reconstructs_buffers():
    spec = PrefixCreditSpec(8, 2, 2, c_shard=1.0, b_max=4, b_0=2.0, rank_thresholds=(1, 2))
    mapping = [1, 1, 1, 1, 0, 0, 0, 0]
    expected = CreditTables.build(spec, "cpu", mapping)
    with torch.device("meta"):
        adm = PrefixCreditAdmission(spec, backend="reference", expert_to_group=mapping)
    adm.to_empty(device="cpu")
    adm.reset_tables()
    assert torch.equal(adm.expert_to_group, expected.expert_to_group)
    assert torch.equal(adm.initial_balance, expected.initial)
    assert torch.equal(adm.rank_thresholds, expected.thresholds)


def test_packed_metadata_padding_zero_length_and_multibatch():
    # pad_micro_batch folds 3 pad tokens into seq_lens[-1] and restarts position_ids at 0; zero-length
    # documents in seq_lens must not mark an adjacent token or write past slen.
    meta = build_packed_metadata(
        bs=1,
        slen=8,
        device=torch.device("cpu"),
        seq_lens=torch.tensor([3, 0, 5]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]]),
        padding=3,
    )
    assert meta.is_valid.tolist() == [[True, True, True, True, True, False, False, False]]
    assert meta.is_bos.tolist() == [[True, False, False, True, False, False, False, False]]

    # Multi-row position_ids (without seq_lens) expands is_valid to [bs, slen].
    multi = build_packed_metadata(
        bs=2, slen=4, device=torch.device("cpu"), position_ids=torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]]), padding=1
    )
    assert multi.is_valid.tolist() == [[True, True, True, False], [True, True, True, False]]
    assert multi.is_bos.tolist() == [[True, False, True, False], [True, False, False, False]]

    with pytest.raises(ValueError, match="multidimensional"):
        build_packed_metadata(
            bs=1, slen=4, device=torch.device("cpu"), position_ids=torch.zeros(3, 1, 4, dtype=torch.int64)
        )


class _AdmissionBlock(torch.nn.Module):
    def __init__(self, admission):
        super().__init__()
        self.gate = torch.nn.Linear(6, 8, bias=False)
        self.admission = admission

    def forward(self, x, routed_experts):
        bs, slen, _ = x.shape
        logits = self.gate(x.reshape(bs * slen, -1))
        probs = logits.softmax(dim=-1)
        ids = routed_experts.reshape(bs * slen, -1)
        top_scores = probs.gather(1, ids)
        admitted_scores, _ = self.admission(top_scores, ids)
        return x + admitted_scores.view(bs, slen, -1).sum(dim=-1, keepdim=True)


def _compiled_checkpointed_blocks(backend="reference", device="cpu"):
    spec = PrefixCreditSpec(8, 2, 2, c_shard=0.5, b_max=2, b_0=1.0, rank_thresholds=(1, 2), per_token_shard_cap=2)
    torch.manual_seed(7)
    plain = _AdmissionBlock(PrefixCreditAdmission(spec, backend="reference")).to(device)
    admission = PrefixCreditAdmission(spec, backend=backend)
    wrapped = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode="full", freq=1))(
        _AdmissionBlock(admission).to(device)
    )
    wrapped._checkpoint_wrapped_module.load_state_dict(plain.state_dict())
    return plain, wrapped, torch.compile(wrapped, backend="aot_eager", fullgraph=True)


@pytest.mark.parametrize(
    ("backend", "device"),
    [
        ("reference", "cpu"),
        pytest.param("cutedsl", "cuda", marks=[pytest.mark.gpu, requires_sm90]),
    ],
)
def test_compiled_activation_checkpointing_needs_the_context_for_the_forward_only(backend, device):
    """The compiled graph takes the metadata as inputs, so the recompute in a backward outside the context is exact."""
    plain, wrapped, compiled = _compiled_checkpointed_blocks(backend, device)
    replay = torch.tensor([[[0, 1]] * 6], dtype=torch.int64, device=device)
    outputs = []
    # Two packings of the same tokens: the BOS reset at t=3 re-admits routes the single document blocks.
    for seq_lens in ([3, 3], [6]):
        pc_meta = build_packed_metadata(bs=1, slen=6, device=torch.device(device), seq_lens=torch.tensor(seq_lens))
        x0 = torch.randn(1, 6, 6, generator=torch.Generator().manual_seed(5)).to(device).requires_grad_()
        x1 = x0.detach().clone().requires_grad_()
        with prefix_credit_batch_context(is_valid=pc_meta.is_valid, is_bos=pc_meta.is_bos, seq_phase=pc_meta.seq_phase):
            y0 = plain(x0, replay)
            y1 = compiled(x1, replay)
        y0.sum().backward()
        y1.sum().backward()

        torch.testing.assert_close(y1, y0, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(x1.grad, x0.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            wrapped._checkpoint_wrapped_module.gate.weight.grad, plain.gate.weight.grad, rtol=1e-5, atol=1e-6
        )
        outputs.append(y0.detach())
    assert not torch.allclose(outputs[0], outputs[1])


def test_runtime_guardrails_missing_context_and_trainer_sections():
    moe = MoE.from_args(
        MoEArgs(num_experts=8, top_k=2, score_func="softmax", route_norm=True, score_before_experts=False),
        dim=6,
        hidden_dim=8,
        shared_expert=None,
    )
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([moe])
    cfg = TrainerModelConfig.model_validate({"moe": {"prefix_credit": {"num_groups": 2, "backend": "reference"}}})
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=1, pp=1, ep=1, world_size=1)

    moe.router.topk_sorted = False
    with pytest.raises(ValueError, match="topk_sorted=True"):
        configure_moe_runtime(model, cfg, dims)

    moe.router.topk_sorted = True
    configure_moe_runtime(model, cfg, dims)
    with pytest.raises(RuntimeError, match="prefix_credit_batch_context"):
        moe(torch.randn(1, 4, 6), routed_experts=torch.zeros((1, 4, 2), dtype=torch.int64))

    with pytest.raises(ValueError, match="enable_router_replay"):
        TrainerSection.model_validate(
            {"enable_router_replay": False, "model": {"moe": {"prefix_credit": {"num_groups": 2}}}}
        )
    with pytest.raises(ValueError, match="RL trainer"):
        SFTTrainerSection.model_validate({"model": {"moe": {"prefix_credit": {"num_groups": 2}}}})


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [1, 130])
def test_cutedsl_prefill_matches_reference(T):
    """T=130 covers two full 64-token chunks and a 2-token tail; T=1 takes the decode kernel."""
    args = _random_packed_case(T, seed=T, device="cuda")
    _assert_same_admission(
        prefix_credit_admit(*args, backend="cutedsl"), prefix_credit_admit(*args, backend="reference")
    )
    cache_snapshot = dict(_CUTEDSL_CACHE)
    # Per-sequence [B] phases take the broadcast path of the per-token [B, T] layout without recompiling.
    per_seq = (*args[:-1], args[-1][:, 0].contiguous())
    _assert_same_admission(
        prefix_credit_admit(*per_seq, backend="cutedsl"), prefix_credit_admit(*per_seq, backend="reference")
    )
    assert dict(_CUTEDSL_CACHE) == cache_snapshot
    if T == 1:
        # Non-unit singleton strides (e.g. (1, 0) broadcast slice and (2,) 1-D slice) must normalize to stride 1.
        ids, weights, tables, is_valid, is_bos, bal, pos, phase = _rows(args, [0])
        strided_phase = phase.expand(1, 3)[:, :1]
        strided_pos = torch.repeat_interleave(pos, 2)[::2]
        assert strided_phase.stride() == (1, 0) and strided_pos.stride() == (2,)
        _assert_same_admission(
            prefix_credit_admit(
                ids, weights, tables, is_valid, is_bos, bal, strided_pos, strided_phase, backend="cutedsl"
            ),
            prefix_credit_admit(
                ids, weights, tables, is_valid, is_bos, bal, strided_pos, strided_phase, backend="reference"
            ),
        )
        assert dict(_CUTEDSL_CACHE) == cache_snapshot
    else:
        # Dynamic (B, T) layouts reuse the compiled prefill kernel across different batch sizes and lengths.
        other = _rows(_random_packed_case(64, seed=64, device="cuda"), [0, 2, 4])
        _assert_same_admission(
            prefix_credit_admit(*other, backend="cutedsl"), prefix_credit_admit(*other, backend="reference")
        )
        assert dict(_CUTEDSL_CACHE) == cache_snapshot
        # The prefill LUTs clamp an out-of-range carried balance into [0, b_max] instead of indexing out of bounds.
        ids, weights, tables, is_valid, is_bos, bal, pos, phase = args
        oob = bal + torch.tensor([-40, 40], dtype=torch.int32, device="cuda").repeat(3)
        clamped = oob.clamp(0, tables.spec.b_max)
        _assert_same_admission(
            prefix_credit_admit(ids, weights, tables, is_valid, is_bos, oob, pos, phase, backend="cutedsl"),
            prefix_credit_admit(ids, weights, tables, is_valid, is_bos, clamped, pos, phase, backend="reference"),
        )


@pytest.mark.gpu
@requires_sm90
def test_cutedsl_decode_steps_match_reference():
    args = _random_packed_case(17, seed=17, device="cuda")
    expected = _decode_token_by_token(args, backend="reference")
    keys_before = set(_CUTEDSL_CACHE)
    _assert_same_admission(_decode_token_by_token(args, backend="cutedsl"), expected)
    # All 17 sliced decode steps share at most one compiled decode kernel.
    assert len(set(_CUTEDSL_CACHE) - keys_before) <= 1
