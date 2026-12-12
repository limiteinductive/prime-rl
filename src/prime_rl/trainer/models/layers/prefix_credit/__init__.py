"""Causal Prefix-Credit Routing (`model.moe.prefix_credit`): an opt-in admission filter on a router's ranked top-k
routes. Each sequence keeps an integer credit reservoir per expert group that refills on an exact rational clock;
a route is admitted only while its group's balance clears the route's rank threshold, which bounds every group's
admitted calls over any window from the causal prefix alone. Blocked routes get expert ``-1``."""

from prime_rl.trainer.models.layers.prefix_credit.adapter import (
    PrefixCreditAdmission,
    PrefixCreditBatchMetadata,
    attach_prefix_credit,
    build_packed_metadata,
    get_active_prefix_credit_metadata,
    maybe_prefix_credit_context,
    prefix_credit_batch_context,
    validate_prefix_credit_runtime,
)
from prime_rl.trainer.models.layers.prefix_credit.clock import (
    MAX_CLOCK_DENOM,
    CreditResult,
    CreditTables,
    PrefixCreditSpec,
    RefillClock,
    default_rank_thresholds,
    initial_credits,
    rescale_admitted_weights,
)
from prime_rl.trainer.models.layers.prefix_credit.ops import prefix_credit_admit, prefix_credit_decode_step

__all__ = [
    "MAX_CLOCK_DENOM",
    "CreditResult",
    "CreditTables",
    "PrefixCreditAdmission",
    "PrefixCreditBatchMetadata",
    "PrefixCreditSpec",
    "RefillClock",
    "attach_prefix_credit",
    "build_packed_metadata",
    "default_rank_thresholds",
    "get_active_prefix_credit_metadata",
    "initial_credits",
    "maybe_prefix_credit_context",
    "prefix_credit_admit",
    "prefix_credit_batch_context",
    "prefix_credit_decode_step",
    "rescale_admitted_weights",
    "validate_prefix_credit_runtime",
]
