# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k selected before the soft-cap (sample/top_k_first.py and
RejectionSampler.verify_top_k_first) against today's path, which soft-caps all
262,144 logits before top-k, top-p and verification.

Probabilities are compared within 1e-6: both sides take the same fp32 logits
and keep the same tokens, and differ only in the order the softmax sums them
(a few fp32 ulps, about 1e-7, per probability).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.logits_processor import apply_soft_cap
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.top_k_first import (
    apply_top_p,
    select_top_k_soft_capped,
    soft_cap_preserves_order,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import _draft_columns

VOCAB_SIZE = 262144
SOFT_CAP = 30.0
TOP_K = 64
PROB_TOL = 1e-6
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _gemma_like_rows(num_rows: int, seed: int, device: str) -> torch.Tensor:
    """Raw bf16 logits: a wide base and a few hundred high logits whose spread
    varies by row, so the cap ties logits around rank 64 in many rows."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_rows, VOCAB_SIZE, generator=generator) * 2.5 - 2.0
    ids = torch.randint(0, VOCAB_SIZE, (num_rows, 300), generator=generator)
    mean = torch.empty(num_rows, 1).uniform_(6.0, 24.0, generator=generator)
    std = torch.empty(num_rows, 1).uniform_(2.0, 7.0, generator=generator)
    top = torch.randn(num_rows, 300, generator=generator) * std + mean
    logits.scatter_(1, ids, top)
    return logits.to(device=device, dtype=torch.bfloat16)


def _reference_probs(
    raw: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Today's probabilities: soft-cap every logit, then keep the k largest
    (lowest ids first among ties) and the fewest of those reaching top_p (lowest
    ids first among equal probabilities). This is what apply_top_k_top_p_triton
    keeps; test_reference_matches_triton_kernel checks it on GPU."""
    logits = apply_soft_cap(raw, SOFT_CAP).float() / temperature
    values, order = logits.sort(dim=1, descending=True, stable=True)
    ranks = torch.arange(VOCAB_SIZE, device=raw.device)
    keep = ranks < top_k.unsqueeze(1)
    probs = values.masked_fill(~keep, float("-inf")).softmax(dim=1)
    keep &= ((probs.cumsum(dim=1) - probs) < top_p.unsqueeze(1)) | (
        top_p.unsqueeze(1) >= 1.0
    )
    probs = values.masked_fill(~keep, float("-inf")).softmax(dim=1)
    return torch.zeros_like(probs).scatter_(1, order, probs)


def _top_k_first_probs(
    raw: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, temperature: float
) -> torch.Tensor:
    ids, capped = select_top_k_soft_capped(raw, top_k, int(top_k.max()), SOFT_CAP)
    logits = apply_top_p(capped.float() / temperature, top_p)
    probs = torch.zeros(raw.shape[0], VOCAB_SIZE + 1, device=raw.device)
    probs.scatter_(1, ids, logits.softmax(dim=1))
    return probs[:, :VOCAB_SIZE]


def _assert_same_probs(got: torch.Tensor, want: torch.Tensor) -> None:
    assert torch.equal(got > 0, want > 0), "kept different tokens"
    assert (got - want).abs().max().item() <= PROB_TOL


def _row_params(num_rows: int, seed: int, device: str):
    rng = np.random.default_rng(seed)
    top_k = rng.choice([64, 64, 64, 1, 7, 40], size=num_rows)
    top_p = rng.choice([0.9, 0.9, 0.5, 0.95, 1.0], size=num_rows)
    return (
        torch.tensor(top_k, dtype=torch.int32, device=device),
        torch.tensor(top_p, dtype=torch.float32, device=device),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_random_rows_match_full_vocab(device: str):
    """1,000 rows, mixed k and top-p. Top-p cuts inside the top-k in most rows,
    and in many the capped top-64 is not the raw top-64."""
    num_cut = num_not_raw_top_k = 0
    for chunk in range(20):
        raw = _gemma_like_rows(50, seed=chunk, device=device)
        top_k, top_p = _row_params(50, seed=chunk, device=device)
        temperature = 0.7 if chunk % 4 == 0 else 1.0
        want = _reference_probs(raw, top_k, top_p, temperature)
        _assert_same_probs(_top_k_first_probs(raw, top_k, top_p, temperature), want)
        num_cut += int(((want > 0).sum(dim=1) < top_k).sum())

        k = torch.full_like(top_k, TOP_K)
        ids, _ = select_top_k_soft_capped(raw, k, TOP_K, SOFT_CAP)
        raw_ids = raw.float().topk(TOP_K, dim=1).indices.sort(dim=1).values
        num_not_raw_top_k += int((ids != raw_ids).any(dim=1).sum())
    assert num_cut > 300
    assert num_not_raw_top_k > 200


def _capped_tie(lo: float, hi: float, device: str) -> tuple[float, float]:
    """Two distinct bf16 raw logits in [lo, hi] that the cap makes equal."""
    raw = torch.arange(lo, hi, 1 / 64, device=device).to(torch.bfloat16).unique()
    capped = apply_soft_cap(raw, SOFT_CAP)
    i = int((capped[1:] == capped[:-1]).nonzero()[0])
    return raw[i + 1].item(), raw[i].item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lower_id_ranks_65", [True, False])
def test_tie_across_ranks_64_and_65_keeps_lowest_id(
    device: str, lower_id_ranks_65: bool
):
    rank_64, rank_65 = _capped_tie(11.0, 13.0, device)
    raw = torch.full((1, VOCAB_SIZE), -5.0)
    raw[0, 1000:1063] = torch.linspace(25.0, 16.0, 63)
    low_id, high_id = 10, 5000
    raw[0, low_id] = rank_65 if lower_id_ranks_65 else rank_64
    raw[0, high_id] = rank_64 if lower_id_ranks_65 else rank_65
    raw = raw.to(device=device, dtype=torch.bfloat16)
    top_k = torch.tensor([TOP_K], dtype=torch.int32, device=device)
    ids, _ = select_top_k_soft_capped(raw, top_k, TOP_K, SOFT_CAP)
    assert low_id in ids[0].tolist() and high_id not in ids[0].tolist()
    top_p = torch.ones(1, device=device)
    _assert_same_probs(
        _top_k_first_probs(raw, top_k, top_p, 1.0),
        _reference_probs(raw, top_k, top_p, 1.0),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_tie_group_much_wider_than_k(device: str):
    """300 tokens share the k-th capped logit, most of them past rank 64."""
    generator = torch.Generator().manual_seed(1)
    raw = torch.randn(4, VOCAB_SIZE, generator=generator)
    tie_a, tie_b = _capped_tie(11.0, 13.0, device)
    for row in range(4):
        ids = torch.randperm(VOCAB_SIZE, generator=generator)[:340]
        raw[row, ids[:40]] = torch.linspace(25.0, 16.0, 40)
        raw[row, ids[40:]] = torch.where(torch.rand(300) < 0.5, tie_a, tie_b)
    raw = raw.to(device=device, dtype=torch.bfloat16)
    top_k = torch.full((4,), TOP_K, dtype=torch.int32, device=device)
    for p in (1.0, 0.9):
        top_p = torch.full((4,), p, device=device)
        _assert_same_probs(
            _top_k_first_probs(raw, top_k, top_p, 1.0),
            _reference_probs(raw, top_k, top_p, 1.0),
        )


@pytest.mark.parametrize("device", DEVICES)
def test_saturated_rows_keep_lowest_ids(device: str):
    """100 raw-distinct logits above 103 all cap to 30.0."""
    generator = torch.Generator().manual_seed(2)
    raw = torch.randn(2, VOCAB_SIZE, generator=generator)
    saturated = torch.randperm(VOCAB_SIZE, generator=generator)[:100]
    raw[:, saturated] = torch.linspace(110.0, 400.0, 100)
    raw = raw.to(device=device, dtype=torch.bfloat16)
    assert (apply_soft_cap(raw[0, saturated], SOFT_CAP) == SOFT_CAP).all()
    top_k = torch.full((2,), TOP_K, dtype=torch.int32, device=device)
    ids, _ = select_top_k_soft_capped(raw, top_k, TOP_K, SOFT_CAP)
    assert ids[0].tolist() == sorted(saturated.tolist())[:TOP_K]
    for p in (1.0, 0.9):
        top_p = torch.full((2,), p, device=device)
        _assert_same_probs(
            _top_k_first_probs(raw, top_k, top_p, 1.0),
            _reference_probs(raw, top_k, top_p, 1.0),
        )


@pytest.mark.parametrize("device", DEVICES)
def test_all_equal_row_keeps_lowest_ids(device: str):
    """Every logit equal: the k lowest ids. Today's Triton kernel keeps the
    whole vocabulary on such a row instead (its pivot equals the maximum)."""
    raw = torch.full((1, VOCAB_SIZE), 3.0, dtype=torch.bfloat16, device=device)
    top_k = torch.tensor([TOP_K], dtype=torch.int32, device=device)
    for p, num_kept in ((1.0, TOP_K), (0.9, 58)):
        top_p = torch.full((1,), p, device=device)
        probs = _top_k_first_probs(raw, top_k, top_p, 1.0)
        assert (probs[0] > 0).nonzero().flatten().tolist() == list(range(num_kept))
        _assert_same_probs(probs, _reference_probs(raw, top_k, top_p, 1.0))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_soft_cap_preserves_order(dtype: torch.dtype):
    assert soft_cap_preserves_order(dtype, torch.device("cpu"), SOFT_CAP)
    assert not soft_cap_preserves_order(torch.float32, torch.device("cpu"), SOFT_CAP)


def test_draft_columns():
    token_ids = torch.tensor([[3, 7, 9, 100], [1, 2, 5, 100], [4, 8, 11, 100]])
    # Drafts sit one row after the row verifying them; row 0 holds no draft.
    draft_sampled = torch.tensor([42, 9, -1])
    assert _draft_columns(token_ids, draft_sampled).tolist() == [-1, 2, -1]
    draft_sampled = torch.tensor([42, 6, 5])
    assert _draft_columns(token_ids, draft_sampled).tolist() == [-1, 3, 2]


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda_only
def test_reference_matches_triton_kernel():
    """The reference keeps what apply_top_k_top_p_triton keeps."""
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

    for chunk in range(20):
        raw = _gemma_like_rows(50, seed=chunk, device="cuda")
        top_k, top_p = _row_params(50, seed=chunk, device="cuda")
        logits = apply_soft_cap(raw, SOFT_CAP).float()
        kept = apply_top_k_top_p_triton(logits, top_k, top_p) > float("-inf")
        want = _reference_probs(raw, top_k, top_p, 1.0)
        assert torch.equal(kept, want > 0)
        _assert_same_probs(_top_k_first_probs(raw, top_k, top_p, 1.0), want)


def _verify_inputs(num_reqs: int, num_steps: int, seed: int, temperature: float):
    """Raw logits and drafts for num_reqs requests of num_steps + 1 rows each.

    A quarter of the requests each: drafts the target accepts with certainty
    (top-p keeps one token), drafts outside the top-k (always rejected, then
    resampled), drafts among the row's top tokens (accepted at random, the
    residual on rejection), and placeholder drafts that verification rejects.
    """
    device = "cuda"
    rows_per_req = num_steps + 1
    num_rows = num_reqs * rows_per_req
    raw = _gemma_like_rows(num_rows, seed=seed, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    quarter = num_reqs // 4
    peaked = torch.arange(quarter * rows_per_req, device=device)
    peak_ids = torch.randint(
        0, VOCAB_SIZE, (peaked.numel(),), generator=generator, device=device
    )
    # Peaked rows: one logit far above the rest, so top-p keeps it alone.
    raw[peaked] = (
        torch.randn(peaked.numel(), VOCAB_SIZE, generator=generator, device=device)
        * 2.5
        - 2.0
    ).to(torch.bfloat16)
    raw[peaked, peak_ids] = 80.0
    top_ids = raw.float().topk(8, dim=1).indices
    pick = torch.randint(0, 8, (num_rows,), generator=generator, device=device)
    drafts = top_ids.gather(1, pick.unsqueeze(1)).squeeze(1)
    drafts[peaked] = peak_ids
    outside = slice(quarter * rows_per_req, 2 * quarter * rows_per_req)
    drafts[outside] = raw[outside].float().argmin(dim=1)
    # Row r's input is the draft verified by row r - 1.
    input_ids = torch.cat([drafts.new_zeros(1), drafts[:-1]])
    local_pos = torch.arange(rows_per_req, device=device).repeat(num_reqs)
    input_ids[local_pos == 0] = 0

    positions = torch.arange(num_rows, device=device) + 100
    prefill_len = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    placeholders = torch.arange(3 * quarter, num_reqs, device=device)
    prefill_len[placeholders] = (positions[placeholders * rows_per_req] + 1).int()
    cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32) * rows_per_req
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        input_ids=input_ids,
        positions=positions,
        logits_indices=torch.arange(num_rows, device=device),
        idx_mapping=idx_mapping,
        idx_mapping_np=np.arange(num_reqs),
        expanded_idx_mapping=idx_mapping.repeat_interleave(rows_per_req),
        expanded_local_pos=local_pos.to(torch.int32),
        cu_num_logits=cu_num_logits.to(device),
        cu_num_logits_np=cu_num_logits.numpy(),
        seq_lens=torch.full((num_reqs,), 10**6, dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 10**6, dtype=torch.int32),
    )
    return raw, input_batch, prefill_len


def _rejection_sampler(num_reqs: int, num_steps: int, prefill_len: torch.Tensor):
    from vllm.v1.worker.gpu.sample.states import SamplingStates
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    states = SamplingStates(num_reqs, VOCAB_SIZE)

    def apply_sampling_params(logits, expanded_idx_mapping, idx, idx_np, *args):
        # Sampler.apply_sampling_params with no logits processors or min-p.
        logits = logits.float()
        states.apply_temperature(logits, expanded_idx_mapping, idx_np)
        return states.apply_top_k_top_p(logits, expanded_idx_mapping, idx_np)

    sampler = SimpleNamespace(
        sampling_states=states,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill_len)),
        apply_sampling_params=apply_sampling_params,
        get_logprobs_dims=lambda idx_mapping_np: None,
        logprobs_mode="raw_logprobs",
        use_fp64_gumbel=False,
        trace_replay_state=None,
        compute_nans=False,
        return_sampling_mask=False,
        may_mask_logits=np.ones(num_reqs, dtype=bool),
        samples_top_k_only=np.ones(num_reqs, dtype=bool),
    )
    rejection_sampler = object.__new__(RejectionSampler)
    rejection_sampler.sampler = sampler
    rejection_sampler.num_speculative_steps = num_steps
    rejection_sampler.enable_adaptive_verification = False
    rejection_sampler.use_block_verification = False
    rejection_sampler.synthetic_conditional_rates = None
    rejection_sampler.fly_window_size = 0
    rejection_sampler.fly_entropy_threshold = 0.3
    rejection_sampler.fly_entropy_top_k = 3
    rejection_sampler.watermark_key = None
    rejection_sampler.top_k_first_soft_cap = SOFT_CAP
    return rejection_sampler, states


@cuda_only
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_verify_top_k_first_matches_full_vocab(temperature: float):
    """Same accepted drafts and resampled tokens as verification over the
    soft-capped full vocabulary, seed by seed."""
    num_reqs, num_steps, num_seeds = 32, 15, 40
    raw, input_batch, prefill_len = _verify_inputs(num_reqs, num_steps, 0, temperature)
    capped = apply_soft_cap(raw, SOFT_CAP)
    rejection_sampler, states = _rejection_sampler(num_reqs, num_steps, prefill_len)
    quarter = num_reqs // 4
    num_sampled_by_kind = np.zeros(4)
    num_resampled = 0
    for seed in range(num_seeds):
        for req in range(num_reqs):
            params = SamplingParams(
                temperature=temperature,
                top_k=TOP_K,
                top_p=0.9,
                seed=seed * num_reqs + req,
            )
            states.add_request(req, params)
        states.apply_staged_writes()
        assert rejection_sampler.can_verify_top_k_first(input_batch)

        want = rejection_sampler(capped, input_batch)
        got = rejection_sampler.verify_top_k_first(raw, input_batch)
        num_sampled = want.num_sampled.cpu()
        assert torch.equal(got.num_sampled.cpu(), num_sampled)
        assert torch.equal(got.num_rejected.cpu(), want.num_rejected.cpu())
        for req in range(num_reqs):
            n = int(num_sampled[req])
            assert torch.equal(
                got.sampled_token_ids[req, :n], want.sampled_token_ids[req, :n]
            )
        num_sampled_by_kind += num_sampled.view(4, quarter).sum(dim=1).numpy()
        num_resampled += int((num_sampled < num_steps + 1).sum())

    total = num_seeds * quarter
    # Certain acceptance: every draft and the bonus token.
    assert num_sampled_by_kind[0] == total * (num_steps + 1)
    # Certain rejection of the first draft, then one resampled token.
    assert num_sampled_by_kind[1] == total
    # Random acceptance: some drafts accepted, some rejected.
    assert total < num_sampled_by_kind[2] < total * (num_steps + 1)
    # Placeholders: rejected, one token sampled from the first row.
    assert num_sampled_by_kind[3] == total
    assert num_resampled > 0
