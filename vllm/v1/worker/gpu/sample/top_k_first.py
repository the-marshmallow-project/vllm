# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k of soft-capped logits, selected before the soft-cap.

`soft_cap * tanh(x / soft_cap)`, rounded to the logits dtype, is
non-decreasing, so the k largest capped logits are the capped k largest raw
logits, up to ties: rounding can make distinct raw logits equal after the cap.
The selection keeps the lowest token ids among the capped logits tied at the
k-th place, as `apply_top_k_top_p_triton` does over the full vocabulary.
"""

import functools

import torch

from vllm.model_executor.layers.logits_processor import _topk, apply_soft_cap
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


@functools.cache
def _soft_cap_table(
    dtype: torch.dtype, device: torch.device, soft_cap: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Every non-NaN value of a 16-bit float dtype in ascending order, and its
    soft-capped value, both in fp32. None if the capped values ever decrease."""
    with gpu_sync_allowed():
        bits = torch.arange(-(2**15), 2**15, dtype=torch.int32, device=device)
        values = bits.to(torch.int16).view(dtype)
        values = values[~values.isnan()].sort().values
        capped = apply_soft_cap(values, soft_cap)
        if bool((capped[1:] < capped[:-1]).any()):
            return None
    return values.float(), capped.float()


def soft_cap_preserves_order(
    dtype: torch.dtype, device: torch.device, soft_cap: float
) -> bool:
    """Whether select_top_k_soft_capped supports logits of this dtype."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    return _soft_cap_table(dtype, device, soft_cap) is not None


@triton.jit
def _ids_in_range_kernel(
    ids_ptr,
    ids_stride,
    logits_ptr,
    logits_stride,
    lo_ptr,
    hi_ptr,
    start_ptr,
    end_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lo = tl.load(lo_ptr + row)
    hi = tl.load(hi_ptr + row)
    num_ids = tl.load(start_ptr + row)
    end = tl.load(end_ptr + row)
    offset = 0
    while (num_ids < end) & (offset < vocab_size):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(logits_ptr + row * logits_stride + block, mask=mask, other=0)
        logits = logits.to(tl.float32)
        in_range = (mask & (logits >= lo) & (logits < hi)).to(tl.int32)
        num_in_range = tl.sum(in_range, axis=0)
        if num_in_range > 0:
            slot = num_ids + tl.cumsum(in_range, axis=0) - 1
            tl.store(
                ids_ptr + row * ids_stride + slot,
                block,
                mask=(in_range > 0) & (slot < end),
            )
            num_ids += num_in_range
        offset += BLOCK_SIZE


def _write_ids_in_range(
    ids: torch.Tensor,
    logits: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
) -> None:
    """Writes the lowest ids with `lo <= logit < hi` to slots [start, end) of
    each row of ids."""
    if logits.device.type == "cpu":
        values = logits.float()
        in_range = (values >= lo[:, None]) & (values < hi[:, None])
        slot = start[:, None] + in_range.cumsum(dim=1) - 1
        rows, cols = (in_range & (slot < end[:, None])).nonzero(as_tuple=True)
        ids[rows, slot[rows, cols]] = cols
        return
    num_rows, vocab_size = logits.shape
    _ids_in_range_kernel[(num_rows,)](
        ids,
        ids.stride(0),
        logits,
        logits.stride(0),
        lo,
        hi,
        start,
        end,
        vocab_size,
        BLOCK_SIZE=8192,
        num_warps=8,
    )


def select_top_k_soft_capped(
    logits: torch.Tensor, top_k: torch.Tensor, max_top_k: int, soft_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The top-k of the soft-capped logits, from the raw logits.

    Args:
        logits: [num_rows, vocab_size] raw logits, bf16 or fp16.
        top_k: [num_rows] k of each row, from 1 to max_top_k.
        max_top_k: The largest k.
        soft_cap: The soft-cap applied to the kept logits.

    Returns:
        ([num_rows, max_top_k] token ids in ascending order, the soft-capped
        logits of those ids). Each row holds its k ids first, then padding:
        id vocab_size with logit -inf.

    """
    num_rows, vocab_size = logits.shape
    table = _soft_cap_table(logits.dtype, logits.device, soft_cap)
    assert table is not None
    values, capped_values = table

    _, top_ids = _topk(logits, max_top_k)
    top_ids = top_ids.long()
    top_logits = logits.gather(1, top_ids)
    top_capped = apply_soft_cap(top_logits, soft_cap)
    top_k = top_k.long()
    kth = top_capped.gather(1, top_k.unsqueeze(1) - 1)
    above = top_capped > kth
    num_above = above.sum(dim=1)

    # The row's logits tied with the k-th after the cap are those in [lo, hi):
    # lo is the least raw value capped to the k-th, and every raw value capped
    # above it is in top_logits.
    lo_index = torch.searchsorted(capped_values, kth.float().squeeze(1))
    lo = values[lo_index.clamp(max=values.numel() - 1)]
    hi = torch.where(above, top_logits.float(), float("inf")).amin(dim=1)

    slots = torch.arange(max_top_k, device=logits.device)
    ids = torch.where(slots < num_above.unsqueeze(1), top_ids, vocab_size)
    _write_ids_in_range(ids, logits, lo, hi, num_above, top_k)
    ids = ids.sort(dim=1).values

    capped = apply_soft_cap(logits.gather(1, ids.clamp(max=vocab_size - 1)), soft_cap)
    capped.masked_fill_(ids == vocab_size, float("-inf"))
    return ids, capped


def apply_top_p(logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Masks each row to the fewest most probable logits whose probabilities
    sum to at least its top_p, as `apply_top_k_top_p_triton` does. Equal
    logits are taken in column order.

    Args:
        logits: [num_rows, num_cols] fp32 logits.
        top_p: [num_rows] top-p of each row; 1.0 keeps the row.

    """
    sorted_logits, order = logits.sort(dim=1, descending=True, stable=True)
    probs = sorted_logits.softmax(dim=1)
    mass_before = probs.cumsum(dim=1) - probs
    keep_sorted = (mass_before < top_p.unsqueeze(1)) | (top_p.unsqueeze(1) >= 1.0)
    keep = torch.empty_like(keep_sorted).scatter_(1, order, keep_sorted)
    return logits.masked_fill(~keep, float("-inf"))
