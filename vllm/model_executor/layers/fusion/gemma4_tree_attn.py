# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-prefix tree-masked attention packing and SM100+ CUDA merge kernel.

Packs concurrent single-token-output prefill requests that share cached KV
prefix blocks (e.g. multi-branch safety classifiers) into a single tree pass:
  [shared uncached tail U] + [branch_0] + ... + [branch_{G-1}]
so all linear layers, norms, MLPs, and prefix KV reads execute once instead of
G times, while preserving bit-exact attention outputs and KV cache state.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Virtual sequence chunk size for FlashInfer prefix wrapper so SM100 trtllm-gen
# launches enough CTAs across 148 SMs when batch_size=1.
TREE_PREFIX_Q_CHUNK_SIZE = 16


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    candidate = Path(cuda_home) / "bin" / "nvcc"
    return str(candidate) if candidate.is_file() else None


def _resolve_tree_cuda_so(major: int, minor: int) -> Path | None:
    prebuilt = Path(__file__).with_name("_gemma4_tree_attn_merge.so")
    if prebuilt.is_file():
        return prebuilt

    cu_path = Path(__file__).with_name("gemma4_tree_attn_merge.cu")
    if not cu_path.is_file():
        return None

    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    arch = f"sm_{major}{minor}a"
    compute = f"compute_{major}{minor}a"
    cache_dir = Path(envs.VLLM_CACHE_ROOT) / "mallow_kernels"
    cached_so = cache_dir / f"gemma4_tree_attn_merge_{arch}_{digest}.so"
    if cached_so.is_file():
        return cached_so

    nvcc = _find_nvcc()
    if nvcc is None:
        logger.warning(
            "nvcc not found; skipping fused Gemma 4 tree attention merge kernel."
        )
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = cache_dir / f".{cached_so.name}.{os.getpid()}.tmp.so"
    cmd = [
        nvcc,
        "-O3",
        "-gencode",
        f"arch={compute},code={arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(tmp_so),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_so, cached_so)
    except (OSError, subprocess.CalledProcessError) as exc:
        tmp_so.unlink(missing_ok=True)
        detail = getattr(exc, "stderr", "") or str(exc)
        logger.warning(
            "Failed to compile %s for %s (%s); disabling tree prefill.",
            cu_path.name,
            arch,
            detail.strip(),
        )
        return None
    return cached_so


@functools.lru_cache(maxsize=1)
def _load_tree_cuda_launcher():
    cap = current_platform.get_device_capability()
    if cap is None or cap.major < 10:
        return None
    so_path = _resolve_tree_cuda_so(cap.major, cap.minor)
    if so_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.launch_gemma4_tree_attn_merge
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load %s (%s); disabling tree prefill.", so_path, exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_int,  # q_is_fp8
        ctypes.c_void_p,  # k_tail
        ctypes.c_void_p,  # v_tail
        ctypes.c_void_p,  # o_prefix
        ctypes.c_void_p,  # lse_prefix
        ctypes.c_void_p,  # branch_start
        ctypes.c_void_p,  # pos_in_tree
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # left_page_ids
        ctypes.c_void_p,  # out_ptr
        ctypes.c_int,  # t_tree
        ctypes.c_int,  # u_shared
        ctypes.c_int,  # tail_start_pos
        ctypes.c_int,  # num_q_heads
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # num_left_tokens
        ctypes.c_int,  # left_start_pos
        ctypes.c_int,  # window_size
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # kv_stride_block
        ctypes.c_int64,  # kv_stride_head
        ctypes.c_int64,  # kv_stride_tok
        ctypes.c_float,  # sm_scale
        ctypes.c_float,  # q_scale
        ctypes.c_float,  # k_scale
        ctypes.c_float,  # v_scale
        ctypes.c_void_p,  # stream_ptr
    ]
    fn.restype = ctypes.c_int
    logger.info(
        "Loaded SM%d%d CUDA Gemma 4 tree attention merge kernel from %s",
        cap.major,
        cap.minor,
        so_path,
    )
    return fn


def is_gemma4_tree_attn_supported() -> bool:
    if os.environ.get("MALLOW_TREE_PREFILL", "1") == "0":
        return False
    return (
        current_platform.is_cuda()
        and current_platform.has_device_capability(100)
        and _load_tree_cuda_launcher() is not None
    )


def launch_gemma4_tree_attn_merge(
    q: torch.Tensor,
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    o_prefix: torch.Tensor | None,
    lse_prefix: torch.Tensor | None,
    branch_start: torch.Tensor,
    pos_in_tree: torch.Tensor,
    kv_cache: torch.Tensor | None,
    left_page_ids: torch.Tensor | None,
    out: torch.Tensor,
    t_tree: int,
    u_shared: int,
    tail_start_pos: int,
    num_left_tokens: int,
    left_start_pos: int,
    window_size: int,
    block_size: int,
    sm_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
) -> None:
    fn = _load_tree_cuda_launcher()
    assert fn is not None
    num_q_heads = int(q.shape[1])
    head_dim = int(q.shape[2])
    num_kv_heads = int(k_tail.shape[1])
    q_is_fp8 = 1 if q.dtype == torch.float8_e4m3fn else 0
    kv_ptr = 0
    s0 = s1 = s2 = 0
    if kv_cache is not None and num_left_tokens > 0:
        kv_ptr = kv_cache.data_ptr()
        s0, s1, s2 = (
            int(kv_cache.stride(0)),
            int(kv_cache.stride(1)),
            int(kv_cache.stride(2)),
        )
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = fn(
        q.data_ptr(),
        q_is_fp8,
        k_tail.data_ptr(),
        v_tail.data_ptr(),
        o_prefix.data_ptr() if o_prefix is not None else 0,
        lse_prefix.data_ptr() if lse_prefix is not None else 0,
        branch_start.data_ptr(),
        pos_in_tree.data_ptr(),
        kv_ptr,
        left_page_ids.data_ptr() if left_page_ids is not None else 0,
        out.data_ptr(),
        int(t_tree),
        int(u_shared),
        int(tail_start_pos),
        num_q_heads,
        num_kv_heads,
        head_dim,
        int(num_left_tokens),
        int(left_start_pos),
        int(window_size),
        int(block_size),
        s0,
        s1,
        s2,
        float(sm_scale),
        float(q_scale),
        float(k_scale),
        float(v_scale),
        stream_ptr,
    )
    assert rc == 0, f"launch_gemma4_tree_attn_merge failed with rc={rc}"


@dataclass
class TreeCandidateInfo:
    """Lightweight CPU record kept only for single-token-output text prefills."""

    prefill_token_ids: list[int]
    block_ids: tuple[list[int], ...]
    num_computed: int


@dataclass
class TreePrefillBatchPlan:
    """Runner-side plan for one shared-prefix tree group packed at the batch tail."""

    num_non_tree_reqs: int
    num_tree_reqs: int
    tree_token_start: int
    t_tree: int
    u_shared: int
    common_prefix_len: int  # L_c
    max_tree_seq_len: int  # L_c + U + max(l_b)

    # Packed tree token arrays (CPU numpy, copied asynchronously to GPU)
    tree_input_ids_np: np.ndarray  # [t_tree], int32
    tree_positions_np: np.ndarray  # [t_tree], int64
    branch_start_np: np.ndarray  # [t_tree], int32
    pos_in_tree_np: np.ndarray  # [t_tree], int32
    # [num_tree_reqs], int32: token index of each branch's last token in batch
    branch_logits_indices_np: np.ndarray
    # [num_tree_reqs], int32: packed query lengths summing to t_tree
    packed_req_lens_np: np.ndarray
    # [num_kv_groups, t_tree], int64: real physical KV slots for shared+branch tokens
    tree_slot_mappings_np: np.ndarray
    # Per KV group: cached prefix block IDs shared by all G requests
    common_prefix_blocks_by_group: tuple[tuple[int, ...], ...]
    # Per KV group: list of (src_block, dst_block, num_tokens) to replicate any
    # newly completed full block in [L_c .. L_c + U) to req_1..req_{G-1} so the
    # prefix cache stays bit-identical regardless of which request caches first.
    shared_block_copies_by_group: tuple[list[tuple[int, int, int]], ...]
    # Original un-packed token count saved (for observability)
    unpacked_tree_tokens: int


@dataclass
class FlashInferTreePrefill:
    """Per-KV-group FlashInfer metadata for a packed shared-prefix tree group."""

    token_start: int
    t_tree: int
    u_shared: int
    tail_start_pos: int  # L_c
    q_data_type: torch.dtype
    prefix_wrapper: Any  # BatchPrefillWithPagedKVCacheWrapper | None
    branch_start: torch.Tensor  # [t_tree], int32 on GPU
    pos_in_tree: torch.Tensor  # [t_tree], int32 on GPU
    left_page_ids: torch.Tensor | None  # [num_left_pages], int32 on GPU
    num_left_tokens: int
    left_start_pos: int
    window_size: int  # 0 for full attention, sliding_window for SWA
    k_scratch: torch.Tensor  # [t_tree, num_kv_heads, head_dim], uint8 (FP8)
    v_scratch: torch.Tensor  # [t_tree, num_kv_heads, head_dim], uint8 (FP8)


def find_tree_prefill_group(
    req_ids: list[str],
    num_scheduled_tokens: np.ndarray,
    idx_mapping_np: np.ndarray,
    prefill_len_np: np.ndarray,
    num_computed_prefill_tokens_np: np.ndarray,
    candidates: dict[int, TreeCandidateInfo],
    block_sizes: list[int],
    min_group_size: int = 3,
) -> tuple[list[int], int, int] | None:
    """Find the largest group of single-step single-output prefills sharing
    identical cached KV prefix blocks.

    Returns `(group_batch_indices, common_prefix_len, u_shared)` or None.
    """
    if len(req_ids) < min_group_size or not candidates or not block_sizes:
        return None

    lcm_bs = math.lcm(*block_sizes)
    buckets: dict[tuple[int, tuple[tuple[int, ...], ...]], list[int]] = {}

    for b_idx in range(len(req_ids)):
        req_state_idx = int(idx_mapping_np[b_idx])
        cand = candidates.get(req_state_idx)
        if cand is None:
            continue
        l_c = int(num_computed_prefill_tokens_np[b_idx])
        p_len = int(prefill_len_np[b_idx])
        sched = int(num_scheduled_tokens[b_idx])
        # Must finish prefill in this single step, have positive block-aligned
        # cached prefix, and have at least 1 uncached token.
        if (
            l_c <= 0
            or l_c != cand.num_computed
            or l_c % lcm_bs != 0
            or sched <= 0
            or l_c + sched != p_len
            or len(cand.prefill_token_ids) != p_len
        ):
            continue
        # Extract cached prefix block IDs for each KV group.
        prefix_blocks_per_group: list[tuple[int, ...]] = []
        valid = True
        for g_idx, bs in enumerate(block_sizes):
            n_cached_pages = l_c // bs
            g_blocks = cand.block_ids[g_idx]
            if len(g_blocks) < n_cached_pages:
                valid = False
                break
            prefix_blocks_per_group.append(tuple(g_blocks[:n_cached_pages]))
        if not valid:
            continue
        key = (l_c, tuple(prefix_blocks_per_group))
        buckets.setdefault(key, []).append(b_idx)

    best_group: list[int] | None = None
    best_score = 0
    best_lc = 0
    best_u = 0

    for (l_c, _), batch_indices in buckets.items():
        if len(batch_indices) < min_group_size:
            continue
        tails = [
            candidates[int(idx_mapping_np[bi])].prefill_token_ids[l_c:]
            for bi in batch_indices
        ]
        # Compute longest common uncached prefix U, leaving >= 1 branch token
        # per request so every request has a distinct branch end position.
        min_tail_len = min(len(t) for t in tails)
        if min_tail_len < 1:
            continue
        max_u = min_tail_len - 1
        u = 0
        t0 = tails[0]
        while u < max_u:
            tok = t0[u]
            if all(t[u] == tok for t in tails[1:]):
                u += 1
            else:
                break
        unpacked_toks = sum(len(t) for t in tails)
        packed_toks = u + sum(len(t) - u for t in tails)
        # Require meaningful savings: either shared uncached tokens saved or
        # substantial shared cached prefix (saves G-1 full KV reads!).
        saved_tokens = unpacked_toks - packed_toks
        if saved_tokens <= 0 and l_c < 512:
            continue
        score = saved_tokens * 64 + (len(batch_indices) - 1) * l_c
        if score > best_score:
            best_score = score
            best_group = batch_indices
            best_lc = l_c
            best_u = u

    if best_group is None:
        return None

    # If a non-tree request in the same batch already references a newly
    # completed block of branch `b` (because vLLM's scheduler committed that
    # block to the prefix cache within the same step), branch `b` MUST be
    # `req_0` so `gemma4_qkv_norm_rope_kv_scatter` writes the shared tail
    # [0..u_shared) directly into branch `b`'s physical block BEFORE attention
    # runs (post-forward `replicate_tree_shared_blocks` would be too late for
    # same-step readers). If >=2 distinct branches have same-step readers,
    # skip tree packing for this step.
    if best_u > 0:
        tree_set = set(best_group)
        non_tree_blocks_by_group: list[set[int]] = [set() for _ in block_sizes]
        for b_idx in range(len(req_ids)):
            if b_idx in tree_set:
                continue
            cand = candidates.get(int(idx_mapping_np[b_idx]))
            if cand is None:
                continue
            for g_idx, g_blocks in enumerate(cand.block_ids):
                non_tree_blocks_by_group[g_idx].update(g_blocks)

        shared_end = best_lc + best_u
        referenced_branches: set[int] = set()
        for pos_in_group, b_idx in enumerate(best_group):
            cand = candidates[int(idx_mapping_np[b_idx])]
            req_end = len(cand.prefill_token_ids)
            for g_idx, bs in enumerate(block_sizes):
                nt_blocks = non_tree_blocks_by_group[g_idx]
                if not nt_blocks:
                    continue
                first_new_page = best_lc // bs
                last_shared_page = (shared_end - 1) // bs
                g_blocks = cand.block_ids[g_idx]
                for p_i in range(first_new_page, last_shared_page + 1):
                    if (p_i + 1) * bs <= req_end and g_blocks[p_i] in nt_blocks:
                        referenced_branches.add(pos_in_group)
                        break

        if len(referenced_branches) > 1:
            return None
        if len(referenced_branches) == 1:
            primary = next(iter(referenced_branches))
            if primary != 0:
                best_group = (
                    [best_group[primary]]
                    + best_group[:primary]
                    + best_group[primary + 1 :]
                )

    return best_group, best_lc, best_u


def build_tree_prefill_plan(
    tree_req_state_indices: list[int],
    tree_token_start: int,
    num_non_tree_reqs: int,
    common_prefix_len: int,
    u_shared: int,
    candidates: dict[int, TreeCandidateInfo],
    block_sizes: list[int],
) -> TreePrefillBatchPlan:
    """Build packed input_ids, positions, slot_mappings, and post-forward
    full-block replication plan for the selected tree group."""
    g_count = len(tree_req_state_indices)
    cands = [candidates[idx] for idx in tree_req_state_indices]
    tails = [c.prefill_token_ids[common_prefix_len:] for c in cands]
    branch_lens = [len(t) - u_shared for t in tails]
    assert all(bl >= 1 for bl in branch_lens)

    t_tree = u_shared + sum(branch_lens)
    unpacked_tokens = sum(len(t) for t in tails)

    tree_input_ids = np.empty(t_tree, dtype=np.int32)
    tree_positions = np.empty(t_tree, dtype=np.int64)
    branch_start = np.empty(t_tree, dtype=np.int32)
    pos_in_tree = np.empty(t_tree, dtype=np.int32)
    branch_logits_indices = np.empty(g_count, dtype=np.int32)
    packed_req_lens = np.empty(g_count, dtype=np.int32)

    if u_shared > 0:
        tree_input_ids[:u_shared] = tails[0][:u_shared]
        shared_pos = np.arange(
            common_prefix_len, common_prefix_len + u_shared, dtype=np.int64
        )
        tree_positions[:u_shared] = shared_pos
        branch_start[:u_shared] = 0
        pos_in_tree[:u_shared] = shared_pos.astype(np.int32)

    cursor = u_shared
    for b_idx, (tail, bl) in enumerate(zip(tails, branch_lens)):
        tree_input_ids[cursor : cursor + bl] = tail[u_shared:]
        b_pos = np.arange(
            common_prefix_len + u_shared,
            common_prefix_len + u_shared + bl,
            dtype=np.int64,
        )
        tree_positions[cursor : cursor + bl] = b_pos
        branch_start[cursor : cursor + bl] = cursor
        pos_in_tree[cursor : cursor + bl] = b_pos.astype(np.int32)
        branch_logits_indices[b_idx] = tree_token_start + cursor + bl - 1
        packed_req_lens[b_idx] = (u_shared + bl) if b_idx == 0 else bl
        cursor += bl
    assert cursor == t_tree

    num_groups = len(block_sizes)
    tree_slot_mappings = np.full((num_groups, t_tree), -1, dtype=np.int64)
    common_prefix_blocks_by_group: list[tuple[int, ...]] = []
    shared_block_copies_by_group: list[list[tuple[int, int, int]]] = []

    for g_idx, bs in enumerate(block_sizes):
        n_cached_pages = common_prefix_len // bs
        common_prefix_blocks_by_group.append(
            tuple(cands[0].block_ids[g_idx][:n_cached_pages])
        )
        # Shared tail [0 .. u_shared) writes to req_0's physical KV slots.
        b0 = cands[0].block_ids[g_idx]
        for k in range(u_shared):
            pos = common_prefix_len + k
            p_i = pos // bs
            tree_slot_mappings[g_idx, k] = b0[p_i] * bs + (pos - p_i * bs)

        # Each branch writes to its OWN physical KV slots.
        cur = u_shared
        for b_idx, bl in enumerate(branch_lens):
            bi_blocks = cands[b_idx].block_ids[g_idx]
            for k in range(bl):
                pos = common_prefix_len + u_shared + k
                p_i = pos // bs
                tree_slot_mappings[g_idx, cur + k] = (
                    bi_blocks[p_i] * bs + (pos - p_i * bs)
                )
            cur += bl

        # Post-forward replication for any newly completed full block that
        # overlaps [common_prefix_len .. common_prefix_len + u_shared).
        copies: list[tuple[int, int, int]] = []
        if u_shared > 0:
            shared_end = common_prefix_len + u_shared
            first_new_page = common_prefix_len // bs
            last_shared_page = (shared_end - 1) // bs
            for b_idx in range(1, g_count):
                req_end = common_prefix_len + u_shared + branch_lens[b_idx]
                bi_blocks = cands[b_idx].block_ids[g_idx]
                for p_i in range(first_new_page, last_shared_page + 1):
                    page_end_pos = (p_i + 1) * bs
                    if page_end_pos > req_end:
                        # Partial block for this single-token request: never
                        # committed to prefix cache and never decoded again.
                        continue
                    src_blk = b0[p_i]
                    dst_blk = bi_blocks[p_i]
                    if src_blk == dst_blk:
                        continue
                    n_toks = min(shared_end, page_end_pos) - p_i * bs
                    copies.append((src_blk, dst_blk, n_toks))
        shared_block_copies_by_group.append(copies)

    return TreePrefillBatchPlan(
        num_non_tree_reqs=num_non_tree_reqs,
        num_tree_reqs=g_count,
        tree_token_start=tree_token_start,
        t_tree=t_tree,
        u_shared=u_shared,
        common_prefix_len=common_prefix_len,
        max_tree_seq_len=common_prefix_len + u_shared + max(branch_lens),
        tree_input_ids_np=tree_input_ids,
        tree_positions_np=tree_positions,
        branch_start_np=branch_start,
        pos_in_tree_np=pos_in_tree,
        branch_logits_indices_np=branch_logits_indices,
        packed_req_lens_np=packed_req_lens,
        tree_slot_mappings_np=tree_slot_mappings,
        common_prefix_blocks_by_group=tuple(common_prefix_blocks_by_group),
        shared_block_copies_by_group=tuple(shared_block_copies_by_group),
        unpacked_tree_tokens=unpacked_tokens,
    )


def replicate_tree_shared_blocks(
    tree_plan: TreePrefillBatchPlan,
    kv_cache_config: Any,
    kv_caches_by_layer: dict[str, torch.Tensor],
) -> None:
    """Copy any newly completed full block in [L_c .. L_c + U) from req_0's
    physical block into req_1..req_{G-1}'s physical blocks so the prefix cache
    stays bit-identical regardless of which request caches first."""
    for g_idx, copies in enumerate(tree_plan.shared_block_copies_by_group):
        if not copies:
            continue
        by_len: dict[int, tuple[list[int], list[int]]] = {}
        for src_blk, dst_blk, n_toks in copies:
            srcs, dsts = by_len.setdefault(n_toks, ([], []))
            srcs.append(src_blk)
            dsts.append(dst_blk)
        layer_names = kv_cache_config.kv_cache_groups[g_idx].layer_names
        index_cache: dict[
            tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        for layer_name in layer_names:
            cache = kv_caches_by_layer.get(layer_name)
            if cache is None or cache.ndim < 4:
                continue
            bs = int(cache.shape[2])
            for n_toks, (srcs, dsts) in by_len.items():
                key = (cache.device, n_toks)
                pair = index_cache.get(key)
                if pair is None:
                    pair = (
                        torch.tensor(srcs, dtype=torch.int64, device=cache.device),
                        torch.tensor(dsts, dtype=torch.int64, device=cache.device),
                    )
                    index_cache[key] = pair
                src_t, dst_t = pair
                if n_toks >= bs:
                    cache[dst_t] = cache[src_t]
                else:
                    cache[dst_t, :, :n_toks] = cache[src_t, :, :n_toks]

