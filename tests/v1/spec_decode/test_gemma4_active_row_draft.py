# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q-only Gemma 4 MTP drafting in steps that mix decoding requests with
zero-output and one-token requests, on a tiny random-weight target and drafter.

Each proposal runs twice: once on the whole batch, as the drafter did before it
skipped rows, and once as served. Decoding rows must get the same drafts from
both, and skipped rows none.
"""

import json
import time

import pytest
import torch

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.engine.llm_engine import LLMEngine

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

VOCAB = 1024
ROPE = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
}


def _text_config(**overrides) -> dict:
    return {
        "model_type": "gemma4_text",
        "vocab_size": VOCAB,
        "vocab_size_per_layer_input": 0,
        "hidden_size_per_layer_input": 0,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_global_key_value_heads": 1,
        "global_head_dim": 128,
        "attention_k_eq_v": True,
        "sliding_window": 64,
        "max_position_embeddings": 4096,
        "final_logit_softcapping": 30.0,
        "rope_parameters": ROPE,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        **overrides,
    }


def _write_models(root) -> tuple[str, str]:
    target = root / "target"
    draft = root / "draft"
    target.mkdir()
    draft.mkdir()
    target_config = _text_config(
        architectures=["Gemma4ForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=6,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
    )
    draft_config = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 256,
        "use_ordered_embeddings": False,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        "text_config": _text_config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_kv_shared_layers=2,
            layer_types=["sliding_attention", "full_attention"],
        ),
    }
    (target / "config.json").write_text(json.dumps(target_config))
    (draft / "config.json").write_text(json.dumps(draft_config))
    return str(target), str(draft)


@torch.no_grad()
def _randomize(worker) -> None:
    """Replace the dummy loader's near-zero weights so drafts differ by row."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    runner = worker.model_runner
    seen = set()
    for model in (runner.model, runner.speculator.model):
        tensors = list(model.named_parameters()) + [
            (name, buffer)
            for name, buffer in model.named_buffers()
            if name.endswith("layer_scalar")
        ]
        for _, tensor in tensors:
            if not tensor.is_floating_point() or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            if tensor.dim() < 2:
                tensor.fill_(1.0)
            else:
                values = torch.randn(
                    tensor.shape, generator=generator, device=tensor.device
                )
                tensor.copy_(values * tensor.shape[-1] ** -0.5)


def _record_drafts(worker, records: list) -> None:
    """Draft each step on the whole batch first, then as served."""
    speculator = worker.model_runner.speculator
    assert speculator.q_only_draft and speculator.skip_prefill_draft
    propose = speculator.propose
    compact = speculator.propose_for_active_requests
    compacted: list[int] = []

    def counting_compact(input_batch, active_rows, *args, **kwargs):
        compacted.append(len(active_rows))
        return compact(input_batch, active_rows, *args, **kwargs)

    def recording_propose(input_batch, *args, **kwargs):
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return propose(input_batch, *args, **kwargs)
        speculator.skip_prefill_draft = False
        try:
            whole_batch = propose(input_batch, *args, **kwargs).clone()
        finally:
            speculator.skip_prefill_draft = True
        calls = len(compacted)
        served = propose(input_batch, *args, **kwargs)
        records.append(
            {
                "req_ids": list(input_batch.req_ids[: input_batch.num_reqs]),
                "whole_batch": whole_batch.cpu(),
                "served": served.clone().cpu(),
                "compacted": len(compacted) > calls,
            }
        )
        return served

    speculator.propose_for_active_requests = counting_compact
    speculator.propose = recording_propose


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    target, draft = _write_models(tmp_path_factory.mktemp("gemma4_tiny"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=target,
                load_format="dummy",
                skip_tokenizer_init=True,
                dtype="bfloat16",
                max_model_len=1024,
                max_num_seqs=8,
                gpu_memory_utilization=0.5,
                enable_prefix_caching=True,
                speculative_config={
                    "method": "mtp",
                    "model": draft,
                    "num_speculative_tokens": 15,
                    "draft_sample_method": "greedy",
                    "enable_adaptive_verification": False,
                },
            )
        )
        yield engine
        del engine
    torch.cuda.empty_cache()


def _prompt(seed: int, length: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(3, VOCAB, (length,), generator=generator)
    return {"prompt_token_ids": tokens.tolist()}


def test_decoding_rows_keep_their_drafts_and_skipped_rows_get_none(engine):
    engine.collective_rpc(_randomize)
    engine.reset_prefix_cache()
    records: list[dict] = []
    engine.collective_rpc(_record_drafts, args=(records,))

    decode = SamplingParams(
        temperature=0.0, max_tokens=40, ignore_eos=True, detokenize=False
    )
    for i in range(3):
        engine.add_request(f"decode{i}", _prompt(i, 48 + 8 * i), decode)
    for _ in range(2):
        engine.step()
    engine.add_request(
        "warmup",
        _prompt(10, 80),
        SamplingParams(max_tokens=1, prefill_only=True, detokenize=False),
    )
    engine.add_request(
        "single", _prompt(11, 72), SamplingParams(max_tokens=1, detokenize=False)
    )
    # Reply-first scheduling holds a warm-up back for its holdback (1 s off
    # B200/H200) while replies run; the engine runs in this thread.
    time.sleep(1.1)
    while engine.has_unfinished_requests():
        engine.step()

    skipped_in_mixed_steps = set()
    decode_tokens = set()
    for record in records:
        decoding = [row.startswith("decode") for row in record["req_ids"]]
        for i, row in enumerate(record["req_ids"]):
            if decoding[i]:
                assert torch.equal(record["served"][i], record["whole_batch"][i]), row
                decode_tokens.update(record["served"][i].tolist())
            elif any(decoding):
                assert record["compacted"], record["req_ids"]
                assert not record["served"][i].any(), row
                skipped_in_mixed_steps.add(row[:6])
    steps = [[row[:6] for row in r["req_ids"]] for r in records]
    assert skipped_in_mixed_steps == {"warmup", "single"}, steps
    assert len(decode_tokens) > 4, decode_tokens
