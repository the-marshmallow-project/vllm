# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q-only Gemma 4 MTP drafting in steps that mix decoding requests with
zero-output and one-token requests, on a tiny random-weight target and drafter.

Each proposal runs twice: once on every row, as with the compact Q-only draft
switched off, and once as served on poisoned buffers. Decoding rows must get
the same drafts from both, and skipped rows none.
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


def _poison(speculator) -> None:
    """Fill the buffers the drafter rewrites each step with values a step does
    not leave there, so a proposal cannot pass on a previous one's."""
    buffers = speculator.input_buffers
    for tensor, value in (
        (buffers.input_ids, 5),
        (buffers.positions, 7),
        (buffers.seq_lens, 9),
        (buffers.query_start_loc, 0),
        (speculator.hidden_states, 3.0),
        (speculator.sample_src_positions, 7),
        (speculator.idx_mapping, -1),
        (speculator.compact_row_indices, 0),
        (speculator.draft_tokens, 13),
        (speculator.lookup_drafts, 13),
        (speculator.full_batch_drafts, 13),
    ):
        tensor.fill_(value)


def _record_drafts(worker, records: list, shapes: list) -> None:
    """Draft each step on every row first, then, on poisoned buffers, as
    served. With the switch off the drafter runs unrecorded."""
    speculator = worker.model_runner.speculator
    assert speculator.q_only_draft and speculator.skip_prefill_draft
    propose = speculator.propose
    compact = speculator.propose_for_active_requests
    active_rows: list[list[int]] = []

    def recording_compact(input_batch, rows, *args, **kwargs):
        active_rows.append(rows.tolist())
        return compact(input_batch, rows, *args, **kwargs)

    def recording_propose(input_batch, *args, **kwargs):
        if not kwargs.get("dummy_run") and not kwargs.get("is_profile"):
            num_reqs = input_batch.num_reqs
            shapes.append(
                [
                    (req_id.split("#")[0], int(tokens))
                    for req_id, tokens in zip(
                        input_batch.req_ids[:num_reqs],
                        input_batch.num_scheduled_tokens[:num_reqs],
                    )
                ]
            )
        if (
            kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or not speculator.compact_q_only_draft
        ):
            return propose(input_batch, *args, **kwargs)
        speculator.compact_q_only_draft = False
        try:
            whole_batch = propose(input_batch, *args, **kwargs).clone()
        finally:
            speculator.compact_q_only_draft = True
        _poison(speculator)
        calls = len(active_rows)
        served = propose(input_batch, *args, **kwargs)
        records.append(
            {
                "req_ids": list(input_batch.req_ids[: input_batch.num_reqs]),
                "whole_batch": whole_batch.cpu(),
                "served": served.clone().cpu(),
                "active_rows": active_rows[-1] if len(active_rows) > calls else None,
            }
        )
        return served

    speculator.propose_for_active_requests = recording_compact
    speculator.propose = recording_propose


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    target, draft = _write_models(tmp_path_factory.mktemp("gemma4_tiny"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        mp.setenv("VLLM_SERVER_DEV_MODE", "1")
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


def _serve(engine, suffix: str) -> dict[str, list[int]]:
    """Decoding requests, joined by a warm-up, a one-token request and a
    decoding request whose longer prompt sorts it behind both."""
    decode = SamplingParams(
        temperature=0.0, max_tokens=40, ignore_eos=True, detokenize=False
    )
    for i in range(3):
        engine.add_request(f"decode{i}#{suffix}", _prompt(i, 48 + 8 * i), decode)
    for _ in range(2):
        engine.step()
    engine.add_request(
        f"warmup#{suffix}",
        _prompt(10, 80),
        SamplingParams(max_tokens=1, prefill_only=True, detokenize=False),
    )
    engine.add_request(
        f"single#{suffix}",
        _prompt(11, 72),
        SamplingParams(temperature=0.0, max_tokens=1, detokenize=False),
    )
    engine.add_request(f"decode3#{suffix}", _prompt(12, 120), decode)
    # Reply-first scheduling holds a warm-up back for its holdback (1 s off
    # B200/H200) while replies run; the engine runs in this thread.
    time.sleep(1.1)
    outputs = {}
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                outputs[output.request_id.split("#")[0]] = list(
                    output.outputs[0].token_ids
                )
    return outputs


def test_compact_switch_needs_dev_mode(monkeypatch):
    import vllm.envs as envs
    from vllm.v1.worker.gpu_worker import Worker

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", False, raising=False)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        Worker.set_compact_q_only_draft(None, False)


def test_decoding_rows_keep_their_drafts_and_skipped_rows_get_none(engine):
    engine.collective_rpc(_randomize)
    engine.reset_prefix_cache()
    records: list[dict] = []
    shapes: list[list] = []
    engine.collective_rpc(_record_drafts, args=(records, shapes))
    compacting = _serve(engine, "a")
    compacting_shapes, shapes[:] = shapes[:], []

    skipped_in_mixed_steps = set()
    decode_tokens = set()
    for record in records:
        decoding = [row.startswith("decode") for row in record["req_ids"]]
        rows = [i for i, is_decoding in enumerate(decoding) if is_decoding]
        if rows and len(rows) < len(decoding):
            assert record["active_rows"] == rows, record["req_ids"]
        for i, row in enumerate(record["req_ids"]):
            if decoding[i]:
                assert torch.equal(record["served"][i], record["whole_batch"][i]), row
                decode_tokens.update(record["served"][i].tolist())
            elif any(decoding):
                assert not record["served"][i].any(), row
                skipped_in_mixed_steps.add(row[:6])
    steps = [[row[:7] for row in r["req_ids"]] for r in records]
    assert skipped_in_mixed_steps == {"warmup", "single"}, steps
    # Some step drafted rows that are not a prefix of the batch.
    assert any(
        r["active_rows"] and r["active_rows"] != list(range(len(r["active_rows"])))
        for r in records
    ), steps
    assert len(decode_tokens) > 4, decode_tokens

    # Drafting every row, which leaves the target's block tables alone, gives
    # the same outputs: nothing reads the tables the compact drafter rewrote.
    assert engine.collective_rpc("set_compact_q_only_draft", args=(False,)) == [
        {"compact_q_only_draft": False, "applies_from_recorder_step": None}
    ]
    num_records = len(records)
    engine.reset_prefix_cache()
    try:
        whole_batch = _serve(engine, "b")
    finally:
        engine.collective_rpc("set_compact_q_only_draft", args=(True,))
    assert len(records) == num_records
    assert compacting_shapes == shapes
    assert compacting == whole_batch
    assert len(compacting) == 6
