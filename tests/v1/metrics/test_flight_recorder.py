# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.v1.metrics import flight_recorder
from vllm.v1.metrics.flight_recorder import (
    GPU_NONE,
    GPU_PENDING,
    GPU_TIMED,
    REQUEST_COLUMNS,
    SKIP_BLOCKED,
    SKIP_RF_HOLDBACK,
    STEP_COLUMNS,
    FlightRecorder,
)


class FakeClock:
    def __init__(self):
        self.now_ms = 0.0
        self.completed_ms = 0.0  # the GPU has run up to here


class FakeEvent:
    """CUDA event stand-in: records the clock, completes when the GPU passes it."""

    clock: FakeClock

    def __init__(self, enable_timing=False):
        self.at_ms = None

    def record(self, stream=None):
        self.at_ms = self.clock.now_ms
        self.clock.now_ms += 1.0

    def query(self):
        return self.at_ms is not None and self.at_ms <= self.clock.completed_ms

    def elapsed_time(self, end):
        assert self.query() and end.query(), "elapsed_time on an unfinished event"
        return end.at_ms - self.at_ms


def fake_torch(clock):
    event = type("Event", (FakeEvent,), {"clock": clock})
    return SimpleNamespace(
        cuda=SimpleNamespace(Event=event, current_stream=lambda: "stream")
    )


def make_request(req_id, prompt, computed, *, prefill_only=False, max_tokens=64):
    return SimpleNamespace(
        request_id=req_id,
        prefill_only=prefill_only,
        max_tokens=max_tokens,
        num_prompt_tokens=prompt,
        num_computed_tokens=computed,
        num_output_tokens=0,
        num_preemptions=0,
        arrival_time=1000.0,
        status=SimpleNamespace(name="FINISHED_STOPPED"),
        prefill_stats=SimpleNamespace(
            num_local_cached_tokens=prompt // 2, num_external_cached_tokens=16
        ),
    )


class FakeScheduler:
    def __init__(self):
        self.requests = {}
        self.running = []
        self.waiting = []
        self.kv_holding_waiting = []
        self.async_kv_waiting = []
        self.reply_first = True
        self.reply_first_prefill_slots = 4
        self.reply_first_holdback_s = 0.2
        self.reply_first_warmup_tokens = 1536
        self.max_num_scheduled_tokens = 4096
        self.block_pool = SimpleNamespace(
            num_gpu_blocks=1000,
            get_num_free_blocks=lambda: 123,
            flight_evictions=None,
        )
        self.kv_cache_manager = SimpleNamespace(block_pool=self.block_pool)
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=SimpleNamespace(sliding_window=1024, block_size=16),
                    layer_names=["a", "b"],
                ),
                SimpleNamespace(
                    kv_cache_spec=SimpleNamespace(block_size=16), layer_names=["c"]
                ),
            ]
        )
        self.outputs = []
        self.during_schedule = None

    def get_request_counts(self):
        return len(self.running), len(self.waiting)

    def add_request(self, request):
        self.requests[request.request_id] = request

    def _preempt_request(self, request):
        pass

    def schedule(self):
        scheduler_output = self.outputs.pop(0)
        if self.during_schedule is not None:
            self.during_schedule()
        # As `_update_after_schedule` does.
        for req_id, num in scheduler_output.num_scheduled_tokens.items():
            self.requests[req_id].num_computed_tokens += num
        return scheduler_output

    def update_from_output(self, scheduler_output, model_runner_output):
        spec = SimpleNamespace(
            num_drafts=2, num_draft_tokens=30, num_accepted_tokens=11
        )
        stats = SimpleNamespace(kv_cache_usage=0.5, spec_decoding_stats=spec)
        return {0: SimpleNamespace(scheduler_stats=stats)}


class FakeEngine:
    def __init__(self):
        self.scheduler = FakeScheduler()
        self.model_executor = SimpleNamespace(
            execute_model=lambda scheduler_output, non_block=False: "future",
            sample_tokens=lambda grammar_output, non_block=False: "future",
        )
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=64, max_num_batched_tokens=4096, async_scheduling=True
            )
        )
        self.handled = []

    def _wait_for_output(self, future):
        self._handle_client_request("ADD", "req")
        return "output"

    def _handle_client_request(self, request_type, request):
        self.handled.append(request_type)


def scheduler_output(num_scheduled_tokens, spec=None):
    return SimpleNamespace(
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
        scheduled_spec_decode_tokens=spec or {},
    )


def col(row, name):
    return row[STEP_COLUMNS.index(name)]


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_FLIGHT_RECORDER_DIR", str(tmp_path))
    recorder = FlightRecorder()
    engine = FakeEngine()
    recorder.attach_engine(engine)
    for request in (
        make_request("reply", prompt=100, computed=100),
        make_request("warm", prompt=4000, computed=0, prefill_only=True),
        make_request("safety", prompt=50, computed=0, max_tokens=1),
    ):
        engine.scheduler.add_request(request)
    yield recorder, engine
    if recorder._sidecar is not None:
        recorder._sidecar.kill()
        recorder._sidecar.wait()


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_FLIGHT_RECORDER", raising=False)
    monkeypatch.setattr(flight_recorder, "_checked", False)
    monkeypatch.setattr(flight_recorder, "_recorder", None)
    assert flight_recorder.get() is None
    assert flight_recorder.drain() is None
    assert flight_recorder.set_active(False) is None


def test_two_steps_in_flight(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    so1 = scheduler_output(
        {"reply": 16, "warm": 1536, "safety": 50}, {"reply": [1] * 15}
    )
    so2 = scheduler_output({"reply": 16})
    scheduler.outputs = [so1, so2]

    # Async scheduling: step 2 is scheduled and launched before step 1's
    # output is processed.
    for so in (scheduler.schedule(), scheduler.schedule()):
        engine.model_executor.execute_model(so, non_block=True)
        engine.model_executor.sample_tokens(None, non_block=True)
    for so in (so1, so2):
        engine._wait_for_output("future")
        scheduler.update_from_output(so, None)

    rows = recorder.drain()["steps"]
    assert [col(r, "step") for r in rows] == [0, 1]
    first = rows[0]
    assert col(first, "reqs") == 3
    assert col(first, "tokens") == 1602
    assert col(first, "decode_reqs") == 1  # the reply was past its prompt
    assert col(first, "prefill_reqs") == 2
    assert col(first, "prefill_tokens") == 1586
    assert col(first, "spec_tokens") == 15
    assert (col(first, "reply_reqs"), col(first, "warmup_reqs")) == (1, 1)
    assert (col(first, "short_reqs"), col(first, "short_tokens")) == (1, 50)
    assert col(first, "budget_left") == 4096 - 1602
    assert col(first, "kv_free_blocks") == 123
    assert col(first, "kv_evicted") == [0, 0]
    assert col(first, "spec_accepted") == 11
    assert col(first, "kv_usage") == 0.5
    assert col(first, "wait_inputs") == 1
    for name in ("cpu_execute_us", "cpu_sample_us", "cpu_wait_us", "cpu_update_us"):
        assert col(first, name) > 0, name
    assert col(first, "gpu") == GPU_NONE  # no model runner hooks in this test
    assert engine.handled == ["ADD", "ADD"]
    assert recorder.hooks["schedule"] == 2 and recorder.hooks["update"] == 2
    cost = recorder.drain()["cost_ns"]
    assert cost["schedule"] > 0 and cost["update"] > 0 and cost["wrappers"] > 0


def test_gpu_timing_harvests_without_blocking(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    clock = FakeClock()
    recorder._torch = fake_torch(clock)
    recorder._free_events = [recorder._new_event_set() for _ in range(3)]

    def run_step(so):
        recorder.gpu_begin(so)
        recorder.gpu_forward_start(SimpleNamespace(name="FULL"), 32)
        recorder.gpu_forward_end()
        recorder.gpu_sample_end()
        recorder.gpu_end()

    outputs = [scheduler_output({"reply": 16}) for _ in range(3)]
    scheduler.outputs = list(outputs)
    for so in outputs:
        scheduler.schedule()
        run_step(so)
        clock.now_ms += 10.0  # a gap before the next step's first event
        scheduler.update_from_output(so, None)

    # The GPU hasn't finished anything: rows stay until their events complete,
    # and nothing waits for them.
    drained = recorder.drain()
    assert drained["steps"] == []
    assert recorder._rows[0][STEP_COLUMNS.index("gpu")] == GPU_PENDING

    clock.completed_ms = clock.now_ms
    rows = recorder.drain()["steps"]
    assert [col(r, "gpu") for r in rows] == [GPU_TIMED] * 3
    assert col(rows[0], "gpu_gap_us") is None
    assert col(rows[1], "gpu_gap_us") == pytest.approx(11_000)  # 10 ms + 1 tick
    assert col(rows[1], "gpu_forward_us") == pytest.approx(1_000)
    assert col(rows[1], "cg_mode") == "FULL"
    assert col(rows[1], "padded_tokens") == 32
    # Three sets in the pool: the last stays held as the next gap's start.
    assert len(recorder._free_events) == 2


def test_cancel_and_pool_exhaustion(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    clock = FakeClock()
    recorder._torch = fake_torch(clock)
    recorder._free_events = []
    so = scheduler_output({"reply": 16})
    scheduler.outputs = [so]
    scheduler.schedule()
    recorder.gpu_begin(so)
    assert recorder._pending[id(so)][STEP_COLUMNS.index("gpu")] == "skipped"
    assert recorder.hooks["gpu_no_free_events"] == 1

    recorder._free_events = [recorder._new_event_set()]
    recorder.gpu_begin(so)
    recorder.gpu_cancel()
    assert recorder._pending[id(so)][STEP_COLUMNS.index("gpu")] == GPU_NONE
    assert len(recorder._free_events) == 1


def test_request_rows_and_skips(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    so = scheduler_output({"warm": 1536})
    scheduler.outputs = [so]
    warm = scheduler.requests["warm"]

    def skips():
        recorder.on_skip(warm, SKIP_RF_HOLDBACK)
        recorder.on_skip(warm, SKIP_RF_HOLDBACK)
        recorder.on_skip(scheduler.requests["safety"], SKIP_BLOCKED)

    scheduler.during_schedule = skips
    scheduler.schedule()
    scheduler.update_from_output(so, None)
    recorder.on_request_freed(warm)

    drained = recorder.drain()
    step = drained["steps"][0]
    assert col(step, "skip_rf_holdback") == 2
    assert col(step, "skip_blocked") == 1
    (row,) = drained["requests"]
    request = dict(zip(REQUEST_COLUMNS, row))
    assert request["kind"] == "warmup"
    assert request["local_cached_tokens"] == 2000
    assert request["external_cached_tokens"] == 16
    assert request["computed_tokens"] == 4000 - 2000 - 16
    assert request["skip_rf_holdback"] == 2
    assert request["scheduled_steps"] == 1 and request["prefill_steps"] == 1
    assert request["t_added"] <= request["t_first_scheduled"] <= request["t_finished"]


def test_evictions_counted_per_group(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    evictions = scheduler.block_pool.flight_evictions
    assert evictions is recorder.evictions
    evictions[1] += 3
    evictions[0] += 1
    so = scheduler_output({"reply": 16})
    scheduler.outputs = [so]
    scheduler.schedule()
    scheduler.update_from_output(so, None)
    assert col(recorder.drain()["steps"][0], "kv_evicted") == [1, 3]
    assert evictions[:2] == [0, 0]


def test_errors_turn_recording_off(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    so = scheduler_output({"reply": 16})
    scheduler.outputs = [so]
    scheduler.get_request_counts = None  # not callable: the hook fails
    assert scheduler.schedule() is so
    assert recorder.active is False
    # Wrappers pass straight through once off.
    assert (
        scheduler.update_from_output(so, None)[0].scheduler_stats.kv_cache_usage == 0.5
    )


def test_paused_recorder_records_nothing(setup):
    recorder, engine = setup
    scheduler = engine.scheduler
    recorder.active = False
    so = scheduler_output({"reply": 16})
    scheduler.outputs = [so]
    scheduler.schedule()
    scheduler.update_from_output(so, None)
    recorder.active = True
    assert recorder.drain()["steps"] == []


def test_sidecar_lines_are_read_once_and_only_when_complete(setup):
    recorder, _ = setup
    recorder._sidecar.kill()
    recorder._sidecar.wait()
    with open(recorder._sidecar_path, "w") as sidecar:
        sidecar.write('{"t": 1}\n{"t": 2}\n{"t"')
    assert recorder.drain()["sidecar"] == [{"t": 1}, {"t": 2}]
    with open(recorder._sidecar_path, "a") as sidecar:
        sidecar.write(": 3}\n")
    assert recorder.drain()["sidecar"] == [{"t": 3}]
    assert recorder.drain()["sidecar"] == []


def test_drain_reads_finished_copies_and_keeps_pending_ones(setup):
    recorder, _ = setup
    clock = FakeClock()
    torch = fake_torch(clock)
    done_start, done_end = torch.cuda.Event(), torch.cuda.Event()
    done_start.record()
    done_end.record()
    clock.completed_ms = clock.now_ms
    late_start, late_end = torch.cuda.Event(), torch.cuda.Event()
    late_start.record()
    late_end.record()
    recorder.on_copy(True, 8, done_start, done_end)
    recorder.on_copy(False, 2, late_start, late_end)

    drained = recorder.drain()
    assert [row[1:] for row in drained["copies"]] == [[1, 8, 1000.0]]
    assert drained["cost_ns"]["drain"] > 0
    clock.completed_ms = clock.now_ms
    assert [row[1:] for row in recorder.drain()["copies"]] == [[0, 2, 1000.0]]
