# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from unittest.mock import Mock

import pytest

from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test
MODEL = "Qwen/Qwen3-0.6B"


def test_tail_full_keeps_fcfs_order_and_uses_z_admission() -> None:
    scheduler = create_scheduler(model=MODEL, policy="lyraserve_tail")
    first, second = create_requests(2, num_tokens=32)
    first.arrival_time = 100.0
    second.arrival_time = 99.0
    first.priority = 100
    second.priority = -100

    scheduler.add_request(first)
    scheduler.add_request(second)

    assert scheduler.policy == SchedulingPolicy.LYRASERVE_TAIL
    assert scheduler.use_pressure_admission
    assert scheduler.use_z_feedback
    assert scheduler.waiting.pop_request() is first
    assert scheduler.waiting.pop_request() is second


def test_baseline_policy_set_matches_design_document() -> None:
    assert {policy.value for policy in SchedulingPolicy} == {
        "fcfs",
        "priority",
        "static_threshold",
        "ema_utilization",
        "concur_aimd",
        "oracle_rate_limited",
        "lyraserve_tail",
    }


def test_full_z_signal_tightens_shared_admission() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        num_blocks=101,
        block_size=16,
        max_num_batched_tokens=160,
        lyraserve_tail_admission_upper_ratio=0.8,
        lyraserve_tail_z_gain=1.0,
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)
    scheduler._estimate_running_growth_demand_blocks = Mock(return_value=0)

    scheduler.recompute_virtual_queue = 0.0
    assert scheduler._pressure_admission_permits(16)

    scheduler.recompute_virtual_queue = 1600.0
    assert not scheduler._pressure_admission_permits(16)


def test_pressure_admission_projects_new_work_in_tokens() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="static_threshold",
        num_blocks=101,
        block_size=16,
        lyraserve_tail_admission_upper_ratio=0.8,
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.795)

    # One token fits. Rounding it up to a full 16-token block would reject it.
    assert scheduler._pressure_admission_permits(1)
    assert not scheduler._pressure_admission_permits(16)


def test_memory_pressure_horizon_uses_expected_decode_growth() -> None:
    scheduler = create_scheduler(model=MODEL, block_size=16)
    requests = create_requests(13, num_tokens=32)
    for request in requests:
        request.status = RequestStatus.RUNNING
        request.num_computed_tokens = request.num_prompt_tokens
    scheduler.running.extend(requests)
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks = Mock(return_value=81)

    free_blocks, growth_blocks_per_step, memory_horizon_steps = (
        scheduler._memory_pressure_horizon()
    )

    assert free_blocks == 81
    assert growth_blocks_per_step == pytest.approx(13 / 16)
    assert memory_horizon_steps == pytest.approx(81 / (13 / 16))


def test_memory_pressure_horizon_counts_only_remaining_prefill() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        block_size=16,
        max_num_batched_tokens=128,
        long_prefill_token_threshold=64,
    )
    prefill, decode = create_requests(2, num_tokens=256)
    prefill.status = RequestStatus.RUNNING
    prefill.num_cached_tokens = 96
    prefill.num_computed_tokens = 128
    decode.status = RequestStatus.RUNNING
    decode.num_computed_tokens = decode.num_prompt_tokens
    scheduler.running.extend([prefill, decode])
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks = Mock(return_value=65)

    free_blocks, growth_blocks_per_step, memory_horizon_steps = (
        scheduler._memory_pressure_horizon()
    )

    # The cached prefix is already included in num_computed_tokens. The next
    # prefill chunk contributes 64 tokens and decode contributes one token.
    assert free_blocks == 65
    assert growth_blocks_per_step == pytest.approx(65 / 16)
    assert memory_horizon_steps == pytest.approx(16)


def test_memory_pressure_horizon_is_infinite_without_growth() -> None:
    scheduler = create_scheduler(model=MODEL)
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks = Mock(return_value=123)

    free_blocks, growth_blocks_per_step, memory_horizon_steps = (
        scheduler._memory_pressure_horizon()
    )

    assert free_blocks == 123
    assert growth_blocks_per_step == 0.0
    assert math.isinf(memory_horizon_steps)


def test_current_admission_threshold_reports_z_tightening_and_floor() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        num_blocks=101,
        block_size=16,
        max_num_batched_tokens=160,
        lyraserve_tail_admission_upper_ratio=0.8,
        lyraserve_tail_z_gain=1.0,
    )

    scheduler.recompute_virtual_queue = 0.0
    assert scheduler._current_admission_threshold() == pytest.approx(0.8)

    scheduler.recompute_virtual_queue = 1600.0
    assert scheduler._current_admission_threshold() == pytest.approx(0.4)

    scheduler.recompute_virtual_queue = 1e12
    assert scheduler._current_admission_threshold() == pytest.approx(0.1)


def test_hybrid_kv_groups_use_logical_token_capacity() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        num_blocks=182,
        block_size=544,
        num_kv_cache_groups=4,
        max_num_batched_tokens=2048,
        lyraserve_tail_admission_upper_ratio=0.95,
        lyraserve_tail_z_gain=1.0,
    )

    assert scheduler.total_kv_blocks == 45
    assert scheduler.total_kv_blocks * scheduler.block_size == 24_480

    scheduler.recompute_virtual_queue = 4087.9
    assert scheduler._current_admission_threshold() == pytest.approx(0.814060536476255)


def test_pressure_admission_rejection_preserves_fcfs_head() -> None:
    scheduler = create_scheduler(model=MODEL, policy="lyraserve_tail")
    first, second = create_requests(2, num_tokens=32)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler._pressure_admission_permits = Mock(return_value=False)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {}
    assert list(scheduler.waiting) == [first, second]
    assert scheduler._pressure_admission_permits.call_count == 1
    assert scheduler.pressure_admission_deferrals == 1


def test_no_z_keeps_static_admission_threshold() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        num_blocks=101,
        block_size=16,
        lyraserve_tail_admission_upper_ratio=0.8,
        lyraserve_tail_variant="no_z",
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)
    scheduler._estimate_running_growth_demand_blocks = Mock(return_value=0)
    scheduler.recompute_virtual_queue = 1600.0

    assert not scheduler.use_z_feedback
    assert scheduler._pressure_admission_permits(16)


def test_no_admission_disables_full_gate() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        lyraserve_tail_variant="no_admission",
    )

    assert not scheduler.use_pressure_admission


def test_z_feedback_preserves_admission_liveness() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        num_blocks=101,
        block_size=16,
        max_num_batched_tokens=160,
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.0)
    scheduler._estimate_running_growth_demand_blocks = Mock(return_value=0)
    scheduler.recompute_virtual_queue = 1e12

    assert scheduler._pressure_admission_permits(160)


def test_ema_utilization_uses_divisive_tightening() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="ema_utilization",
        num_blocks=101,
        block_size=16,
        lyraserve_tail_admission_upper_ratio=0.8,
        lyraserve_tail_z_gain=1.0,
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)
    scheduler._estimate_running_growth_demand_blocks = Mock(return_value=0)
    scheduler.ema_kv_usage = 0.5

    # upper = 0.8 / (1 + 0.5) = 0.533..., so one new block still fits.
    assert scheduler._pressure_admission_permits(16)


def test_ema_utilization_updates_with_memory() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="ema_utilization",
        baseline_ema_alpha=0.25,
    )
    usage = Mock(return_value=0.8)
    scheduler.kv_cache_manager.block_pool.get_usage = usage

    scheduler._update_baseline_controllers()
    assert scheduler.ema_kv_usage == pytest.approx(0.8)

    usage.return_value = 0.4
    scheduler._update_baseline_controllers()
    assert scheduler.ema_kv_usage == pytest.approx(0.7)


def test_aimd_window_uses_utilization_feedback() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="concur_aimd",
        max_num_seqs=8,
        baseline_aimd_additive_increase=1,
        baseline_aimd_multiplicative_decrease=0.5,
    )
    usage = Mock(return_value=0.95)
    scheduler.kv_cache_manager.block_pool.get_usage = usage

    scheduler._update_baseline_controllers()
    assert scheduler.aimd_concurrency_window == 4

    usage.return_value = 0.5
    scheduler._update_baseline_controllers()
    assert scheduler.aimd_concurrency_window == 5


def test_static_threshold_does_not_consume_a_feedback_signal() -> None:
    scheduler = create_scheduler(model=MODEL, policy="static_threshold")

    assert scheduler.use_static_admission
    assert not scheduler.use_ema_admission
    assert scheduler._normalized_admission_signal() == 0.0


def test_oracle_budget_reserves_running_lifetime_growth() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="oracle_rate_limited",
        block_size=16,
        max_model_len=4096,
    )
    first, second = create_requests(2, num_tokens=32)
    first.max_tokens = 128
    second.max_tokens = 16
    scheduler.running = [first, second]
    scheduler._request_allocated_block_count = Mock(
        side_effect=lambda request: 4 if request is first else 2
    )
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks = Mock(return_value=20)

    expected_reserved = (
        scheduler._oracle_peak_blocks(first)
        - 4
        + scheduler._oracle_peak_blocks(second)
        - 2
    )
    assert scheduler._oracle_admission_budget_blocks() == 20 - expected_reserved


def test_oracle_rejection_preserves_fcfs_head() -> None:
    scheduler = create_scheduler(model=MODEL, policy="oracle_rate_limited")
    first, second = create_requests(2, num_tokens=32)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler._oracle_admission_budget_blocks = Mock(return_value=1)
    scheduler._oracle_peak_blocks = Mock(
        side_effect=lambda request: 2 if request is first else 1
    )

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {}
    assert list(scheduler.waiting) == [first, second]
    assert scheduler._oracle_peak_blocks.call_count == 1
    assert scheduler.pressure_admission_deferrals == 1


def test_oracle_admission_decrements_lifetime_budget() -> None:
    scheduler = create_scheduler(model=MODEL, policy="oracle_rate_limited")
    first, second = create_requests(2, num_tokens=32)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler._oracle_admission_budget_blocks = Mock(return_value=3)
    scheduler._oracle_peak_blocks = Mock(return_value=2)

    output = scheduler.schedule()

    assert set(output.num_scheduled_tokens) == {first.request_id}
    assert list(scheduler.waiting) == [second]
    assert scheduler.pressure_admission_deferrals == 1


def test_bidkv_selects_high_recovery_low_disruption_victim() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        capacity_preemption_policy="bidkv",
        baseline_bidkv_sustain_seconds=0.0,
    )
    cheap, expensive = create_requests(2, num_tokens=32)
    cheap.num_computed_tokens = 16
    expensive.num_computed_tokens = 256
    scheduler.running = [cheap, expensive]
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.9)
    scheduler._request_allocated_block_count = Mock(
        side_effect=lambda request: 8 if request is cheap else 10
    )

    assert scheduler._select_capacity_preemption_victim() is cheap


def test_bidkv_falls_back_to_native_victim_below_pressure() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        capacity_preemption_policy="bidkv",
        baseline_bidkv_sustain_seconds=0.0,
    )
    first, second = create_requests(2)
    scheduler.running = [first, second]
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)

    assert scheduler._select_capacity_preemption_victim() is second


def test_bidkv_requires_sustained_pressure_and_honors_cooldown() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        capacity_preemption_policy="bidkv",
        baseline_bidkv_sustain_seconds=0.1,
        baseline_bidkv_cooldown_seconds=1.5,
    )
    usage = Mock(return_value=0.9)
    scheduler.kv_cache_manager.block_pool.get_usage = usage

    assert not scheduler._bidkv_under_pressure(10.0)
    assert not scheduler._bidkv_under_pressure(10.05)
    assert scheduler._bidkv_under_pressure(10.11)

    usage.return_value = 0.5
    assert scheduler._bidkv_under_pressure(11.0)
    assert not scheduler._bidkv_under_pressure(11.62)


def test_full_capacity_preemption_keeps_native_lifo() -> None:
    scheduler = create_scheduler(model=MODEL, policy="lyraserve_tail")
    first, second = create_requests(2)
    scheduler.running = [first, second]

    assert scheduler._select_capacity_preemption_victim() is second


def test_tail_deferred_restore_matches_073313_reverse_order() -> None:
    first, second, third = create_requests(3)
    waiting = create_request_queue(SchedulingPolicy.LYRASERVE_TAIL)
    skipped = create_request_queue(SchedulingPolicy.LYRASERVE_TAIL)
    for request in (first, second, third):
        waiting.add_request(request)

    skipped.prepend_request(waiting.pop_request())
    skipped.prepend_request(waiting.pop_request())
    waiting.prepend_requests(skipped)

    assert list(waiting) == [second, first, third]


def test_frontier_accounting_separates_recompute_from_useful_progress() -> None:
    scheduler = create_scheduler(model=MODEL, policy="lyraserve_tail")
    (request,) = create_requests(1)
    request.recompute_frontier = 100

    scheduler._record_scheduled_progress(request, 40)
    request.num_computed_tokens += 40
    scheduler._record_scheduled_progress(request, 80)

    assert scheduler.recomputed_tokens == 100
    assert scheduler.useful_progress_tokens == 20
    assert request.recompute_frontier == 120


def test_recompute_virtual_queue_tracks_ratio_violation() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="lyraserve_tail",
        lyraserve_tail_z_drain_ratio=0.1,
    )
    scheduler.recompute_arrival_tokens = 30
    scheduler.useful_progress_tokens = 100

    scheduler._update_recompute_virtual_queue()
    assert scheduler.recompute_virtual_queue == pytest.approx(20.0)

    scheduler.useful_progress_tokens = 300
    scheduler._update_recompute_virtual_queue()
    assert scheduler.recompute_virtual_queue == 0.0


def test_recompute_accounting_across_repeated_preemption() -> None:
    scheduler = create_scheduler(model=MODEL, policy="lyraserve_tail")
    (request,) = create_requests(1)
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = 100
    request.recompute_frontier = 100

    scheduler._preempt_request(request, 1.0)
    scheduler.waiting.remove_request(request)
    request.status = RequestStatus.RUNNING
    scheduler._record_scheduled_progress(request, 40)
    request.num_computed_tokens = 40
    scheduler._preempt_request(request, 2.0)
    scheduler.waiting.remove_request(request)
    request.status = RequestStatus.RUNNING
    scheduler._record_scheduled_progress(request, 100)

    assert scheduler.recompute_arrival_tokens == 140
    assert scheduler.recomputed_tokens == 140
    assert scheduler.useful_progress_tokens == 0
