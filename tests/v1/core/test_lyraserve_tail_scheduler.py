# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
    assert not scheduler.use_dynamic_priority
    assert scheduler.use_pressure_admission
    assert scheduler.use_z_feedback
    assert scheduler.waiting.pop_request() is first
    assert scheduler.waiting.pop_request() is second


def test_baseline_policy_set_matches_design_document() -> None:
    assert {policy.value for policy in SchedulingPolicy} == {
        "fcfs",
        "priority",
        "sjf",
        "pressure_only",
        "concur_aimd",
        "reactive_preemption",
        "lyraserve_tail",
    }


def test_sjf_uses_oracle_job_length_and_aging() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="sjf",
        max_model_len=4096,
        baseline_sjf_aging_seconds=30.0,
    )
    short, long = create_requests(2, num_tokens=32)
    short.max_tokens = 16
    long.max_tokens = 1024
    short.arrival_time = long.arrival_time = 100.0

    assert scheduler._scheduler_priority(short, 100.0) < (
        scheduler._scheduler_priority(long, 100.0)
    )
    long.arrival_time = 0.0
    assert scheduler._scheduler_priority(long, 100.0) == 0.0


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


def test_a_group_signals_share_admission_framework() -> None:
    expected_signals = {
        "instantaneous_utilization": 0.5,
        "instantaneous_debt": 0.25,
        "ema_utilization": 0.4,
    }
    for source, expected in expected_signals.items():
        scheduler = create_scheduler(
            model=MODEL,
            policy="pressure_only",
            num_blocks=101,
            block_size=16,
            baseline_signal_source=source,
        )
        scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)
        scheduler.recompute_arrival_tokens = 600
        scheduler.recomputed_tokens = 200
        scheduler.ema_kv_usage = 0.4

        assert scheduler.use_signal_admission
        assert not scheduler.use_z_feedback
        assert scheduler._normalized_admission_signal() == pytest.approx(expected)


def test_a_group_uses_identical_divisive_tightening() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="pressure_only",
        num_blocks=101,
        block_size=16,
        lyraserve_tail_admission_upper_ratio=0.8,
        lyraserve_tail_z_gain=1.0,
        baseline_signal_source="instantaneous_utilization",
    )
    scheduler.kv_cache_manager.block_pool.get_usage = Mock(return_value=0.5)
    scheduler._estimate_running_growth_demand_blocks = Mock(return_value=0)

    # upper = 0.8 / (1 + 0.5) = 0.533..., so one new block still fits.
    assert scheduler._pressure_admission_permits(16)


def test_ema_utilization_updates_with_memory() -> None:
    scheduler = create_scheduler(
        model=MODEL,
        policy="pressure_only",
        baseline_signal_source="ema_utilization",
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


def test_reactive_preemption_selects_lowest_kv_occupancy() -> None:
    scheduler = create_scheduler(model=MODEL, policy="reactive_preemption")
    small, large = create_requests(2)
    scheduler.running = [large, small]
    scheduler._request_allocated_block_count = Mock(
        side_effect=lambda request: 2 if request is small else 10
    )

    assert scheduler._select_capacity_preemption_victim() is small
    assert not scheduler.use_pressure_admission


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
