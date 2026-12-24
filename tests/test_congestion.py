"""Tests for ECN marking and DCQCN congestion control."""

import pytest

from simulator.congestion import check_ecn, dcqcn_adjust
from simulator.gpu import Flow


def test_ecn_below_threshold():
    """No ECN mark when queue is under 50%."""
    assert not check_ecn(queue_depth=49, capacity=100)


def test_ecn_at_threshold():
    """ECN marks at exactly 50% utilization."""
    assert check_ecn(queue_depth=50, capacity=100)


def test_ecn_above_threshold():
    """ECN marks above 50% utilization."""
    assert check_ecn(queue_depth=51, capacity=100)


def test_ecn_zero_capacity():
    """No ECN mark when capacity is zero (edge case)."""
    assert not check_ecn(queue_depth=0, capacity=0)


def test_dcqcn_decrease_on_ecn():
    """Rate should decrease multiplicatively on ECN."""
    flow = Flow(flow_id=0, src_gpu=0, dst_gpu=1, rate=10.0, base_rate=10.0)
    dcqcn_adjust(flow, ecn_marked=True)
    assert flow.rate == 5.0
    assert flow.ecn_count == 1


@pytest.mark.parametrize("base_rate, recovered", [(10.0, 5.5), (20.0, 6.0)])
def test_dcqcn_increase_without_ecn(base_rate, recovered):
    """One unmarked tick restores 5% of the base rate."""
    flow = Flow(flow_id=0, src_gpu=0, dst_gpu=1, rate=5.0, base_rate=base_rate)
    dcqcn_adjust(flow, ecn_marked=False)
    assert flow.rate == recovered
    assert flow.ecn_count == 0


def test_dcqcn_no_exceed_base_rate():
    """Rate should not exceed the base rate during recovery."""
    flow = Flow(flow_id=0, src_gpu=0, dst_gpu=1, rate=9.8, base_rate=10.0)
    dcqcn_adjust(flow, ecn_marked=False)
    assert flow.rate == 10.0


@pytest.mark.parametrize("base_rate, floor", [(10.0, 0.5), (20.0, 1.0)])
def test_dcqcn_min_rate_floor(base_rate, floor):
    """A marked flow already at 5% of its base rate stays there."""
    flow = Flow(flow_id=0, src_gpu=0, dst_gpu=1, rate=floor, base_rate=base_rate)
    dcqcn_adjust(flow, ecn_marked=True)
    assert flow.rate == floor
    assert flow.ecn_count == 1


def test_dcqcn_repeated_ecn():
    """Multiple ECN events should converge the rate toward the floor."""
    flow = Flow(flow_id=0, src_gpu=0, dst_gpu=1, rate=10.0, base_rate=10.0)
    for _ in range(20):
        dcqcn_adjust(flow, ecn_marked=True)
    assert flow.rate == 0.5
    assert flow.ecn_count == 20
