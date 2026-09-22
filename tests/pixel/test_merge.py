"""merge.py 테스트 (L2-3, L2-4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.pixel.merge import merge_regions, sweep_tau
from paper_theater.pixel.segment import check_contract


def _three_strips():
    """0·1 은 같은 평평한 깊이(합쳐야 함), 2 는 깊이가 크게 변한다."""
    lab = np.zeros((20, 30), np.int32)
    lab[:, 10:20] = 1
    lab[:, 20:] = 2
    d = np.full(lab.shape, 0.30, np.float32)
    d[:, 20:] = np.linspace(0.3, 0.9, 20, dtype=np.float32)[:, None]
    return lab, d


def test_flat_neighbours_merge_and_varied_region_stays():
    lab, d = _three_strips()
    r = merge_regions(lab, d, tau=0.05)
    check_contract(r.labels)
    assert r.n_before == 3 and r.n_after == 2
    assert r.labels[0, 0] == r.labels[0, 15], "같은 깊이의 0·1 은 합쳐져야 한다"
    assert r.labels[0, 25] != r.labels[0, 0]
    assert sorted(i for v in r.merged_from.values() for i in v) == [0, 1, 2]


def test_tau_zero_merges_nothing_and_large_tau_merges_all():
    lab, d = _three_strips()
    assert merge_regions(lab, d, tau=-1).n_after == 3
    assert merge_regions(lab, d, tau=1.0).n_after == 1


def test_sweep_is_monotone():
    lab, d = _three_strips()
    counts = [r.n_after for r in sweep_tau(lab, d, (0.0, 0.05, 0.3, 1.0))]
    assert counts == sorted(counts, reverse=True)


def test_size_mismatch():
    with pytest.raises(ValueError):
        merge_regions(np.zeros((4, 4), np.int32), np.zeros((5, 5), np.float32), 0.1)


def test_non_finite_tau_rejected():
    lab, d = _three_strips()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            merge_regions(lab, d, tau=bad)


def test_toy_fixture_small_tau_keeps_cycle_regions():
    fx = Path(__file__).resolve().parents[1] / "fixtures"
    if not (fx / "toy_labels.npy").exists():
        pytest.skip("합성 표본 없음")
    lab, d = np.load(fx / "toy_labels.npy"), np.load(fx / "toy_depth.npy")
    r = merge_regions(lab, d, tau=0.02)
    check_contract(r.labels)
    # 손바닥(3)은 내부 깊이 범위가 커서 누구와도 합쳐지지 않는다 — 순환의 원인이 남는다
    groups = [set(v) for v in r.merged_from.values()]
    assert {3} in groups
