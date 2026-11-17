"""merge.py 테스트 (L2-3, L2-4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.pixel.merge import boundary_gradient, merge_regions, sweep_tau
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


# --------------------------------------------------------------------------
# 경계 조건 (edge_max, #185)
# --------------------------------------------------------------------------


def _two_objects(color_b=(200, 40, 40)):
    """깊이가 같은 두 영역 0 · 1 (가운데에서 나뉜다). 1 의 색만 ``color_b``."""
    lab = np.zeros((20, 30), np.int32)
    lab[:, 15:] = 1
    d = np.full(lab.shape, 0.4, np.float32)
    img = np.full((*lab.shape, 3), 120, np.uint8)
    img[:, 15:] = color_b
    return lab, d, img


def test_edge_condition_off_is_unchanged():
    """edge_max 를 안 주면 사진을 줘도 깊이 범위만 본다."""
    lab, d = _three_strips()
    img = np.zeros((*lab.shape, 3), np.uint8)
    a = merge_regions(lab, d, tau=0.05)
    b = merge_regions(lab, d, tau=0.05, image=img)
    assert np.array_equal(a.labels, b.labels)
    assert a.n_blocked == b.n_blocked == 0 and a.edge_max is b.edge_max is None


def test_strong_edge_blocks_merge_of_same_depth_objects():
    lab, d, img = _two_objects()
    assert merge_regions(lab, d, tau=0.05).n_after == 1  # 깊이만 보면 합친다
    r = merge_regions(lab, d, tau=0.05, image=img, edge_max=50.0)
    check_contract(r.labels)
    assert r.n_after == 2 and r.n_blocked == 1 and r.edge_max == 50.0


def test_weak_edge_still_merges():
    lab, d, img = _two_objects(color_b=(122, 120, 120))  # 거의 같은 색
    r = merge_regions(lab, d, tau=0.05, image=img, edge_max=50.0)
    assert r.n_after == 1 and r.n_blocked == 0


def test_boundary_gradient_counts_shared_boundary():
    lab, _d, img = _two_objects()
    got = boundary_gradient(lab, img)
    assert set(got) == {(0, 1)}
    count, total = got[(0, 1)]
    assert count == 20  # 세로 경계 20 화소 쌍
    assert total / count > 50.0
    flat = np.full_like(img, 90)
    assert boundary_gradient(lab, flat)[(0, 1)][1] == 0.0


def _blocked_then_neighbour(strong_side: bool):
    """0 (위 왼쪽) · 1 (아래 왼쪽) · 2 (오른쪽 전체). 세 영역이 서로 맞닿는다.

    깊이는 0-2 가 가장 가깝고 (먼저 차례가 온다) 그다음이 0-1 이다. 사진은 회색 바탕에 0-2 경계에만
    붉은 조각이 붙어 있어 0-2 경계가 강하다. ``strong_side`` 면 1-2 경계에도 붉은 조각을 붙인다.
    """
    lab = np.zeros((20, 60), np.int32)
    lab[6:, :30] = 1
    lab[:, 30:] = 2
    d = np.full(lab.shape, 0.500, np.float32)
    d[lab == 1] = 0.488
    d[lab == 2] = 0.508
    img = np.full((*lab.shape, 3), 120, np.uint8)
    img[0:4, 26:30] = (220, 30, 30)  # 0 안쪽, 0-2 경계에 붙은 조각
    if strong_side:
        img[8:20, 26:30] = (220, 30, 30)  # 1 안쪽, 1-2 경계에 붙은 조각
    return lab, d, img


def test_blocked_pair_merges_once_its_boundary_gets_weaker():
    """막힌 쌍 0-2 는 1 이 0 에 합쳐져 경계가 길고 약해지면 다시 보고 합친다."""
    lab, d, img = _blocked_then_neighbour(strong_side=False)
    g = boundary_gradient(lab, img)
    edge_max = 100.0
    mean = {k: t / c for k, (c, t) in g.items()}
    assert mean[(0, 2)] > edge_max  # 처음에는 막힌다
    assert mean[(0, 1)] <= edge_max  # 0-1 은 합쳐진다
    joined = (g[(0, 2)][1] + g[(1, 2)][1]) / (g[(0, 2)][0] + g[(1, 2)][0])
    assert joined <= edge_max  # 0+1 과 2 의 경계는 기준 아래
    r = merge_regions(lab, d, tau=0.05, image=img, edge_max=edge_max)
    check_contract(r.labels)
    assert r.n_blocked == 1 and r.n_merges == 2  # 0-2 막힘 → 0-1 합침 → 0-2 다시 보고 합침
    assert r.n_after == 1


def test_blocked_pair_stays_blocked_if_new_boundary_is_still_strong():
    """다시 봐도 합친 경계가 기준을 넘으면 또 막는다 (막힌 횟수 2)."""
    lab, d, img = _blocked_then_neighbour(strong_side=True)
    g = boundary_gradient(lab, img)
    edge_max = 100.0
    assert g[(0, 1)][1] / g[(0, 1)][0] <= edge_max
    joined = (g[(0, 2)][1] + g[(1, 2)][1]) / (g[(0, 2)][0] + g[(1, 2)][0])
    assert joined > edge_max
    r = merge_regions(lab, d, tau=0.05, image=img, edge_max=edge_max)
    check_contract(r.labels)
    assert sorted(map(sorted, r.merged_from.values())) == [[0, 1], [2]]
    assert r.n_blocked == 2 and r.n_merges == 1


def test_edge_condition_input_errors():
    lab, d, img = _two_objects()
    with pytest.raises(ValueError, match="image"):
        merge_regions(lab, d, tau=0.05, edge_max=50.0)
    with pytest.raises(ValueError):
        merge_regions(lab, d, tau=0.05, image=img, edge_max=-1.0)
    with pytest.raises(ValueError):
        merge_regions(lab, d, tau=0.05, image=img[:, :-1], edge_max=50.0)
    with pytest.raises(ValueError):
        merge_regions(lab, d, tau=0.05, image=img.astype(np.float32), edge_max=50.0)
