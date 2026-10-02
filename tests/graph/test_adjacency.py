from __future__ import annotations

import time

import numpy as np
import pytest

from paper_theater.graph.adjacency import Adjacency, boundary_pixels, build_adjacency
from paper_theater.graph.synth import (
    grid_labelmap,
    split_label_map,
    stripe_labelmap,
    voronoi_labelmap,
)

H, W, ROWS, COLS = 100, 100, 5, 5


@pytest.fixture(scope="module")
def grid() -> tuple[np.ndarray, Adjacency]:
    lm = grid_labelmap(H, W, ROWS, COLS)
    return lm, build_adjacency(lm)


@pytest.fixture(scope="module")
def voronoi() -> tuple[np.ndarray, Adjacency]:
    lm = voronoi_labelmap(120, 90, 25, seed=3)
    return lm, build_adjacency(lm)


# ---- 격자: 해석적 정답 ----


def test_grid_pair_count(grid):
    _, adj = grid
    assert len(adj.pairs) == ROWS * (COLS - 1) + (ROWS - 1) * COLS


def test_grid_boundary_lengths(grid):
    _, adj = grid
    for r in range(ROWS):
        for c in range(COLS):
            a = r * COLS + c
            if c + 1 < COLS:  # 가로 이웃: 세로 이음매 길이 = 블록 높이
                assert adj.pairs[(a, a + 1)] == H // ROWS == 20
            if r + 1 < ROWS:  # 세로 이웃: 가로 이음매 길이 = 블록 너비
                assert adj.pairs[(a, a + COLS)] == W // COLS == 20


def test_grid_diagonals_not_adjacent(grid):
    _, adj = grid
    for r in range(ROWS - 1):
        for c in range(COLS):
            a = r * COLS + c
            for d in (a + COLS - 1, a + COLS + 1):
                if d // COLS == r + 1:  # 다음 행 안에 있는 대각 이웃만
                    assert (min(a, d), max(a, d)) not in adj.pairs


def test_grid_areas(grid):
    _, adj = grid
    assert len(adj.stats) == ROWS * COLS
    assert all(s.area == (H // ROWS) * (W // COLS) == 400 for s in adj.stats.values())


def test_grid_touches_frame_only_on_border(grid):
    _, adj = grid
    for r in range(ROWS):
        for c in range(COLS):
            on_border = r in (0, ROWS - 1) or c in (0, COLS - 1)
            assert adj.stats[r * COLS + c].touches_frame is on_border


@pytest.mark.parametrize("args", [(100, 100, 3, 5), (100, 100, 5, 3), (10, 10, 0, 2)])
def test_grid_indivisible_raises(args):
    with pytest.raises(ValueError):
        grid_labelmap(*args)


# ---- 줄무늬 ----


def test_stripes_with_one_pixel_width():
    adj = build_adjacency(stripe_labelmap(20, [1, 3, 1, 5]))
    assert adj.pairs == {(0, 1): 20, (1, 2): 20, (2, 3): 20}
    assert {i: s.area for i, s in adj.stats.items()} == {0: 20, 1: 60, 2: 20, 3: 100}


# ---- 보로노이: 불변식 ----


def test_voronoi_keys_ordered(voronoi):
    _, adj = voronoi
    assert adj.pairs and all(a < b for a, b in adj.pairs)


def test_voronoi_total_boundary(voronoi):
    lm, adj = voronoi
    hb = lm[:, :-1] != lm[:, 1:]
    vb = lm[:-1, :] != lm[1:, :]
    assert sum(adj.pairs.values()) == int(hb.sum() + vb.sum())


def test_voronoi_stats_cover_all_labels(voronoi):
    lm, adj = voronoi
    assert set(adj.stats) == set(np.unique(lm).tolist())


def test_voronoi_areas_sum_to_frame(voronoi):
    lm, adj = voronoi
    assert sum(s.area for s in adj.stats.values()) == lm.shape[0] * lm.shape[1]
    assert (adj.height, adj.width) == lm.shape


def test_voronoi_reproducible():
    a = voronoi_labelmap(60, 80, 12, seed=7)
    b = voronoi_labelmap(60, 80, 12, seed=7)
    assert a.dtype == np.int32
    assert np.array_equal(a, b)
    assert not np.array_equal(a, voronoi_labelmap(60, 80, 12, seed=8))


# ---- 엣지 케이스 ----


def test_single_region():
    adj = build_adjacency(np.full((4, 6), 9, dtype=np.int32))
    assert adj.pairs == {}
    assert len(adj.stats) == 1
    assert adj.stats[9].area == 24 and adj.stats[9].touches_frame
    assert boundary_pixels(np.full((4, 6), 9, dtype=np.int32)) == {}


def test_split_region_counts_as_one():
    lm = split_label_map()
    adj = build_adjacency(lm)
    assert set(adj.stats) == {0, 1}  # 끊긴 두 덩어리도 라벨 0 하나로 센다
    assert adj.stats[0].area == 20 and adj.stats[1].area == 5
    assert adj.pairs == {(0, 1): 10}  # 라벨 1 의 양옆 5행 × 2쪽


def test_sparse_labels_not_assumed_contiguous():
    lm = np.array([[5, 5, 1000], [5, 7, 1000]], dtype=np.int64)
    adj = build_adjacency(lm)
    assert set(adj.stats) == {5, 7, 1000}
    assert adj.pairs == {(5, 7): 2, (5, 1000): 1, (7, 1000): 1}


def test_invalid_input_raises():
    with pytest.raises(ValueError):
        build_adjacency(np.array([[0, -1], [0, 0]]))
    with pytest.raises(ValueError):
        build_adjacency(np.zeros(5, dtype=np.int32))
    with pytest.raises(ValueError):
        build_adjacency(np.zeros((2, 2), dtype=np.float32))


# ---- 경계 좌표 ----


@pytest.mark.parametrize("which", ["grid", "voronoi"])
def test_boundary_pixels(which, request):
    lm, adj = request.getfixturevalue(which)
    bp = boundary_pixels(lm)
    assert set(bp) == set(adj.pairs)
    for (a, b), xy in bp.items():
        assert xy.dtype == np.int32 and xy.shape == (adj.pairs[(a, b)], 4)
        ra, ca, rb, cb = xy.T
        assert (lm[ra, ca] == a).all()
        assert (lm[rb, cb] == b).all()
        assert (np.abs(ra - rb) + np.abs(ca - cb) == 1).all()
        assert len(np.unique(xy, axis=0)) == len(xy)


# ---- 성능 ----


def test_build_adjacency_speed():
    lm = voronoi_labelmap(1000, 1000, 300)
    t0 = time.perf_counter()
    build_adjacency(lm)
    assert time.perf_counter() - t0 < 2.0


def test_boundary_by_key_matches_toy_fixture():
    """relation 이 받는 꼴의 경계가 tests/fixtures/toy_boundary.npz 와 화소 단위로 같다.

    다르면 간선 수와 경계 길이가 달라져 G1 숫자가 통째로 흔들린다.
    """
    from pathlib import Path

    from paper_theater.graph.adjacency import boundary_by_key

    fix = Path(__file__).resolve().parents[1] / "fixtures"
    got = boundary_by_key(np.load(fix / "toy_labels.npy"))
    want = np.load(fix / "toy_boundary.npz")
    assert set(got) == set(want.files)
    for key in want.files:
        theirs = np.unique(want[key].astype(np.int32), axis=0)
        assert got[key].dtype == np.int32
        assert np.array_equal(got[key], theirs), key
