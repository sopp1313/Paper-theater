"""g3_supports.py 테스트 — 정답을 아는 합성 장면으로만 단언한다.

실제 사진에는 "이 조각이 떠 있다" 는 정답이 없다. 여기서 검사하는 것은
**세는 방법이 정의대로인가** 뿐이다. 정의 자체가 맞는지는 사람이 판단한다
(스크립트 머리말 참고).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "g3_supports", ROOT / "scripts" / "gates" / "g3_supports.py"
)
g3 = importlib.util.module_from_spec(_spec)
sys.modules["g3_supports"] = g3
_spec.loader.exec_module(g3)


def _edge(a_id: int, b_id: int, direction: int, length_px: int = 100) -> dict:
    return {
        "a": a_id,
        "b": b_id,
        "direction": direction,
        "features": {"boundary_len_px": length_px},
    }


# ---------------------------------------------------------------------------
# 층 나누기
# ---------------------------------------------------------------------------


def test_chain_becomes_one_layer_each():
    """0 이 1 을, 1 이 2 를 가리면 층은 0 · 1 · 2 다."""
    layers = g3.compute_layers([_edge(0, 1, 1), _edge(1, 2, 1)], [0, 1, 2])
    assert layers == {0: 0, 1: 1, 2: 2}


def test_longest_path_decides_the_level():
    """두 경로가 있으면 **긴 쪽**이 층을 정한다. 짧은 쪽으로 정하면 간선을 어긴다."""
    edges = [_edge(0, 1, 1), _edge(1, 3, 1), _edge(0, 2, 1), _edge(2, 3, 1), _edge(1, 2, 1)]
    layers = g3.compute_layers(edges, [0, 1, 2, 3])
    assert layers == {0: 0, 1: 1, 2: 2, 3: 3}


def test_a_cycle_shares_one_layer():
    """순환 안에서는 앞뒤를 못 정한다. 같은 층에 둘 수밖에 없다."""
    edges = [_edge(0, 1, 1), _edge(1, 2, 1), _edge(2, 0, 1), _edge(2, 3, 1)]
    layers = g3.compute_layers(edges, [0, 1, 2, 3])
    assert layers[0] == layers[1] == layers[2]
    assert layers[3] > layers[0]


def test_undecided_edges_do_not_split_layers():
    """**미정 간선은 층을 가르지 못한다.**

    그래서 방향이 하나도 안 잡힌 영역은 전부 0 층에 몰린다. 이 쏠림이
    고립 성분을 부풀릴 수 있어 `무관계` 열로 따로 보고한다.
    """
    layers = g3.compute_layers([_edge(0, 1, 0), _edge(1, 2, 0)], [0, 1, 2])
    assert layers == {0: 0, 1: 0, 2: 0}


# ---------------------------------------------------------------------------
# 조각과 지지대
# ---------------------------------------------------------------------------


def test_one_piece_needs_no_support():
    """이어진 한 덩어리는 뜨지 않는다. 지지대가 필요 없다."""
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    pieces = g3._find_piece_rims(mask)
    assert len(pieces) == 1
    assert g3.compute_support_len_px(pieces) == 0.0


def test_diagonal_touch_is_two_pieces():
    """4-연결로 센다. 대각선으로만 닿은 것은 **두 조각**이다.

    종이는 대각선 한 점으로 붙어 있지 못한다. L1-6 출력 계약도 4-연결이다.
    """
    mask = np.zeros((10, 10), bool)
    mask[2:4, 2:4] = True
    mask[4:6, 4:6] = True
    assert len(g3._find_piece_rims(mask)) == 2


def test_support_length_is_the_gap_between_pieces():
    """지지대 길이는 두 조각 사이 최단 직선거리다."""
    mask = np.zeros((10, 30), bool)
    mask[4:6, 0:5] = True  # x = 0..4
    mask[4:6, 12:17] = True  # x = 12..16  → 틈은 12 - 4 = 8
    pieces = g3._find_piece_rims(mask)
    assert len(pieces) == 2
    assert g3.compute_support_len_px(pieces) == pytest.approx(8.0)


def test_three_pieces_are_joined_by_two_supports():
    """조각 c 개는 지지대 c-1 개다. 최소 신장 트리라 **가장 가까운 것끼리** 붙는다.

    0..4 · 12..16 · 24..28 이면 8 + 8 = 16 이다. 양 끝을 직접 이으면 20 인데
    그 간선은 트리에 들어가면 안 된다.
    """
    mask = np.zeros((10, 40), bool)
    for x0 in (0, 12, 24):
        mask[4:6, x0 : x0 + 5] = True
    pieces = g3._find_piece_rims(mask)
    assert len(pieces) == 3
    assert g3.compute_support_len_px(pieces) == pytest.approx(16.0)


def test_min_gap_is_exact_on_large_pieces():
    """**큰 조각에서도 정확해야 한다.**

    전에는 조각에서 화소 3000 개를 뽑아 거리를 쟀다. 여기서는 두 덩어리가
    각각 3600 px 이고, 가장 가까운 짝은 **가시 하나의 끝**뿐이다. 표본을
    뽑으면 그 한 화소가 빠져 거리가 4 대신 20 으로 나온다. 지지대가 길어지면
    가시성이 부풀고, 기준 5 % 근처에서 판정이 뒤집힌다.
    """
    mask = np.zeros((70, 150), bool)
    mask[5:65, 5:65] = True  # 3600 px
    mask[5:65, 85:145] = True  # 3600 px  → 덩어리끼리는 20 px 떨어져 있다
    mask[34:35, 65:82] = True  # 가시. 끝이 81, 오른쪽 덩어리가 85 → 틈 4
    pieces = g3._find_piece_rims(mask)
    assert len(pieces) == 2
    assert min(len(rim) for rim in pieces) > 200, "가장자리만 남겨도 표본보다 크게 잡았다"
    assert g3.compute_support_len_px(pieces) == pytest.approx(4.0)


def test_pieces_returns_rim_pixels_only():
    """조각은 가장자리 화소만 돌려준다. 최단거리 짝은 반드시 가장자리에 있다."""
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True  # 100 px, 테두리 36 px
    (rim,) = g3._find_piece_rims(mask)
    assert len(rim) == 36


# ---------------------------------------------------------------------------
# 관통 — 정답을 아는 장면
# ---------------------------------------------------------------------------


@pytest.fixture
def two_layers():
    """왼쪽 띠가 가깝고 오른쪽이 멀다. 층 둘, 각 층 한 조각. 뜨는 것이 없다."""
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    depth = np.full((40, 40), 0.80, np.float32)
    depth[:, :20] = 0.20
    return labels, depth


def test_two_clean_layers_have_no_isolated_piece(two_layers):
    labels, depth = two_layers
    stats = g3.compute_support_stats(labels, depth, g3._build_boundary_dict(labels))
    assert stats["num_layers"] == 2
    assert stats["num_pieces"] == 2
    assert stats["num_isolated"] == 0
    assert stats["support_len_px"] == 0.0
    assert stats["visibility"] == 0.0


def test_a_split_layer_produces_one_isolated_piece():
    """같은 깊이의 두 조각이 떨어져 있으면 고립 성분 1 개, 지지대 1 개다.

    가운데 가까운 기둥을 두고 양옆을 같은 먼 깊이로 둔다. 양옆은 같은 층에
    들어가는데 4-연결로는 안 이어진다 — 종이 한 장으로 자르면 한쪽이 뜬다.
    """
    labels = np.zeros((40, 60), np.int32)
    labels[:, 20:40] = 1  # 가운데 기둥
    labels[:, 40:] = 2  # 오른쪽
    depth = np.full((40, 60), 0.80, np.float32)
    depth[:, 20:40] = 0.20  # 기둥만 가깝다
    stats = g3.compute_support_stats(labels, depth, g3._build_boundary_dict(labels))
    assert stats["num_layers"] == 2
    assert stats["num_pieces"] == 3  # 앞 층 1 조각 + 뒤 층 2 조각
    assert stats["num_isolated"] == 1
    assert stats["support_len_px"] == pytest.approx(21.0)  # 0..19 와 40..59 사이 틈
    assert stats["visibility"] > 0


def test_unanchored_regions_are_counted_and_land_in_layer_zero():
    """방향이 하나도 안 잡히면 층이 하나뿐이고 무관계 수가 영역 수와 같다."""
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    depth = np.full((40, 40), 0.50, np.float32)  # 깊이 차가 없다 → 전부 미정
    stats = g3.compute_support_stats(labels, depth, g3._build_boundary_dict(labels))
    assert stats["num_undecided"] == stats["num_edges"]
    assert stats["num_unanchored"] == stats["num_regions"] == 2
    assert stats["num_layers"] == 1
    assert stats["occlusion_len_px"] == 0
    assert (
        stats["visibility"] is None
    ), "가림 경계가 0 이면 비율을 낼 수 없다. 0 이라고 쓰면 안 된다"


def test_criteria_are_the_ones_in_gates_md():
    """기준은 docs/gates.md 에 고정돼 있다. 코드가 마음대로 바꾸면 안 된다."""
    assert g3.MIN_ISOLATED == 3.0
    assert g3.MAX_VISIBILITY == 0.05


def _row(support_len_px: float, occlusion_len_px: float, adjacent_len_px: float) -> dict:
    return {
        "support_len_px": support_len_px,
        "occlusion_len_px": occlusion_len_px,
        "adjacent_len_px": adjacent_len_px,
    }


def test_overall_visibility_is_none_when_no_occlusion_boundary():
    """여러 장을 합쳐도 가림 경계가 0 이면 0.0 이 아니라 None 이다.

    한 장짜리 값과 같은 규칙이다. 0.0 으로 적으면 "재 보니 0" 과 "잴 수 없음" 이
    JSON 에서 구분되지 않는다.
    """
    visibility, visibility_all = g3.compute_overall_visibility([_row(10.0, 0, 0)])
    assert visibility is None
    assert visibility_all is None


def test_overall_visibility_sums_before_dividing():
    """장마다 나눈 뒤 평균하지 않고, 길이를 모두 더한 뒤 나눈다."""
    visibility, visibility_all = g3.compute_overall_visibility(
        [_row(10.0, 100, 200), _row(30.0, 300, 400)]
    )
    assert visibility == pytest.approx(40 / 400)
    assert visibility_all == pytest.approx(40 / 600)
