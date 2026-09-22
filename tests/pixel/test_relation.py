"""relation.py 테스트 — 합성 표본의 정답으로 L2-8 을 검증한다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.pixel.relation import (
    adjacent_edges,
    boundary_lengths,
    confidence,
    direction_from_medians,
    load_boundary,
    nonadjacent_edges,
)

FX = Path(__file__).resolve().parents[1] / "fixtures"
need_fx = pytest.mark.skipif(
    not (FX / "toy_boundary.npz").exists(), reason="합성 표본이 없다 (feat/pixel-toy-fixture)"
)


@pytest.fixture
def toy():
    labels = np.load(FX / "toy_labels.npy")
    depth = np.load(FX / "toy_depth.npy")
    boundary = load_boundary(FX / "toy_boundary.npz")
    expected = json.loads((FX / "toy_expected.json").read_text(encoding="utf-8"))
    return labels, depth, boundary, expected


def _front(e):
    """간선에서 앞에 있는 영역 id. 방향이 정해지지 않았으면(0) 실패시킨다."""
    if e["direction"] == 1:
        return e["a"]
    if e["direction"] == -1:
        return e["b"]
    raise AssertionError(f"방향이 정해지지 않았다 (direction=0): {e['a']}-{e['b']}")


@need_fx
def test_boundary_lengths_match_fixture(toy):
    labels, _, _, exp = toy
    got = boundary_lengths(labels)
    want = {f"{r['a']}-{r['b']}": r["shared_boundary_px"] for r in exp["adjacency"]}
    assert got == want


@need_fx
def test_directions_match_intended_scene(toy):
    """장면 설계상의 앞뒤(intended_direction)와 방향이 일치해야 한다."""
    labels, depth, boundary, exp = toy
    edges = {f"{e['a']}-{e['b']}": e for e in adjacent_edges(labels, depth, boundary)}
    assert len(edges) == 14
    for key, text in exp["intended_direction"].items():
        front = int(text.split()[0])
        assert _front(edges[key]) == front, f"{key}: {text}"


@need_fx
def test_toy_cycle_is_reproduced(toy):
    """3-4-5 순환이 방향 간선에서 실제로 나와야 한다 (G1 경로 전체 검증)."""
    nx = pytest.importorskip("networkx")
    labels, depth, boundary, _ = toy
    g = nx.DiGraph()
    for e in adjacent_edges(labels, depth, boundary):
        if e["direction"] != 0:
            g.add_edge(_front(e), e["b"] if _front(e) == e["a"] else e["a"])
    sccs = [sorted(c) for c in nx.strongly_connected_components(g) if len(c) >= 2]
    assert sccs == [[3, 4, 5]]


@need_fx
def test_unmeasured_features_are_none(toy):
    labels, depth, boundary, _ = toy
    e = adjacent_edges(labels, depth, boundary)[0]
    assert e["features"]["depth_uncertainty"] is None
    assert e["features"]["t_junction"] is None
    assert e["kind"] == "adjacent"
    assert 0.0 <= e["confidence"] <= 1.0


@need_fx
def test_nonadjacent_edges(toy):
    labels, depth, boundary, _ = toy
    adj = set(boundary)
    non = nonadjacent_edges(labels, depth, adj)
    keys = {f"{e['a']}-{e['b']}" for e in non}
    assert keys.isdisjoint(adj)
    assert all(e["kind"] == "nonadjacent" and e["distance_px"] > 0 for e in non)
    # 64x64 장면은 전부 126 px 안이라 비인접 쌍 전부가 후보다
    n = int(labels.max()) + 1
    assert len(non) == n * (n - 1) // 2 - len(adj)


def test_direction_rule():
    assert direction_from_medians(0.2, 0.5, delta=0.01) == 1
    assert direction_from_medians(0.5, 0.2, delta=0.01) == -1
    assert direction_from_medians(0.300, 0.304, delta=0.01) == 0


def test_unmeasured_edge_is_none_not_zero():
    """밴드에 한쪽 화소가 없으면 depth_diff·confidence 는 None 이다 (PR #24 리뷰)."""
    labels = np.zeros((20, 20), np.int32)
    labels[:, 10:] = 1
    depth = np.full((20, 20), 0.5, np.float32)
    far_from_1 = np.array([[5, 1], [6, 1]], np.int64)  # 영역 0 안쪽, 영역 1 은 밴드 밖
    (e,) = adjacent_edges(labels, depth, {"0-1": far_from_1}, band=1)
    assert e["direction"] == 0
    assert e["confidence"] is None
    assert e["features"]["depth_diff"] is None


def test_confidence_does_not_saturate_on_typical_edges():
    """p001 의 p90 수준 간선도 0.99 밑이라 순서가 남는다 (PR #24 리뷰)."""
    assert confidence(0.065, 400) < 0.99
    assert confidence(0.0106, 99, scale=0.8) == pytest.approx(0.567, abs=0.01)
    assert confidence(0.03, 200) < confidence(0.03, 400) < confidence(0.06, 400)


def test_confidence_grows_with_depth_diff_and_length():
    assert confidence(0.0, 100) == 0.0
    assert confidence(0.1, 10) < confidence(0.1, 100) < 1.0
    assert confidence(0.01, 50) < confidence(0.1, 50)


def test_load_boundary_rejects_bad_key(tmp_path):
    np.savez(tmp_path / "b.npz", **{"5-2": np.zeros((3, 2), np.int32)})
    with pytest.raises(ValueError):
        load_boundary(tmp_path / "b.npz")
