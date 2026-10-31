"""순환 처리의 분할 선택지 (Y6-5): 후보, 비용, 적용, 그리디 · 정확해 양쪽.

담당: 이예은 · 작업 항목: Y6-5.
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.graph.acyclic import (
    _delete_min_w,
    _restore_harmless,
    contract_merge_groups,
    resolve_cycles,
)
from paper_theater.graph.acyclic_ilp import resolve_cycles_ilp, resolve_cycles_with
from paper_theater.graph.acyclic_split import (
    SplitInput,
    greedy_delete,
    split_candidates,
)
from paper_theater.graph.cycles import cyclic_components, is_dag, scope_graph
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1

# p049 는 분할을 고르는 성분이 있고, p054 는 후보가 있어도 삭제가 싸다
SPLITS = "p049_object_cc0"
KEEPS = "p054_portrait_cc0"


def fixture(image_id: str):
    fx = load_fixture_v1(image_id, "all")
    with np.load(FIXTURE_V1_DIR / image_id / "depth.npz") as z:
        depth = z["depth"]
    return fx, SplitInput(fx.labels, depth)


def solvers():
    return [("greedy", resolve_cycles), ("ilp", resolve_cycles_ilp)]


# ---------------------------------------------------------------------------
# 후보 · 삭제 풀이
# ---------------------------------------------------------------------------


def test_candidates_are_wide_regions_largest_first():
    g = RegionGraph(10, 10, "t")
    gap = CFG.pixel.split_min_depth_gap
    # (id, 면적, 깊이 범위)
    for rid, area, spread in [
        (0, 50, 0.3),
        (1, 80, gap / 2),
        (2, 80, 0.2),
        (3, 20, 0.5),
        (4, 80, 0.4),
    ]:
        g.add_vertex(Vertex(rid, 0.5, area, 0.5 - spread / 2, 0.5 + spread / 2, False))
    # 1 은 범위가 τ 아래라 빠진다. 면적이 같으면 id 순
    assert split_candidates(g, [0, 1, 2, 3, 4], 10) == [2, 4, 0, 3]
    assert split_candidates(g, [0, 1, 2, 3, 4], 2) == [2, 4]
    assert split_candidates(g, [3, 1], 10) == [3]
    assert split_candidates(g, [0, 2], 0) == []
    with pytest.raises(ValueError):
        split_candidates(g, [0], -1)


def test_greedy_delete_is_the_greedy_rule():
    import networkx as nx

    inside = nx.DiGraph([(0, 1), (1, 2), (2, 0), (1, 0)])
    w = {(0, 1): 3.0, (1, 2): 1.0, (2, 0): 2.0, (1, 0): 5.0}
    work = nx.DiGraph(inside)
    want = _restore_harmless(work, _delete_min_w(work, dict(w)), dict(w))
    got = greedy_delete(inside, w)
    assert list(got.deleted) == want
    assert got.cost == pytest.approx(sum(w[e] for e in want))
    assert got.lower_bound is None and got.proven is None
    assert nx.is_directed_acyclic_graph(nx.restricted_view(inside, [], got.deleted))


# ---------------------------------------------------------------------------
# 판정 표본에서
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "solve"), solvers())
def test_split_is_chosen_only_when_cheaper(name, solve):
    fx, split = fixture(SPLITS)
    _, plain = solve(fx.graph, "all")
    out, res = solve(fx.graph, "all", split=split)
    assert res.method == name
    assert res.splits  # p049 는 분할을 고른다
    assert res.total_cost < plain.total_cost
    for comp, before in zip(res.components, plain.components, strict=True):
        assert comp.members == before.members
        assert comp.delete_cost == pytest.approx(before.delete_cost)
        assert comp.merge_cost == pytest.approx(before.merge_cost)
        if comp.choice == "split":
            assert comp.split_cost < before.cost
            assert comp.split_region in comp.members
            assert comp.pieces[0] == comp.split_region and len(comp.pieces) >= 2
        else:
            assert comp.choice == before.choice and comp.deleted == before.deleted
            assert comp.split_cost is None or comp.split_cost >= before.cost
    # 남은 순환이 없다 — 병합 그룹을 축약하면 DAG
    assert res.unresolved == ()
    assert is_dag(scope_graph(contract_merge_groups(out, res.merge_groups), "all"))


@pytest.mark.parametrize(("name", "solve"), solvers())
def test_split_rewrites_labels_and_graph_consistently(name, solve):
    fx, split = fixture(SPLITS)
    labels_before = fx.labels.copy()
    out, res = solve(fx.graph, "all", split=split)
    assert np.array_equal(fx.labels, labels_before)  # 입력은 그대로
    labels = res.labels
    assert labels.shape == fx.labels.shape
    assert {int(x) for x in np.unique(labels)} == {v.region_id for v in out.vertices}
    changed = labels != fx.labels
    for region, pieces in res.splits:
        # 조각을 합치면 원래 영역이고, 조각의 split_from 은 원래 영역이다
        assert np.array_equal(np.isin(labels, pieces), fx.labels == region)
        for p in pieces:
            assert out.nx.nodes[p]["vertex"].split_from == region
    assert set(fx.labels[changed].tolist()) <= {
        r for r, _ in res.splits
    }  # 바뀐 화소는 자른 영역 안뿐
    # 분할 비용 = λ_s · 절단선 + 지운 간선 w
    w = {(e.u, e.v): e.w for e in out.edges}
    for comp in res.components:
        if comp.choice == "split":
            want = CFG.optimization.seam_weight * comp.cut_len + sum(
                w[e] for e in comp.deleted
            )
            assert comp.split_cost == pytest.approx(want)
            for e in comp.deleted:
                assert (e[0], e[1]) in w and not out.nx.has_edge(*e)
    assert sorted(res.deleted) == sorted(e for c in res.components for e in c.deleted)
    assert res.total_cost == pytest.approx(sum(c.cost for c in res.components))


def test_exact_split_records_bounds():
    fx, split = fixture(SPLITS)
    _, res = resolve_cycles_ilp(fx.graph, "all", split=split)
    for comp in res.components:
        assert comp.lower_bound is not None and comp.lower_bound <= comp.cost + 1e-6
        if comp.proven:
            assert comp.cost == pytest.approx(comp.lower_bound)
    _, greedy = resolve_cycles(fx.graph, "all", split=split)
    assert all(c.lower_bound is None and c.proven is None for c in greedy.components)


@pytest.mark.parametrize(("name", "solve"), solvers())
def test_nothing_changes_when_no_split_is_cheaper(name, solve):
    fx, split = fixture(KEEPS)
    plain_out, plain = solve(fx.graph, "all")
    out, res = solve(fx.graph, "all", split=split)
    assert res.splits == ()
    assert any(c.split_region is not None for c in res.components)  # 후보는 봤다
    assert [c.choice for c in res.components] == [c.choice for c in plain.components]
    assert res.deleted == plain.deleted and res.total_cost == pytest.approx(
        plain.total_cost
    )
    assert out.vertices == plain_out.vertices and out.edges == plain_out.edges
    assert np.array_equal(res.labels, fx.labels)


def test_no_candidates_is_the_same_as_no_split():
    fx, split = fixture(SPLITS)
    none = SplitInput(split.labels, split.depth, max_candidates=0)
    plain_out, plain = resolve_cycles(fx.graph, "all")
    out, res = resolve_cycles(fx.graph, "all", split=none)
    assert res == plain  # labels 는 비교에서 빠진다
    assert out.edges == plain_out.edges
    assert plain.labels is None and np.array_equal(res.labels, fx.labels)


def test_split_is_deterministic_and_reachable_by_method_name():
    fx, split = fixture(SPLITS)
    a_out, a = resolve_cycles_with("greedy", fx.graph, "all", split=split)
    b_out, b = resolve_cycles(fx.graph, "all", split=split)
    assert a == b and a_out.edges == b_out.edges
    assert np.array_equal(a.labels, b.labels)


def test_split_input_must_match_the_graph():
    fx, split = fixture(SPLITS)
    with pytest.raises(ValueError, match="크기"):
        resolve_cycles(fx.graph, split=SplitInput(split.labels[:-1], split.depth[:-1]))
    with pytest.raises(ValueError, match="크기"):
        resolve_cycles(fx.graph, split=SplitInput(split.labels, split.depth[:, :-1]))
    _, res = resolve_cycles(fx.graph, "all")
    if res.merge_groups:  # 축약한 그래프는 라벨맵과 정점이 다르다
        contracted = contract_merge_groups(fx.graph, res.merge_groups)
        with pytest.raises(ValueError, match="정점"):
            resolve_cycles(contracted, split=split)


def test_split_leaves_dags_alone():
    g = RegionGraph(4, 2, "t")
    g.add_vertex(Vertex(0, 0.2, 4, 0.0, 0.5, True))
    g.add_vertex(Vertex(1, 0.8, 4, 0.6, 1.0, True))
    g.add_edge(Edge(0, 1, 1.0, "adj", 2))
    labels = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], np.int32)
    depth = np.array([[0.0, 0.5, 0.6, 1.0]] * 2, np.float32)
    out, res = resolve_cycles(g, split=SplitInput(labels, depth))
    assert res.components == () and res.deleted == () and res.splits == ()
    assert out.edges == g.edges and cyclic_components(scope_graph(out, "all")) == []
