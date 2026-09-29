"""relation.py 테스트 — 합성 표본의 정답으로 L2-8 을 검증한다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.pixel.relation import (
    BoundaryLengthsMissing,
    adjacent_edges,
    boundary_lengths,
    confidence,
    direction_from_medians,
    load_boundary,
    load_boundary_lengths,
    load_boundary_sides,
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


# --------------------------------------------------------------------------
# CSR 형식 boundary.npz (Y1-12 현행). 쌍별 키 형식도 계속 읽어야 한다.
# --------------------------------------------------------------------------


def _csr_from_labels(path, labels):
    """라벨맵에서 Y1-12 와 같은 규약으로 CSR boundary.npz 를 만든다 (테스트용)."""
    import json

    h, w = labels.shape
    y, x = np.nonzero(labels[:, :-1] != labels[:, 1:])
    y1 = [y]
    x1 = [x]
    y2 = [y]
    x2 = [x + 1]
    y, x = np.nonzero(labels[:-1, :] != labels[1:, :])
    y1.append(y)
    x1.append(x)
    y2.append(y + 1)
    x2.append(x)
    y1, x1 = np.concatenate(y1), np.concatenate(x1)
    y2, x2 = np.concatenate(y2), np.concatenate(x2)
    l1, l2 = labels[y1, x1], labels[y2, x2]
    sw = l1 > l2
    a = np.where(sw, l2, l1)
    b = np.where(sw, l1, l2)
    ya = np.where(sw, y2, y1)
    xa = np.where(sw, x2, x1)
    yb = np.where(sw, y1, y2)
    xb = np.where(sw, x1, x2)
    pairs, inv, counts = np.unique(
        np.stack([a, b], 1), axis=0, return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    ptr = [0]
    yx = []
    side = []
    start = 0
    for c in counts:
        idx = order[start : start + c]
        start += c
        ua = np.unique(ya[idx] * w + xa[idx])
        ub = np.unique(yb[idx] * w + xb[idx])
        f = np.concatenate([ua, ub])
        yx.append(np.stack([f // w, f % w], 1))
        side.append(np.concatenate([np.zeros(len(ua), np.int8), np.ones(len(ub), np.int8)]))
        ptr.append(ptr[-1] + len(f))
    np.savez_compressed(
        path,
        labels=labels.astype(np.int32),
        pairs=pairs.astype(np.int32),
        boundary_len=counts.astype(np.float32),
        bnd_ptr=np.asarray(ptr, np.int64),
        bnd_yx=np.concatenate(yx).astype(np.int32),
        bnd_side=np.concatenate(side).astype(np.int8),
        meta=np.array(json.dumps({"H": h, "W": w, "connectivity": 4})),
    )
    return path


def test_load_boundary_reads_csr(tmp_path):
    """CSR 형식이 쌍별 키 형식과 같은 값을 준다. 두 형식이 갈리면 안 된다."""
    labels = np.load(FX / "toy_labels.npy")
    p = _csr_from_labels(tmp_path / "b.npz", labels)
    csr = load_boundary(p)
    flat = load_boundary(FX / "toy_boundary.npz")
    assert set(csr) == set(flat)
    for k in flat:
        assert np.array_equal(np.unique(csr[k], axis=0), np.unique(flat[k], axis=0)), k


def test_load_boundary_sides_splits_a_and_b(tmp_path):
    """bnd_side 로 나눈 a 쪽·b 쪽을 합치면 전체 경계 화소가 된다."""
    labels = np.load(FX / "toy_labels.npy")
    p = _csr_from_labels(tmp_path / "b.npz", labels)
    sides = load_boundary_sides(p)
    whole = load_boundary(p)
    for k, (sa, sb) in sides.items():
        both = np.unique(np.concatenate([sa, sb], axis=0), axis=0)
        assert np.array_equal(both, np.unique(whole[k], axis=0)), k
        a, b = (int(x) for x in k.split("-"))
        assert (labels[sa[:, 0], sa[:, 1]] == a).all()
        assert (labels[sb[:, 0], sb[:, 1]] == b).all()


def test_load_boundary_lengths_matches_labelmap(tmp_path):
    """파일의 boundary_len 이 boundary_lengths(labels) 와 같아야 한다."""
    labels = np.load(FX / "toy_labels.npy")
    p = _csr_from_labels(tmp_path / "b.npz", labels)
    assert load_boundary_lengths(p) == boundary_lengths(labels)


def test_load_boundary_sides_rejects_flat_format():
    """쌍별 키 형식에는 side 정보가 없다. 조용히 빈 값을 주면 안 된다."""
    with pytest.raises(ValueError, match="side"):
        load_boundary_sides(FX / "toy_boundary.npz")


def test_csr_rejects_pairs_not_sorted(tmp_path):
    """pairs 가 a < b 가 아니면 거부한다."""
    p = tmp_path / "b.npz"
    np.savez_compressed(
        p,
        pairs=np.array([[3, 1]], np.int32),
        bnd_ptr=np.array([0, 1], np.int64),
        bnd_yx=np.array([[0, 0]], np.int32),
    )
    with pytest.raises(ValueError, match="a < b"):
        load_boundary(p)


def test_csr_rejects_broken_ptr(tmp_path):
    """bnd_ptr 의 끝이 bnd_yx 길이와 다르면 거부한다."""
    p = tmp_path / "b.npz"
    np.savez_compressed(
        p,
        pairs=np.array([[0, 1]], np.int32),
        bnd_ptr=np.array([0, 5], np.int64),
        bnd_yx=np.array([[0, 0]], np.int32),
    )
    with pytest.raises(ValueError, match="bnd_ptr"):
        load_boundary(p)


def test_csr_rejects_duplicate_pairs(tmp_path):
    """같은 쌍이 두 줄이면 거부한다.

    a < b 검사만으로는 통과한다. 그런데 load_boundary 는 쌍을 dict 키로 쓰므로
    **뒤 줄이 앞 줄의 경계 화소를 조용히 덮어쓴다.** 경계가 반만 남은 채로
    방향이 정해지고, 어디서도 경고가 나지 않는다.
    """
    p = tmp_path / "b.npz"
    np.savez_compressed(
        p,
        pairs=np.array([[0, 1], [0, 1]], np.int32),
        bnd_ptr=np.array([0, 1, 2], np.int64),
        bnd_yx=np.array([[0, 0], [1, 1]], np.int32),
    )
    with pytest.raises(ValueError, match="두 번"):
        load_boundary(p)


def test_csr_rejects_decreasing_ptr_with_unsigned_dtype(tmp_path):
    """bnd_ptr 이 부호 없는 dtype 이어도 감소를 잡아낸다.

    ``np.diff`` 로 재면 uint 의 음수 차가 큰 양수로 감싸 돌아 ``[0, 2, 1, 3]``
    이 통과한다. 그러면 가운데 쌍이 빈 경계를 받고 화소가 겹쳐 쓰인다.
    """
    p = tmp_path / "b.npz"
    np.savez_compressed(
        p,
        pairs=np.array([[0, 1], [0, 2], [1, 2]], np.int32),
        bnd_ptr=np.array([0, 2, 1, 3], np.uint64),
        bnd_yx=np.array([[0, 0], [0, 1], [1, 0]], np.int32),
    )
    with pytest.raises(ValueError, match="감소"):
        load_boundary(p)


def test_csr_rejects_side_values_other_than_0_and_1(tmp_path):
    """bnd_side 는 0 아니면 1 이다.

    다른 값이 있으면 load_boundary_sides 가 a 쪽에도 b 쪽에도 넣지 않아 그
    화소가 조용히 사라진다. 길이만 맞으면 통과하던 검사를 값까지 본다.
    """
    p = tmp_path / "b.npz"
    np.savez_compressed(
        p,
        pairs=np.array([[0, 1]], np.int32),
        bnd_ptr=np.array([0, 2], np.int64),
        bnd_yx=np.array([[0, 0], [0, 1]], np.int32),
        bnd_side=np.array([0, 2], np.int8),
    )
    with pytest.raises(ValueError, match="0"):
        load_boundary_sides(p)


def test_missing_lengths_and_broken_lengths_are_different_errors(tmp_path):
    """**없는 것과 깨진 것을 구분한다.**

    run_relation.py 는 boundary_len 이 없을 때만 라벨맵에서 다시 센다. 모양이
    틀린 boundary_len 까지 "없음" 으로 삼키면 깨진 파일로 relation.json 이
    조용히 만들어진다. 없음은 BoundaryLengthsMissing, 깨짐은 그냥 ValueError 다.
    """
    common = dict(
        pairs=np.array([[0, 1]], np.int32),
        bnd_ptr=np.array([0, 2], np.int64),
        bnd_yx=np.array([[0, 0], [0, 1]], np.int32),
    )
    absent = tmp_path / "absent.npz"
    np.savez_compressed(absent, **common)
    with pytest.raises(BoundaryLengthsMissing):
        load_boundary_lengths(absent)

    broken = tmp_path / "broken.npz"
    np.savez_compressed(broken, **common, boundary_len=np.array([2.0, 3.0], np.float32))
    with pytest.raises(ValueError) as got:
        load_boundary_lengths(broken)
    assert not isinstance(got.value, BoundaryLengthsMissing), "깨진 파일을 없는 파일로 삼켰다"


def test_csr_rejects_nonpositive_boundary_len(tmp_path):
    """경계 길이는 양수여야 한다.

    쌍이 파일에 있다는 것은 경계 화소가 있다는 뜻이다. 모양만 보고 통과시키면
    음수가 그대로 features["boundary_len_px"] 로 나가고, confidence 가 문서화된
    0..1 밖으로 나간다.
    """
    common = dict(
        pairs=np.array([[0, 1]], np.int32),
        bnd_ptr=np.array([0, 2], np.int64),
        bnd_yx=np.array([[0, 0], [0, 1]], np.int32),
    )
    for bad in (-3.0, 0.0):
        p = tmp_path / f"b{bad}.npz"
        np.savez_compressed(p, **common, boundary_len=np.array([bad], np.float32))
        with pytest.raises(ValueError, match="양수"):
            load_boundary_lengths(p)


def test_csr_rejects_fractional_boundary_len(tmp_path):
    """소수인 경계 길이는 **반올림하지 않고 거부한다.**

    이 값은 4-인접 화소 쌍의 개수다. 3.7 이 왔다는 것은 만든 쪽이 다른
    정의로 쟀다는 뜻이고, 4 로 받아버리면 그 어긋남이 조용히 묻힌다.
    정수값이 float32 로 저장된 것(2.0)은 받는다 — 규약이 float32 다.
    """
    common = dict(
        pairs=np.array([[0, 1]], np.int32),
        bnd_ptr=np.array([0, 2], np.int64),
        bnd_yx=np.array([[0, 0], [0, 1]], np.int32),
    )
    ok = tmp_path / "ok.npz"
    np.savez_compressed(ok, **common, boundary_len=np.array([2.0], np.float32))
    assert load_boundary_lengths(ok) == {"0-1": 2}

    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, **common, boundary_len=np.array([3.7], np.float32))
    with pytest.raises(ValueError, match="개수"):
        load_boundary_lengths(bad)


def test_csr_accepts_label_zero(tmp_path):
    """라벨 0 은 배경이 아니라 진짜 영역이다 (L1-6 출력 계약)."""
    labels = np.zeros((8, 8), np.int32)
    labels[:, 4:] = 1
    p = _csr_from_labels(tmp_path / "b.npz", labels)
    out = load_boundary(p)
    assert "0-1" in out
    assert len(out["0-1"]) == 16
