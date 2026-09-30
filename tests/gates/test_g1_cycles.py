"""G1 판정 스크립트 — 합성 표본으로 검증한다.

`tests/fixtures/` 의 toy 장면은 **정답을 알고 있다.** `toy_expected.json` 이
의도한 순환 `[3, 4, 5]`(손바닥→손잡이→손가락→손바닥)을 못박아 둔다. 실제
사진에서는 순환이 몇 개인지 아무도 모르므로, 계측기의 검증은 여기서 한다.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
FIX = ROOT / "tests" / "fixtures"


def _load_module():
    path = ROOT / "scripts" / "gates" / "g1_cycles.py"
    spec = importlib.util.spec_from_file_location("g1_cycles", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g1 = _load_module()


@pytest.fixture(scope="module")
def toy():
    label_map = np.load(FIX / "toy_labels.npy")
    depth_map = np.load(FIX / "toy_depth.npy")
    expected = json.loads((FIX / "toy_expected.json").read_text(encoding="utf-8"))
    return label_map, depth_map, expected


def _stats(toy, **filters):
    label_map, depth_map, _ = toy
    boundary = g1._build_boundary_from_labels(label_map)
    return g1.compute_cycle_stats(label_map, depth_map, boundary, **filters)


def _longer_than_every_boundary(label_map):
    """어떤 공유 경계보다도 긴 길이. 경계 필터가 간선을 전부 빼게 만든다."""
    from paper_theater.pixel.relation import boundary_lengths

    return max(boundary_lengths(label_map).values()) + 1


def test_min_scc_matches_gates_doc():
    """gates.md 의 G1 기준은 '크기 3 이상' 이다. 상수를 바꾸면 게이트가 바뀐다."""
    assert g1.MIN_SCC == 3


def test_boundary_from_labels_matches_fixture(toy):
    """경계 정의가 toy_boundary.npz 와 화소 단위로 같아야 한다.

    다르면 간선 수와 경계 길이가 달라져 G1 숫자가 통째로 흔들린다.
    """
    label_map, _, _ = toy
    got = g1._build_boundary_from_labels(label_map)
    want = np.load(FIX / "toy_boundary.npz")
    assert set(got) == set(want.files)
    for key in want.files:
        mine = np.unique(got[key], axis=0)
        theirs = np.unique(want[key].astype(np.int32), axis=0)
        assert np.array_equal(mine, theirs), key


def test_finds_the_intended_cycle(toy):
    """표본이 의도한 순환 [3, 4, 5] 를 찾아야 한다."""
    _, _, expected = toy
    stats = _stats(toy)["adjacent"]
    assert stats["num_scc"] == 1
    assert stats["max_scc"] == 3
    assert stats["scc"][0] == expected["intended_cycle"]


def test_region_count_matches_fixture(toy):
    _, _, expected = toy
    assert _stats(toy)["num_regions"] == expected["n_regions"]


def test_both_edge_modes_come_from_one_run(toy):
    """인접만 센 값과 비인접을 더한 값을 한 번에 같은 필터로 낸다.

    두 번 돌려 붙이면 분모가 어긋난다. 필터 전 간선 수를 따로 내고, 비인접을
    더한 쪽의 간선 수가 정확히 그 합이어야 한다.
    """
    stats = _stats(toy)
    both = stats["with_nonadjacent"]
    assert stats["adjacent"]["num_edges"] == stats["num_edges_adjacent"]
    assert both["num_edges"] == stats["num_edges_adjacent"] + stats["num_edges_nonadjacent"]


def test_nonadjacent_mode_keeps_the_intended_cycle(toy):
    """비인접을 더해도 인접만으로 찾은 순환은 그대로 남는다.

    비인접 검사에 인접 쌍 키를 넘기지 않아 TypeError 로 죽던 경로다.
    """
    _, _, expected = toy
    assert expected["intended_cycle"] in _stats(toy)["with_nonadjacent"]["scc"]


def test_boundary_filter_removes_the_cycle(toy):
    """경계가 짧은 간선을 빼면 순환이 사라진다.

    표본의 순환은 경계가 12~40 px 인 간선으로 이어져 있다. 문턱을 표본의 가장 긴
    경계보다 높이면 모든 간선이 빠진다. 실제 사진에서 이 필터가 순환을 지우는 것과
    같은 원리다.
    """
    label_map, _, _ = toy
    assert _stats(toy, min_boundary=0)["adjacent"]["max_scc"] == 3
    too_long = _longer_than_every_boundary(label_map)
    assert _stats(toy, min_boundary=too_long)["adjacent"]["max_scc"] == 0


def test_range_filter_drops_regions_above_the_threshold(toy):
    """상한보다 내부 깊이 범위가 큰 영역만 빠진다.

    표본의 범위는 0.000 ~ 0.505 다 (손잡이·손가락이 0.0, 손바닥이 0.505).
    넉넉한 상한이면 아무것도 안 빠지고, 0 이면 범위가 0 인 둘만 남는다.
    """
    base = _stats(toy)

    loose = _stats(toy, max_range=0.9)
    assert loose["num_regions_dropped"] == 0
    assert loose["adjacent"]["num_edges_kept"] == base["adjacent"]["num_edges_kept"]

    tight = _stats(toy, max_range=0.0)
    assert tight["num_regions_dropped"] == 5
    # 남는 것은 손잡이(4)-손가락(5) 한 쌍뿐이다. 둘 다 범위가 정확히 0 이다
    assert tight["adjacent"]["num_edges_kept"] == 1
    assert tight["adjacent"]["max_scc"] == 0


def test_range_filter_also_removes_a_genuine_cycle(toy):
    """**깊이 범위 필터는 진짜 순환도 지운다.** 이 표본이 반례다.

    표본의 순환 [3, 4, 5] 는 손이 머그를 감싼 장면을 손으로 그린 것이고,
    `docs/dataset.md` 가 "크기 3 이상 순환의 주된 출처" 로 지목한 바로 그
    구도다. 그런데 손바닥(3)의 내부 깊이 범위는 **0.505** 다 — 손이 굽어
    있으니 당연하다.

    실제 사진에서 가짜 순환을 만든 영역(p041 영역 5)의 범위가 0.569 였다.
    둘이 거의 같다. **깊이 범위만으로는 진짜와 가짜를 구분할 수 없다.**
    구분되는 것은 면적이다 (손바닥 8.3 % 대 영역 5 의 52.3 %).

    이 테스트는 필터를 G1 판정에 쓰지 못하게 막는 울타리다. 깨진다면
    필터 기준이 바뀐 것이므로 G1 을 어떻게 세는지도 다시 봐야 한다.
    """
    label_map, _, expected = toy
    assert _stats(toy)["adjacent"]["scc"][0] == expected["intended_cycle"]

    stats = _stats(toy, max_range=0.30)["adjacent"]
    assert stats["max_scc"] == 0, "진짜 순환이 살아남았다면 필터 기준이 바뀐 것이다"

    areas = np.bincount(label_map.ravel())
    palm_id = expected["intended_cycle"][0]
    assert 100 * areas[palm_id] / label_map.size < 10, "손바닥은 화면의 10 % 미만이다"


def test_dropped_edges_are_counted(toy):
    """거른 간선 수가 보고돼야 한다. 얼마나 버렸는지 모르면 판정을 믿을 수 없다."""
    label_map, _, _ = toy
    base = _stats(toy)["adjacent"]
    none_left = _stats(toy, min_boundary=_longer_than_every_boundary(label_map))["adjacent"]
    assert none_left["num_edges_dropped"] == base["num_edges"]
    assert none_left["num_edges_kept"] == 0


def test_undecided_pct_is_none_when_no_edges(toy):
    """분모가 0 일 때 0.0 이 아니라 None 이어야 한다. 0 % 와 '잴 수 없음' 은 다르다."""
    label_map, _, _ = toy
    stats = _stats(toy, min_boundary=_longer_than_every_boundary(label_map))["adjacent"]
    assert stats["undecided_pct"] is None


def test_largest_region_pct(toy):
    """가장 큰 영역의 화면 비율. 분할 실패를 알아보는 값이다."""
    label_map, _, _ = toy
    areas = np.bincount(label_map.ravel())
    assert _stats(toy)["largest_region_pct"] == pytest.approx(
        100 * areas.max() / label_map.size, abs=0.05
    )


def test_area_filter_keeps_the_genuine_cycle(toy):
    """**면적 필터는 진짜 순환을 살린다.** 깊이 범위 필터와 갈리는 지점이다.

    손바닥은 화면의 8.3 % 라 20 % 상한을 넘지 않는다. p041 의 영역 5 는
    52.3 % 라 걸린다. 분할 실패를 골라내는 데는 이쪽이 맞다.
    """
    _, _, expected = toy
    sccs = _stats(toy, max_area_pct=20.0)["adjacent"]["scc"]
    assert sccs and sccs[0] == expected["intended_cycle"]


def test_area_filter_drops_oversized_regions(toy):
    """표본의 하늘(40.1 %)과 땅(32.6 %)은 35 % 상한에서 하나만 빠진다."""
    assert _stats(toy, max_area_pct=35.0)["num_regions_dropped"] == 1
    assert _stats(toy, max_area_pct=30.0)["num_regions_dropped"] == 2
    assert _stats(toy, max_area_pct=99.0)["num_regions_dropped"] == 0


def test_filters_combine(toy):
    """필터를 같이 걸면 제외 영역이 합쳐진다 (합집합)."""
    by_range = _stats(toy, max_range=0.30)["num_regions_dropped"]
    by_area = _stats(toy, max_area_pct=35.0)["num_regions_dropped"]
    combined = _stats(toy, max_range=0.30, max_area_pct=35.0)
    assert combined["num_regions_dropped"] == by_range + by_area


@pytest.mark.parametrize(
    "argv",
    [
        ["--all", "--render", "out.png"],
        ["p001", "p002", "--render", "out.png"],
    ],
)
def test_render_needs_exactly_one_image(argv, monkeypatch, capsys):
    """--render 를 여러 장과 같이 주면 조용히 넘어가지 않고 인자 오류로 멈춘다."""
    monkeypatch.setattr("sys.argv", ["g1_cycles.py", *argv])
    with pytest.raises(SystemExit) as caught:
        g1.main()
    assert caught.value.code == 2
    assert "--render" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--all", "--boundary", "b.npz"],
        ["p001", "p002", "--boundary", "b.npz"],
    ],
)
def test_boundary_file_needs_exactly_one_image(argv, monkeypatch, capsys):
    """boundary.npz 하나를 여러 장에 쓰면 엉뚱한 간선이 붙는다. 인자 오류로 멈춘다."""
    monkeypatch.setattr("sys.argv", ["g1_cycles.py", *argv])
    with pytest.raises(SystemExit) as caught:
        g1.main()
    assert caught.value.code == 2
    assert "--boundary" in capsys.readouterr().err
