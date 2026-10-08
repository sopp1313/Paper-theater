"""J4-2: fixtures/v1 레벨링 배정을 place 에 넣는다."""

from __future__ import annotations

import pytest

pytest.importorskip("cvxpy")

from paper_theater.config import Config, OutputSpec, PlacementSpec
from paper_theater.geometry.place import PlacementInfeasible, place
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.metrics.worst_exposure import worst_exposure

SCOPES = ("adj", "all")
TOL = 1e-4


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_fixture_assignment_places_or_reports_infeasible(image_id, scope):
    # 기본 상수(g* = 7 mm)에서는 불가능이 나올 수 있다. 순서 위반 ValueError 는 안 된다
    fx = load_fixture_v1(image_id, scope)
    try:
        z = place(fx.sheet, fx.graph, scope=scope)
    except PlacementInfeasible as e:
        assert e.reason
        return
    assert list(z) == list(range(fx.n_sheets))


@pytest.mark.parametrize("scope", SCOPES)
def test_fixture_places_under_loose_constants_and_feeds_exposure(scope):
    # p049 은 시트가 적다 (adj 5, all 7). g* 를 상자 두께로 풀면 배치가 된다
    fx = load_fixture_v1("p049_object_cc0", scope)
    loose = Config(
        output=OutputSpec(T_mm=50.0, g_min_mm=3.0),
        placement=PlacementSpec(gstar_mm=50.0),
    )
    z = place(fx.sheet, fx.graph, loose, scope=scope)
    assert z[0] == 0.0 and z[fx.n_sheets - 1] <= 50.0 + TOL
    assert all(
        b - a >= 3.0 - TOL for a, b in zip(list(z.values()), list(z.values())[1:])
    )

    ex = worst_exposure(fx.labels, fx.graph, fx.sheet, z)
    assert ex.c_is_dummy and ex.defect_mm2 == 0.0
    assert ex.pairs and ex.exposed_mm2 > 0.0


def test_adj_assignment_under_all_scope_violates_order():
    # adj 배정은 비인접 간선을 지키지 않는다 — scope 를 맞춰야 하는 이유
    fx = load_fixture_v1("p021_indoor_cc0", "adj")
    with pytest.raises(ValueError, match="violates order"):
        place(fx.sheet, fx.graph, scope="all")


def test_unknown_scope_is_rejected():
    with pytest.raises(ValueError):
        load_fixture_v1("p021_indoor_cc0", "nope")
