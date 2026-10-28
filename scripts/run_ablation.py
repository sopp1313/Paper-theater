#!/usr/bin/env python
"""ablation 틀 — 설정 파일로 요소를 켜고 끄며 지표를 재서 표로 저장한다 (L6-1).

    python scripts/run_ablation.py scripts/ablation/pixel.json
    python scripts/run_ablation.py scripts/ablation/pixel.json --images p054_portrait_cc0
    python scripts/run_ablation.py scripts/ablation/cycles.json    # 순환 처리 (Y6, 예은)
    python scripts/run_ablation.py --list                    # 요소와 지표 목록

설정 파일 (JSON)
    {
      "name": "pixel",                         산출 폴더 이름
      "description": "...",
      "images": "direction_eval",              "direction_eval" (9) · "judged" (10) · "full" (80)
                                               · [id, ...]
      "metrics": ["direction", "edges"],
      "base": {"depth.upsample": "guided_filter"},   모든 변형의 기본값 (생략한 요소는 ELEMENTS 기본값)
      "variants": [
        {"name": "기준", "set": {}},
        {"name": "1/4 블러", "set": {"depth.upsample": "naive_blur"}}
      ]
    }

산출: ``data/out/ablation/<name>/`` (커밋하지 않는다)

    per_image.csv   변형 × 사진 한 줄씩
    summary.csv     변형마다 합산 한 줄
    summary.md      위 표를 마크다운으로 (PR · 노션에 붙이기용)
    manifest.json   설정 사본, 입력, 날짜

입력 (사진마다)
    tests/fixtures/full/<id>/            L6-3 픽스처 (드라이브에서 받는다). ``depth.npz`` 의 ``raw``
                                         (모델 출력) · ``uncertainty`` 와 ``labels.npz``. 없으면
                                         판정 표본은 ``tests/fixtures/v1/<id>/`` (같은 두 파일, 불확실도
                                         없음), 그것도 없으면 ``data/out/<id>__unc/depth.npz`` 와
                                         ``data/out/c_map`` 을 쓴다
    data/raw/<id>.jpg                    업샘플 안내 영상 (장변 1024 로 줄여 쓴다)
    data/annot/<id>.labels.npz · pairs.json · <주석자>.json
                                         방향 정확도에만 필요하다. 있으면 라벨맵이 위 라벨맵과
                                         같은지 해시로 확인하고, 다르면 멈춘다

    깊이는 ``raw`` 에서 다시 업샘플한다 — 모델을 다시 돌리지 않으므로 변형 하나에 몇 초다.
    guided_filter 로 다시 만들면 저장된 ``depth`` 와 화소 단위로 같다.

요소 · 지표 더하기
    ``ELEMENTS`` 에 :class:`Element` 하나, ``run_image`` 에 그 요소를 쓰는 한 줄을 넣는다.
    지표는 ``METRICS`` 에 :class:`Metric` 하나 — 사진 한 장의 상태(:class:`State`)를 받아
    값을 내고, 변형마다 합산한다. 예은 · 아람 단계(순환 처리 · 배정 · 배치)는 각자 추가한다.
    상태의 ``graph`` 는 요소를 적용한 간선(인접 + 비인접)으로 만든 :class:`RegionGraph` 다
    (``graph_from_labels`` 와 같은 방법, 처음 쓸 때 만든다). ``cycles`` 지표가 예시다.

순환 처리 · 배정 (예은)
    요소 ``cycles.method`` (greedy · ilp · merge_all) 와 ``cycles.split`` 이 순환 처리를 정한다.
    ``merge_all`` 은 비교군 「SCC 전체 병합」 — 순환 성분을 모두 병합 그룹으로 둔다 (Y4-4). 순환
    처리만 다르게 하고 **배정은 모든 변형이 같다**: 파이프라인과 같은 Ishikawa → 국소 탐색 (full),
    K = 1 .. 두께 상한 중 total 이 가장 낮은 것 (:func:`assign_sheets`, ``run_pipeline.py`` 의 assign
    단계와 같다). 그래서 지표 차이는 순환 처리 차이다. 상태의 ``resolved`` · ``sheet`` 가 그 결과이고
    ``separation`` · ``seam`` · ``resolution`` 지표가 쓴다. 분할하면 정점과 라벨맵이 바뀌므로 지표는 자른
    뒤의 그래프에서 잰다.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "annotate"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.io.sources import DIRECTION_EVAL_SAMPLE, JUDGED_SAMPLE, TUNING_SAMPLE

OUT_DIR = CFG.data_out_dir / "ablation"
FIXTURE_FULL_DIR = ROOT / "tests" / "fixtures" / "full"
FIXTURE_V1_DIR = ROOT / "tests" / "fixtures" / "v1"
SCOPE = "all"
ASSIGN_KS = tuple(range(1, CFG.max_sheets_by_thickness + 1))
"""배정에서 견줄 K. ``run_pipeline.py`` 와 같다 (테스트는 줄여 쓴다)."""


def _full_ids() -> tuple[str, ...]:
    from paper_theater.io.sources import load_categories

    return tuple(sorted(load_categories(CFG.data_raw_dir)))


IMAGE_SETS = {
    "direction_eval": lambda: DIRECTION_EVAL_SAMPLE,
    "judged": lambda: JUDGED_SAMPLE,
    "full": _full_ids,
}


# --------------------------------------------------------------------------
# 요소
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Element:
    """켜고 끌 수 있는 요소 하나. ``check`` 는 값이 맞으면 그대로, 틀리면 ValueError."""

    default: Any
    check: Callable[[Any], Any]
    owner: str
    help: str


def _one_of(*choices):
    def check(value):
        if value not in choices:
            raise ValueError(f"{value!r} — 고를 수 있는 값: {choices}")
        return value

    return check


def _none_or_nonneg(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{value!r} — null 또는 0 이상의 수")
    return float(value)


ELEMENTS: dict[str, Element] = {
    "depth.upsample": Element(
        "guided_filter",
        _one_of("guided_filter", "joint_bilateral", "naive_blur"),
        "윤교",
        "저해상도 깊이를 키우는 방식 (pixel/depth.py upsample). naive_blur = 1/4 블러 대조군",
    ),
    "relation.uncertainty_abstain": Element(
        None,
        _none_or_nonneg,
        "윤교",
        "인접 쌍 밴드의 깊이 불확실도 평균이 이 값을 넘으면 방향을 내지 않는다 (0 = 미정). "
        "null 이면 쓰지 않음. 파이프라인에는 없는 ablation 전용 규칙 — 불확실도는 지금 "
        "relation 의 특징 칸만 채우고 방향에 영향이 없어서다 (w_depth_uncertainty = 0)",
    ),
}


def _bool(value):
    if not isinstance(value, bool):
        raise ValueError(f"{value!r} — true 또는 false")  # noqa: TRY004 — 설정 오류는 ValueError 로 통일
    return value


ELEMENTS.update(
    {
        "cycles.method": Element(
            "greedy",
            _one_of("greedy", "ilp", "merge_all"),
            "예은",
            "순환 처리. greedy = 파이프라인 기본 (graph/acyclic.py), ilp = 정확해 "
            "(graph/acyclic_ilp.py), merge_all = 비교군 「SCC 전체 병합」 (순환 성분을 모두 병합)",
        ),
        "cycles.split": Element(
            False,
            _bool,
            "예은",
            "순환 처리에 분할 선택지를 켠다 (graph/acyclic_split.py, Y6-5). merge_all 과는 함께 못 쓴다",
        ),
    }
)


def settings_of(base: dict, overrides: dict) -> dict:
    """기본값 ← base ← 변형. 모르는 요소 이름이나 틀린 값이면 ValueError."""
    merged = {name: el.default for name, el in ELEMENTS.items()}
    for source in (base, overrides):
        for name, value in source.items():
            if name not in ELEMENTS:
                raise ValueError(f"모르는 요소 '{name}'. 있는 것: {sorted(ELEMENTS)}")
            merged[name] = ELEMENTS[name].check(value)
    if merged["cycles.method"] == "merge_all" and merged["cycles.split"]:
        raise ValueError("cycles.split 은 merge_all 과 함께 쓸 수 없다 — 병합만 하는 비교군이다")
    return merged


# --------------------------------------------------------------------------
# 사진 한 장
# --------------------------------------------------------------------------


@dataclass
class Inputs:
    """변형과 상관없는 사진 한 장의 입력. 변형마다 다시 읽지 않는다."""

    image_id: str
    image: np.ndarray
    raw: np.ndarray
    uncertainty: np.ndarray | None
    labels: np.ndarray
    boundary: dict
    annotations: dict[str, dict]
    """주석자 → {(a, b): 방향}. 주석이 없는 사진은 빈 dict."""
    source: str


@dataclass
class State:
    """변형 하나를 적용한 사진 한 장. 지표 함수가 받는다."""

    inputs: Inputs
    settings: dict
    depth: np.ndarray
    edges: list[dict]
    """인접 간선 (relation.adjacent_edges 형식, 요소 적용 뒤)."""
    pred: dict[tuple[int, int], int] = field(default_factory=dict)

    @cached_property
    def resolved(self) -> Resolved:
        """``cycles.method`` · ``cycles.split`` 로 순환을 처리한 결과."""
        return resolve(self.graph, self.inputs.labels, self.depth, self.settings)

    @cached_property
    def assigned(self) -> Assigned:
        """모든 변형이 같은 방법으로 한 배정 (:func:`assign_sheets`)."""
        return assign_sheets(self.resolved)

    @property
    def sheet(self) -> dict[int, int]:
        """순환 처리 뒤 그래프의 영역 (축약 전, 분할했으면 자른 뒤) → 시트."""
        return self.assigned.sheet

    @cached_property
    def graph(self):
        """요소를 적용한 인접 + 비인접 간선으로 만든 RegionGraph (graph_from_labels 와 같다)."""
        from paper_theater.graph.from_relation import graph_from_labels
        from paper_theater.pixel.relation import nonadjacent_edges

        non = nonadjacent_edges(self.inputs.labels, self.depth, set(self.inputs.boundary))
        return graph_from_labels(
            self.inputs.labels,
            self.depth,
            image_id=self.inputs.image_id,
            relation_edges=[*self.edges, *non],
        )


@dataclass(frozen=True, eq=False)
class Resolved:
    """순환 처리 결과 — 지표가 쓰는 것만."""

    graph: object
    """순환 처리 뒤 RegionGraph (지운 간선은 deleted, 병합 그룹은 순환으로 남는다)."""
    groups: tuple[tuple[int, ...], ...]
    labels: np.ndarray
    """``graph`` 와 같은 영역 번호의 라벨맵 (분할했으면 자른 것)."""
    cost: float
    n_deleted: int
    n_splits: int


@dataclass(frozen=True)
class Assigned:
    sheet: dict[int, int]
    K: int
    total: float
    n_floating: int


def resolve(graph, labels: np.ndarray, depth: np.ndarray, settings: dict) -> Resolved:
    """설정대로 순환을 처리한다. ``merge_all`` 은 scope 범위의 순환 성분을 모두 병합 그룹으로 둔다."""
    from paper_theater.graph.acyclic import merge_loss
    from paper_theater.graph.acyclic_ilp import resolve_cycles_with
    from paper_theater.graph.acyclic_split import SplitInput
    from paper_theater.graph.cycles import cyclic_components, scope_graph

    method = settings["cycles.method"]
    if method == "merge_all":
        groups = tuple(tuple(c) for c in cyclic_components(scope_graph(graph, SCOPE)))
        cost = sum((merge_loss(graph, c) for c in groups), 0.0)
        return Resolved(graph, groups, labels, cost, 0, 0)
    split = SplitInput(labels, depth) if settings["cycles.split"] else None
    out, res = resolve_cycles_with(method, graph, SCOPE, split=split)
    if res.has_unresolved:
        raise RuntimeError(f"{graph.image_id}: 해소되지 않은 순환 {res.unresolved}")
    return Resolved(
        out,
        res.merge_groups,
        labels if res.labels is None else res.labels,
        res.total_cost,
        len(res.deleted),
        len(res.splits),
    )


def assign_sheets(r: Resolved) -> Assigned:
    """파이프라인과 같은 배정 (``run_pipeline.py`` assign 단계). 축약 전 id 의 시트 맵."""
    from paper_theater.graph.acyclic import contract_merge_groups
    from paper_theater.graph.assign_cost import assign_cost, compact_sheets, seam_pairs
    from paper_theater.graph.assign_ilp import expand_sheet
    from paper_theater.graph.assign_local import SupportLength, local_search
    from paper_theater.graph.assign_penalty import WidthPenalty
    from paper_theater.graph.connectivity import (
        contract_connectivity,
        frame_connectivity,
    )
    from paper_theater.graph.ishikawa import solve_ishikawa

    g = contract_merge_groups(r.graph, r.groups)
    conn = contract_connectivity(frame_connectivity(r.graph, r.labels), r.groups)
    support = SupportLength(r.labels, conn, r.groups)
    width = WidthPenalty(r.labels, r.groups)
    seams = seam_pairs(r.graph, r.groups)
    best = None
    for K in ASSIGN_KS:
        cost = assign_cost(g, K, SCOPE, seams=seams)
        start = solve_ishikawa(
            cost.unary,
            cost.order,
            same_sheet_penalty=cost.same_sheet_penalty,
            max_gap=cost.max_gap,
        )
        found = local_search(cost, start.sheet, mode="full", support=support, width=width)
        if best is None or found.total < best[1].total:
            best = (cost, found)
    cost, found = best
    sheet = expand_sheet(r.graph, r.groups, compact_sheets(found.sheet))
    return Assigned(sheet, cost.K, found.total, found.n_floating)


def load_annotations(image_id: str, labels: np.ndarray) -> dict[str, dict]:
    """있는 주석자 파일을 모두 읽는다. 주석이 없는 사진이면 빈 dict.

    주석의 라벨맵이 ``labels`` 와 다르면 멈춘다 — 다른 라벨맵의 쌍 번호로 채점하게 된다.
    """
    from common import (
        ANNOTATORS,
        annotation_path,
        label_map_sha256,
        load_label_set,
        records_by_pair,
        set_paths,
    )

    if not set_paths(image_id)["pairs"].exists():
        return {}
    _annot_labels, pairs_doc = load_label_set(image_id)
    if label_map_sha256(labels) != pairs_doc["label_map_sha256"]:
        raise SystemExit(f"{image_id}: 주석 라벨맵이 입력 라벨맵과 다르다")
    out = {}
    for who in ANNOTATORS:
        path = annotation_path(image_id, who)
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("label_map_sha256") != pairs_doc["label_map_sha256"]:
            raise SystemExit(f"{path.name}: 다른 라벨맵으로 만든 주석이다")
        out[who] = {key: r["direction"] for key, r in records_by_pair(doc).items()}
    return out


def input_paths(image_id: str) -> tuple[Path, Path, str]:
    """(depth.npz, 라벨맵, 출처). fixtures/full → fixtures/v1 → data/out 순으로 있는 것."""
    for root, name in (
        (FIXTURE_FULL_DIR, "fixtures/full"),
        (FIXTURE_V1_DIR, "fixtures/v1"),
    ):
        fixture = root / image_id
        if (fixture / "depth.npz").exists() and (fixture / "labels.npz").exists():
            return fixture / "depth.npz", fixture / "labels.npz", name
    out = CFG.data_out_dir
    depth = out / f"{image_id}__unc" / "depth.npz"
    return depth, out / "c_map" / image_id / "labels.npy", "data/out"


def load_inputs(image_id: str) -> Inputs:
    from PIL import Image

    from paper_theater.graph.adjacency import boundary_by_key
    from paper_theater.pixel.segment import resize_long_side

    depth_path, labels_path, source = input_paths(image_id)
    photo = CFG.data_raw_dir / f"{image_id}.jpg"
    for p in (depth_path, labels_path, photo):
        if not p.exists():
            raise SystemExit(f"입력이 없다: {p}")
    if labels_path.suffix == ".npz":
        with np.load(labels_path) as z:
            labels = z["labels"]
    else:
        labels = np.load(labels_path)
    with np.load(depth_path) as z:
        raw = z["raw"]
        uncertainty = z["uncertainty"] if "uncertainty" in z.files else None
    image = resize_long_side(np.asarray(Image.open(photo).convert("RGB")))
    if image.shape[:2] != labels.shape:
        raise SystemExit(f"{image_id}: 사진 {image.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다")
    return Inputs(
        image_id,
        image,
        raw,
        uncertainty,
        labels,
        boundary_by_key(labels),
        load_annotations(image_id, labels),
        source,
    )


def run_image(inputs: Inputs, settings: dict) -> State:
    """요소를 적용해 깊이 → 인접 간선 → 예측 방향까지 만든다."""
    from paper_theater.pixel.depth import normalize_far, upsample
    from paper_theater.pixel.relation import adjacent_edges

    depth = upsample(normalize_far(inputs.raw), inputs.image, settings["depth.upsample"])
    edges = adjacent_edges(inputs.labels, depth, inputs.boundary, uncertainty=inputs.uncertainty)
    abstain = settings["relation.uncertainty_abstain"]
    if abstain is not None:
        if inputs.uncertainty is None:
            raise SystemExit(f"{inputs.image_id}: depth.npz 에 불확실도가 없다")
        for e in edges:
            unc = e["features"]["depth_uncertainty"]
            if unc is not None and unc > abstain:
                e["direction"] = 0
    pred = {(int(e["a"]), int(e["b"])): e["direction"] for e in edges}
    return State(inputs, settings, depth, edges, pred)


# --------------------------------------------------------------------------
# 지표
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    """``per_image(state)`` → 사진 한 장의 원자료, ``row(x)`` → 표 칸, ``total(xs)`` → 합산 칸."""

    per_image: Callable[[State], Any]
    row: Callable[[Any], dict]
    total: Callable[[list], dict]
    help: str


def _direction_cells(r) -> dict:
    return {
        "judged_acc": r.judged_acc,
        "ref_acc": r.ref_acc,
        "coverage": r.coverage,
        "false_occlusion_rate": r.false_occlusion_rate,
        "hit": r.hit,
        "miss": r.miss,
        "undecided": r.undecided,
        "n_false_occlusion": r.n_false_occlusion,
        "n_no_occlusion": r.n_no_occlusion,
    }


def _direction(state: State):
    from paper_theater.metrics.direction import direction_accuracy

    if not state.inputs.annotations:
        raise SystemExit(
            f"{state.inputs.image_id}: 주석이 없다 (data/annot). 방향 정확도는 주석이 있는 "
            "사진에서만 — images 를 direction_eval 로 두거나 metrics 에서 direction 을 뺀다"
        )
    return direction_accuracy(state.inputs.annotations, {}, state.pred, state.inputs.image_id)


def _direction_total(results: list) -> dict:
    from paper_theater.metrics.direction import aggregate_direction

    return _direction_cells(aggregate_direction(results).total)


def _edges(state: State) -> dict:
    return {
        "n_adjacent": len(state.edges),
        "n_undecided_pred": sum(e["direction"] == 0 for e in state.edges),
    }


def _cycles(state: State) -> dict:
    """그래프를 쓰는 지표의 예시 — scope 별 순환 성분 수 (G1 과 같은 셈)."""
    from paper_theater.graph.cycles import cyclic_components, scope_graph

    return {
        f"n_cyclic_{scope}": len(cyclic_components(scope_graph(state.graph, scope)))
        for scope in ("adj", "all")
    }


def _sum(rows: list[dict]) -> dict:
    return {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}


def _resolution(state: State) -> dict:
    r, a = state.resolved, state.assigned
    return {
        "cycle_cost": r.cost,
        "n_deleted": r.n_deleted,
        "n_merge_groups": len(r.groups),
        "n_splits": r.n_splits,
        "n_regions": len(r.graph),
        "n_sheets": len(set(a.sheet.values())),
        "assign_total": a.total,
        "n_floating": a.n_floating,
    }


def _pooled_cells(p) -> dict:
    return {"pooled": p.pooled, "image_mean": p.image_mean, "num": p.num, "den": p.den}


def _separation(state: State):
    from paper_theater.metrics.separation import separation

    return separation(state.resolved.graph, state.sheet)


def _separation_total(results: list) -> dict:
    from paper_theater.metrics.separation import aggregate_separation

    return _pooled_cells(aggregate_separation(results))


def _seam(state: State):
    from paper_theater.metrics.seam_length import seam_length

    return seam_length(state.resolved.graph, state.sheet)


def _seam_total(results: list) -> dict:
    from paper_theater.metrics.seam_length import aggregate_seam

    return _pooled_cells(aggregate_seam(results))


METRICS: dict[str, Metric] = {
    "direction": Metric(
        _direction,
        _direction_cells,
        _direction_total,
        "방향 정확도 G2 (metrics/direction.py). judged_acc = hit / (hit + miss), 미정은 miss",
    ),
    "edges": Metric(_edges, dict, _sum, "인접 쌍 수와 그중 방향 미정 수"),
    "cycles": Metric(_cycles, dict, _sum, "scope 별 순환 성분 수 (State.graph 를 쓰는 예시)"),
    "resolution": Metric(
        _resolution,
        dict,
        _sum,
        "순환 처리 · 배정 요약 — 순환 비용, 지운 간선 · 병합 그룹 · 분할 수, 영역 · 시트 수, "
        "배정 total, 떠 있는 조각 수 (합산은 단순 합)",
    ),
    "separation": Metric(
        _separation,
        lambda r: {"kept_px": r.kept_px, "total_px": r.total_px, "ratio": r.ratio},
        _separation_total,
        "가림 분리율 Y3-5 (metrics/separation.py). pooled = Σ지킨 경계 / Σ방향 있는 인접 경계",
    ),
    "seam": Metric(
        _seam,
        lambda r: {
            "seam_px": r.seam_px,
            "d_all_px": r.d_all_px,
            "ratio": r.ratio,
            "undecided_px": r.undecided_px,
            "split_px": r.split_px,
        },
        _seam_total,
        "분절 가시 길이 Y3-6 (metrics/seam_length.py). pooled = Σ분절 / ΣD_all",
    ),
}


# --------------------------------------------------------------------------
# 실행
# --------------------------------------------------------------------------


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "variants"):
        if key not in cfg:
            raise SystemExit(f"{path}: '{key}' 가 없다")
    if not isinstance(cfg["variants"], list) or not cfg["variants"]:
        raise SystemExit(f"{path}: variants 가 비었다 — 변형이 하나 이상 있어야 한다")
    if not cfg.get("metrics", ["direction"]):
        raise SystemExit(f"{path}: metrics 가 비었다")
    for v in cfg["variants"]:
        if not isinstance(v, dict) or not v.get("name"):
            raise SystemExit(f"{path}: 이름 없는 변형이 있다 — {v!r}")
    unknown = [m for m in cfg.get("metrics", ["direction"]) if m not in METRICS]
    if unknown:
        raise SystemExit(f"모르는 지표 {unknown}. 있는 것: {sorted(METRICS)}")
    names = [v["name"] for v in cfg["variants"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"변형 이름이 겹친다: {names}")
    for v in cfg["variants"]:  # 돌리기 전에 설정 오류를 다 잡는다
        try:
            settings_of(cfg.get("base", {}), v.get("set", {}))
        except ValueError as err:
            raise SystemExit(f"변형 '{v['name']}': {err}") from err
    return cfg


def image_ids(cfg: dict, override: list[str] | None) -> tuple[str, ...]:
    if override:
        ids = tuple(override)
    else:
        images = cfg.get("images", "direction_eval")
        if isinstance(images, str):
            if images not in IMAGE_SETS:
                raise SystemExit(f"모르는 사진 묶음 '{images}'. 있는 것: {sorted(IMAGE_SETS)}")
            ids = tuple(IMAGE_SETS[images]())
        else:
            ids = tuple(images)
    if not ids:
        raise SystemExit("돌릴 사진이 없다 — images 가 비었다")
    return ids


def preflight(cfg: dict, ids: tuple[str, ...]) -> dict[str, Inputs]:
    """돌리기 전에 입력을 모두 읽고, 중간에 멈출 일을 미리 잡는다.

    - 불확실도 보류를 쓰는 변형이 있으면 모든 사진에 ``uncertainty`` 가 있어야 한다
    - ``direction`` 지표를 쓰면 튜닝 사진 (``TUNING_SAMPLE``) 이 없어야 하고, 모든 사진에 주석이
      있고, 주석자 구성이 사진마다 같아야 한다 (``direction_accuracy`` 가 튜닝 사진을 거부하고,
      ``aggregate_direction`` 이 κ 를 한 표로 모으려면 주석자가 같아야 한다)
    """
    inputs = {image_id: load_inputs(image_id) for image_id in ids}
    settings = [settings_of(cfg.get("base", {}), v.get("set", {})) for v in cfg["variants"]]
    if any(s["relation.uncertainty_abstain"] is not None for s in settings):
        lacking = [i for i, x in inputs.items() if x.uncertainty is None]
        if lacking:
            raise SystemExit(f"불확실도 보류 변형이 있는데 불확실도가 없는 사진: {lacking}")
    if "direction" in cfg.get("metrics", ["direction"]):
        tuning = [i for i in ids if i in TUNING_SAMPLE]
        if tuning:
            raise SystemExit(
                f"튜닝 사진이 섞여 있다: {tuning}. 방향 정확도는 튜닝 사진을 재지 않는다 "
                "(io/sources.py TUNING_SAMPLE) — --images 로 튜닝 사진을 뺀 목록을 고르거나 "
                "metrics 에서 direction 을 뺀다"
            )
        lacking = [i for i, x in inputs.items() if not x.annotations]
        if lacking:
            raise SystemExit(
                f"주석이 없는 사진: {lacking}. 방향 정확도는 주석이 있는 사진에서만 — "
                "images 를 direction_eval 로 두거나 metrics 에서 direction 을 뺀다"
            )
        who = {i: tuple(sorted(x.annotations)) for i, x in inputs.items()}
        if len(set(who.values())) > 1:
            groups: dict[tuple, list[str]] = {}
            for image_id, names in who.items():
                groups.setdefault(names, []).append(image_id)
            detail = "; ".join(f"{list(k)}: {v}" for k, v in groups.items())
            raise SystemExit(
                f"사진마다 주석자가 다르다 — 방향 정확도를 한 표로 모을 수 없다 ({detail}). "
                "--images 로 주석자가 같은 사진만 고른다"
            )
    return inputs


def run(
    cfg: dict, ids: tuple[str, ...], log=print, on_variant=None, on_ready=None
) -> tuple[list[dict], list[dict]]:
    """(per_image 줄, summary 줄). ``on_variant(per_image, summary)`` 는 변형 하나가 끝날 때마다
    부른다 — 뒤 변형에서 멈춰도 앞 변형의 결과가 남게 바로 저장하는 데 쓴다. ``on_ready()`` 는
    사전 검사를 통과한 직후에 부른다 — 검사에서 멈추면 산출 폴더에 아무것도 남기지 않으려는 것."""
    metrics = cfg.get("metrics", ["direction"])
    inputs = preflight(cfg, ids)
    if on_ready is not None:
        on_ready()
    per_image, summary = [], []
    for variant in cfg["variants"]:
        settings = settings_of(cfg.get("base", {}), variant.get("set", {}))
        raw: dict[str, list] = {m: [] for m in metrics}
        t0 = time.perf_counter()
        for image_id in ids:
            state = run_image(inputs[image_id], settings)
            row = {"variant": variant["name"], "image_id": image_id}
            for m in metrics:
                x = METRICS[m].per_image(state)
                raw[m].append(x)
                row.update({f"{m}.{k}": v for k, v in METRICS[m].row(x).items()})
            per_image.append(row)
        total = {"variant": variant["name"], "n_images": len(ids)}
        for m in metrics:
            total.update({f"{m}.{k}": v for k, v in METRICS[m].total(raw[m]).items()})
        total["seconds"] = round(time.perf_counter() - t0, 2)
        summary.append(total)
        log(f"{variant['name']}: " + _brief(total))
        if on_variant is not None:
            on_variant(per_image, summary)
    return per_image, summary


def _brief(total: dict) -> str:
    acc = total.get("direction.judged_acc")
    return f"방향 정확도 {acc:.3f}" if acc is not None else f"{total['seconds']}s"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else str(v)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)


def markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def list_registry() -> str:
    out = ["요소"]
    for name, el in ELEMENTS.items():
        out.append(f"  {name}  (기본 {el.default!r}, {el.owner}) — {el.help}")
    out.append("지표")
    out += [f"  {name} — {m.help}" for name, m in METRICS.items()]
    out.append(f"사진 묶음  {sorted(IMAGE_SETS)}")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, help="설정 파일 (JSON)")
    parser.add_argument("--images", nargs="+", help="설정의 사진 묶음 대신 이 사진들")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--list", action="store_true", help="요소 · 지표 목록을 보이고 끝낸다")
    args = parser.parse_args(argv)
    if args.list:
        print(list_registry())
        return 0
    if args.config is None:
        parser.error("설정 파일을 주거나 --list")

    cfg = load_config(args.config)
    ids = image_ids(cfg, args.images)
    out = args.out / cfg["name"]

    def save(per_image: list[dict], summary: list[dict]) -> None:
        write_csv(out / "per_image.csv", per_image)
        write_csv(out / "summary.csv", summary)
        (out / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")

    manifest = {
        "work_item": "L6-1",
        "created": date.today().isoformat(),
        "config_file": Path(args.config).as_posix(),
        "config": cfg,
        "images": list(ids),
        "settings": {
            v["name"]: settings_of(cfg.get("base", {}), v.get("set", {}))
            for v in cfg["variants"]
        },
        "inputs": {
            "photo": "data/raw/<id>.jpg",
            "depth_labels": "tests/fixtures/full/<id>/ (없으면 data/out/<id>__unc · c_map)",
            "annotations": "data/annot/<id>.labels.npz · pairs.json · <주석자>.json",
            "source_by_image": {i: input_paths(i)[2] for i in ids},
        },
        "python": platform.python_version(),
    }

    def start() -> None:
        # 사전 검사를 통과한 뒤에야 폴더와 manifest 를 만든다 — 검사에서 멈추면 아무것도 남지 않는다
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    run(cfg, ids, on_variant=save, on_ready=start)  # 변형마다 표를 바로 저장한다
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
