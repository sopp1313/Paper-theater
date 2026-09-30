#!/usr/bin/env python
"""G3 계측기 — 고립 성분과 직선 지지의 절단 가시성 (docs/gates.md).

    python scripts/gates/g3_supports.py --all --tau 0.05
    python scripts/gates/g3_supports.py p041_object_cc0 --tau 0.05 --json g3.json

``docs/gates.md`` 의 G3 기준은 이렇게 고정돼 있다.

    이미지당 고립 성분 평균 **3개 이상**, 그리고
    직선 지지의 절단 가시성이 **전체 가림 경계 길이의 5 % 초과**

**그런데 두 값을 어떻게 세는지가 레포에 없다.** 제안서에만 있고 옮겨오지
않았다. 아래가 이 스크립트가 쓴 정의다. 기준(3개, 5 %)은 고정이지만 정의는
고정된 적이 없으므로, **판정에 쓰기 전에 팀이 확인해야 한다.** 다르게 세야
하면 이 파일만 고치면 된다.

정의를 이렇게 잡은 이유는 G3 의 미달 시 조치에서 거꾸로 읽었다 — "형상 이완
미착수 확정, 직선 지지 baseline 사용". 즉 G3 는 **직선 지지만으로 버틸 수
있는가**를 묻는다. 뜨는 조각이 적거나(3개 미만) 지지대가 눈에 안 띄면(5 %
이하) 형상 이완은 필요 없다는 뜻이다.

층 나누기
---------
방향이 정해진 간선(``direction != 0``)만으로 방향 그래프를 만들고, SCC 로
응축한 뒤 **최장경로 레벨**을 층 번호로 쓴다. 0 층이 가장 앞이다.

3.2(시트 배정 정수계획)가 아직 없어서 이것이 시트의 **대용**이다. 최장경로
레벨은 간선 순서를 지키는 **최소 층 수**라, 실제 배정의 층은 이보다 적을 수
없다. 다만 층이 늘어난다고 고립 조각이 반드시 늘지도 않는다 (한 층을 둘로
쪼개면 조각이 각각 이어질 수도 있다). **그러므로 이 값은 근사이지 상한도
하한도 아니다.** 3.2 가 나오면 실제 배정으로 다시 재야 한다.

미정 간선은 순서를 못 정하므로 층을 가르는 데 쓰지 않는다. 그래서 **방향이
정해진 간선이 하나도 없는 영역은 전부 0 층에 몰린다** — 그 수를 `무관계`
열로 따로 낸다. 미정 비율이 높은 사진일수록 이 값이 커지고, 0 층이 잘게
갈라져 고립 성분이 부풀 수 있다. 이것도 판정 전에 봐야 할 자리다.

고립 성분
---------
한 층에 속한 영역들의 합집합을 4-연결로 세어 조각이 ``c`` 개면 ``c - 1`` 이
그 층의 고립 성분이다. **종이 한 장으로 그 층을 자르면 공중에 뜨는 조각의
수**다. 층마다 세어 합한 것이 그 이미지의 고립 성분 수다.

직선 지지
---------
한 층의 조각들을 잇는 최소 신장 트리. 간선 길이는 두 조각 사이 **최단
직선거리**[px]다. 조각 ``c`` 개면 지지대 ``c - 1`` 개다. 이것이 "직선 지지
baseline" 이다 — 형상을 건드리지 않고 조각을 붙이는 가장 단순한 방법.

절단 가시성
-----------
지지대 길이 합 / **가림 경계 길이 합**. 분모는 방향이 정해진 간선의 경계
길이만 센다. 방향이 없는 경계는 애초에 자를 일이 없어서다. 분모를 전체
인접 경계로 잡은 값도 같이 내보낸다 (`참고` 열) — 어느 쪽이 판정값인지도
팀이 정해야 한다.

계측기이지 파이프라인 단계가 아니다. ``run_merge.py`` / ``run_depth.py`` 의
산출물을 읽기만 하고 ``src/`` 는 건드리지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.graph.adjacency import boundary_pixels
from paper_theater.pixel.relation import adjacent_edges

MIN_ISOLATED = 3.0  # 이미지당 고립 성분 평균 기준 (docs/gates.md)
MAX_VISIBILITY = 0.05  # 절단 가시성 기준
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)  # 4-연결


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------


def _load_outputs(image_id: str, tau: str) -> tuple[np.ndarray, np.ndarray]:
    folder = CFG.data_out_dir / image_id
    if tau == "raw":
        labels_path = folder / "labels.npy"
    else:
        labels_path = folder / f"tau_{tau}" / "labels.npy"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"{labels_path} 가 없다. run_segment.py / run_merge.py 를 먼저 돌릴 것"
        )
    depth_path = next(
        (
            candidate / "depth.npz"
            for candidate in (labels_path.parent, folder)
            if (candidate / "depth.npz").exists()
        ),
        None,
    )
    if depth_path is None:
        raise FileNotFoundError(f"{image_id}: depth.npz 가 없다. run_depth.py 를 먼저 돌릴 것")
    return np.load(labels_path), np.load(depth_path)["depth"]


def _build_boundary_dict(label_map: np.ndarray) -> dict[str, np.ndarray]:
    """``relation.adjacent_edges`` 가 받는 꼴로. 양쪽 화소를 합친 고유 좌표다."""
    boundary = {}
    for (u, v), coords in boundary_pixels(label_map).items():
        both_sides = np.concatenate([coords[:, :2], coords[:, 2:]], axis=0).astype(np.int64)
        boundary[f"{u}-{v}"] = np.unique(both_sides, axis=0)
    return boundary


# ---------------------------------------------------------------------------
# 층 나누기
# ---------------------------------------------------------------------------


def compute_layers(edges: list[dict], regions: list[int]) -> dict[int, int]:
    """영역마다 층 번호. 0 이 가장 앞이다.

    방향이 정해진 간선만 쓴다. 순환은 SCC 로 응축해 한 노드로 본다 — 순환
    안에서는 앞뒤를 못 정하므로 같은 층에 둘 수밖에 없다.
    """
    import networkx as nx

    from paper_theater.graph.cycles import strongly_connected_components

    graph = nx.DiGraph()
    graph.add_nodes_from(regions)
    for edge in edges:
        if edge["direction"] == 1:
            graph.add_edge(edge["a"], edge["b"])  # a 가 앞
        elif edge["direction"] == -1:
            graph.add_edge(edge["b"], edge["a"])

    scc_of = {}
    sccs = strongly_connected_components(graph)
    for scc_id, scc in enumerate(sccs):
        for region_id in scc:
            scc_of[region_id] = scc_id

    condensed = nx.DiGraph()
    condensed.add_nodes_from(range(len(sccs)))
    for u, v in graph.edges():
        if scc_of[u] != scc_of[v]:
            condensed.add_edge(scc_of[u], scc_of[v])

    levels = {node: 0 for node in condensed.nodes}
    for node in nx.topological_sort(condensed):
        for successor in condensed.successors(node):
            levels[successor] = max(levels[successor], levels[node] + 1)
    return {region_id: levels[scc_of[region_id]] for region_id in regions}


# ---------------------------------------------------------------------------
# 고립 성분과 지지대
# ---------------------------------------------------------------------------


def _find_piece_rims(mask: np.ndarray) -> list[np.ndarray]:
    """마스크의 4-연결 성분. 각 원소는 그 성분의 **가장자리** 화소 (N,2) int64.

    가장자리만 남기는 이유는, 두 조각 사이 가장 가까운 화소 짝은 반드시 양쪽
    가장자리에 있기 때문이다. 속을 빼면 큰 조각에서도 표본을 뽑지 않고
    **정확한** 거리를 낼 수 있다. 조각 수는 그대로이므로 고립 성분 세기에는
    영향이 없다.
    """
    from scipy.ndimage import binary_erosion
    from scipy.ndimage import label as label_components

    component_map, num_components = label_components(mask, structure=_CROSS)
    rims = []
    for index in range(num_components):
        piece = component_map == index + 1
        rim = piece & ~binary_erosion(piece, structure=_CROSS, border_value=0)
        rims.append(np.argwhere(rim))
    return rims


def _compute_min_gap_px(first_rim: np.ndarray, second_rim: np.ndarray) -> float:
    """두 화소 집합 사이 **정확한** 최단 직선거리 [px].

    표본을 뽑아 재면 가장 가까운 짝이 빠질 수 있고, 그러면 거리가 실제보다
    크게 나온다. 지지대가 길어지면 가시성이 부풀어 기준 근처에서 판정이
    뒤집힌다. 가장자리 화소만 넘어오므로 전부 봐도 비싸지 않다.
    """
    from scipy.spatial import cKDTree

    return float(cKDTree(second_rim).query(first_rim, k=1)[0].min())


def compute_support_len_px(rims: list[np.ndarray]) -> float:
    """조각들을 잇는 최소 신장 트리의 길이 합 [px]. 조각이 하나면 0."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    num_pieces = len(rims)
    if num_pieces < 2:
        return 0.0
    gaps_px = np.zeros((num_pieces, num_pieces))
    for i in range(num_pieces):
        for j in range(i + 1, num_pieces):
            gaps_px[i, j] = gaps_px[j, i] = _compute_min_gap_px(rims[i], rims[j])
    # 거리 0 은 csr 에서 "간선 없음" 이 되므로 아주 작은 값으로 올린다
    gaps_px[gaps_px == 0] = 1e-9
    np.fill_diagonal(gaps_px, 0.0)
    return float(minimum_spanning_tree(csr_matrix(gaps_px)).sum())


# ---------------------------------------------------------------------------
# 한 장 재기
# ---------------------------------------------------------------------------


def compute_support_stats(
    label_map: np.ndarray, depth_map: np.ndarray, boundary: dict[str, np.ndarray]
) -> dict:
    """한 장의 G3 값. 층마다 고립 성분과 지지대 길이를 센다."""
    edges = adjacent_edges(label_map, depth_map, boundary)
    regions = sorted(int(region_id) for region_id in np.unique(label_map))
    layers = compute_layers(edges, regions)

    anchored = {edge["a"] for edge in edges if edge["direction"] != 0} | {
        edge["b"] for edge in edges if edge["direction"] != 0
    }
    unanchored = [region_id for region_id in regions if region_id not in anchored]

    num_isolated = 0
    num_pieces = 0
    support_len_px = 0.0
    per_layer = []
    for layer in sorted(set(layers.values())):
        members = [region_id for region_id in regions if layers[region_id] == layer]
        rims = _find_piece_rims(np.isin(label_map, members))
        num_isolated += max(len(rims) - 1, 0)
        num_pieces += len(rims)
        layer_support_px = compute_support_len_px(rims)
        support_len_px += layer_support_px
        per_layer.append(
            {
                "layer": layer,
                "num_regions": len(members),
                "num_pieces": len(rims),
                "support_len_px": layer_support_px,
            }
        )

    occlusion_len_px = sum(
        edge["features"]["boundary_len_px"] for edge in edges if edge["direction"] != 0
    )
    adjacent_len_px = sum(edge["features"]["boundary_len_px"] for edge in edges)
    return {
        "num_regions": len(regions),
        "num_edges": len(edges),
        "num_undecided": sum(1 for edge in edges if edge["direction"] == 0),
        "num_unanchored": len(unanchored),
        "num_layers": len(per_layer),
        "num_pieces": num_pieces,
        "num_isolated": num_isolated,
        "support_len_px": support_len_px,
        "occlusion_len_px": occlusion_len_px,
        "adjacent_len_px": adjacent_len_px,
        "visibility": support_len_px / occlusion_len_px if occlusion_len_px else None,
        "visibility_all": support_len_px / adjacent_len_px if adjacent_len_px else None,
        "per_layer": per_layer,
    }


def compute_overall_visibility(rows: list[dict]) -> tuple[float | None, float | None]:
    """여러 장을 합친 절단 가시성 (가림 경계 기준, 전체 인접 경계 기준).

    분모가 0 이면 **None** 이다. 한 장짜리 :func:`compute_support_stats` 와 같은
    규칙이다 — "재 보니 0" 과 "잴 수 없음" 은 다르다.
    """
    support_len_px = sum(row["support_len_px"] for row in rows)
    occlusion_len_px = sum(row["occlusion_len_px"] for row in rows)
    adjacent_len_px = sum(row["adjacent_len_px"] for row in rows)
    visibility = support_len_px / occlusion_len_px if occlusion_len_px else None
    visibility_all = support_len_px / adjacent_len_px if adjacent_len_px else None
    return visibility, visibility_all


def _format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:6.2f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _save_json(path, record) -> None:
    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {path}  (verdict: {record['verdict']})")


def _find_image_ids(args) -> list[str]:
    """``--all`` 은 **사진 폴더만** 고른다.

    ``run_segment.py --tag`` 와 sweep 은 ``<image_id>__<tag>`` 로 따로 저장한다
    (`p041_object_cc0__sweepC` 같은 것). 그것들은 같은 사진의 다른 설정이라
    표본에 섞이면 한 사진을 여러 번 세게 된다. 게다가 병합을 안 돌린 것이
    대부분이라 "빠진 사진" 으로 잡혀 판정이 막힌다.
    """
    if args.all:
        return sorted(
            folder.name
            for folder in CFG.data_out_dir.iterdir()
            if folder.is_dir() and "__" not in folder.name
        )
    return args.images


def main() -> int:
    parser = argparse.ArgumentParser(description="G3 계측기 — 고립 성분과 직선 지지 가시성")
    parser.add_argument("images", nargs="*", help="image_id. --all 이면 비워둔다")
    parser.add_argument("--all", action="store_true", help="data/out 아래 전부")
    parser.add_argument("--tau", default="raw", help="병합 τ. 'raw' 면 병합 전 (기본)")
    parser.add_argument("--json", default=None, help="판정 기록에 붙일 형태로 저장")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="산출물이 없는 사진을 건너뛰고도 판정을 낸다. 표본이 달라진다",
    )
    args = parser.parse_args()

    image_ids = _find_image_ids(args)
    if not image_ids:
        parser.error("사진을 지정하거나 --all 을 줄 것")

    rows = []
    skipped = []
    print(
        f"{'사진':26s} {'영역':>5s} {'무관계':>6s} {'층':>4s} "
        f"{'조각':>5s} {'고립':>5s} {'지지px':>8s} {'가시성':>7s}"
    )
    print("-" * 78)
    for image_id in image_ids:
        try:
            label_map, depth_map = _load_outputs(image_id, args.tau)
        except FileNotFoundError as error:
            print(f"{image_id:26s} 건너뜀 — {error}")
            skipped.append(image_id)
            continue
        row = compute_support_stats(label_map, depth_map, _build_boundary_dict(label_map))
        row["image_id"] = image_id
        rows.append(row)
        visibility_text = _format_pct(row["visibility"])
        print(
            f"{image_id:26s} {row['num_regions']:5d} {row['num_unanchored']:6d} "
            f"{row['num_layers']:4d} {row['num_pieces']:5d} {row['num_isolated']:5d} "
            f"{row['support_len_px']:8.0f} {visibility_text:>7s}"
        )

    criteria = {"min_isolated": MIN_ISOLATED, "max_visibility": MAX_VISIBILITY}
    if not rows:
        print("잰 것이 없다.")
        # **한 장도 못 쟀을 때도 쓴다.** 안 쓰고 나가면 같은 경로에 있던 앞선
        # 실행의 "통과" 가 그대로 남아 게이트 근거로 읽힌다. 아래 판정 보류와
        # 같은 이유다 — 없는 결과보다 낡은 결과가 위험하다.
        if args.json:
            _save_json(
                args.json,
                {
                    "tau": args.tau,
                    "num_requested": len(image_ids),
                    "num_images": 0,
                    "skipped": skipped,
                    "is_partial": True,
                    "mean_isolated": None,
                    "visibility": None,
                    "visibility_all": None,
                    "criteria": criteria,
                    "verdict": "no_data",
                    "images": [],
                },
            )
        return 1

    num_images = len(rows)
    mean_isolated = sum(row["num_isolated"] for row in rows) / num_images
    visibility, visibility_all = compute_overall_visibility(rows)

    print()
    print(f"표본 {num_images}장 · τ={args.tau}")
    print(
        f"  이미지당 고립 성분 평균   {mean_isolated:6.2f}   기준 {MIN_ISOLATED:.0f} 이상 → ",
        end="",
    )
    print("충족" if mean_isolated >= MIN_ISOLATED else "미달")
    is_visibility_ok = visibility is not None and visibility > MAX_VISIBILITY
    if visibility is None:
        # 판정할 수 없다. 기준을 "넘지 못한" 것으로 세지만 이유를 같이 남긴다.
        print(
            f"  절단 가시성 (가림 경계)        —   기준 {MAX_VISIBILITY * 100:.0f}% 초과 → "
            "판정 불가 (방향이 정해진 가림 경계가 0 이다. 미달로 센다)"
        )
    else:
        print(
            f"  절단 가시성 (가림 경계)   {_format_pct(visibility)}  "
            f"기준 {MAX_VISIBILITY * 100:.0f}% 초과 → " + ("충족" if is_visibility_ok else "미달")
        )
    print(f"  (참고) 전체 인접 경계 기준 {_format_pct(visibility_all)}")
    mean_unanchored = sum(row["num_unanchored"] for row in rows) / num_images
    print(f"  (참고) 이미지당 무관계 영역 {mean_unanchored:6.2f}  ← 전부 0 층에 몰린다")
    print()
    is_pass = mean_isolated >= MIN_ISOLATED and is_visibility_ok

    # 요청한 사진 중 일부가 빠졌는데 판정을 내면, 기록된 표본과 실제로 잰
    # 표본이 어긋난다. 게이트 판정은 표본이 곧 근거다. 그래서 막는다.
    is_withheld = bool(skipped) and not args.allow_partial
    if is_withheld:
        verdict = "withheld"
    elif skipped:
        verdict = "pass_partial" if is_pass else "fail_partial"
    else:
        verdict = "pass" if is_pass else "fail"

    if is_withheld:
        more = " …" if len(skipped) > 5 else ""
        print(f"요청 {len(image_ids)}장 중 {len(skipped)}장이 빠졌다: {skipped[:5]}{more}")
        print("**판정을 내지 않는다.** run_merge.py 로 빠진 사진을 채우거나,")
        print("표본이 줄어도 된다면 --allow-partial 을 줄 것.")
    else:
        result_text = "통과" if is_pass else "미달"
        if skipped:
            result_text += f" (부분 표본 — 요청 {len(image_ids)}장 중 {num_images}장만 쟀다)"
        print(f"G3 → {result_text} (둘 다 충족해야 한다)")
        print()
        print("위 정의(세는 방법)는 팀 확인 전이다.")

    # 판정을 안 내는 경우에도 **반드시 쓴다.** 같은 경로를 다시 쓰는 습관이라,
    # 안 쓰고 나가면 앞선 실행의 "통과" 가 그대로 남아 그게 근거로 읽힌다.
    # verdict 는 pass / fail / pass_partial / fail_partial / withheld / no_data 다 —
    # 읽는 쪽이 num_images 와 skipped 를 따로 들여다보지 않아도 알 수 있게 한다.
    if args.json:
        _save_json(
            args.json,
            {
                "tau": args.tau,
                "num_requested": len(image_ids),
                "num_images": num_images,
                "skipped": skipped,
                "is_partial": bool(skipped),
                "mean_isolated": mean_isolated,
                "visibility": visibility,
                "visibility_all": visibility_all,
                # None 인 이유를 남긴다. 읽는 쪽이 0 과 헷갈리지 않게.
                "visibility_note": (
                    "방향이 정해진 가림 경계가 0 이라 낼 수 없다" if visibility is None else None
                ),
                "criteria": criteria,
                "verdict": verdict,
                "images": rows,
            },
        )
    return 2 if is_withheld else 0


if __name__ == "__main__":
    raise SystemExit(main())
