#!/usr/bin/env python
"""G1 판정 — 가림 관계 그래프의 순환을 센다 (L2-8 결과를 읽는 계측기).

    python scripts/gates/g1_cycles.py --all --tau 0.05
    python scripts/gates/g1_cycles.py --all --tau 0.05 --min-boundary 10 --max-area 40
    python scripts/gates/g1_cycles.py p041_object_cc0 --tau 0.05 --render out.png

`docs/gates.md` 의 G1 표를 채우는 것이 이 스크립트의 목적이다.

    G1  2주차  크기 3 이상 강결합 성분을 포함한 이미지 비율  10 % 이상

파이프라인 단계가 아니다. `run_merge.py` 와 `run_relation.py` 가 만든 산출물을
읽어 게이트 숫자만 뽑는다. `src/` 를 바꾸지 않는다.

왜 필터가 필요한가
------------------
`relation.py` 의 방향은 **공유 경계 근처 밴드의 깊이 중앙값**으로 정한다. 영역
전체의 대표 깊이가 아니다. 그래서 내부 깊이가 넓게 퍼진 영역은 이웃마다 다른
깊이로 비교되고, 거기서 순환이 생긴다. 뒤집어 말하면 **영역마다 깊이가 하나로
정해지는 한 밴드 비교는 전순서를 만들고 순환은 원리상 나올 수 없다.**

따라서 필터 없이 센 순환은 "상호 가림이 있다" 가 아니라 "깊이가 하나로 정해지지
않는 영역이 있다" 를 뜻할 수 있다. 필터를 켠 값과 끈 값 중 어느 쪽을 G1
판정값으로 쓸지는 팀이 정한다.

인접만 센 값과 비인접을 더한 값은 **한 번 실행에 둘 다** 낸다. gates.md 는
인접만 센 값으로 판정하고 비인접을 더한 값은 참고로 적는다. 두 번 돌려 사람이
맞춰 붙이면 분모가 어긋나기 쉬워서, 같은 필터·같은 분모로 나란히 낸다.

  --min-boundary  공유 경계가 이 화소 수 미만인 간선을 뺀다.
                  `docs/annotation-guide.md` 가 "판단 근거가 없다" 고 규정한 값.
  --max-range     영역 내부 깊이 범위(p90-p10)가 이 값을 넘는 영역을 뺀다.
  --max-area      화면에서 차지하는 비율이 이 % 를 넘는 영역을 뺀다.

전부 기본값은 **끄기**다. 필터를 켠 값을 판정에 쓰려면 명시해야 한다.

깊이 범위 필터를 조심할 것 — 진짜 순환도 지운다
-----------------------------------------------
``tests/fixtures/`` 의 합성 표본에는 손으로 그린 **진짜** 순환 [3, 4, 5] 이 있다
(손이 머그를 감싼 장면). 그런데 손바닥의 내부 깊이 범위는 **0.505** 다. 손이
굽어 있으니 당연하다. ``--max-range 0.30`` 을 걸면 이 진짜 순환이 사라진다.

실제 사진에서 가짜 순환을 만든 영역(p041 영역 5)의 범위는 0.569 로
거의 같다. 다른 것은 면적이다 — 손바닥 8.3 % 대 영역 5 의 52.3 %.

**깊이 범위만으로는 진짜와 가짜를 구분할 수 없다.** 분할 실패를 골라내려면
``--max-area`` 쪽이 맞다. ``tests/gates/test_g1_cycles.py`` 가 이 반례를 묶어둔다.

입력
----
``data/out/<image_id>/tau_<τ>/labels.npy``  (run_merge.py)
``data/out/<image_id>/depth.npz``           (run_depth.py)
``--tau raw`` 를 주면 병합 전 ``data/out/<image_id>/labels.npy`` 를 쓴다.

경계 화소는 ``graph.adjacency.boundary_pixels`` 로 센다 (g3_supports.py 와 같다).
그 정의가 ``tests/fixtures/toy_boundary.npz`` 와 같다는 것은
``tests/gates/test_g1_cycles.py`` 가 묶어두고 있다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

MIN_SCC = 3
"""docs/gates.md 의 G1 기준. 이보다 작은 강결합 성분은 세지 않는다."""

EDGE_MODES = ("adjacent", "with_nonadjacent")
"""한 번 실행에 두 가지를 같이 센다. 앞이 판정값, 뒤가 참고값이다."""


def _find_labels_dir(out_dir: Path, image_id: str, tau: str) -> Path:
    base_dir = out_dir / image_id
    return base_dir if tau == "raw" else base_dir / f"tau_{tau}"


def _build_boundary_from_labels(label_map):
    """쌍별 공유 경계 화소. 키 "{a}-{b}" (a<b), 값 int32 [N,2] (row, col).

    relation.load_boundary 가 검사하는 계약과 같은 형식이다. 예은 쪽
    boundary.npz 가 있으면 --boundary 로 그것을 쓴다.
    """
    import numpy as np

    from paper_theater.graph.adjacency import boundary_pixels

    boundary = {}
    for (u, v), coords in boundary_pixels(label_map).items():
        both_sides = np.concatenate([coords[:, :2], coords[:, 2:]], axis=0)
        boundary[f"{u}-{v}"] = np.unique(both_sides, axis=0).astype(np.int32)
    return boundary


def _compute_region_depth_ranges(label_map, depth_map):
    """영역별 내부 깊이 범위 p90-p10."""
    import numpy as np

    num_regions = int(label_map.max()) + 1
    depth_ranges = np.zeros(num_regions, dtype=np.float64)
    for region_id in range(num_regions):
        mask = label_map == region_id
        if mask.any():
            low, high = np.percentile(depth_map[mask], [10, 90])
            depth_ranges[region_id] = float(high - low)
    return depth_ranges


def _compute_scc_stats(edges, kept_regions, min_boundary, dropped_regions):
    """간선 목록 하나에 필터를 걸고 SCC 를 센다."""
    import networkx as nx

    kept_edges, num_dropped = [], 0
    for edge in edges:
        if edge["a"] in dropped_regions or edge["b"] in dropped_regions:
            num_dropped += 1
            continue
        boundary_len_px = edge["features"]["boundary_len_px"]
        if boundary_len_px is not None and boundary_len_px < min_boundary:
            num_dropped += 1
            continue
        kept_edges.append(edge)

    graph = nx.DiGraph()
    graph.add_nodes_from(kept_regions)
    for edge in kept_edges:
        if edge["direction"] == 1:
            graph.add_edge(edge["a"], edge["b"])
        elif edge["direction"] == -1:
            graph.add_edge(edge["b"], edge["a"])

    sccs = [sorted(component) for component in nx.strongly_connected_components(graph)]
    sccs = sorted((scc for scc in sccs if len(scc) >= MIN_SCC), key=len, reverse=True)
    num_undecided = sum(1 for edge in kept_edges if edge["direction"] == 0)
    return {
        "num_edges": len(edges),
        "num_edges_kept": len(kept_edges),
        "num_edges_dropped": num_dropped,
        "num_undecided": num_undecided,
        "undecided_pct": (round(100 * num_undecided / len(kept_edges), 1) if kept_edges else None),
        "num_scc": len(sccs),
        "max_scc": len(sccs[0]) if sccs else 0,
        "scc": sccs[:5],
    }


def compute_cycle_stats(
    label_map,
    depth_map,
    boundary,
    min_boundary=0,
    max_range=None,
    max_area_pct=None,
):
    """한 장의 G1 관련 값. 인접만 센 것과 비인접을 더한 것을 같은 필터로 함께 낸다.

    ``num_edges_adjacent`` · ``num_edges_nonadjacent`` 는 필터 전 간선 수다.
    ``adjacent`` 가 판정값, ``with_nonadjacent`` 가 참고값이다 (gates.md).
    """
    import numpy as np

    from paper_theater.pixel.relation import adjacent_edges, nonadjacent_edges

    adjacent = list(adjacent_edges(label_map, depth_map, boundary))
    # 인접 쌍 키를 넘겨야 비인접 검사가 인접 쌍을 다시 만들지 않는다 (L2-10)
    nonadjacent = list(nonadjacent_edges(label_map, depth_map, set(boundary)))

    num_regions = int(label_map.max()) + 1
    areas = np.bincount(label_map.ravel(), minlength=num_regions)
    dropped_regions = set()
    if max_range is not None:
        depth_ranges = _compute_region_depth_ranges(label_map, depth_map)
        dropped_regions |= {
            region_id for region_id in range(num_regions) if depth_ranges[region_id] > max_range
        }
    if max_area_pct is not None:
        limit_px = max_area_pct / 100 * label_map.size
        dropped_regions |= {
            region_id for region_id in range(num_regions) if areas[region_id] > limit_px
        }
    kept_regions = [
        region_id for region_id in range(num_regions) if region_id not in dropped_regions
    ]

    return {
        "num_regions": num_regions,
        "num_regions_dropped": len(dropped_regions),
        "largest_region_pct": round(100 * float(areas.max()) / label_map.size, 1),
        "num_edges_adjacent": len(adjacent),
        "num_edges_nonadjacent": len(nonadjacent),
        "adjacent": _compute_scc_stats(adjacent, kept_regions, min_boundary, dropped_regions),
        "with_nonadjacent": _compute_scc_stats(
            adjacent + nonadjacent, kept_regions, min_boundary, dropped_regions
        ),
    }


def save_cycle_render(label_map, image_path, members, out_path):
    """순환에 든 영역을 원본 사진 위에 칠해 저장한다. 육안 확인용."""
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    if img is None:
        raise SystemExit(f"사진을 열 수 없다: {image_path}")
    img = cv2.resize(img, (label_map.shape[1], label_map.shape[0]), interpolation=cv2.INTER_AREA)
    colors = [(0, 0, 255), (0, 180, 255), (0, 220, 0), (255, 120, 0), (255, 0, 200), (200, 0, 255)]
    overlay = (img * 0.35).astype(np.uint8)
    for index, region_id in enumerate(members):
        mask = label_map == region_id
        if not mask.any():
            continue
        color = np.array(colors[index % len(colors)])
        overlay[mask] = (img[mask] * 0.45 + color * 0.55).astype(np.uint8)
        row_idx, col_idx = np.nonzero(mask)
        cv2.putText(
            overlay,
            str(region_id),
            (int(col_idx.mean()) - 10, int(row_idx.mean())),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
        )
    cv2.imwrite(str(out_path), overlay)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("images", nargs="*", help="image_id (data/out 아래 폴더 이름)")
    parser.add_argument("--all", action="store_true", help="data/out 전체")
    parser.add_argument("--tau", default="raw", help='병합 τ. "raw" 면 병합 전 (기본)')
    parser.add_argument(
        "--min-boundary",
        type=int,
        default=0,
        help="공유 경계가 이 화소 수 미만인 간선을 뺀다 (기본 0 = 끄기)",
    )
    parser.add_argument(
        "--max-range",
        type=float,
        default=None,
        help="내부 깊이 범위(p90-p10)가 이 값을 넘는 영역을 뺀다 (기본 끄기)",
    )
    parser.add_argument(
        "--max-area",
        type=float,
        default=None,
        dest="max_area_pct",
        help="화면 비율이 이 %% 를 넘는 영역을 뺀다 (기본 끄기). 분할 실패를 골라낸다",
    )
    parser.add_argument(
        "--boundary", default=None, help="예은 쪽 boundary.npz (없으면 라벨맵에서 센다)"
    )
    parser.add_argument(
        "--render", default=None, help="가장 큰 순환을 이 경로에 그림으로 저장 (사진 하나일 때만)"
    )
    parser.add_argument("--json", dest="json_out", default=None, help="결과를 JSON 으로 저장")
    args = parser.parse_args()

    # --render 는 사진 한 장의 순환을 그린다. 여러 장이면 어느 것을 그릴지 정할 수
    # 없어 아무것도 안 그리고 넘어가던 것을 여기서 막는다.
    if args.render and (args.all or len(args.images) != 1):
        parser.error("--render 는 사진 하나를 지정할 때만 쓸 수 있다 (--all 과 같이 못 쓴다)")
    # --boundary 파일 하나는 라벨맵 하나에 속한다. 여러 장에 같은 파일을 쓰면 다른
    # 라벨맵에 엉뚱한 간선이 붙거나 좌표가 어긋난다.
    if args.boundary and (args.all or len(args.images) != 1):
        parser.error("--boundary 는 사진 하나를 지정할 때만 쓸 수 있다 (--all 과 같이 못 쓴다)")

    import numpy as np

    from paper_theater.config import CFG
    from paper_theater.pixel.relation import load_boundary

    out_dir = CFG.data_out_dir
    if args.all:
        image_ids = sorted(path.name for path in out_dir.iterdir() if path.is_dir())
    else:
        image_ids = args.images
    if not image_ids:
        raise SystemExit("사진을 지정하거나 --all 을 줄 것.")

    if args.min_boundary or args.max_range is not None or args.max_area_pct is not None:
        conditions = [f"경계 >= {args.min_boundary} px"]
        if args.max_range is not None:
            conditions.append(f"영역 내부 깊이 범위 <= {args.max_range}")
        if args.max_area_pct is not None:
            conditions.append(f"영역 면적 <= {args.max_area_pct} %")
        print("필터: " + ", ".join(conditions) + "\n")

    # 파일은 한 번만 읽는다 (위에서 사진이 하나인 것을 확인했다)
    given_boundary = load_boundary(args.boundary) if args.boundary else None

    rows, skipped = [], []
    for image_id in image_ids:
        labels_path = _find_labels_dir(out_dir, image_id, args.tau) / "labels.npy"
        depth_path = out_dir / image_id / "depth.npz"
        if not labels_path.exists() or not depth_path.exists():
            skipped.append(image_id)
            continue
        label_map = np.load(labels_path)
        depth_map = np.load(depth_path)["depth"]
        if given_boundary is not None:
            boundary = given_boundary
        else:
            boundary = _build_boundary_from_labels(label_map)
        row = compute_cycle_stats(
            label_map,
            depth_map,
            boundary,
            min_boundary=args.min_boundary,
            max_range=args.max_range,
            max_area_pct=args.max_area_pct,
        )
        row["image_id"] = image_id
        rows.append(row)

        largest = row["adjacent"]["scc"]
        if args.render and largest:
            image_path = CFG.data_raw_dir / f"{image_id}.jpg"
            save_cycle_render(label_map, image_path, largest[0], Path(args.render))
            print(f"가장 큰 순환을 그렸다 → {args.render}\n")
        elif args.render:
            print("그릴 순환이 없다 (인접 기준 크기 3 이상 SCC 없음).\n")

    if not rows:
        raise SystemExit("잴 수 있는 사진이 없다. run_merge.py / run_depth.py 를 먼저 돌릴 것.")

    header = (
        f"{'사진':<24}{'영역':>5}{'인접':>6}{'비인접':>7}{'미정%':>7}"
        f"{'SCC':>5}{'최대':>5}{'SCC+':>6}{'최대+':>6}{'최대영역%':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        adjacent_stats, combined_stats = row["adjacent"], row["with_nonadjacent"]
        undecided_text = (
            "-"
            if adjacent_stats["undecided_pct"] is None
            else f"{adjacent_stats['undecided_pct']:.1f}"
        )
        print(
            f"{row['image_id'][:23]:<24}{row['num_regions']:>5}{adjacent_stats['num_edges_kept']:>6}"
            f"{combined_stats['num_edges_kept'] - adjacent_stats['num_edges_kept']:>7}{undecided_text:>7}"
            f"{adjacent_stats['num_scc']:>5}{adjacent_stats['max_scc']:>5}"
            f"{combined_stats['num_scc']:>6}{combined_stats['max_scc']:>6}"
            f"{row['largest_region_pct']:>9.1f}"
        )
    print("(+ 는 비인접 간선을 더해 센 참고값)")

    summary = {}
    for mode in EDGE_MODES:
        num_hit = sum(1 for row in rows if row[mode]["max_scc"] >= MIN_SCC)
        summary[mode] = {"num_images_with_cycle": num_hit, "pct": 100 * num_hit / len(rows)}
    judged, reference = summary["adjacent"], summary["with_nonadjacent"]
    print()
    print(
        f"크기 {MIN_SCC} 이상 SCC 를 가진 이미지 (인접, 판정값): "
        f"{judged['num_images_with_cycle']} / {len(rows)} = {judged['pct']:.1f} %"
    )
    print(
        f"크기 {MIN_SCC} 이상 SCC 를 가진 이미지 (비인접 포함, 참고): "
        f"{reference['num_images_with_cycle']} / {len(rows)} = {reference['pct']:.1f} %"
    )
    print(f"G1 기준 10 % → {'통과' if judged['pct'] >= 10 else '미달'}")
    if skipped:
        more = " ..." if len(skipped) > 8 else ""
        print(f"\n건너뜀 ({len(skipped)}장, 산출물 없음): {', '.join(skipped[:8])}{more}")

    if args.json_out:
        payload = {
            "tau": args.tau,
            "min_boundary": args.min_boundary,
            "max_range": args.max_range,
            "max_area_pct": args.max_area_pct,
            "min_scc": MIN_SCC,
            "num_images": len(rows),
            "adjacent": {**judged, "pct": round(judged["pct"], 1)},
            "with_nonadjacent": {**reference, "pct": round(reference["pct"], 1)},
            "rows": rows,
        }
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n→ {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
