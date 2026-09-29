#!/usr/bin/env python
"""G1 판정 — 가림 관계 그래프의 순환을 센다 (L2-8 결과를 읽는 계측기).

    python scripts/gates/g1_cycles.py --all --tau 0.05
    python scripts/gates/g1_cycles.py --all --tau 0.05 --min-boundary 10 --max-range 0.30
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
않는 영역이 있다" 를 뜻할 수 있다. 이 스크립트는 **두 값을 모두 출력한다.**
어느 쪽을 G1 판정값으로 쓸지는 팀이 정한다 (`docs/experiments.md` 참고).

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

``docs/experiments.md`` 에서 p041 의 가짜 순환을 만든 영역 5 의 범위는 0.569 로
거의 같다. 다른 것은 면적이다 — 손바닥 8.3 % 대 영역 5 의 52.3 %.

**깊이 범위만으로는 진짜와 가짜를 구분할 수 없다.** 분할 실패를 골라내려면
``--max-area`` 쪽이 맞다. ``tests/gates/test_g1_cycles.py`` 가 이 반례를 묶어둔다.

입력
----
``data/out/<image_id>/tau_<τ>/labels.npy``  (run_merge.py)
``data/out/<image_id>/depth.npz``           (run_depth.py)
``--tau raw`` 를 주면 병합 전 ``data/out/<image_id>/labels.npy`` 를 쓴다.

경계 화소는 ``band.boundary_side_pixels`` 로 센다 (L3-7). 그 정의가
``relation.boundary_lengths`` 및 ``tests/fixtures/toy_boundary.npz`` 와 같다는
것은 ``tests/pixel/test_band.py`` 가 묶어두고 있다.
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


def _labels_dir(out_dir: Path, image_id: str, tau: str) -> Path:
    base = out_dir / image_id
    return base if tau == "raw" else base / f"tau_{tau}"


def _boundary_from_labels(labels):
    """쌍별 공유 경계 화소. 키 "{a}-{b}" (a<b), 값 int32 [N,2] (row, col).

    relation.load_boundary 가 검사하는 계약과 같은 형식이다. 예은 쪽
    boundary.npz 가 있으면 --boundary 로 그것을 쓴다.
    """
    import numpy as np

    from paper_theater.pixel.band import boundary_side_pixels
    from paper_theater.pixel.relation import boundary_lengths

    out = {}
    for key in boundary_lengths(labels):
        a, b = (int(x) for x in key.split("-"))
        both = np.concatenate(
            [boundary_side_pixels(labels, a, b), boundary_side_pixels(labels, b, a)], axis=0
        )
        out[key] = np.unique(both, axis=0).astype(np.int32)
    return out


def _region_depth_ranges(labels, depth):
    """영역별 내부 깊이 범위 p90-p10."""
    import numpy as np

    n = int(labels.max()) + 1
    rng = np.zeros(n, dtype=np.float64)
    for r in range(n):
        m = labels == r
        if m.any():
            lo, hi = np.percentile(depth[m], [10, 90])
            rng[r] = float(hi - lo)
    return rng


def measure(
    labels,
    depth,
    boundary,
    min_boundary=0,
    max_range=None,
    max_area_pct=None,
    include_nonadjacent=False,
):
    """한 장의 G1 관련 값. 필터를 건 뒤 방향 그래프를 만들고 SCC 를 센다."""
    import networkx as nx
    import numpy as np

    from paper_theater.pixel.relation import adjacent_edges, nonadjacent_edges

    edges = list(adjacent_edges(labels, depth, boundary))
    if include_nonadjacent:
        edges += list(nonadjacent_edges(labels, depth))

    n_regions = int(labels.max()) + 1
    areas = np.bincount(labels.ravel(), minlength=n_regions)
    dropped_region = set()
    if max_range is not None:
        rng = _region_depth_ranges(labels, depth)
        dropped_region |= {r for r in range(n_regions) if rng[r] > max_range}
    if max_area_pct is not None:
        limit = max_area_pct / 100 * labels.size
        dropped_region |= {r for r in range(n_regions) if areas[r] > limit}

    kept, dropped_edge = [], 0
    for e in edges:
        if e["a"] in dropped_region or e["b"] in dropped_region:
            dropped_edge += 1
            continue
        blen = e["features"]["boundary_len_px"]
        if blen is not None and blen < min_boundary:
            dropped_edge += 1
            continue
        kept.append(e)

    g = nx.DiGraph()
    g.add_nodes_from(r for r in range(n_regions) if r not in dropped_region)
    for e in kept:
        if e["direction"] == 1:
            g.add_edge(e["a"], e["b"])
        elif e["direction"] == -1:
            g.add_edge(e["b"], e["a"])

    scc = [sorted(c) for c in nx.strongly_connected_components(g) if len(c) >= MIN_SCC]
    scc.sort(key=len, reverse=True)
    undecided = sum(1 for e in kept if e["direction"] == 0)

    return {
        "n_regions": n_regions,
        "n_edges_total": len(edges),
        "n_edges_kept": len(kept),
        "n_edges_dropped": dropped_edge,
        "n_regions_dropped": len(dropped_region),
        "undecided": undecided,
        "undecided_pct": round(100 * undecided / len(kept), 1) if kept else None,
        "n_scc": len(scc),
        "max_scc": len(scc[0]) if scc else 0,
        "scc": scc[:5],
        "largest_region_pct": round(100 * float(areas.max()) / labels.size, 1),
    }


def render(labels, image_path, members, out_path):
    """순환에 든 영역을 원본 사진 위에 칠해 저장한다. 육안 확인용."""
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    if img is None:
        raise SystemExit(f"사진을 열 수 없다: {image_path}")
    img = cv2.resize(img, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA)
    cols = [(0, 0, 255), (0, 180, 255), (0, 220, 0), (255, 120, 0), (255, 0, 200), (200, 0, 255)]
    vis = (img * 0.35).astype(np.uint8)
    for k, r in enumerate(members):
        m = labels == r
        if not m.any():
            continue
        vis[m] = (img[m] * 0.45 + np.array(cols[k % len(cols)]) * 0.55).astype(np.uint8)
        ys, xs = np.nonzero(m)
        cv2.putText(
            vis,
            str(r),
            (int(xs.mean()) - 10, int(ys.mean())),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
        )
    cv2.imwrite(str(out_path), vis)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="image_id (data/out 아래 폴더 이름)")
    ap.add_argument("--all", action="store_true", help="data/out 전체")
    ap.add_argument("--tau", default="raw", help='병합 τ. "raw" 면 병합 전 (기본)')
    ap.add_argument(
        "--min-boundary",
        type=int,
        default=0,
        help="공유 경계가 이 화소 수 미만인 간선을 뺀다 (기본 0 = 끄기)",
    )
    ap.add_argument(
        "--max-range",
        type=float,
        default=None,
        help="내부 깊이 범위(p90-p10)가 이 값을 넘는 영역을 뺀다 (기본 끄기)",
    )
    ap.add_argument(
        "--max-area",
        type=float,
        default=None,
        dest="max_area_pct",
        help="화면 비율이 이 %% 를 넘는 영역을 뺀다 (기본 끄기). 분할 실패를 골라낸다",
    )
    ap.add_argument(
        "--nonadjacent",
        action="store_true",
        help="비인접 간선도 포함해 센다. gates.md 상 판정값이 아니라 참고값이다",
    )
    ap.add_argument(
        "--boundary", default=None, help="예은 쪽 boundary.npz (없으면 라벨맵에서 센다)"
    )
    ap.add_argument("--render", default=None, help="가장 큰 순환을 이 경로에 그림으로 저장")
    ap.add_argument("--json", dest="json_out", default=None, help="결과를 JSON 으로 저장")
    args = ap.parse_args()

    import numpy as np

    from paper_theater.config import CFG
    from paper_theater.pixel.relation import load_boundary

    out_dir = CFG.data_out_dir
    if args.all:
        ids = sorted(p.name for p in out_dir.iterdir() if p.is_dir())
    else:
        ids = args.images
    if not ids:
        raise SystemExit("사진을 지정하거나 --all 을 줄 것.")

    if args.nonadjacent:
        print("주의: 비인접 간선을 포함한 값이다. gates.md 상 판정값이 아니다.\n")
    if args.min_boundary or args.max_range is not None or args.max_area_pct is not None:
        parts = [f"경계 >= {args.min_boundary} px"]
        if args.max_range is not None:
            parts.append(f"영역 내부 깊이 범위 <= {args.max_range}")
        if args.max_area_pct is not None:
            parts.append(f"영역 면적 <= {args.max_area_pct} %")
        print("필터: " + ", ".join(parts) + "\n")

    rows, skipped = [], []
    for iid in ids:
        folder = _labels_dir(out_dir, iid, args.tau)
        lab_p, dep_p = folder / "labels.npy", out_dir / iid / "depth.npz"
        if not lab_p.exists() or not dep_p.exists():
            skipped.append(iid)
            continue
        labels = np.load(lab_p)
        depth = np.load(dep_p)["depth"]
        boundary = load_boundary(args.boundary) if args.boundary else _boundary_from_labels(labels)
        r = measure(
            labels,
            depth,
            boundary,
            min_boundary=args.min_boundary,
            max_range=args.max_range,
            max_area_pct=args.max_area_pct,
            include_nonadjacent=args.nonadjacent,
        )
        r["image_id"] = iid
        rows.append(r)

        if args.render and len(ids) == 1 and r["scc"]:
            render(labels, CFG.data_raw_dir / f"{iid}.jpg", r["scc"][0], Path(args.render))
            print(f"가장 큰 순환을 그렸다 → {args.render}\n")

    if not rows:
        raise SystemExit("잴 수 있는 사진이 없다. run_merge.py / run_depth.py 를 먼저 돌릴 것.")

    head = f"{'사진':<24}{'영역':>5}{'간선':>6}{'미정%':>7}{'SCC':>5}{'최대':>5}{'최대영역%':>9}"
    print(head)
    print("-" * len(head.encode("utf-8").decode("utf-8")))
    for r in rows:
        u = "-" if r["undecided_pct"] is None else f"{r['undecided_pct']:.1f}"
        print(
            f"{r['image_id'][:23]:<24}{r['n_regions']:>5}{r['n_edges_kept']:>6}{u:>7}"
            f"{r['n_scc']:>5}{r['max_scc']:>5}{r['largest_region_pct']:>9.1f}"
        )

    hit = [r for r in rows if r["max_scc"] >= MIN_SCC]
    pct = 100 * len(hit) / len(rows)
    print()
    print(f"크기 {MIN_SCC} 이상 SCC 를 가진 이미지: {len(hit)} / {len(rows)} = {pct:.1f} %")
    print(f"G1 기준 10 % → {'통과' if pct >= 10 else '미달'}")
    print()
    print("판정 근거를 docs/gates.md 에 적을 때 커밋 해시를 함께 적을 것.")
    if skipped:
        print(
            f"\n건너뜀 ({len(skipped)}장, 산출물 없음): {', '.join(skipped[:8])}"
            + (" ..." if len(skipped) > 8 else "")
        )

    if args.json_out:
        payload = {
            "tau": args.tau,
            "min_boundary": args.min_boundary,
            "max_range": args.max_range,
            "max_area_pct": args.max_area_pct,
            "include_nonadjacent": args.nonadjacent,
            "min_scc": MIN_SCC,
            "n_images": len(rows),
            "n_images_with_cycle": len(hit),
            "pct": round(pct, 1),
            "rows": rows,
        }
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n→ {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
