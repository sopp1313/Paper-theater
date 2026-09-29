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


def _load(image_id: str, tau: str) -> tuple[np.ndarray, np.ndarray]:
    folder = CFG.data_out_dir / image_id
    lab = folder / "labels.npy" if tau == "raw" else folder / f"tau_{tau}" / "labels.npy"
    if not lab.exists():
        raise FileNotFoundError(f"{lab} 가 없다. run_segment.py / run_merge.py 를 먼저 돌릴 것")
    dep = next((p / "depth.npz" for p in (lab.parent, folder) if (p / "depth.npz").exists()), None)
    if dep is None:
        raise FileNotFoundError(f"{image_id}: depth.npz 가 없다. run_depth.py 를 먼저 돌릴 것")
    return np.load(lab), np.load(dep)["depth"]


def _boundary_dict(labels: np.ndarray) -> dict[str, np.ndarray]:
    """``relation.adjacent_edges`` 가 받는 꼴로. 양쪽 화소를 합친 고유 좌표다."""
    out = {}
    for (a, b), co in boundary_pixels(labels).items():
        both = np.concatenate([co[:, :2], co[:, 2:]], axis=0).astype(np.int64)
        out[f"{a}-{b}"] = np.unique(both, axis=0)
    return out


# ---------------------------------------------------------------------------
# 층 나누기
# ---------------------------------------------------------------------------


def layer_of(edges: list[dict], regions: list[int]) -> dict[int, int]:
    """영역마다 층 번호. 0 이 가장 앞이다.

    방향이 정해진 간선만 쓴다. 순환은 SCC 로 응축해 한 노드로 본다 — 순환
    안에서는 앞뒤를 못 정하므로 같은 층에 둘 수밖에 없다.
    """
    import networkx as nx

    from paper_theater.graph.cycles import strongly_connected_components

    g = nx.DiGraph()
    g.add_nodes_from(regions)
    for e in edges:
        if e["direction"] == 1:
            g.add_edge(e["a"], e["b"])  # a 가 앞
        elif e["direction"] == -1:
            g.add_edge(e["b"], e["a"])

    comp_of = {}
    comps = strongly_connected_components(g)
    for i, c in enumerate(comps):
        for r in c:
            comp_of[r] = i

    cg = nx.DiGraph()
    cg.add_nodes_from(range(len(comps)))
    for u, v in g.edges():
        if comp_of[u] != comp_of[v]:
            cg.add_edge(comp_of[u], comp_of[v])

    level = {n: 0 for n in cg.nodes}
    for n in nx.topological_sort(cg):
        for m in cg.successors(n):
            level[m] = max(level[m], level[n] + 1)
    return {r: level[comp_of[r]] for r in regions}


# ---------------------------------------------------------------------------
# 고립 성분과 지지대
# ---------------------------------------------------------------------------


def _pieces(mask: np.ndarray) -> list[np.ndarray]:
    """마스크의 4-연결 성분. 각 원소는 그 성분의 **가장자리** 화소 (N,2) int64.

    가장자리만 남기는 이유는, 두 조각 사이 가장 가까운 화소 짝은 반드시 양쪽
    가장자리에 있기 때문이다. 속을 빼면 큰 조각에서도 표본을 뽑지 않고
    **정확한** 거리를 낼 수 있다. 조각 수는 그대로이므로 고립 성분 세기에는
    영향이 없다.
    """
    from scipy.ndimage import binary_erosion
    from scipy.ndimage import label as nd_label

    comp, n = nd_label(mask, structure=_CROSS)
    out = []
    for i in range(n):
        piece = comp == i + 1
        rim = piece & ~binary_erosion(piece, structure=_CROSS, border_value=0)
        out.append(np.argwhere(rim))
    return out


def _min_gap(p: np.ndarray, q: np.ndarray) -> float:
    """두 화소 집합 사이 **정확한** 최단 직선거리 [px].

    표본을 뽑아 재면 가장 가까운 짝이 빠질 수 있고, 그러면 거리가 실제보다
    크게 나온다. 지지대가 길어지면 가시성이 부풀어 기준 근처에서 판정이
    뒤집힌다. 가장자리 화소만 넘어오므로 전부 봐도 비싸지 않다.
    """
    from scipy.spatial import cKDTree

    return float(cKDTree(q).query(p, k=1)[0].min())


def support_length(pieces: list[np.ndarray]) -> float:
    """조각들을 잇는 최소 신장 트리의 길이 합 [px]. 조각이 하나면 0."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    c = len(pieces)
    if c < 2:
        return 0.0
    d = np.zeros((c, c))
    for i in range(c):
        for j in range(i + 1, c):
            d[i, j] = d[j, i] = _min_gap(pieces[i], pieces[j])
    # 거리 0 은 csr 에서 "간선 없음" 이 되므로 아주 작은 값으로 올린다
    d[d == 0] = 1e-9
    np.fill_diagonal(d, 0.0)
    return float(minimum_spanning_tree(csr_matrix(d)).sum())


# ---------------------------------------------------------------------------
# 한 장 재기
# ---------------------------------------------------------------------------


def measure(labels: np.ndarray, depth: np.ndarray, boundary: dict[str, np.ndarray]) -> dict:
    edges = adjacent_edges(labels, depth, boundary)
    regions = sorted(int(r) for r in np.unique(labels))
    lv = layer_of(edges, regions)

    anchored = {e["a"] for e in edges if e["direction"] != 0} | {
        e["b"] for e in edges if e["direction"] != 0
    }
    unanchored = [r for r in regions if r not in anchored]

    isolated = 0
    total_pieces = 0
    support_px = 0.0
    per_layer = []
    for layer in sorted(set(lv.values())):
        members = [r for r in regions if lv[r] == layer]
        mask = np.isin(labels, members)
        pieces = _pieces(mask)
        isolated += max(len(pieces) - 1, 0)
        total_pieces += len(pieces)
        sup = support_length(pieces)
        support_px += sup
        per_layer.append(
            {"layer": layer, "regions": len(members), "pieces": len(pieces), "support_px": sup}
        )

    occ_len = sum(e["features"]["boundary_len_px"] for e in edges if e["direction"] != 0)
    all_len = sum(e["features"]["boundary_len_px"] for e in edges)
    undecided = sum(1 for e in edges if e["direction"] == 0)
    return {
        "regions": len(regions),
        "edges": len(edges),
        "undecided": undecided,
        "unanchored": len(unanchored),
        "layers": len(per_layer),
        "pieces": total_pieces,
        "isolated": isolated,
        "support_px": support_px,
        "occlusion_len_px": occ_len,
        "adjacent_len_px": all_len,
        "visibility": support_px / occ_len if occ_len else None,
        "visibility_all": support_px / all_len if all_len else None,
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path, doc) -> None:
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {path}  (verdict: {doc['verdict']})")


def _ids(args) -> list[str]:
    """``--all`` 은 **사진 폴더만** 고른다.

    ``run_segment.py --tag`` 와 sweep 은 ``<image_id>__<tag>`` 로 따로 저장한다
    (`p041_object_cc0__sweepC` 같은 것). 그것들은 같은 사진의 다른 설정이라
    표본에 섞이면 한 사진을 여러 번 세게 된다. 게다가 병합을 안 돌린 것이
    대부분이라 "빠진 사진" 으로 잡혀 판정이 막힌다.
    """
    if args.all:
        return sorted(
            p.name for p in CFG.data_out_dir.iterdir() if p.is_dir() and "__" not in p.name
        )
    return args.images


def main() -> int:
    ap = argparse.ArgumentParser(description="G3 계측기 — 고립 성분과 직선 지지 가시성")
    ap.add_argument("images", nargs="*", help="image_id. --all 이면 비워둔다")
    ap.add_argument("--all", action="store_true", help="data/out 아래 전부")
    ap.add_argument("--tau", default="raw", help="병합 τ. 'raw' 면 병합 전 (기본)")
    ap.add_argument("--json", default=None, help="판정 기록에 붙일 형태로 저장")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="산출물이 없는 사진을 건너뛰고도 판정을 낸다. 표본이 달라진다",
    )
    args = ap.parse_args()

    ids = _ids(args)
    if not ids:
        ap.error("사진을 지정하거나 --all 을 줄 것")

    rows = []
    skipped = []
    print(
        f"{'사진':26s} {'영역':>5s} {'무관계':>6s} {'층':>4s} "
        f"{'조각':>5s} {'고립':>5s} {'지지px':>8s} {'가시성':>7s}"
    )
    print("-" * 78)
    for iid in ids:
        try:
            labels, depth = _load(iid, args.tau)
        except FileNotFoundError as e:
            print(f"{iid:26s} 건너뜀 — {e}")
            skipped.append(iid)
            continue
        r = measure(labels, depth, _boundary_dict(labels))
        r["image_id"] = iid
        rows.append(r)
        vis = "—" if r["visibility"] is None else f"{r['visibility'] * 100:6.2f}%"
        print(
            f"{iid:26s} {r['regions']:5d} {r['unanchored']:6d} {r['layers']:4d} "
            f"{r['pieces']:5d} {r['isolated']:5d} {r['support_px']:8.0f} {vis:>7s}"
        )

    if not rows:
        print("잰 것이 없다.")
        # **한 장도 못 쟀을 때도 쓴다.** 안 쓰고 나가면 같은 경로에 있던 앞선
        # 실행의 "통과" 가 그대로 남아 게이트 근거로 읽힌다. 아래 판정 보류와
        # 같은 이유다 — 없는 결과보다 낡은 결과가 위험하다.
        if args.json:
            _write_json(
                args.json,
                {
                    "tau": args.tau,
                    "n_requested": len(ids),
                    "n_images": 0,
                    "skipped": skipped,
                    "partial": True,
                    "mean_isolated": None,
                    "visibility": None,
                    "visibility_all": None,
                    "criteria": {
                        "min_isolated": MIN_ISOLATED,
                        "max_visibility": MAX_VISIBILITY,
                    },
                    "verdict": "no_data",
                    "images": [],
                },
            )
        return 1

    n = len(rows)
    mean_iso = sum(r["isolated"] for r in rows) / n
    sup = sum(r["support_px"] for r in rows)
    occ = sum(r["occlusion_len_px"] for r in rows)
    adj = sum(r["adjacent_len_px"] for r in rows)
    vis = sup / occ if occ else 0.0
    vis_all = sup / adj if adj else 0.0

    print()
    print(f"표본 {n}장 · τ={args.tau}")
    print(f"  이미지당 고립 성분 평균   {mean_iso:6.2f}   기준 {MIN_ISOLATED:.0f} 이상 → ", end="")
    print("충족" if mean_iso >= MIN_ISOLATED else "미달")
    print(
        f"  절단 가시성 (가림 경계)   {vis * 100:6.2f}%  기준 {MAX_VISIBILITY * 100:.0f}% 초과 → ",
        end="",
    )
    print("충족" if vis > MAX_VISIBILITY else "미달")
    print(f"  (참고) 전체 인접 경계 기준 {vis_all * 100:6.2f}%")
    un = sum(r["unanchored"] for r in rows) / n
    print(f"  (참고) 이미지당 무관계 영역 {un:6.2f}  ← 전부 0 층에 몰린다")
    print()
    both = mean_iso >= MIN_ISOLATED and vis > MAX_VISIBILITY

    # 요청한 사진 중 일부가 빠졌는데 판정을 내면, 기록된 표본과 실제로 잰
    # 표본이 어긋난다. 게이트 판정은 표본이 곧 근거다. 그래서 막는다.
    withheld = bool(skipped) and not args.allow_partial
    if withheld:
        verdict = "withheld"
    elif skipped:
        verdict = "pass_partial" if both else "fail_partial"
    else:
        verdict = "pass" if both else "fail"

    if withheld:
        more = " …" if len(skipped) > 5 else ""
        print(f"요청 {len(ids)}장 중 {len(skipped)}장이 빠졌다: {skipped[:5]}{more}")
        print("**판정을 내지 않는다.** run_merge.py 로 빠진 사진을 채우거나,")
        print("표본이 줄어도 된다면 --allow-partial 을 줄 것.")
    else:
        label = "통과" if both else "미달"
        if skipped:
            label += f" (부분 표본 — 요청 {len(ids)}장 중 {n}장만 쟀다)"
        print(f"G3 → {label} (둘 다 충족해야 한다)")
        print()
        print("이 숫자를 docs/gates.md 에 적기 전에 위 정의를 팀이 확인할 것.")
        print("판정 근거가 된 산출물의 커밋 해시도 함께 적을 것.")

    # 판정을 안 내는 경우에도 **반드시 쓴다.** 같은 경로를 다시 쓰는 습관이라,
    # 안 쓰고 나가면 앞선 실행의 "통과" 가 그대로 남아 그게 근거로 읽힌다.
    # verdict 는 pass / fail / pass_partial / fail_partial / withheld / no_data 다 —
    # 읽는 쪽이 n_images 와 skipped 를 따로 들여다보지 않아도 알 수 있게 한다.
    if args.json:
        _write_json(
            args.json,
            {
                "tau": args.tau,
                "n_requested": len(ids),
                "n_images": n,
                "skipped": skipped,
                "partial": bool(skipped),
                "mean_isolated": mean_iso,
                "visibility": vis,
                "visibility_all": vis_all,
                "criteria": {"min_isolated": MIN_ISOLATED, "max_visibility": MAX_VISIBILITY},
                "verdict": verdict,
                "images": rows,
            },
        )
    return 2 if withheld else 0


if __name__ == "__main__":
    raise SystemExit(main())
