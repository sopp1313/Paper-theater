#!/usr/bin/env python
"""L1-6 출력 계약을 못박는 합성 표본을 만든다.

    python tests/fixtures/make_toy.py

실제 사진이 아니라 손으로 그린 64x64 장면이다. 그래프 쪽(Y1-12)이
L1-6 구현을 기다리지 않고 시작할 수 있게 하는 것이 목적이고, 동시에
아래 네 가지 계약이 실제로 성립하는 예시가 된다.

  1. 깊이는 클수록 멀다. float32, [0, 1] 정규화
  2. 라벨은 0..N-1 연속. 배경 라벨을 따로 두지 않는다
  3. 한 라벨은 4-연결 단일 성분
  4. 경계 화소 좌표는 (row, col), 4-연결 인접 기준

장면은 "머그를 쥔 손"이다. 제안서 3.1이 순환의 예로 든 그 장면이라,
크기 3 강결합 성분이 실제로 나오도록 깊이를 배치했다.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
H = W = 64

# 영역 이름 — 라벨 번호가 곧 인덱스다
NAMES = ["하늘", "땅", "먼 건물", "손바닥", "손잡이", "손가락", "머그 몸통"]


# ---------------------------------------------------------------------------
# 1. 라벨맵 — 먼 것부터 칠해 덮어쓴다. 그래서 빈틈이 생기지 않는다
# ---------------------------------------------------------------------------


def build_labels() -> np.ndarray:
    lab = np.zeros((H, W), dtype=np.int32)  # 0 = 하늘, 전체 기본값
    lab[40:, :] = 1  # 땅
    lab[16:40, 0:16] = 2  # 먼 건물
    lab[26:46, 24:44] = 3  # 손바닥
    lab[34:40, 42:50] = 4  # 손잡이
    lab[24:34, 38:56] = 5  # 손가락
    lab[28:48, 50:60] = 6  # 머그 몸통
    return lab


# ---------------------------------------------------------------------------
# 2. 깊이맵 — 클수록 멀다
# ---------------------------------------------------------------------------


def build_depth(lab: np.ndarray) -> np.ndarray:
    rows = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)
    cols = np.ones((H, 1), dtype=np.float32) * np.arange(W, dtype=np.float32)[None, :]
    d = np.zeros((H, W), dtype=np.float32)

    # 하늘 — 거의 평평, 가장 멀다
    m = lab == 0
    d[m] = 0.96 + 0.02 * (1 - rows[m] / H)

    # 땅 — 지평선에서 멀고 발밑으로 올수록 가깝다
    m = lab == 1
    d[m] = 0.82 - 0.50 * (rows[m] - 40) / 23.0

    # 먼 건물 — 평평
    m = lab == 2
    d[m] = 0.72 + 0.02 * (cols[m] / W)

    # 손바닥 — 내부 깊이가 크게 변한다. 순환은 여기서 나온다.
    # 위(손가락에 닿는 쪽)는 가깝고, 아래(손잡이에 닿는 쪽)는 멀다.
    m = lab == 3
    d[m] = 0.05 + 0.60 * (rows[m] - 26) / 19.0

    # 손잡이 — 평평
    m = lab == 4
    d[m] = 0.36

    # 손가락 — 평평, 손잡이보다 가깝다
    m = lab == 5
    d[m] = 0.32

    # 머그 몸통
    m = lab == 6
    d[m] = 0.45 + 0.03 * (rows[m] - 28) / 19.0

    return np.clip(d, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. 계약 검사 — 이게 통과해야 표본으로 쓸 수 있다
# ---------------------------------------------------------------------------


def four_connected_components(mask: np.ndarray) -> int:
    """4-연결 성분 수. scipy 없이 직접 센다 (의존성을 늘리지 않는다)."""
    seen = np.zeros_like(mask, dtype=bool)
    n = 0
    for r0 in range(mask.shape[0]):
        for c0 in range(mask.shape[1]):
            if not mask[r0, c0] or seen[r0, c0]:
                continue
            n += 1
            stack = [(r0, c0)]
            seen[r0, c0] = True
            while stack:
                r, c = stack.pop()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if (
                        0 <= rr < mask.shape[0]
                        and 0 <= cc < mask.shape[1]
                        and mask[rr, cc]
                        and not seen[rr, cc]
                    ):
                        seen[rr, cc] = True
                        stack.append((rr, cc))
    return n


def check_contract(lab: np.ndarray, dep: np.ndarray) -> None:
    ids = np.unique(lab)
    assert ids[0] == 0, f"라벨이 0에서 시작하지 않는다: {ids[:3]}"
    assert (ids == np.arange(len(ids))).all(), f"라벨이 연속이 아니다: {ids}"
    assert lab.dtype == np.int32, f"라벨맵 dtype 이 int32 가 아니다: {lab.dtype}"
    assert (lab >= 0).all(), "배정되지 않은 화소가 있다 (빈틈)"

    for i in ids:
        n = four_connected_components(lab == i)
        assert n == 1, f"라벨 {i}({NAMES[i]}) 가 {n} 덩어리로 끊겼다"

    assert dep.dtype == np.float32, f"깊이맵 dtype 이 float32 가 아니다: {dep.dtype}"
    assert 0.0 <= dep.min() and dep.max() <= 1.0, "깊이가 [0,1] 을 벗어난다"
    # 클수록 멀다: 하늘이 가장 멀고 손가락이 가장 가까워야 한다
    assert dep[lab == 0].mean() > dep[lab == 5].mean(), "깊이 방향이 뒤집혔다"


# ---------------------------------------------------------------------------
# 4. 인접 쌍과 경계 화소 — 무식하게 센다. 이게 정답의 기준이다
# ---------------------------------------------------------------------------


def adjacency(lab: np.ndarray):
    """4-연결 인접 쌍.

    shared_boundary_px = **인접 화소 쌍의 개수**
    boundary[(a,b)]   = 그 쌍에 관여한 **고유 화소** (row, col)

    둘은 다르다. 한 화소가 여러 쌍에 관여할 수 있고, 한 쌍이 같은 화소를
    여러 번 쓸 수도 있다. 이 차이를 지금 맞춰두지 않으면 지표에서 어긋난다.
    """
    pair_count: Counter = Counter()
    pair_px: dict[tuple[int, int], set[tuple[int, int]]] = {}

    def note(a_rc, b_rc):
        a, b = int(lab[a_rc]), int(lab[b_rc])
        if a == b:
            return
        key = (min(a, b), max(a, b))
        pair_count[key] += 1
        pair_px.setdefault(key, set()).update((a_rc, b_rc))

    for r in range(H):
        for c in range(W):
            if c + 1 < W:
                note((r, c), (r, c + 1))
            if r + 1 < H:
                note((r, c), (r + 1, c))

    boundary = {
        f"{a}-{b}": np.array(sorted(px), dtype=np.int32) for (a, b), px in pair_px.items()
    }
    return pair_count, boundary


# ---------------------------------------------------------------------------
# 5. region 메타
# ---------------------------------------------------------------------------


def regions(lab: np.ndarray, dep: np.ndarray) -> list[dict]:
    out = []
    for i in range(int(lab.max()) + 1):
        m = lab == i
        rr, cc = np.nonzero(m)
        d = dep[m]
        p10, p50, p90 = (float(x) for x in np.percentile(d, [10, 50, 90]))
        out.append(
            {
                "id": i,
                "name": NAMES[i],
                "area_px": int(m.sum()),
                # (x0, y0, x1, y1), x1·y1 배타적
                "bbox_px": [int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1],
                "centroid_px": [round(float(cc.mean()), 3), round(float(rr.mean()), 3)],
                "depth_median": round(p50, 5),
                "depth_p10": round(p10, 5),
                "depth_p90": round(p90, 5),
                "depth_range": round(p90 - p10, 5),
                "touches_image_border": bool(
                    rr.min() == 0 or cc.min() == 0 or rr.max() == H - 1 or cc.max() == W - 1
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 6. L2-8 을 흉내내 방향을 뽑고, 순환이 실제로 생기는지 본다
# ---------------------------------------------------------------------------


def directions(lab, dep, boundary, band=3):
    """공유 경계 ±band px 밴드의 깊이 중앙값을 비교한다 (L2-8 방식).

    밴드는 **화소 집합**이다. 여러 경계 화소의 밴드가 겹쳐도 한 화소는 한 번만
    센다. src/paper_theater/pixel/relation.py 와 같은 정의다.

    여기서 내는 값은 **참고용**이다. 실제 방향 결정은 relation.py 가 하고,
    표본의 정답은 아래 INTENDED 에 손으로 적은 장면 설계다.
    """
    from itertools import product

    res, raw = {}, {}
    for key, pts in boundary.items():
        a, b = (int(x) for x in key.split("-"))
        cells = set()
        for r, c in pts:
            for dr, dc in product(range(-band, band + 1), repeat=2):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    cells.add((rr, cc))
        da = [dep[rc] for rc in cells if lab[rc] == a]
        db = [dep[rc] for rc in cells if lab[rc] == b]
        ma, mb = float(np.median(da)), float(np.median(db))
        raw[key] = (ma, mb)
        # 작은 쪽이 가깝다 = 앞. +1 은 a 가 b 를 가린다
        res[key] = {
            "a": a,
            "b": b,
            "band_median_a": round(ma, 5),
            "band_median_b": round(mb, 5),
            "direction": 1 if ma < mb else (-1 if mb < ma else 0),
        }
    return res, raw


def sccs(nodes, edges):
    """Tarjan 없이 간단히: 도달 가능성 행렬로 강결합 성분을 구한다."""
    n = max(nodes) + 1
    reach = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        reach[u, v] = True
    for k in range(n):
        reach |= reach[:, k][:, None] & reach[k][None, :]
    comps, seen = [], set()
    for u in nodes:
        if u in seen:
            continue
        grp = {v for v in nodes if v != u and reach[u, v] and reach[v, u]} | {u}
        seen |= grp
        comps.append(sorted(grp))
    return comps


# ---------------------------------------------------------------------------

# 장면 설계상의 정답. 깊이에서 유도한 게 아니라 내가 그릴 때 의도한 앞뒤다.
INTENDED = {
    "0-2": "2 가 앞 (건물이 하늘을 가린다)",
    "1-3": "3 이 앞 (손이 땅을 가린다)",
    "3-4": "4 가 앞 (손잡이가 손바닥을 가린다)",
    "4-5": "5 가 앞 (손가락이 손잡이를 가린다)",
    "3-5": "3 이 앞 (손바닥이 손가락 뿌리를 가린다)",
    "5-6": "5 가 앞 (손가락이 머그 몸통을 가린다)",
    "1-6": "6 이 앞 (머그가 땅을 가린다)",
}
INTENDED_CYCLE = [3, 4, 5]

MIN_CYCLE_MARGIN = 0.04
"""순환 간선의 밴드 중앙값 차 하한. 이보다 작으면 밴드 계산 방식에 따라 방향이 뒤집힌다
(처음 버전의 3→5 가 0.006 이라 실제로 뒤집혔다. README 참고)."""


def save_preview(
    lab: np.ndarray, dep: np.ndarray, path: Path, *, scale: int = 6
) -> None:
    """왼쪽 라벨 색칠(+경계선) · 오른쪽 깊이 회색조(밝을수록 멂). 육안 확인용 (L1-3, README)."""
    from PIL import Image

    palette = np.array(
        [
            (135, 206, 235),  # 0 하늘
            (214, 205, 196),  # 1 땅
            (176, 176, 176),  # 2 먼 건물
            (150, 158, 178),  # 3 손바닥
            (240, 165, 60),  # 4 손잡이
            (235, 120, 110),  # 5 손가락
            (120, 200, 140),  # 6 머그 몸통
        ],
        dtype=np.uint8,
    )
    color = palette[lab % len(palette)].copy()
    edge = np.zeros(lab.shape, bool)
    edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    edge[:-1, :] |= lab[:-1, :] != lab[1:, :]
    color[edge] = 0

    gray = (np.clip(dep, 0, 1) * 255).astype(np.uint8)
    gray_rgb = np.repeat(gray[:, :, None], 3, axis=2)

    def up(a):
        return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)

    combo = np.hstack([up(color), up(gray_rgb)])
    Image.fromarray(combo).save(path)


def main() -> int:
    lab = build_labels()
    dep = build_depth(lab)
    check_contract(lab, dep)

    pair_count, boundary = adjacency(lab)
    regs = regions(lab, dep)
    dirs, raw_medians = directions(lab, dep, boundary)

    edges = [
        (d["a"], d["b"]) if d["direction"] == 1 else (d["b"], d["a"])
        for d in dirs.values()
        if d["direction"] != 0
    ]
    comps = [c for c in sccs(list(range(len(regs))), edges) if len(c) >= 2]

    # 불변식 두 개를 쓰기 전에 검사한다. 실패하면 기존 참조 파일을 덮어쓰지 않는다
    ok_scc = any(sorted(c) == INTENDED_CYCLE for c in comps)
    # 노드 집합만 보면 순환의 방향이 통째로 뒤집혀도 통과한다. 의도한 앞뒤와 간선을 맞춰 본다
    intended_edges = {
        (int(text.split()[0]), int(next(x for x in key.split("-") if x != text.split()[0])))
        for key, text in INTENDED.items()
    }
    wrong_edges = sorted(intended_edges - set(edges))
    ok_dir = not wrong_edges
    # 마진은 반올림 전 중앙값으로 검사한다. 출력과 JSON 에만 반올림 값을 쓴다
    raw_margins = {
        f"{a}-{b}": abs(raw_medians[f"{a}-{b}"][0] - raw_medians[f"{a}-{b}"][1])
        for a, b in combinations(sorted(INTENDED_CYCLE), 2)
    }
    ok_margin = min(raw_margins.values()) >= MIN_CYCLE_MARGIN
    min_margin = round(min(raw_margins.values()), 5)

    print(f"영역 {len(regs)}개, 인접 쌍 {len(pair_count)}개")
    for (a, b), n in sorted(pair_count.items()):
        d = dirs[f"{a}-{b}"]
        arrow = "→" if d["direction"] == 1 else ("←" if d["direction"] == -1 else "—")
        print(
            f"  {a}({NAMES[a]}) {arrow} {b}({NAMES[b]})   "
            f"쌍 {n:4d}  고유화소 {len(boundary[f'{a}-{b}']):4d}  "
            f"밴드중앙값 {d['band_median_a']:.3f} / {d['band_median_b']:.3f}"
        )
    print(f"\n크기 2 이상 강결합 성분: {comps}")
    print(f"의도한 순환: {INTENDED_CYCLE}")
    print("순환 재현: " + ("성공" if ok_scc else "실패 — 깊이 값을 조정해야 한다"))
    print(
        "의도한 앞뒤: "
        + ("전부 일치" if ok_dir else f"어긋남 {wrong_edges} — 깊이 값을 조정해야 한다")
    )
    print(
        f"순환 간선 최소 마진: {min_margin:.4f} (하한 {MIN_CYCLE_MARGIN}) "
        + ("통과" if ok_margin else "미달 — 깊이 값을 조정해야 한다")
    )
    if not (ok_scc and ok_dir and ok_margin):
        print("불변식 실패. 참조 파일을 쓰지 않았다.")
        return 1

    np.save(OUT / "toy_labels.npy", lab)
    np.save(OUT / "toy_depth.npy", dep)
    np.savez_compressed(OUT / "toy_boundary.npz", **boundary)
    save_preview(lab, dep, OUT / "toy_preview.png")

    expected = {
        "_comment": [
            "L1-6 출력 계약의 참조 표본. tests/fixtures/make_toy.py 가 생성한다.",
            "adjacency 의 shared_boundary_px 는 '인접 화소 쌍의 개수' 다.",
            "toy_boundary.npz 의 배열 길이는 '그 쌍에 관여한 고유 화소 수' 라 값이 다르다.",
            "direction 은 참고용이다. 표본의 정답은 intended_direction 이다.",
        ],
        "shape": [H, W],
        "n_regions": len(regs),
        "connectivity": 4,
        "depth_convention": "클수록 멀다. float32, [0,1] 정규화, 이미지별 정규화라 이미지 간 비교 불가",
        "regions": regs,
        "adjacency": [
            {
                "a": a,
                "b": b,
                "shared_boundary_px": int(n),
                "boundary_unique_px": int(len(boundary[f"{a}-{b}"])),
            }
            for (a, b), n in sorted(pair_count.items())
        ],
        "direction_from_depth_band": dirs,
        "intended_direction": INTENDED,
        "intended_cycle": INTENDED_CYCLE,
        "detected_scc": comps,
        "cycle_min_margin": min_margin,
    }
    (OUT / "toy_expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("참조 파일 저장 완료.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
