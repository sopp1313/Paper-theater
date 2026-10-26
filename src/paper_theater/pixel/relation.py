"""가림 관계 추출 — 인접 쌍 방향, 비인접 겹침 후보, 임시 신뢰도.

담당: 이윤교 · 작업 항목: L2-8 (G1 경로 최우선), L2-11, L2-10

입력
----
- ``labels``   int32 라벨맵 (segment / merge 결과)
- ``depth``    float32 [0,1], 클수록 멂 (depth.py)
- ``boundary`` 쌍별 경계 화소. **예은 Y1-12 의 출력**을 그대로 받는다.
               키 ``"{a}-{b}"`` (a < b), 값 int32 [N, 2] = (row, col)
- ``uncertainty`` (선택) float32 H×W, 0 이상. 화소별 깊이 불확실도 (depth.py 의
               tta_std, L4-1). 없으면 그 특징은 None 이다

출력 — 간선 하나당
-----------------
direction  +1 = a 가 b 를 가린다 (a 가 앞) · −1 = 반대 · 0 = 정하지 못함
kind       "adjacent" (L2-8) 또는 "nonadjacent" (L2-10)
confidence 0..1. L2-11 임시식. 측정할 수 없으면 None
features   depth_diff, boundary_len_px, depth_uncertainty, t_junction(None)

측정하지 않은 특징은 None 이다. 0.0 으로 채우지 않는다 — 0.0 은 "측정했고 0".
t_junction 은 아직 없다 (L2-9).

depth_uncertainty (L5-4)
------------------------
방향을 정한 밴드 화소(a 쪽 + b 쪽)의 불확실도 **평균**이다. L2-1a 에서 방식을 고를 때
잰 값과 같은 정의다 (docs/constants.md). 비인접 쌍은 밴드가 없어 None 이고,
``uncertainty`` 를 안 주면 인접 쌍도 None 이다. 가중치 ``w_depth_uncertainty`` 는 0 이라
신뢰도는 바뀌지 않는다.

L2-8 방향 결정
-------------
공유 경계 화소에서 ±k px (체비셰프) 밴드를 잡고, 밴드 안의 a 화소와 b 화소 깊이
중앙값을 비교한다. 작은 쪽(가까운 쪽)이 앞이다. 차가 ``direction_min_depth_diff``
보다 작으면 0 이다. 밴드는 **화소 집합**이다 — 여러 경계 화소의 밴드가 겹쳐도 한
화소는 한 번만 센다.

L2-10 비인접 쌍
--------------
경계를 공유하지 않지만 시차로 겹칠 수 있는 쌍. 두 영역 사이 거리가
``T_mm·tanθ/s`` (θ=20° 에서 126 px) 이하이면 후보다. 방향은 대표 깊이
(중앙값) 비교. 상자 두께 상한을 쓴 **보수적** 상위집합이다.
G1 판정은 adjacent 기준이며, nonadjacent 를 넣은 값은 참고로 따로 보고한다.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.segment import _adjacency_counts

__all__ = [
    "BoundaryLengthsMissing",
    "adjacent_edges",
    "band_uncertainty",
    "boundary_lengths",
    "confidence",
    "direction_from_medians",
    "load_boundary",
    "load_boundary_lengths",
    "load_boundary_sides",
    "nonadjacent_edges",
]


class BoundaryLengthsMissing(ValueError):
    """파일에 ``boundary_len`` 이 **없다.** 깨진 것과 다르다.

    쌍별 키 형식이거나 CSR 인데 키가 없는 경우다. 부르는 쪽은 이때만 라벨맵에서
    다시 세도 된다. 모양이 틀린 ``boundary_len`` 은 그냥 ``ValueError`` 로
    올라가서 멈춰야 한다 — 잘못된 파일을 "없는 파일" 로 삼키면 relation.json 이
    조용히 다른 값으로 만들어진다.
    """


def _open_boundary(path):
    """boundary.npz 를 열고 형식을 판별한다. (archive, is_csr)

    두 형식을 받는다.

    **CSR** (Y1-12 현행) — 키 ``pairs`` ``bnd_ptr`` ``bnd_yx`` ``bnd_side``
    ``boundary_len`` ``labels`` ``meta``. 쌍이 수백 개가 되면 키가 수백 개인
    dict 보다 빠르고, ``bnd_side`` 가 a 쪽·b 쪽을 구분해 준다.

    **쌍별 키** (초기 형식) — 키 ``"{a}-{b}"`` (a<b), 값 int32 [N,2].
    ``tests/fixtures/toy_boundary.npz`` 가 이 형식이라 계속 읽을 수 있어야 한다.
    """
    archive = np.load(path, allow_pickle=False)
    return archive, "bnd_ptr" in archive.files


def _check_side_owners(archive, pairs, bnd_ptr, bnd_yx, bnd_side) -> None:
    """``labels`` 가 들어 있으면 경계 화소가 정말 그 쪽 영역 것인지 본다.

    스펙상 ``bnd_side == 0`` 인 화소는 쌍의 a, ``1`` 인 화소는 b 소속이다. 값이
    0/1 인지만 보면 a 쪽이라 적혔는데 실제 라벨은 c 인 파일도 통과한다.
    ``bnd_side`` 가 없으면 적어도 a 나 b 중 하나여야 한다.
    """
    if "labels" not in archive.files or len(bnd_yx) == 0:
        return
    label_map = archive["labels"]
    if label_map.ndim != 2:
        raise ValueError(f"labels 는 2차원이어야 한다: {label_map.shape}")
    height, width = label_map.shape
    rows, cols = bnd_yx[:, 0].astype(np.int64), bnd_yx[:, 1].astype(np.int64)
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= height or cols.max() >= width:
        raise ValueError(f"bnd_yx 가 labels 의 범위({height}×{width}) 밖을 가리킨다")
    pair_index = np.repeat(np.arange(len(pairs)), np.diff(bnd_ptr))
    actual = label_map[rows, cols].astype(np.int64)
    a_ids = pairs[pair_index, 0].astype(np.int64)
    b_ids = pairs[pair_index, 1].astype(np.int64)
    if bnd_side is not None:
        expected = np.where(bnd_side == 0, a_ids, b_ids)
        wrong = np.flatnonzero(actual != expected)
        what = "bnd_side 가 가리키는 영역"
    else:
        wrong = np.flatnonzero((actual != a_ids) & (actual != b_ids))
        what = "그 쌍의 두 영역"
    if wrong.size:
        examples = [
            f"{int(a_ids[i])}-{int(b_ids[i])} ({int(rows[i])},{int(cols[i])})={int(actual[i])}"
            for i in wrong[:5]
        ]
        raise ValueError(f"경계 화소 {wrong.size}개가 labels 에서 {what} 소속이 아니다: {examples}")


def _load_csr_arrays(archive):
    """CSR 계약을 검사하고 (pairs, bnd_ptr, bnd_yx, bnd_side) 를 돌려준다."""
    for key in ("pairs", "bnd_ptr", "bnd_yx"):
        if key not in archive.files:
            raise ValueError(f"CSR boundary.npz 에 '{key}' 가 없다")
    pairs, bnd_ptr, bnd_yx = archive["pairs"], archive["bnd_ptr"], archive["bnd_yx"]
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"pairs 의 모양이 [E,2] 가 아니다: {pairs.shape}")
    if not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError(f"pairs 는 정수여야 한다: {pairs.dtype}")
    if pairs.size and not bool((pairs[:, 0] < pairs[:, 1]).all()):
        raise ValueError("pairs 는 a < b 여야 한다")
    if pairs.size and int(pairs.min()) < 0:
        raise ValueError("라벨은 음수일 수 없다")
    # a < b 만으로는 같은 쌍이 두 줄 들어오는 것을 막지 못한다. load_boundary 는
    # 쌍을 dict 키로 쓰므로 뒤 줄이 앞 줄의 경계 화소를 조용히 덮어쓴다.
    if pairs.size and len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("pairs 에 같은 쌍이 두 번 들어 있다")
    if not np.issubdtype(bnd_ptr.dtype, np.integer):
        raise ValueError(f"bnd_ptr 은 정수여야 한다: {bnd_ptr.dtype}")
    if bnd_ptr.shape != (len(pairs) + 1,):
        raise ValueError(f"bnd_ptr 의 길이가 E+1 이 아니다: {bnd_ptr.shape}")
    # 부호 없는 dtype 이면 np.diff 의 음수가 큰 양수로 감싸 돌아 [0,2,1,3] 이
    # 통과한다. 뺄셈 없이 이웃끼리 직접 비교한다.
    bnd_ptr = bnd_ptr.astype(np.int64)
    if int(bnd_ptr[0]) != 0 or int(bnd_ptr[-1]) != len(bnd_yx):
        raise ValueError("bnd_ptr 의 처음은 0, 끝은 bnd_yx 의 길이여야 한다")
    if len(bnd_ptr) > 1 and not bool((bnd_ptr[1:] >= bnd_ptr[:-1]).all()):
        raise ValueError("bnd_ptr 은 감소하면 안 된다")
    if bnd_yx.ndim != 2 or bnd_yx.shape[1] != 2:
        raise ValueError(f"bnd_yx 의 모양이 [N,2] 가 아니다: {bnd_yx.shape}")
    # 좌표는 정수여야 한다. 실수가 오면 아래에서 int 로 잘려 다른 화소를 가리키고,
    # labels 가 없는 파일에서는 그 어긋남을 잡을 검사가 없다.
    if not np.issubdtype(bnd_yx.dtype, np.integer):
        raise ValueError(f"bnd_yx 는 정수여야 한다: {bnd_yx.dtype}")
    bnd_side = archive["bnd_side"] if "bnd_side" in archive.files else None
    if bnd_side is not None:
        if bnd_side.shape != (len(bnd_yx),):
            raise ValueError(f"bnd_side 의 길이가 bnd_yx 와 다르다: {bnd_side.shape}")
        if not np.issubdtype(bnd_side.dtype, np.integer):
            raise ValueError(f"bnd_side 는 정수여야 한다: {bnd_side.dtype}")
        # load_boundary_sides 는 0 과 1 만 골라낸다. 다른 값이 있으면 그 화소는
        # 양쪽 어디에도 안 들어가고 조용히 사라진다.
        if bnd_side.size and not bool(np.isin(bnd_side, (0, 1)).all()):
            raise ValueError("bnd_side 는 0(a 쪽) 아니면 1(b 쪽) 이어야 한다")
    _check_side_owners(archive, pairs, bnd_ptr, bnd_yx, bnd_side)
    return pairs, bnd_ptr, bnd_yx, bnd_side


def load_boundary(path) -> dict[str, np.ndarray]:
    """boundary.npz 를 읽어 쌍별 경계 화소를 돌려준다.

    키 ``"{a}-{b}"`` (a<b), 값 int64 [N,2] (row, col). a 쪽과 b 쪽을 합친
    **고유 화소**다. 두 형식을 모두 읽는다 (:func:`_open_boundary`).

    라벨 0 도 영역이다. 우리 라벨맵에는 배경 라벨이 없다 (L1-6 출력 계약).
    """
    archive, is_csr = _open_boundary(path)
    boundary: dict[str, np.ndarray] = {}
    if not is_csr:
        for key in archive.files:
            a_id, b_id = (int(part) for part in key.split("-"))
            if a_id >= b_id:
                raise ValueError(f"경계 키는 a < b 여야 한다: '{key}'")
            pixels = archive[key]
            if pixels.dtype != np.int32:
                raise ValueError(f"'{key}' 의 dtype 이 int32 가 아니다: {pixels.dtype}")
            if pixels.ndim != 2 or pixels.shape[1] != 2:
                raise ValueError(f"'{key}' 의 모양이 [N,2] 가 아니다: {pixels.shape}")
            boundary[key] = pixels.astype(np.int64)
        return boundary

    pairs, bnd_ptr, bnd_yx, _ = _load_csr_arrays(archive)
    for index, (a_id, b_id) in enumerate(pairs):
        segment = bnd_yx[int(bnd_ptr[index]) : int(bnd_ptr[index + 1])]
        boundary[f"{int(a_id)}-{int(b_id)}"] = np.unique(segment, axis=0).astype(np.int64)
    return boundary


def load_boundary_sides(path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """쌍별 (a 쪽 화소, b 쪽 화소). CSR 형식에만 있다.

    ``band.find_boundary_side_pixels`` 와 같은 값이다. 파일이 들고 있으면 다시
    계산하지 않는다.
    """
    archive, is_csr = _open_boundary(path)
    if not is_csr:
        raise ValueError("쌍별 키 형식에는 side 정보가 없다. CSR 형식을 쓸 것")
    pairs, bnd_ptr, bnd_yx, bnd_side = _load_csr_arrays(archive)
    if bnd_side is None:
        raise ValueError("bnd_side 가 없다")
    sides: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, (a_id, b_id) in enumerate(pairs):
        start, stop = int(bnd_ptr[index]), int(bnd_ptr[index + 1])
        segment, segment_side = bnd_yx[start:stop], bnd_side[start:stop]
        sides[f"{int(a_id)}-{int(b_id)}"] = (
            np.unique(segment[segment_side == 0], axis=0).astype(np.int64),
            np.unique(segment[segment_side == 1], axis=0).astype(np.int64),
        )
    return sides


def load_boundary_lengths(path) -> dict[str, int]:
    """쌍별 공유 경계 길이. CSR 형식의 ``boundary_len`` 을 그대로 읽는다.

    이 값은 **4-인접 화소 쌍의 개수**다. ``boundary_lengths(labels)`` 와 같은
    정의라 둘 중 아무거나 써도 된다 (tests/fixtures/README.md "두 숫자가 다르다").
    """
    archive, is_csr = _open_boundary(path)
    if not is_csr or "boundary_len" not in archive.files:
        raise BoundaryLengthsMissing("boundary_len 이 없다. CSR 형식을 쓸 것")
    pairs, *_ = _load_csr_arrays(archive)
    boundary_len = archive["boundary_len"]
    if boundary_len.shape != (len(pairs),):
        raise ValueError(f"boundary_len 의 길이가 pairs 와 다르다: {boundary_len.shape}")
    keys = [f"{int(a_id)}-{int(b_id)}" for a_id, b_id in pairs]
    if np.issubdtype(boundary_len.dtype, np.integer):
        # 정수 dtype 은 float 을 거치지 않는다. 2**53 을 넘는 값은 float64 로
        # 바꾸는 순간 옆 정수로 바뀌고, 그러면 아래 소수 검사도 통과해 버린다.
        values = [int(value) for value in boundary_len.tolist()]
    else:
        # 소수가 들어오면 **반올림하지 않고 거부한다.** 이 값은 개수다. 3.7 이
        # 왔다는 것은 만든 쪽이 다른 정의(예: 실수 길이)로 잰 것이고, 4 로
        # 반올림해 받으면 그 어긋남이 조용히 묻힌다.
        floats = [float(value) for value in boundary_len.tolist()]
        fractional = {
            key: value for key, value in zip(keys, floats, strict=True) if value != int(value)
        }
        if fractional:
            raise ValueError(
                f"boundary_len 은 4-인접 화소 쌍의 **개수**다. 소수가 있다: "
                f"{dict(list(fractional.items())[:5])}"
            )
        values = [int(value) for value in floats]
    lengths = dict(zip(keys, values, strict=True))
    # 인접 쌍이 파일에 있다는 것은 경계 화소가 있다는 뜻이다. 길이가 0 이하일 수
    # 없다. 음수가 그대로 나가면 confidence 가 문서화된 0..1 밖으로 나간다.
    non_positive = {key: value for key, value in lengths.items() if value <= 0}
    if non_positive:
        raise ValueError(f"boundary_len 은 양수여야 한다: {dict(list(non_positive.items())[:5])}")
    return lengths


def boundary_lengths(labels: np.ndarray) -> dict[str, int]:
    """쌍별 공유 경계 = 4-인접 화소 쌍의 개수.

    그래프 쪽이 같은 값을 넘겨주면 그걸 쓰고, 없을 때만 라벨맵에서 센다.
    정의가 같아야 한다 (tests/fixtures/README.md "두 숫자가 다르다").
    """
    n = int(labels.max()) + 1
    lo, hi, cnt = _adjacency_counts(labels.astype(np.int64), n)
    return {
        f"{a}-{b}": int(c) for a, b, c in zip(lo.tolist(), hi.tolist(), cnt.tolist(), strict=True)
    }


def direction_from_medians(ma: float, mb: float, delta: float | None = None) -> int:
    """a·b 의 깊이 중앙값 → +1 (a 가 앞) / −1 / 0. 깊이는 클수록 멂."""
    delta = CFG.pixel.direction_min_depth_diff if delta is None else delta
    if mb - ma > delta:
        return 1
    if ma - mb > delta:
        return -1
    return 0


def confidence(depth_diff: float, boundary_len_px: float, scale: float | None = None) -> float:
    """L2-11 임시식 c = x / (x + scale), x = |Δd| · L. 5-fold 학습 전까지만 쓴다.

    1 − exp(−x/scale) 는 쓰지 않는다. p001 에서 x 가 0.04~15 로 수백 배 퍼져 있어
    어떤 scale 을 골라도 위쪽 20% 가 0.99 이상으로 포화해 동률이 된다. x/(x+scale) 은
    x = scale 에서 0.5 이고 큰 쪽에서도 천천히 1 에 다가가 순서가 남는다.
    """
    scale = CFG.pixel.confidence_scale if scale is None else scale
    x = abs(depth_diff) * boundary_len_px
    return float(x / (x + scale))


def _band_pixels(labels, pts, a, b, k):
    """경계 화소 ``pts`` 의 ±k 밴드 안에서 a 또는 b 에 속한 화소의 1차원 인덱스."""
    h, w = labels.shape
    off = np.arange(-k, k + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    rr = (pts[:, 0:1] + dr.ravel()[None, :]).ravel()
    cc = (pts[:, 1:2] + dc.ravel()[None, :]).ravel()
    ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    lin = np.unique(rr[ok] * w + cc[ok])
    lab = labels.ravel()[lin]
    return lin[lab == a], lin[lab == b]


def _band_medians(labels, depth, pts, a, b, k):
    lin_a, lin_b = _band_pixels(labels, pts, a, b, k)
    if lin_a.size == 0 or lin_b.size == 0:
        return None, None, 0, 0
    da, db = depth.ravel()[lin_a], depth.ravel()[lin_b]
    return float(np.median(da)), float(np.median(db)), int(da.size), int(db.size)


def band_uncertainty(labels, uncertainty, pts, a, b, k) -> float | None:
    """L5-4. 밴드 안 a·b 화소의 불확실도 평균. 밴드에 a 나 b 화소가 없으면 None."""
    lin_a, lin_b = _band_pixels(labels, pts, a, b, k)
    if lin_a.size == 0 or lin_b.size == 0:
        return None
    values = uncertainty.ravel()[np.concatenate([lin_a, lin_b])]
    return float(np.mean(values))


def adjacent_edges(
    labels: np.ndarray,
    depth: np.ndarray,
    boundary: dict[str, np.ndarray],
    *,
    lengths: dict[str, int] | None = None,
    band: int | None = None,
    uncertainty: np.ndarray | None = None,
) -> list[dict]:
    """L2-8 + L2-11 (+ L5-4). 인접 쌍마다 간선 하나.

    ``uncertainty`` 를 주면 밴드 화소의 불확실도 평균이 ``features.depth_uncertainty``
    에 들어간다 (:func:`band_uncertainty`). 안 주면 None 이다.
    """
    if labels.shape != depth.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    if uncertainty is not None and uncertainty.shape != labels.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 불확실도맵 {uncertainty.shape} 크기가 다르다")
    band = CFG.pixel.boundary_band_px if band is None else band
    lengths = boundary_lengths(labels) if lengths is None else lengths
    edges = []
    for key in sorted(boundary, key=lambda s: tuple(int(x) for x in s.split("-"))):
        a, b = (int(x) for x in key.split("-"))
        pts = boundary[key]
        ma, mb, na, nb = _band_medians(labels, depth, pts, a, b, band)
        L = int(lengths.get(key, 0))
        if ma is None:
            # 밴드에 한쪽 화소가 없다 = 측정하지 못함. 0.0 은 "측정했고 0" 이라 쓰지 않는다
            edges.append(_edge(a, b, 0, "adjacent", None, None, None, L, None, na, nb))
            continue
        d = direction_from_medians(ma, mb)
        diff = abs(ma - mb)
        e = _edge(a, b, d, "adjacent", ma, mb, diff, L, confidence(diff, L), na, nb)
        if uncertainty is not None:
            unc = band_uncertainty(labels, uncertainty, pts, a, b, band)
            e["features"]["depth_uncertainty"] = None if unc is None else round(unc, 5)
        edges.append(e)
    return edges


def nonadjacent_edges(
    labels: np.ndarray,
    depth: np.ndarray,
    adjacent_keys: set[str],
    *,
    radius_px: float | None = None,
    only: Iterable[int] | None = None,
) -> list[dict]:
    """L2-10. 비인접이면서 거리 ≤ radius 인 쌍. 방향은 대표 깊이 비교.

    ``only`` 를 주면 그 영역이 하나라도 낀 쌍만 만든다 (분할 뒤 그래프 갱신,
    ``graph.split_graph``). 거리 변환을 그 영역들에만 하므로 빠르고, 만든 쌍의 값은
    전부 만들 때와 같다 — 두 영역 사이 거리는 어느 쪽에서 재도 같다.
    """
    import cv2

    radius_px = CFG.nonadjacent_radius_px if radius_px is None else radius_px
    n = int(labels.max()) + 1
    flat = labels.ravel()
    flat_depth = depth.ravel()
    rows = range(n) if only is None else sorted({int(i) for i in only})
    for i in rows:
        if not 0 <= i < n:
            raise ValueError(f"only 의 영역 {i} 가 라벨맵에 없다")

    # dist[i][j] = 영역 j 화소 중 영역 i 에 가장 가까운 거리 (i 는 rows 만)
    dist = {}
    for i in rows:
        not_i = (labels != i).astype(np.uint8)
        d = cv2.distanceTransform(not_i, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).ravel()
        row = np.full(n, np.inf)
        np.minimum.at(row, flat, d)
        dist[i] = row
    med: dict[int, float] = {}

    def median(i: int) -> float:
        if i not in med:
            med[i] = float(np.median(flat_depth[flat == i]))
        return med[i]

    edges = []
    for a in range(n):
        for b in range(a + 1, n):
            if a not in dist and b not in dist:
                continue
            key = f"{a}-{b}"
            gap = min(dist[a][b] if a in dist else np.inf, dist[b][a] if b in dist else np.inf)
            if key in adjacent_keys or gap > radius_px:
                continue
            ma, mb = median(a), median(b)
            diff = abs(ma - mb)
            e = _edge(
                a, b, direction_from_medians(ma, mb), "nonadjacent", ma, mb, diff, 0, None, 0, 0
            )
            e["distance_px"] = round(float(gap), 2)
            edges.append(e)
    return edges


def _edge(a, b, d, kind, ma, mb, diff, L, conf, na, nb) -> dict:
    return {
        "a": a,
        "b": b,
        "direction": d,
        "kind": kind,
        "confidence": None if conf is None else round(conf, 5),
        "band_median_a": None if ma is None else round(ma, 5),
        "band_median_b": None if mb is None else round(mb, 5),
        "band_px_a": na,
        "band_px_b": nb,
        "features": {
            "depth_diff": None if diff is None else round(float(diff), 5),
            "boundary_len_px": L,
            "depth_uncertainty": None,
            "t_junction": None,
        },
    }
