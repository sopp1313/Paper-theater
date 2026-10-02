from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegionStats:
    region_id: int
    area: int
    touches_frame: bool


@dataclass(frozen=True)
class Adjacency:
    height: int
    width: int
    stats: dict[int, RegionStats]
    pairs: dict[tuple[int, int], int]  # 키는 (작은 라벨, 큰 라벨), 값은 경계 길이


def _validate(labelmap: np.ndarray) -> np.ndarray:
    lbl = np.asarray(labelmap)
    if lbl.ndim != 2 or lbl.size == 0 or not np.issubdtype(lbl.dtype, np.integer):
        raise ValueError("labelmap must be a non-empty 2D integer array")
    if lbl.min() < 0:
        raise ValueError("labelmap must not contain negative labels")
    return lbl


def _boundary_edges(
    lbl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """4-이웃 경계쌍 (r, c, 첫 화소 라벨, 둘째 화소 라벨, 가로 여부).

    둘째 화소는 가로면 (r, c+1), 세로면 (r+1, c).
    """
    hr, hc = np.nonzero(lbl[:, :-1] != lbl[:, 1:])
    vr, vc = np.nonzero(lbl[:-1, :] != lbl[1:, :])
    r = np.concatenate([hr, vr])
    c = np.concatenate([hc, vc])
    is_h = np.concatenate([np.ones(hr.size, bool), np.zeros(vr.size, bool)])
    la = lbl[r, c]
    lb = lbl[r + ~is_h, c + is_h]
    return r, c, la, lb, is_h


def build_adjacency(labelmap: np.ndarray) -> Adjacency:
    """라벨맵에서 영역 통계와 4-이웃 인접쌍별 경계 길이를 만든다."""
    lbl = _validate(labelmap)
    labels, counts = np.unique(lbl, return_counts=True)

    border = np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])
    on_frame = np.isin(labels, border)
    stats = {
        int(l): RegionStats(int(l), int(n), bool(f))
        for l, n, f in zip(labels, counts, on_frame)
    }

    _, _, la, lb, _ = _boundary_edges(lbl)
    # 라벨 값을 압축 인덱스로 바꿔 두 라벨을 한 정수로 합친다 (라벨이 커도 오버플로 없음)
    k = labels.size
    ia = np.searchsorted(labels, np.minimum(la, lb))
    ib = np.searchsorted(labels, np.maximum(la, lb))
    keys, lens = np.unique(ia * k + ib, return_counts=True)
    pairs = {
        (int(labels[i // k]), int(labels[i % k])): int(n)
        for i, n in zip(keys, lens)
    }
    return Adjacency(lbl.shape[0], lbl.shape[1], stats, pairs)


def boundary_pixels(labelmap: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """인접쌍별 경계 화소 좌표 (K, 4) int32, 행은 (r_a, c_a, r_b, c_b), a < b."""
    lbl = _validate(labelmap)
    r, c, la, lb, is_h = _boundary_edges(lbl)
    r2 = r + ~is_h
    c2 = c + is_h
    swap = la > lb
    coords = np.stack(
        [
            np.where(swap, r2, r),
            np.where(swap, c2, c),
            np.where(swap, r, r2),
            np.where(swap, c, c2),
        ],
        axis=1,
    ).astype(np.int32)
    lo = np.minimum(la, lb).astype(np.int64)
    hi = np.maximum(la, lb).astype(np.int64)

    # lexsort 는 안정적이라 같은 쌍 안에서 원래 순서(가로 먼저)가 유지된다
    order = np.lexsort((hi, lo))
    lo, hi, coords = lo[order], hi[order], coords[order]
    change = np.nonzero((lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1]))[0] + 1
    starts = np.concatenate([[0], change])
    groups = np.split(coords, change)
    return {
        (int(lo[s]), int(hi[s])): g for s, g in zip(starts, groups) if g.size
    }


def boundary_by_key(labelmap: np.ndarray) -> dict[str, np.ndarray]:
    """``"{a}-{b}"`` → 양쪽 경계 화소의 고유 좌표 (N, 2) int32 (row, col), a < b.

    ``pixel.relation.load_boundary`` 가 돌려주는 것과 같은 꼴이다. boundary.npz 가
    없을 때 라벨맵에서 바로 만든다 (tests/fixtures/toy_boundary.npz 와 같은 정의).
    """
    out = {}
    for (u, v), coords in boundary_pixels(labelmap).items():
        both_sides = np.concatenate([coords[:, :2], coords[:, 2:]], axis=0)
        out[f"{u}-{v}"] = np.unique(both_sides, axis=0).astype(np.int32)
    return out
