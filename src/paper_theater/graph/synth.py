from __future__ import annotations

import networkx as nx
import numpy as np

# 브로드캐스팅 중간 배열(청크 행 수 × width × n_seeds)의 원소 수 상한
_VORONOI_CHUNK_ELEMS = 4_000_000


def grid_labelmap(height: int, width: int, rows: int, cols: int) -> np.ndarray:
    """height×width 를 rows×cols 직사각형으로 나눈 라벨맵 (행 우선 라벨)."""
    if min(height, width, rows, cols) <= 0:
        raise ValueError("height, width, rows, cols must be positive")
    if height % rows or width % cols:
        raise ValueError(
            f"{height}x{width} is not divisible into {rows}x{cols} blocks"
        )
    r = np.arange(height) // (height // rows)
    c = np.arange(width) // (width // cols)
    return (r[:, None] * cols + c[None, :]).astype(np.int32)


def stripe_labelmap(height: int, widths: list[int]) -> np.ndarray:
    """폭이 widths 인 세로 줄무늬 라벨맵 (왼쪽부터 0..len(widths)-1)."""
    w = np.asarray(widths, dtype=np.int64)
    if height <= 0 or w.ndim != 1 or w.size == 0 or (w < 1).any():
        raise ValueError("height must be positive and widths must be >= 1")
    row = np.repeat(np.arange(w.size, dtype=np.int32), w)
    return np.tile(row, (height, 1))


def voronoi_labelmap(
    height: int, width: int, n_seeds: int, seed: int = 0
) -> np.ndarray:
    """랜덤 시드 n_seeds 개의 유클리드 보로노이 라벨맵."""
    if min(height, width, n_seeds) <= 0:
        raise ValueError("height, width, n_seeds must be positive")
    rng = np.random.default_rng(seed)
    sy = rng.integers(0, height, n_seeds)
    sx = rng.integers(0, width, n_seeds)

    # 정수 제곱거리라 동률 처리가 플랫폼과 무관하게 결정적이다
    dy2 = (np.arange(height)[:, None] - sy[None, :]) ** 2  # (H, n)
    dx2 = (np.arange(width)[:, None] - sx[None, :]) ** 2  # (W, n)

    out = np.empty((height, width), dtype=np.int32)
    step = max(1, _VORONOI_CHUNK_ELEMS // (width * n_seeds))
    for r0 in range(0, height, step):  # 행 청크 단위. 화소 단위 반복이 아니다
        d = dy2[r0 : r0 + step, None, :] + dx2[None, :, :]
        out[r0 : r0 + step] = d.argmin(axis=2)
    return out


def split_label_map() -> np.ndarray:
    """라벨 0 이 라벨 1 세로띠로 갈라져 두 덩어리인 5×5 고정 라벨맵."""
    return np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
        ],
        dtype=np.int32,
    )


def random_dag(n: int, density: float, seed: int = 0) -> nx.DiGraph:
    """노드 0..n-1, 랜덤 순열 상 앞→뒤 쌍에만 density 비율로 간선을 넣은 DAG."""
    if n < 0 or not 0.0 <= density <= 1.0:
        raise ValueError("n must be >= 0 and density in [0, 1]")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        hit = np.flatnonzero(rng.random(n - i - 1) < density) + i + 1
        g.add_edges_from((perm[i], perm[j]) for j in hit.tolist())
    return g


def inject_cycles(
    g: nx.DiGraph, k: int, seed: int = 0
) -> tuple[nx.DiGraph, list[tuple[int, int]]]:
    """DAG 사본에 순환을 닫는 역방향 간선 k 개를 넣고, 넣은 간선 목록도 돌려준다."""
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    # u 에서 v 로 갈 수 있는 쌍만 후보다. v→u 를 넣어야 반드시 순환이 닫힌다
    cand = [(v, u) for u in sorted(g) for v in sorted(nx.descendants(g, u))]
    out = g.copy()
    if not cand or k == 0:
        return out, []
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    added = [cand[i] for i in pick.tolist()]
    out.add_edges_from(added)
    return out, added
