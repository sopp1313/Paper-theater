"""
Scratch: python-mip (CBC) lazy_constrs_generator 연결성 절단면 검증.

문제: n개 정점 무방향 그래프, 정점 0/1 변수, 가중치 합 최대화.
제약: 선택된 정점은 앵커(정점 0)에 선택된 정점들만 거쳐 닿아야 한다.

절단면: 앵커 없는 선택 성분 S의 각 u에 대해
    x[u] <= sum(x[v] for v in N(S))
여기서 N(S) = S 밖에서 S와 이웃한 집합.

방법:
 (A) 전수 탐색 (n <= 12)
 (B) lazy_constrs_generator
 (C) 풀기 -> 위반 성분 찾기 -> 제약 추가 -> 재풀이 반복

랜덤 인스턴스 200개 (n=8~12, 시드 고정), threads=1, seed=0.
"""

from __future__ import annotations

import io
import sys
import time
import platform
import contextlib

import numpy as np
import mip


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------

def make_instance(rng: np.random.Generator, n: int):
    adj = [set() for _ in range(n)]
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < 0.4:
                adj[u].add(v)
                adj[v].add(u)
    weights = rng.integers(1, 10, size=n).astype(float).tolist()
    return adj, weights


def is_anchor_connected(selected: set, adj: list, anchor: int = 0) -> bool:
    if not selected:
        return True
    if anchor not in selected:
        return True
    visited = {anchor}
    stack = [anchor]
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            if nb in selected and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return selected <= visited


def find_violating_components(x_vals: list, adj: list, anchor: int = 0):
    """선택된 정점 중 앵커와 단절된 성분 반환. 각 성분은 (S, N(S)) 튜플."""
    selected = {i for i, v in enumerate(x_vals) if (v or 0.0) > 0.5}
    if not selected or anchor not in selected:
        return []
    visited = {anchor}
    stack = [anchor]
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            if nb in selected and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    unvisited = selected - visited
    if not unvisited:
        return []
    components = []
    remaining = set(unvisited)
    while remaining:
        start = next(iter(remaining))
        comp = {start}
        q = [start]
        while q:
            node = q.pop()
            for nb in adj[node]:
                if nb in remaining and nb not in comp:
                    comp.add(nb)
                    q.append(nb)
        remaining -= comp
        nbrs = set()
        for u in comp:
            for nb in adj[u]:
                if nb not in comp:
                    nbrs.add(nb)
        components.append((comp, nbrs))
    return components


# ---------------------------------------------------------------------------
# (A) 전수 탐색 (앵커 고정)
# ---------------------------------------------------------------------------

def brute_force(adj: list, weights: list, anchor: int = 0) -> float:
    n = len(weights)
    best = 0.0
    for mask in range(1 << n):
        if not ((mask >> anchor) & 1):
            continue
        selected = {i for i in range(n) if (mask >> i) & 1}
        if not is_anchor_connected(selected, adj, anchor):
            continue
        val = sum(weights[i] for i in selected)
        if val > best:
            best = val
    return best


# ---------------------------------------------------------------------------
# (B) lazy_constrs_generator
# ---------------------------------------------------------------------------

class ConnectivityCutGen(mip.ConstrsGenerator):
    def __init__(self, adj, anchor=0):
        super().__init__()
        self.adj = adj
        self.anchor = anchor
        self.cuts_added = 0

    def generate_constrs(self, model: mip.Model, depth: int = 0, npass: int = 0):
        n = len(self.adj)
        # 콜백 모델에서 변수를 이름으로 조회 (프리솔브로 변수가 줄어들 수 있음)
        x_vals = []
        vars_in_model = []
        for i in range(n):
            v = model.var_by_name(f"x_{i}")
            vars_in_model.append(v)
            x_vals.append(v.x if (v is not None and v.x is not None) else 0.0)

        components = find_violating_components(x_vals, self.adj, self.anchor)
        for S, NS in components:
            for u in S:
                vu = vars_in_model[u]
                if vu is None:
                    continue
                rhs = [vars_in_model[nb] for nb in NS if vars_in_model[nb] is not None]
                if rhs:
                    model.add_lazy_constr(vu <= mip.xsum(rhs))
                else:
                    model.add_lazy_constr(vu <= 0)
                self.cuts_added += 1


def solve_B(adj: list, weights: list, anchor: int = 0):
    n = len(weights)
    m = mip.Model(sense=mip.MAXIMIZE, solver_name=mip.CBC)
    m.verbose = 0
    m.threads = 1
    m.seed = 0

    x = [m.add_var(var_type=mip.BINARY, name=f"x_{i}") for i in range(n)]
    m += x[anchor] == 1
    m.objective = mip.xsum(weights[i] * x[i] for i in range(n))

    gen = ConnectivityCutGen(adj, anchor)
    m.lazy_constrs_generator = gen

    buf = io.StringIO()
    exc_text = ""
    try:
        with contextlib.redirect_stderr(buf):
            m.optimize()
    except Exception as e:
        exc_text = f"{type(e).__name__}: {e}"

    warn_text = buf.getvalue().strip()
    obj = m.objective_value

    if obj is None:
        return None, warn_text or exc_text, gen.cuts_added, False

    x_vals = [(x[i].x or 0.0) for i in range(n)]
    selected = {i for i, v in enumerate(x_vals) if v > 0.5}
    connected = is_anchor_connected(selected, adj, anchor)
    return float(obj), warn_text or exc_text, gen.cuts_added, connected


# ---------------------------------------------------------------------------
# (C) 반복 재풀이
# ---------------------------------------------------------------------------

def solve_C(adj: list, weights: list, anchor: int = 0):
    n = len(weights)
    m = mip.Model(sense=mip.MAXIMIZE, solver_name=mip.CBC)
    m.verbose = 0
    m.threads = 1
    m.seed = 0

    x = [m.add_var(var_type=mip.BINARY, name=f"x_{i}") for i in range(n)]
    m += x[anchor] == 1
    m.objective = mip.xsum(weights[i] * x[i] for i in range(n))

    iters = 0
    while True:
        iters += 1
        m.optimize()
        x_vals = [(x[i].x or 0.0) for i in range(n)]
        comps = find_violating_components(x_vals, adj, anchor)
        if not comps:
            break
        for S, NS in comps:
            for u in S:
                rhs = [x[nb] for nb in NS]
                if rhs:
                    m += x[u] <= mip.xsum(rhs)
                else:
                    m += x[u] <= 0

    obj = m.objective_value
    return (float(obj) if obj is not None else None), iters


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    print(f"mip 버전  : {mip.__version__}")
    print(f"Python    : {sys.version.split()[0]}")
    print(f"OS        : {platform.system()} {platform.release()}")
    print()

    N_INST = 200
    rng = np.random.default_rng(42)

    b_infeasible = 0
    b_wrong = 0
    b_exc = 0
    b_time = 0.0
    b_warn_samples: list[str] = []

    c_wrong = 0
    c_exc = 0
    c_iters_total = 0
    c_time = 0.0

    for _ in range(N_INST):
        n = int(rng.integers(8, 13))
        adj, weights = make_instance(rng, n)

        # (A)
        opt_a = brute_force(adj, weights, anchor=0)

        # (B)
        t0 = time.perf_counter()
        try:
            obj_b, warn, _, connected = solve_B(adj, weights, anchor=0)
            b_time += time.perf_counter() - t0
            if warn and len(b_warn_samples) < 5:
                b_warn_samples.append(warn)
            if obj_b is None:
                b_wrong += 1
            else:
                if not connected:
                    b_infeasible += 1
                if abs(obj_b - opt_a) > 1e-4:
                    b_wrong += 1
        except Exception as e:
            b_time += time.perf_counter() - t0
            b_exc += 1
            if len(b_warn_samples) < 5:
                b_warn_samples.append(f"{type(e).__name__}: {e}")

        # (C)
        t0 = time.perf_counter()
        try:
            obj_c, iters_c = solve_C(adj, weights, anchor=0)
            c_time += time.perf_counter() - t0
            c_iters_total += iters_c
            if obj_c is None or abs(obj_c - opt_a) > 1e-4:
                c_wrong += 1
        except Exception as e:
            c_time += time.perf_counter() - t0
            c_exc += 1

    print(f"=== 결과 ({N_INST}개 인스턴스, n=8~12, CBC, threads=1, seed=0) ===")
    print()
    print("(B) lazy_constrs_generator")
    print(f"  연결성 위반 횟수          : {b_infeasible}")
    print(f"  최적값이 (A)와 다른 횟수  : {b_wrong}")
    print(f"  예외 발생 횟수            : {b_exc}")
    print(f"  평균 풀이 시간            : {b_time / N_INST * 1000:.1f} ms")
    if b_warn_samples:
        print(f"  경고/예외 전문 (첫 {len(b_warn_samples)}건):")
        for w in b_warn_samples:
            print(f"    >> {w[:300]}")
    else:
        print(f"  경고/예외                 : 없음")
    print()
    print("  [콜백에서 변수 읽는 방법]")
    print("  model.var_by_name(\"x_i\") 로 이름 기반 조회. translate 별도 불필요.")
    print("  프리솔브로 변수가 제거됐으면 None 반환 -> 0.0 으로 처리.")
    print()
    print("(C) 반복 재풀이")
    print(f"  최적값이 (A)와 다른 횟수  : {c_wrong}")
    print(f"  예외 발생 횟수            : {c_exc}")
    print(f"  평균 반복 횟수            : {c_iters_total / N_INST:.2f}")
    print(f"  평균 풀이 시간            : {c_time / N_INST * 1000:.1f} ms")
    print()


if __name__ == "__main__":
    main()
