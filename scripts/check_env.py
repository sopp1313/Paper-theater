"""
환경 확인 — 세 사람이 같은 환경에 있는지 한 번에 본다.

실행:  python scripts/check_env.py

의존성 버전이 갈리면 3.2 정확해 결과가 사람마다 달라진다. 특히 mip 은
lazy constraint 동작이 버전에 민감하므로 정확히 일치해야 한다.
"""

from __future__ import annotations

import importlib
import platform
import sys

# (import 이름, 배포 이름, 필수 여부, 담당)
PACKAGES = [
    ("numpy",      "numpy",      True,  "공통"),
    ("networkx",   "networkx",   True,  "그래프"),
    ("mip",        "mip",        True,  "솔버"),
    ("maxflow",    "PyMaxflow",  True,  "Ishikawa"),
    ("cvxpy",      "cvxpy",      False, "깊이 배치"),
    ("jsonschema", "jsonschema", False, "스키마 검증"),
    ("pytest",     "pytest",     False, "테스트"),
]

PINNED = {"mip": "2.0.0"}   # requirements.txt 와 일치해야 함


def version_of(mod, dist):
    # 배포 메타데이터를 먼저 본다. mod.__version__ 접근이 경고를 내는
    # 패키지(jsonschema 등)가 있기 때문.
    try:
        from importlib.metadata import version as _dist_version
        return _dist_version(dist)
    except Exception:
        pass
    for attr in ("__version__", "VERSION", "version"):
        v = getattr(mod, attr, None)
        if isinstance(v, str):
            return v
    return "?"


def main() -> int:
    print(f"python  {sys.version.split()[0]}   ({platform.system()} {platform.machine()})")
    print("-" * 60)

    missing, mismatched = [], []
    for imp, dist, required, owner in PACKAGES:
        try:
            mod = importlib.import_module(imp)
        except ImportError:
            mark = "없음 (필수)" if required else "없음 (선택)"
            print(f"  {dist:<12} {mark:<14} [{owner}]")
            if required:
                missing.append(dist)
            continue

        ver = version_of(mod, dist)
        note = ""
        if imp in PINNED and ver != PINNED[imp]:
            note = f"  <-- {PINNED[imp]} 이어야 함"
            mismatched.append((dist, ver, PINNED[imp]))
        print(f"  {dist:<12} {ver:<14} [{owner}]{note}")

    # CBC 가 실제로 붙어 있는지
    print("-" * 60)
    try:
        import mip
        m = mip.Model(solver_name=mip.CBC)
        m.verbose = 0
        v = m.add_var(var_type=mip.BINARY)
        m.objective = mip.maximize(v)
        m.optimize()
        print(f"  CBC 연결  OK  (시험 문제 목적값 {m.objective_value})")
    except Exception as e:
        print(f"  CBC 연결  실패: {type(e).__name__}: {e}")
        missing.append("CBC")

    print("-" * 60)
    if missing:
        print(f"필수 누락: {', '.join(missing)}")
        print("  pip install -r requirements.txt")
    if mismatched:
        for dist, got, want in mismatched:
            print(f"버전 불일치: {dist} {got} (필요: {want})")
            print(f"  pip install {dist}=={want}")
    if not missing and not mismatched:
        print("모두 정상. 다음: python scripts/gates/g1_lazy_constraints.py")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
