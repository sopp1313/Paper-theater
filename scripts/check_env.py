#!/usr/bin/env python
"""환경 검증 (0-12 ~ 0-14, 0-20).

    python scripts/check_env.py               전체
    python scripts/check_env.py --quick       모델 추론을 건너뛴다 (빠름)
    python scripts/check_env.py --bench       CPU 추론 시간까지 측정한다

**이 스크립트가 전부 PASS여야 세팅이 끝난 것이다.**

왜 import 확인만으로는 부족한가
------------------------------
세 가지 사고가 import 단계에서 잡히지 않는다.

1. ``opencv-python`` 과 ``opencv-contrib-python`` 을 함께 깔면 충돌로
   ``cv2.ximgproc`` 가 사라진다. ``import cv2`` 는 성공한다 (0-12).
2. ``cvxpy`` 는 import되지만 솔버가 없어 ``solve()`` 에서 터진다 (0-13b).
3. 모델은 import되지만 가중치가 없어 첫 추론에서 터진다 (0-13c).

그래서 이 스크립트는 실제로 필터를 걸고, 실제로 풀고, 실제로 추론한다.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


@dataclass
class Result:
    name: str
    status: str
    detail: str = ""
    hint: str = ""
    timing_s: float | None = None


@dataclass
class Checker:
    results: list[Result] = field(default_factory=list)

    def run(self, name: str, fn, *, hint: str = "", required: bool = True) -> Result:
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            status = PASS
        except _Skip as e:
            detail, status = str(e), SKIP
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            status = FAIL if required else WARN
            if os.environ.get("PT_CHECK_TRACEBACK"):
                traceback.print_exc()
        dt = time.perf_counter() - t0
        r = Result(name, status, detail, hint if status in (FAIL, WARN) else "", dt)
        self.results.append(r)
        mark = {PASS: "  ok ", FAIL: "FAIL", WARN: "warn", SKIP: "skip"}[status]
        line = f"[{mark}] {name}"
        if detail:
            line += f" — {detail}"
        if dt > 1.0:
            line += f"  ({dt:.1f}s)"
        print(line, flush=True)
        if r.hint:
            print(f"         → {r.hint}", flush=True)
        return r

    @property
    def failed(self) -> list[Result]:
        return [r for r in self.results if r.status == FAIL]

    @property
    def warned(self) -> list[Result]:
        return [r for r in self.results if r.status == WARN]


class _Skip(Exception):
    """이 검사는 지금 단계에서 건너뛴다."""


def _section(title: str) -> None:
    print(f"\n── {title} " + "─" * max(0, 58 - len(title)), flush=True)


# ===========================================================================
# 0. 인터프리터
# ===========================================================================


def check_python_version() -> str:
    v = sys.version_info
    got = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) != (3, 11):
        raise RuntimeError(
            f"Python 3.11 이 아니다 (현재 {got}). " "3인이 같은 마이너 버전을 쓴다 (0-9)."
        )
    return got


def check_venv() -> str:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if not in_venv:
        raise RuntimeError("가상환경이 아니다. python -m venv .venv 후 활성화할 것 (0-10).")
    return Path(sys.prefix).name


def check_config_overrides() -> str:
    """환경변수 덮어쓰기가 걸려 있으면 경고한다. 이 값으로 지표를 보고하면 안 된다."""
    active = {k: v for k, v in os.environ.items() if k.startswith("PT_")}
    active.pop("PT_CHECK_TRACEBACK", None)
    if active:
        raise RuntimeError(f"환경변수 덮어쓰기가 걸려 있다: {active}. 실험본이다.")
    return "없음"


# ===========================================================================
# 1. import (0-13)
# ===========================================================================

_IMPORTS = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("skimage", "scikit-image"),
    ("sklearn", "scikit-learn"),
    ("PIL", "Pillow"),
    ("cv2", "opencv-contrib-python"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("transformers", "transformers"),
    ("segment_anything", "segment-anything"),
    ("networkx", "networkx"),
    ("maxflow", "PyMaxflow"),
    ("cvxpy", "cvxpy"),
    ("mip", "mip"),
    ("shapely", "shapely"),
    ("pymatting", "pymatting"),
    ("pydantic", "pydantic"),
]


def _import_check(module: str, package: str):
    def fn() -> str:
        m = importlib.import_module(module)
        return getattr(m, "__version__", "?")

    fn.__doc__ = f"pip install {package}"
    return fn


# ===========================================================================
# 2. opencv 충돌과 ximgproc (0-12)
# ===========================================================================


def check_opencv_no_conflict() -> str:
    """opencv-python 과 opencv-contrib-python 이 함께 깔려 있으면 실패다."""
    try:
        from importlib.metadata import distributions
    except ImportError:  # pragma: no cover
        raise _Skip("importlib.metadata 없음") from None

    installed = set()
    for d in distributions():
        nm = (d.metadata["Name"] or "").lower().replace("_", "-")
        if nm.startswith("opencv"):
            installed.add(f"{nm}=={d.version}")

    contrib = {p for p in installed if "contrib" in p}
    plain = {p for p in installed if "contrib" not in p and "headless" not in p}
    if contrib and plain:
        raise RuntimeError(
            f"opencv 패키지가 충돌한다: {sorted(installed)}. "
            "pip uninstall opencv-python 후 opencv-contrib-python 만 남길 것."
        )
    if not contrib:
        raise RuntimeError(
            f"opencv-contrib-python 이 없다 (설치된 것: {sorted(installed) or '없음'}). "
            "contrib 가 없으면 cv2.ximgproc.guidedFilter 를 쓸 수 없다."
        )
    return ", ".join(sorted(installed))


def check_ximgproc_guided_filter() -> str:
    """실제로 guidedFilter 를 한 번 걸어본다. 존재 확인만으로는 부족하다."""
    import cv2
    import numpy as np

    if not hasattr(cv2, "ximgproc"):
        raise RuntimeError("cv2.ximgproc 가 없다. opencv-contrib-python 이 아니거나 충돌한 것이다.")
    rng = np.random.default_rng(0)
    guide = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    src = (rng.random((64, 64)) * 255).astype(np.uint8)
    out = cv2.ximgproc.guidedFilter(guide=guide, src=src, radius=4, eps=1e-2)
    if out.shape != src.shape:
        raise RuntimeError(f"guidedFilter 출력 모양이 이상하다: {out.shape}")
    return f"cv2 {cv2.__version__}, guidedFilter 동작"


# ===========================================================================
# 3. 솔버 (0-13b)
# ===========================================================================


def check_cvxpy_solves() -> str:
    """import 는 되는데 솔버가 없어 solve() 에서 터지는 경우가 흔하다."""
    import cvxpy as cp

    x = cp.Variable()
    p = cp.Problem(cp.Maximize(cp.log(x)), [x <= 2])
    p.solve()
    if p.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"solve() 상태가 {p.status} 다. 솔버 설치를 확인할 것.")
    if x.value is None or abs(float(x.value) - 2.0) > 1e-3:
        raise RuntimeError(f"해가 틀렸다: x={x.value} (기대 2.0)")
    return f"{p.status}, x={float(x.value):.4f}, solver={p.solver_stats.solver_name}"


def check_cvxpy_placement_shape() -> str:
    """깊이 배치(3.3)와 같은 형태의 문제를 실제로 풀어본다.

    max Σ log g_k  s.t.  g_k ≥ g_min,  Σ g_k ≤ T_mm
    배정이 고정되면 제약이 z에 선형이고 목적이 오목이라 전역해가 보장된다.
    """
    import cvxpy as cp
    import numpy as np

    from paper_theater.config import CFG

    K = 5
    g = cp.Variable(K - 1)
    prob = cp.Problem(
        cp.Maximize(cp.sum(cp.log(g))),
        [g >= CFG.output.g_min_mm, cp.sum(g) <= CFG.output.T_mm],
    )
    prob.solve()
    if prob.status != "optimal":
        raise RuntimeError(f"배치 형태 문제가 풀리지 않았다: {prob.status}")
    gv = np.asarray(g.value).ravel()
    return f"K={K}, Σg={gv.sum():.2f}mm ≤ {CFG.output.T_mm:g}mm, " f"Σlog g={float(prob.value):.3f}"


def check_mip_solves() -> str:
    """python-mip + CBC. 배정 정수계획(3.2)의 백엔드다."""
    import mip

    m = mip.Model(solver_name=mip.CBC)
    m.verbose = 0
    x = m.add_var(var_type=mip.BINARY)
    y = m.add_var(var_type=mip.BINARY)
    m += x + y <= 1
    m.objective = mip.maximize(2 * x + y)
    st = m.optimize()
    if st != mip.OptimizationStatus.OPTIMAL:
        raise RuntimeError(f"CBC 최적화 상태가 {st} 다.")
    return f"CBC optimal, obj={m.objective_value:g}"


def check_maxflow() -> str:
    """PyMaxflow. 분할 절단선(3.1)과 Ishikawa 완화(3.2)가 쓴다."""
    import maxflow
    import numpy as np

    g = maxflow.Graph[float]()
    nodes = g.add_nodes(2)
    g.add_edge(nodes[0], nodes[1], 1.0, 1.0)
    g.add_tedge(nodes[0], 2.0, 0.0)
    g.add_tedge(nodes[1], 0.0, 3.0)
    flow = g.maxflow()
    seg = [g.get_segment(n) for n in nodes]
    if not np.isfinite(flow):
        raise RuntimeError("maxflow 값이 유한하지 않다.")
    return f"maxflow={flow:g}, segments={seg}"


def check_networkx_scc() -> str:
    """강결합 성분 검출(3.1)과 위상 정렬(3.2)."""
    import networkx as nx

    g = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
    sccs = [c for c in nx.strongly_connected_components(g) if len(c) >= 2]
    if len(sccs) != 1 or sccs[0] != {0, 1, 2}:
        raise RuntimeError(f"SCC 결과가 이상하다: {sccs}")
    return f"nx {nx.__version__}, SCC {sccs[0]}"


# ===========================================================================
# 4. 장치와 모델 추론 (0-13c, 0-14)
# ===========================================================================


def check_device() -> str:
    """GPU 가용성과 config의 device 설정이 맞는지."""
    import torch

    from paper_theater.config import CFG

    cuda = torch.cuda.is_available()
    resolved = CFG.resolve_device()
    msg = f"torch {torch.__version__}, cuda_available={cuda}, config→{resolved}"
    if resolved == "cuda" and not cuda:
        raise RuntimeError(f"config가 cuda를 요구하지만 CUDA가 없다. {msg}")
    if cuda and resolved == "cpu":
        raise RuntimeError(
            "CUDA가 있는데 config는 cpu다. 임의로 바꾸지 말고 3인이 합의할 것. "
            "CPU판과 CUDA판을 섞으면 추론 결과가 미세하게 달라진다."
        )
    return msg


def _sample_image(size: int = 256):
    """추론 확인용 이미지. samples/ 에 사진이 있으면 그것을 쓴다."""
    import numpy as np
    from PIL import Image

    for pat in ("*.jpg", "*.jpeg", "*.png"):
        for p in sorted((ROOT / "samples").glob(pat)):
            return Image.open(p).convert("RGB"), p.name
    rng = np.random.default_rng(0)
    arr = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    return Image.fromarray(arr), "(합성 노이즈)"


def check_depth_inference(bench: bool = False) -> str:
    """Depth Anything V2 실제 추론. import 만으로는 가중치 유무를 알 수 없다."""
    import numpy as np
    from transformers import pipeline

    from paper_theater.config import CFG

    img, src = _sample_image()
    pipe = pipeline(
        "depth-estimation",
        model=CFG.models.depth_model_id,
        device=-1 if CFG.resolve_device() == "cpu" else 0,
    )
    t0 = time.perf_counter()
    out = pipe(img)
    dt = time.perf_counter() - t0
    depth = np.asarray(out["depth"], dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise RuntimeError(f"깊이맵 모양이 이상하다: {depth.shape}")
    msg = f"{src} {img.size} → depth {depth.shape}, {dt:.1f}s"
    if bench:
        big = img.resize((CFG.output.long_side_px, CFG.output.long_side_px))
        t0 = time.perf_counter()
        pipe(big)
        msg += f" / 1024px {time.perf_counter() - t0:.1f}s"
    return msg


def check_sam_inference(bench: bool = False) -> str:
    """SAM 체크포인트 로드 + 자동 마스크 생성 실제 실행."""
    import numpy as np
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    from paper_theater.config import CFG

    ckpt = CFG.models.sam_checkpoint_path
    if not ckpt.exists():
        raise RuntimeError(
            f"체크포인트가 없다: {ckpt.relative_to(ROOT).as_posix()}. "
            "python scripts/download_weights.py 를 먼저 실행할 것."
        )
    sam = sam_model_registry[CFG.models.sam_variant](checkpoint=str(ckpt))
    sam.to(device=CFG.resolve_device())

    img, src = _sample_image(size=256)
    arr = np.asarray(img)
    gen = SamAutomaticMaskGenerator(
        sam,
        points_per_side=8 if not bench else CFG.pixel.sam_points_per_side,
        pred_iou_thresh=CFG.pixel.sam_pred_iou_thresh,
        min_mask_region_area=CFG.pixel.sam_min_mask_region_area,
    )
    t0 = time.perf_counter()
    masks = gen.generate(arr)
    dt = time.perf_counter() - t0
    return f"{CFG.models.sam_variant}, {src} {arr.shape[:2]} → " f"masks={len(masks)}, {dt:.1f}s"


# ===========================================================================
# 5. 프로젝트 자체 (0-8, 0-8c)
# ===========================================================================


def check_config_importable() -> str:
    from paper_theater.config import CFG

    return f"θ={CFG.viewing.theta_deg:g}°, 검사 반경={CFG.nonadjacent_radius_px:.1f}px"


def check_config_tests() -> str:
    """상수 정본의 유도값 테스트를 실제로 돌린다.

    docs/constants.md 의 숫자와 코드가 어긋나면 여기서 잡힌다. 같은 내용을
    여기서 다시 구현하면 두 곳이 갈라지므로 pytest 를 부른다.
    """
    import subprocess

    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_config.py"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if r.returncode == 5:
        raise _Skip("테스트가 수집되지 않았다")
    if r.returncode != 0:
        tail = (r.stdout or r.stderr).strip().splitlines()[-6:]
        raise RuntimeError("pytest 실패:\n      " + "\n      ".join(tail))
    out = r.stdout or ""
    for ln in reversed(out.splitlines()):
        if "passed" in ln:
            return ln.strip(" =")
    n = sum(ln.count(".") for ln in out.splitlines() if set(ln.strip()) <= set(".%[]0123456789 "))
    return f"{n} passed" if n else "통과"


def check_directory_skeleton() -> str:
    """0-8 골격이 그대로 있는지."""
    need = [
        "docs",
        "src/paper_theater/pixel",
        "src/paper_theater/graph",
        "src/paper_theater/geometry",
        "src/paper_theater/metrics",
        "src/paper_theater/baselines",
        "src/paper_theater/ablation",
        "src/paper_theater/io",
        "scripts",
        "models",
        "tests",
        "tools/annotate",
        "web",
        "data/raw",
        "data/annot",
        "data/out",
        "samples",
    ]
    missing = [d for d in need if not (ROOT / d).is_dir()]
    if missing:
        raise RuntimeError(f"없는 디렉터리: {missing}")
    return f"{len(need)}개 확인"


def check_gitattributes() -> str:
    """줄바꿈 규약. Windows 3인이 같은 파일을 서로 전부 수정한 것으로 보는 사고를 막는다."""
    ga = ROOT / ".gitattributes"
    if not ga.exists():
        raise RuntimeError(
            ".gitattributes 가 없다. Windows 에서 clone 만 해도 텍스트 파일 전체가 "
            "수정된 것으로 보이고, 그 상태로 커밋하면 diff 가 무의미해진다."
        )
    text = ga.read_text(encoding="utf-8")
    if "text=auto eol=lf" not in text:
        raise RuntimeError(".gitattributes 에 '* text=auto eol=lf' 규칙이 없다")
    return "규칙 확인"


def check_gitignore_rules() -> str:
    """가중치·데이터 규칙과 png/svg 전역 무시 금지."""
    gi = ROOT / ".gitignore"
    if not gi.exists():
        raise RuntimeError(".gitignore 가 없다")
    text = gi.read_text(encoding="utf-8")
    for bad in ("*.png", "*.svg"):
        for line in text.splitlines():
            if line.strip() == bad:
                raise RuntimeError(
                    f"{bad} 가 전역으로 무시된다. README 그림과 웹 아이콘이 사라진다."
                )
    for need in ("*.pth", "models/", "data/raw/", "data/out/", "*.npz", "*.npy"):
        if need not in text:
            raise RuntimeError(f".gitignore 에 {need} 규칙이 없다")
    return "규칙 확인"


# ===========================================================================


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="모델 추론을 건너뛴다")
    ap.add_argument("--bench", action="store_true", help="1024px CPU 추론 시간까지 측정한다")
    args = ap.parse_args()

    c = Checker()

    print(f"paper-theater 환경 검증  ({platform.platform()})")
    print(f"python: {sys.executable}")

    _section("0. 인터프리터 (0-9, 0-10)")
    c.run("Python 3.11", check_python_version, hint="3.11 을 설치하고 venv 를 다시 만든다")
    c.run(
        "가상환경 활성화",
        check_venv,
        hint="python -m venv .venv 후 활성화. 전역 설치는 3인 환경을 어긋나게 한다",
        required=False,
    )
    c.run("환경변수 덮어쓰기 없음", check_config_overrides, required=False)

    _section("1. 프로젝트 정본 (0-8, 0-8c)")
    c.run("디렉터리 골격", check_directory_skeleton)
    c.run(".gitignore 규칙", check_gitignore_rules)
    c.run(".gitattributes 줄바꿈 규약", check_gitattributes)
    c.run("src/paper_theater/config.py", check_config_importable)
    c.run(
        "정본 테스트 (tests/test_config.py)",
        check_config_tests,
        hint="pip install pytest. 실패 내용은 python -m pytest -q 로 자세히 본다",
    )

    _section("2. 라이브러리 import (0-13)")
    for module, package in _IMPORTS:
        c.run(module, _import_check(module, package), hint=f"pip install {package}")

    _section("3. opencv contrib (0-12)")
    c.run(
        "opencv 패키지 충돌 없음",
        check_opencv_no_conflict,
        hint="pip uninstall opencv-python; pip install opencv-contrib-python",
    )
    c.run(
        "cv2.ximgproc.guidedFilter 동작",
        check_ximgproc_guided_filter,
        hint="contrib 빌드가 아니다. 위 항목을 먼저 해결할 것",
    )

    _section("4. 솔버 실제 풀이 (0-13b)")
    c.run(
        "cvxpy solve()",
        check_cvxpy_solves,
        hint="pip install cvxpy 후에도 실패하면 pip install ecos scs",
    )
    c.run("cvxpy 깊이 배치 형태", check_cvxpy_placement_shape)
    c.run("python-mip + CBC", check_mip_solves, hint="pip install mip")
    c.run("PyMaxflow", check_maxflow, hint="pip install PyMaxflow")
    c.run("networkx SCC", check_networkx_scc)

    _section("5. 장치 (0-14)")
    c.run("device 설정 정합", check_device)

    _section("6. 모델 실제 추론 (0-13c) ← 가장 중요")
    if args.quick:
        print("[skip] --quick 이므로 건너뛴다. 세팅 완료 판정에는 이 절이 반드시 필요하다.")
    else:
        c.run(
            "Depth Anything V2 추론",
            lambda: check_depth_inference(args.bench),
            hint="python scripts/download_weights.py 실행. 첫 실행은 HF 캐시 다운로드가 섞인다",
        )
        c.run(
            "SAM 자동 마스크 생성",
            lambda: check_sam_inference(args.bench),
            hint="python scripts/download_weights.py --only sam_vit_b",
        )

    # ---- 요약 ----
    _section("요약")
    from paper_theater.config import CFG

    print(CFG.summary())
    print()
    n = len(c.results)
    npass = sum(1 for r in c.results if r.status == PASS)
    print(f"{npass}/{n} 통과, 실패 {len(c.failed)}, 경고 {len(c.warned)}")

    if c.failed:
        print("\n실패 항목:")
        for r in c.failed:
            print(f"  - {r.name}: {r.detail}")
            if r.hint:
                print(f"      → {r.hint}")
        print("\n세팅이 끝나지 않았다. 위 항목을 해결하고 다시 실행할 것.")
        return 1

    if c.warned:
        print("\n경고 항목 (진행은 가능하다):")
        for r in c.warned:
            print(f"  - {r.name}: {r.detail}")

    if args.quick:
        print(
            "\n--quick 이므로 모델 추론을 확인하지 않았다. "
            "옵션 없이 한 번 더 실행해야 세팅 완료다 (0-20)."
        )
        return 0

    print("\n세팅 완료 (0-20). docs/gates.md 에 날짜와 실행 결과를 적어 둘 것.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
