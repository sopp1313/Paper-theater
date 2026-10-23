#!/usr/bin/env python
"""fixtures/v1 레벨링 배정으로 z 배치 (J4-2) + 최악 노출 결함 면적 (J4-4).

    python scripts/run_place_v1.py                # v1 (J4-2)
    python scripts/run_place_v1.py --fixture v3   # 최종 배정 (J6-3, data/out/place_v3/)

정수계획 배정(예은)을 기다리지 않고 ``tests/fixtures/v1`` 의 최장 경로 레벨링 배정을
``place`` 에 넣는다. 판정 표본 10장 × scope (adj, all).

배치가 되면 ``metrics.worst_exposure`` 로 노출 · 결함 면적을 낸다. c 는 윤교의 채움
신뢰도 맵 (L4-5) 이다. ``data/out/c_map/<id>/c_map.npy`` 에 두고, 같은 폴더의
``labels.npy`` 가 fixture 라벨맵과 화소 단위로 같아야 쓴다 (다르면 멈춘다).
없으면 c ≡ 1 더미로 내고 결과의 ``cIsDummy`` 가 True 다.
배치가 안 되면 ``PlacementInfeasible`` 의 원인을 그대로 적는다.

입력: ``data/out/c_map/<id>/{c_map.npy, labels.npy}`` (드라이브 공유본 10/04 판, 커밋 안 함)
산출: ``data/out/place_v1/results.json``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.geometry.place import PlacementInfeasible, place
from paper_theater.io.fixtures import load_fixture_v1, load_fixture_v3
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.metrics.worst_exposure import worst_exposure

SCOPES = {"v1": ("adj", "all"), "v3": ("all",)}
OUT_DIRS = {"v1": CFG.data_out_dir / "place_v1", "v3": CFG.data_out_dir / "place_v3"}
C_MAP_DIR = CFG.data_out_dir / "c_map"


def load_c_map(
    image_id: str, labels: np.ndarray, root: Path = C_MAP_DIR
) -> np.ndarray | None:
    """윤교의 c_map (L4-5). 파일이 없으면 None (c ≡ 1 더미).

    c_map 은 함께 둔 ``labels.npy`` 의 화소 위치를 따른다. 그 라벨맵이 fixture 와
    다르면 결함 면적이 엉뚱한 화소에서 세어지므로 ValueError 로 멈춘다.
    """
    d = Path(root) / image_id
    c_path, labels_path = d / "c_map.npy", d / "labels.npy"
    if not c_path.exists():
        return None
    if not labels_path.exists():
        raise ValueError(f"{d}: c_map 을 만든 labels.npy 가 없다")
    if not np.array_equal(np.load(labels_path), labels):
        raise ValueError(f"{d}: c_map 의 라벨맵이 fixture 라벨맵과 다르다")
    return np.load(c_path)


def run_one(image_id: str, scope: str, fixture: str = "v1") -> dict:
    if fixture == "v3":
        # 순환 처리를 마친 그래프 (지운 간선은 deleted) 와 최종 배정 (J6-3)
        fx = load_fixture_v3(image_id)
        graph = fx.resolved
    else:
        fx = load_fixture_v1(image_id, scope)
        graph = fx.graph
    rec = {
        "imageId": image_id,
        "scope": scope,
        "method": fx.method,
        "nSheets": fx.n_sheets,
    }
    try:
        z = place(fx.sheet, graph, scope=scope)
    except PlacementInfeasible as e:
        return rec | {"feasible": False, "reason": e.reason}
    c_map = load_c_map(image_id, fx.labels)
    ex = worst_exposure(fx.labels, graph, fx.sheet, z, c_map=c_map)
    worst = ex.worst_pair
    return rec | {
        "feasible": True,
        "sheetZ": {str(k): v for k, v in z.items()},
        "exposure": {
            "cIsDummy": ex.c_is_dummy,
            "exposedMm2": ex.exposed_mm2,
            "defectMm2": ex.defect_mm2,
            "worstPair": None if worst is None else [worst.front, worst.back],
            "nPairs": len(ex.pairs),
        },
    }


def main() -> int:
    # Windows 콘솔 기본(cp949)은 "—" · "²" 같은 글자를 못 찍는다
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument(
        "--fixture",
        choices=("v1", "v3"),
        default="v1",
        help="v1 = 최장 경로 레벨링 배정, v3 = 순환 처리를 거친 최종 배정 (build_fixtures_v3.py)",
    )
    fixture = ap.parse_args().fixture
    o, p = CFG.output, CFG.placement
    print(f"g* = {p.gstar_mm:g} mm · g_min = {o.g_min_mm:g} mm · T = {o.T_mm:g} mm")
    results = []
    for image_id in JUDGED_SAMPLE:
        for scope in SCOPES[fixture]:
            r = run_one(image_id, scope, fixture)
            results.append(r)
            tail = (
                f"z_max {max(map(float, r['sheetZ'].values())):.2f} mm · "
                f"노출 {r['exposure']['exposedMm2']:.1f} mm² · "
                f"결함 {r['exposure']['defectMm2']:.1f} mm²"
                f"{' (c 더미)' if r['exposure']['cIsDummy'] else ''}"
                if r["feasible"]
                else f"불가능 — {r['reason']}"
            )
            print(f"{image_id} {scope:3s} K={r['nSheets']:2d}  {tail}")

    n_inf = sum(not r["feasible"] for r in results)
    print(f"불가능 {n_inf} / {len(results)}")

    out_dir = OUT_DIRS[fixture]
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "workItem": "J4-2" if fixture == "v1" else "J6-3",
        "fixture": fixture,
        "config": {"gstar_mm": p.gstar_mm, "g_min_mm": o.g_min_mm, "T_mm": o.T_mm},
        "results": results,
    }
    path = out_dir / "results.json"
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
