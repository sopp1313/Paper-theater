#!/usr/bin/env python
"""G3 단독 확인 — 고립 성분과 직선 지지의 절단 가시성 (docs/gates.md G3).

**판정은 ``scripts/run_g1_batch.py`` 에서만 낸다. 이 스크립트는 단독 확인용이다.**
통과/미달을 적지 않고 참고값만 출력한다. 판정이 두 곳에서 나오면 어느 쪽이 근거인지
흐려지기 때문이다.

    python scripts/gates/g3_supports.py --all
    python scripts/gates/g3_supports.py p041_object_cc0 --sam-preset week3
    python scripts/gates/g3_supports.py --all --json g3_check.json

``run_g1_batch.py`` 와 같은 폴더 구조를 읽는다 — 라벨맵은 ``data/out/<preset>/<id>/``,
깊이는 ``data/out/_shared/<id>/``. 계산도 같은 함수다 (``graph/supports.py`` 의
``g3_rows`` · ``g3_summary``). τ 는 판정과 같은 병합 전(raw) 과 τ = 0.05 이고, 0.05 병합은
배치처럼 여기서 한다.

값: 고립 성분 F2 (판정 정의, J1-12 확정 전 임시) · F0 · F1, 절단 가시성 D_all (판정
분모) · D_occ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG, SAM_PRESETS, SHARED_OUT_DIR  # noqa: E402
from paper_theater.graph.supports import (  # noqa: E402
    G3_TAUS,
    JUDGED_FRAME,
    g3_rows,
    g3_summary,
)

NOTE = "참고값 — 게이트 판정은 scripts/run_g1_batch.py 에서만 낸다"


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------


def load_outputs(out_root: Path, preset: str, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """(라벨맵, 깊이맵). 라벨맵은 <preset>/<id>/, 깊이는 _shared/<id>/."""
    labels_path = out_root / preset / image_id / "labels.npy"
    depth_path = out_root / SHARED_OUT_DIR / image_id / "depth.npz"
    for path, how in ((labels_path, "분할"), (depth_path, "깊이")):
        if not path.exists():
            raise FileNotFoundError(f"{path} 가 없다 ({how}). run_g1_batch.py 를 먼저 돌릴 것")
    return np.load(labels_path), np.load(depth_path)["depth"]


def measure(out_root: Path, preset: str, image_id: str) -> list[dict]:
    """한 장 · 한 프리셋의 G3 값, τ 마다 한 줄 (supports.g3_rows)."""
    labels, depth = load_outputs(out_root, preset, image_id)
    return g3_rows(labels, depth, image_id=image_id)


def find_image_ids(out_root: Path, presets: list[str]) -> list[str]:
    """프리셋 폴더에 있는 image_id 전부 (합집합). ``__`` 가 붙은 sweep·tag 폴더는 뺀다."""
    ids = set()
    for preset in presets:
        folder = out_root / preset
        if folder.is_dir():
            ids |= {p.name for p in folder.iterdir() if p.is_dir() and "__" not in p.name}
    return sorted(ids)


def _format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:6.2f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="G3 단독 확인 (참고값만, 판정은 run_g1_batch.py)")
    parser.add_argument("images", nargs="*", help="image_id. --all 이면 비워둔다")
    parser.add_argument("--all", action="store_true", help="프리셋 폴더 아래 전부")
    parser.add_argument(
        "--sam-preset", choices=(*SAM_PRESETS, "both"), default="both", help="기본 both"
    )
    parser.add_argument("--out", default=None, help="산출 루트 (기본 data/out)")
    parser.add_argument("--json", default=None, help="값을 JSON 으로 저장 (판정 없음)")
    args = parser.parse_args()

    out_root = Path(args.out) if args.out else CFG.data_out_dir
    presets = list(SAM_PRESETS) if args.sam_preset == "both" else [args.sam_preset]
    image_ids = find_image_ids(out_root, presets) if args.all else args.images
    if not image_ids:
        parser.error("사진을 지정하거나 --all 을 줄 것")

    rows: dict[str, list[dict]] = {preset: [] for preset in presets}
    skipped: dict[str, list[str]] = {preset: [] for preset in presets}
    print(
        f"{'프리셋':8s} {'사진':26s} {'τ':>5s} {'영역':>5s} {'무관계':>6s} {'층':>4s} "
        f"{'조각':>5s} {'고립':>5s} {'지지px':>8s} {'D_all':>7s}"
    )
    print("-" * 92)
    for preset in presets:
        for image_id in image_ids:
            try:
                measured = measure(out_root, preset, image_id)
            except FileNotFoundError as error:
                print(f"{preset:8s} {image_id:26s} 건너뜀 — {error}")
                skipped[preset].append(image_id)
                continue
            rows[preset] += measured
            for row in measured:
                print(
                    f"{preset:8s} {image_id:26s} {row['tau']:>5s} {row['num_regions']:5d} "
                    f"{row['num_unanchored']:6d} {row['num_layers']:4d} {row['num_pieces']:5d} "
                    f"{row[f'isolated_{JUDGED_FRAME}']:5d} "
                    f"{row[f'support_px_{JUDGED_FRAME}']:8.0f} {row['d_all_px']:7d}"
                )

    summaries = {
        preset: {tau: g3_summary(r for r in rows[preset] if r["tau"] == tau) for tau in G3_TAUS}
        for preset in presets
    }
    print()
    for preset, by_tau in summaries.items():
        for tau, s in by_tau.items():
            if not s["num_images"]:
                print(f"SAM {preset} · τ={tau}: 잰 사진 없음")
                continue
            print(
                f"SAM {preset} · τ={tau} · {s['num_images']}장 — "
                f"고립(F2) {s['mean_isolated']:.2f} · 가시성(D_all) {_format_pct(s['visibility'])}"
                f"   | F0 {s['mean_isolated_F0']:.2f} · F1 {s['mean_isolated_F1']:.2f}"
                f" · 가시성 D_occ {_format_pct(s[f'visibility_occ_{JUDGED_FRAME}'])}"
            )
    print()
    print(NOTE)

    if args.json:
        # 판정 필드는 두지 않는다. 판정은 run_g1_batch.py 의 gate_summary.json 한 곳이다
        for by_tau in summaries.values():
            for s in by_tau.values():
                s.pop("passed", None)
        Path(args.json).write_text(
            json.dumps(
                {
                    "note": NOTE,
                    "sam_presets": presets,
                    "taus": list(G3_TAUS),
                    "num_requested": len(image_ids),
                    "skipped": skipped,
                    "summaries": summaries,
                    "images": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"저장: {args.json}")
    return 1 if not any(rows.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
