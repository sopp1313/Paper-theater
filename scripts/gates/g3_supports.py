#!/usr/bin/env python
"""G3 계측기 — 고립 성분과 직선 지지의 절단 가시성 (docs/gates.md G3).

    python scripts/gates/g3_supports.py --all
    python scripts/gates/g3_supports.py p041_object_cc0 --json g3.json
    python scripts/gates/g3_supports.py --all --tau 0.05        참고값 (τ 하나만)

정의와 계산은 ``src/paper_theater/graph/supports.py`` 에 있고, 정본은 docs/gates.md
G3 「판정 기준 확정」이다. 여기는 산출물을 읽고 판정을 적는 실행기다.

판정값 (docs/gates.md)

- 고립 성분: 프레임 F2 (w_f 띠에 닿으면 고정, J1-12 확정 전 임시)
- 절단 가시성: 분모 D_all (전체 인접 경계)
- τ: **병합 전(raw) 과 τ = 0.05 둘 다** 기준을 넘어야 통과

F0 / F1 과 D_occ 는 참고값으로 같이 낸다. ``--tau`` 로 판정 τ 목록과 다른 것을
주면 값은 내지만 판정은 ``reference`` 로 적는다.

``run_merge.py`` / ``run_depth.py`` 의 산출물을 읽기만 한다.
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
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.supports import (
    G3_TAUS,
    JUDGED_FRAME,
    MAX_VISIBILITY,
    MIN_ISOLATED,
    g3_summary,
    g3_verdict,
    support_stats,
)

JUDGED_TAUS = G3_TAUS
"""docs/gates.md G3 — 두 그래프 모두 기준을 넘어야 통과."""


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------


def _load_outputs(image_id: str, tau: str) -> tuple[np.ndarray, np.ndarray]:
    folder = CFG.data_out_dir / image_id
    if tau == "raw":
        labels_path = folder / "labels.npy"
    else:
        labels_path = folder / f"tau_{tau}" / "labels.npy"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"{labels_path} 가 없다. run_segment.py / run_merge.py 를 먼저 돌릴 것"
        )
    depth_path = next(
        (
            candidate / "depth.npz"
            for candidate in (labels_path.parent, folder)
            if (candidate / "depth.npz").exists()
        ),
        None,
    )
    if depth_path is None:
        raise FileNotFoundError(f"{image_id}: depth.npz 가 없다. run_depth.py 를 먼저 돌릴 것")
    return np.load(labels_path), np.load(depth_path)["depth"]


def measure(image_id: str, tau: str) -> dict:
    """한 장 · 한 τ 의 G3 값 (supports.support_stats)."""
    labels, depth = _load_outputs(image_id, tau)
    graph = graph_from_labels(labels, depth, image_id=image_id, nonadjacent=False)
    return support_stats(labels, graph)


def _format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:6.2f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _save_json(path, record) -> None:
    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {path}  (verdict: {record['verdict']})")


def _find_image_ids(args) -> list[str]:
    """``--all`` 은 **사진 폴더만** 고른다.

    ``run_segment.py --tag`` 와 sweep 은 ``<image_id>__<tag>`` 로 따로 저장한다.
    같은 사진의 다른 설정이라 표본에 섞이면 한 사진을 여러 번 세게 된다.
    """
    if args.all:
        return sorted(
            folder.name
            for folder in CFG.data_out_dir.iterdir()
            if folder.is_dir() and "__" not in folder.name
        )
    return args.images


def _print_summary(tau: str, summary: dict) -> None:
    print(f"τ={tau} · 표본 {summary['num_images']}장")
    iso, vis = summary["mean_isolated"], summary["visibility"]
    print(
        f"  고립 성분 평균 ({JUDGED_FRAME})    {iso:6.2f}   기준 {MIN_ISOLATED:.0f} 이상 → "
        + ("충족" if iso >= MIN_ISOLATED else "미달")
    )
    vis_ok = vis is not None and vis > MAX_VISIBILITY
    print(
        f"  절단 가시성 ({JUDGED_FRAME} · D_all) {_format_pct(vis)}  "
        f"기준 {MAX_VISIBILITY * 100:.0f}% 초과 → "
        + ("충족" if vis_ok else "미달" if vis is not None else "판정 불가 (D_all = 0, 미달로 센다)")
    )
    print(
        "  (참고) 고립 F0 {:.2f} · F1 {:.2f}   가시성 D_occ {}".format(
            summary["mean_isolated_F0"],
            summary["mean_isolated_F1"],
            _format_pct(summary[f"visibility_occ_{JUDGED_FRAME}"]),
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="G3 계측기 — 고립 성분과 직선 지지 가시성")
    parser.add_argument("images", nargs="*", help="image_id. --all 이면 비워둔다")
    parser.add_argument("--all", action="store_true", help="data/out 아래 전부")
    parser.add_argument(
        "--tau",
        nargs="+",
        default=list(JUDGED_TAUS),
        help="병합 τ 목록. 'raw' 는 병합 전. 기본은 판정 목록 raw 0.05",
    )
    parser.add_argument("--json", default=None, help="판정 기록에 붙일 형태로 저장")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="산출물이 없는 사진을 건너뛰고도 판정을 낸다. 표본이 달라진다",
    )
    args = parser.parse_args()

    image_ids = _find_image_ids(args)
    if not image_ids:
        parser.error("사진을 지정하거나 --all 을 줄 것")
    taus = list(dict.fromkeys(args.tau))
    is_judged_taus = sorted(taus) == sorted(JUDGED_TAUS)

    # 한 사진은 모든 τ 가 있어야 표본에 든다. τ 마다 표본이 다르면 비교가 안 된다
    rows: dict[str, list[dict]] = {tau: [] for tau in taus}
    skipped = []
    print(
        f"{'사진':26s} {'τ':>5s} {'영역':>5s} {'무관계':>6s} {'층':>4s} "
        f"{'조각':>5s} {'고립':>5s} {'지지px':>8s} {'D_all':>7s}"
    )
    print("-" * 82)
    for image_id in image_ids:
        try:
            measured = {tau: measure(image_id, tau) for tau in taus}
        except FileNotFoundError as error:
            print(f"{image_id:26s} 건너뜀 — {error}")
            skipped.append(image_id)
            continue
        for tau, row in measured.items():
            rows[tau].append(row)
            print(
                f"{image_id:26s} {tau:>5s} {row['num_regions']:5d} {row['num_unanchored']:6d} "
                f"{row['num_layers']:4d} {row['num_pieces']:5d} "
                f"{row[f'isolated_{JUDGED_FRAME}']:5d} "
                f"{row[f'support_px_{JUDGED_FRAME}']:8.0f} {row['d_all_px']:7d}"
            )

    criteria = {
        "min_isolated": MIN_ISOLATED,
        "max_visibility": MAX_VISIBILITY,
        "frame": JUDGED_FRAME,
        "denominator": "D_all",
        "taus": list(JUDGED_TAUS),
    }
    num_images = len(image_ids) - len(skipped)
    if not num_images:
        print("잰 것이 없다.")
        # **한 장도 못 쟀을 때도 쓴다.** 안 쓰고 나가면 같은 경로에 있던 앞선
        # 실행의 "통과" 가 그대로 남아 게이트 근거로 읽힌다.
        if args.json:
            _save_json(
                args.json,
                {
                    "taus": taus,
                    "num_requested": len(image_ids),
                    "num_images": 0,
                    "skipped": skipped,
                    "is_partial": True,
                    "summaries": {},
                    "criteria": criteria,
                    "verdict": "no_data",
                    "images": {},
                },
            )
        return 1

    summaries = {tau: g3_summary(rows[tau]) for tau in taus}
    print()
    for tau in taus:
        _print_summary(tau, summaries[tau])
    mean_unanchored = sum(r["num_unanchored"] for r in rows[taus[0]]) / num_images
    print(f"  (참고) 이미지당 무관계 영역 {mean_unanchored:6.2f} (τ={taus[0]})  ← 전부 0 층에 몰린다")
    print()
    is_pass = bool(g3_verdict(summaries))

    # 요청한 사진 중 일부가 빠졌는데 판정을 내면 기록된 표본과 잰 표본이 어긋난다
    is_withheld = bool(skipped) and not args.allow_partial
    if is_withheld:
        verdict = "withheld"
    elif not is_judged_taus:
        verdict = "reference"
    elif skipped:
        verdict = "pass_partial" if is_pass else "fail_partial"
    else:
        verdict = "pass" if is_pass else "fail"

    if is_withheld:
        more = " …" if len(skipped) > 5 else ""
        print(f"요청 {len(image_ids)}장 중 {len(skipped)}장이 빠졌다: {skipped[:5]}{more}")
        print("**판정을 내지 않는다.** 빠진 사진을 채우거나, 표본이 줄어도 된다면 --allow-partial.")
    elif not is_judged_taus:
        print(f"τ {taus} 는 판정 목록 {list(JUDGED_TAUS)} 과 다르다 — 참고값이다.")
    else:
        result_text = "통과" if is_pass else "미달"
        if skipped:
            result_text += f" (부분 표본 — 요청 {len(image_ids)}장 중 {num_images}장만 쟀다)"
        print(f"G3 → {result_text} (raw 와 τ=0.05 모두, 두 기준 다 충족해야 한다)")

    # 판정을 안 내는 경우에도 **반드시 쓴다.** verdict 는
    # pass / fail / pass_partial / fail_partial / withheld / reference / no_data 다.
    if args.json:
        _save_json(
            args.json,
            {
                "taus": taus,
                "num_requested": len(image_ids),
                "num_images": num_images,
                "skipped": skipped,
                "is_partial": bool(skipped),
                "summaries": summaries,
                "criteria": criteria,
                "verdict": verdict,
                "images": rows,
            },
        )
    return 2 if is_withheld else 0


if __name__ == "__main__":
    raise SystemExit(main())
