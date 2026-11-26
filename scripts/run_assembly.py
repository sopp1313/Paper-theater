#!/usr/bin/env python
"""시트 SVG 에 탭을 달고, 깊이 배치 z 에 맞춰 바닥판 슬롯을 뚫는다 (J5-2).

    python scripts/run_assembly.py                        # data/out/assign 에 있는 장 전부
    python scripts/run_assembly.py p054_portrait_cc0      # 그 장만
    python scripts/run_assembly.py p054_portrait_cc0 --exact --no-matte
    python scripts/run_assembly.py p054_portrait_cc0 --side-tab-ratio 3

입력
    배정 · 라벨맵 · 사진은 ``run_vectorize.py`` 와 같다 (J5-1 을 이 안에서 다시 돌린다).
    z 는 ``geometry.place.place`` 로 그 자리에서 구한다 (순환을 푼 그래프, 배정의 scope).

산출: ``data/out/assembly/<id>/`` (커밋하지 않는다)

    sheet_00.svg …    탭을 단 시트 절단 SVG (0 이 맨 앞)
    base.svg          바닥판 (x-z 평면도, 슬롯 · 시트 번호 표식. 옆벽이 있으면 옆벽 슬롯도)
    top.svg           위판 — 시트 상단 탭을 끼운다 (assembly.top_tabs). 바닥판과 같은 도형
    side_wall.svg     옆벽 — 측면 지지 탭을 달 때만. 하단 탭으로 바닥판에 끼운다.
                      왼쪽 · 오른쪽에 한 장씩 쓴다 (한 장은 뒤집는다)
    assembly.json     쓴 치수, 시트별 z, 정합 검사 결과
    labels.npy        SVG 를 그린 라벨맵 (매팅 후, int32). J5-3 (run_validity.py) 의 입력

정합 검사 (``geometry.assembly.check_assembly``) 를 하나라도 못 넘으면 종료 코드 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from run_vectorize import load_photo

from paper_theater.config import CFG
from paper_theater.geometry.assembly import build_assembly
from paper_theater.geometry.drawing import build_sheet_drawings
from paper_theater.geometry.place import place
from paper_theater.graph.acyclic import resolve_cycles
from paper_theater.io.assign_out import ASSIGN_OUT_DIR, load_assign
from paper_theater.io.photo import load_photo

OUT_DIR = CFG.data_out_dir / "assembly"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def run_image(image_id: str, args) -> dict:
    fx = load_assign(image_id, exact=args.exact)
    z = place(fx.sheet, resolve_cycles(fx.graph, fx.scope)[0], scope=fx.scope)
    image = None if args.no_matte else load_photo(image_id, fx.labels.shape)
    drawings = build_sheet_drawings(
        image, fx.labels, fx.sheet, matte=not args.no_matte, title=image_id
    )
    a = build_assembly(
        drawings,
        z,
        title=image_id,
        thickness_mm=args.thickness,
        tab_width_mm=args.tab_width,
        tab_height_mm=args.tab_height,
        tab_count=args.tab_count,
        side_tab_ratio=args.side_tab_ratio,
    )

    d = OUT_DIR / image_id
    d.mkdir(parents=True, exist_ok=True)
    for old in (
        *d.glob("sheet_*.svg"),
        d / "base.svg",
        d / "top.svg",
        d / "side_wall.svg",
    ):
        old.unlink(missing_ok=True)
    for s in a.sheets:
        _write(d / f"sheet_{s.sheet:02d}.svg", s.svg)
    _write(d / "base.svg", a.base_svg)
    if a.top_svg is not None:
        _write(d / "top.svg", a.top_svg)
    if a.side_wall_svg is not None:
        _write(d / "side_wall.svg", a.side_wall_svg)
    # SVG 를 그린 라벨맵 (매팅 후). J5-3 이 영역 귀속 · 마스크 단계 검사에 쓴다
    np.save(d / "labels.npy", drawings.labels.astype(np.int32))

    p, c = a.params, a.check
    doc = {
        "work_item": "J5-2",
        "imageId": image_id,
        "assignment": {"method": fx.method, "scope": fx.scope, "exact": args.exact},
        "matte": not args.no_matte,
        "params": {
            "sheet_thickness_mm": p.thickness_mm,
            "slot_clearance_mm": p.clearance_mm,
            "slot_width_mm": round(p.slot_width_mm, 6),
            "slot_length_mm": round(p.slot_length_mm, 6),
            "tab_width_mm": p.tab_width_mm,
            "tab_height_mm": p.tab_height_mm,
            "tab_count": p.tab_count,
            "base_margin_mm": p.margin_mm,
            "side_tab_ratio": p.side_tab_ratio,
            "top_tabs": p.top_tabs,
            "kerf_offset_mm": p.kerf_mm,
            "z_tol_mm": p.z_tol_mm,
        },
        "sheet_mm": [round(drawings.width_mm, 3), round(drawings.height_mm, 3)],
        "base_mm": [round(a.base.width_mm, 3), round(a.base.height_mm, 3)],
        "side_wall": a.side_wall is not None,
        "top": a.top is not None,
        "z_mm": {str(k): round(v, 6) for k, v in a.z_mm.items()},
        "check": {
            "ok": c.ok,
            "problems": list(c.problems),
            "n_slots": c.n_slots,
            "expected_slots": c.expected_slots,
            "slot_width_err_mm": c.slot_width_err_mm,
            "slot_length_err_mm": c.slot_length_err_mm,
            "slot_x_err_mm": c.slot_x_err_mm,
            "z_err_mm": c.z_err_mm,
            "min_web_mm": round(c.min_web_mm, 6),
            "parts_before": {str(k): v for k, v in c.parts_before.items()},
            "parts_after": {str(k): v for k, v in c.parts_after.items()},
            "tabs_attached": c.tabs_attached,
        },
        "floating": {
            str(s.sheet): [list(f) for f in s.floating] for s in drawings.sheets
        },
    }
    _write(d / "assembly.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    return doc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "ids", nargs="*", help="사진 id. 비우면 data/out/assign 에 있는 장 전부"
    )
    p.add_argument(
        "--exact", action="store_true", help="정수계획 배정 (assignment_exact.json)"
    )
    p.add_argument(
        "--no-matte", action="store_true", help="매팅하지 않고 라벨맵 그대로"
    )
    p.add_argument("--thickness", type=float, default=None, help="종이 두께 [mm]")
    p.add_argument("--tab-width", type=float, default=None, help="하단 탭 폭 [mm]")
    p.add_argument("--tab-height", type=float, default=None, help="하단 탭 높이 [mm]")
    p.add_argument("--tab-count", type=int, default=None, help="시트당 하단 탭 수")
    p.add_argument(
        "--side-tab-ratio",
        type=float,
        default=None,
        help="시트 높이 / 하단 탭 폭 합 이 이 값을 넘으면 측면 지지 탭 (기본: 달지 않음)",
    )
    args = p.parse_args()

    ids = args.ids or sorted(x.name for x in ASSIGN_OUT_DIR.iterdir() if x.is_dir())
    if not ids:
        raise SystemExit(
            f"{ASSIGN_OUT_DIR} 에 배정이 없다. 먼저 scripts/run_assign.py 를 돌린다"
        )
    ok = True
    for image_id in ids:
        doc = run_image(image_id, args)
        c = doc["check"]
        ok &= c["ok"]
        z = ", ".join(f"{v:.2f}" for v in doc["z_mm"].values())
        print(
            f"{image_id}: 시트 {len(doc['z_mm'])} · z [{z}] mm · 슬롯 {c['n_slots']} · "
            f"z 오차 {c['z_err_mm']:.1e} · 최소 재료 {c['min_web_mm']:.2f} mm · "
            f"{'통과' if c['ok'] else '실패: ' + '; '.join(c['problems'])}",
            flush=True,
        )
    print(f"→ {OUT_DIR.relative_to(ROOT).as_posix()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
