#!/usr/bin/env python
"""E4 기하 검증 시험편 인쇄 파일 — 앞 시트 (창) 와 뒤 시트 (체커 + 빗금 + 마커).

    python scripts/r4/make_geom_specimen.py
    python scripts/r4/make_geom_specimen.py --dpi 600 --out data/out/r4/specimen

산출: ``geom_front.{png,pdf}``, ``geom_back.{png,pdf}``, ``layout.json`` (측정 스크립트가 같은 치수를 읽는다).
PDF 는 쪽 크기가 실제 크기다. 인쇄할 때 「실제 크기 (100 %)」 로 찍고, 막대가 100 mm 인지 자로 확인한다.
장치 · 촬영 절차는 ``docs/r4-rig.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.measure.geom_specimen import (
    GeomLayout,
    render_back,
    render_front,
    save_print,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=CFG.data_out_dir / "r4" / "specimen")
    ap.add_argument("--dpi", type=float, default=300.0)
    args = ap.parse_args()

    layout = GeomLayout()
    ppm = args.dpi / 25.4
    files = save_print(render_front(layout, ppm), args.out / "geom_front", ppm)
    files += save_print(render_back(layout, ppm), args.out / "geom_back", ppm)
    (args.out / "layout.json").write_text(
        json.dumps(layout.to_doc(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for f in files:
        print(f)
    print(args.out / "layout.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
