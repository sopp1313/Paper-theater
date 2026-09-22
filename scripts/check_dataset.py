#!/usr/bin/env python
"""data/raw 사진이 docs/dataset.md 규칙을 지키는지 검사한다 (L1-13).

    python scripts/check_dataset.py

검사하는 것
  - 파일명 p<3자리>_<유형>_<출처>.<확장자>
  - 단변 1024 px 이상
  - SOURCES.csv 와 파일 목록·크기가 맞는지
  - 유형별 비율 (목표 각 25 %) 과 진행률 (30장 / 80장)

검사 못 하는 것 — 사람이 볼 것
  - 제3자 얼굴이 식별 가능한가
  - 상표·로고가 주요 피사체인가
  - 라이선스가 정말 CC0 / CC BY 인가
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

NAME = re.compile(r"^p(\d{3})_(portrait|indoor|landscape|object)_(own|cc0|ccby)\.(jpg|jpeg|png)$")
TYPES = ("portrait", "indoor", "landscape", "object")
TARGETS = (30, 80)


def main() -> int:
    import argparse

    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    from PIL import Image

    from paper_theater.config import CFG

    raw = CFG.data_raw_dir
    if not raw.is_dir():
        print(f"문제 1건:\n  - 사진 폴더가 없다: {raw}")
        return 1
    files = sorted(p for p in raw.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    errors: list[str] = []
    types: Counter = Counter()
    sizes: dict[str, tuple[int, int]] = {}
    nums: Counter = Counter()

    for p in files:
        m = NAME.match(p.name)
        if not m:
            errors.append(f"{p.name}: 파일명 규칙 위반 (p001_landscape_own.jpg 형식)")
            continue
        nums[m.group(1)] += 1
        types[m.group(2)] += 1
        with Image.open(p) as im:
            w, h = im.size
        sizes[p.stem] = (w, h)
        if min(w, h) < CFG.output.long_side_px:
            errors.append(f"{p.name}: 단변 {min(w, h)}px < {CFG.output.long_side_px}px")
    for n, c in nums.items():
        if c > 1:
            errors.append(f"번호 p{n} 가 {c}번 쓰였다")

    src = raw / "SOURCES.csv"
    if not src.exists():
        errors.append("SOURCES.csv 가 없다")
    else:
        with open(src, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            csv_rows = list(reader)
            header = reader.fieldnames or []
        if "image_id" not in header:
            errors.append(f"SOURCES.csv 에 image_id 열이 없다 (열: {', '.join(header) or '없음'})")
            csv_rows = []
        for iid, count in sorted(Counter(r["image_id"] for r in csv_rows).items()):
            if count != 1:
                errors.append(f"{iid}: SOURCES.csv 에 {count}번 기록됨")
        rows = {r["image_id"]: r for r in csv_rows}
        for iid in sorted(set(sizes) - set(rows)):
            errors.append(f"{iid}: SOURCES.csv 에 기록 없음")
        for iid in sorted(set(rows) - set(sizes)):
            errors.append(f"{iid}: SOURCES.csv 에만 있고 파일이 없다")
        for iid in sorted(set(rows) & set(sizes)):
            r, (w, h) = rows[iid], sizes[iid]
            if (str(w), str(h)) != (r.get("width"), r.get("height")):
                errors.append(
                    f"{iid}: SOURCES.csv 크기 {r.get('width')}x{r.get('height')} ≠ 실제 {w}x{h}"
                )
            if not r.get("license"):
                errors.append(f"{iid}: 라이선스 칸이 비었다")

    total = sum(types.values())
    print(f"사진 {total}장 · 목표 {TARGETS[0]}장(1주차) / {TARGETS[1]}장(3주차)")
    print(f"{'유형':<12}{'장':>4}{'비율':>8}   목표 25 %")
    for t in TYPES:
        k = types[t]
        r = k / total if total else 0
        print(f"{t:<12}{k:>4}{r:>8.0%}   {'#' * k}")
    need = max(0, TARGETS[0] - total)
    if need:
        each = {t: max(0, round(TARGETS[0] / 4) - types[t]) for t in TYPES}
        print(
            f"\n30장까지 {need}장 남음. 비율을 맞추려면: "
            + ", ".join(f"{t} {n}" for t, n in each.items() if n)
        )
    print("\n사람이 확인할 것: 제3자 얼굴 · 상표/로고 · 라이선스 원문 (docs/dataset.md)")

    if errors:
        print(f"\n문제 {len(errors)}건:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\n규칙 위반 없음.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
