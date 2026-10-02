"""``data/raw/SOURCES.csv`` 읽기 (docs/dataset.md).

게이트 참고값을 유형(인물·실내·풍경·사물)별로 나눠 보려고 쓴다. 표본이 한 유형에
쏠리면 전체 비율만으로는 편향을 못 본다.
"""

from __future__ import annotations

import csv
from pathlib import Path

SOURCES_FILE = "SOURCES.csv"


def load_categories(raw_dir: Path) -> dict[str, str]:
    """image_id → 유형 (SOURCES.csv 의 ``type`` 열). 파일이 없으면 빈 dict.

    같은 image_id 가 두 번 있거나 ``image_id`` / ``type`` 열이 없으면 ValueError —
    유형을 잘못 붙인 참고값이 조용히 나가는 것보다 멈추는 편이 낫다.
    """
    path = Path(raw_dir) / SOURCES_FILE
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"image_id", "type"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: 열이 없다 — {', '.join(sorted(missing))}")
        out: dict[str, str] = {}
        for row in reader:
            image_id = row["image_id"]
            if image_id in out:
                raise ValueError(f"{path}: {image_id} 가 두 번 있다")
            out[image_id] = row["type"]
    return out


JUDGED_SAMPLE = (
    "p021_indoor_cc0",
    "p023_indoor_cc0",
    "p025_indoor_cc0",
    "p029_indoor_cc0",
    "p035_object_cc0",
    "p039_object_cc0",
    "p041_object_cc0",
    "p046_object_cc0",
    "p049_object_cc0",
    "p054_portrait_cc0",
)
"""게이트 판정 표본 10장 — 초기 주석 표본 (docs/dataset.md, docs/gates.md).

3주차 G1·G2 판정에 쓴 목록 그대로다 (``data/annot/<id>.yungyo.json`` 이 있는 사진
전부, origin/docs/gates-week3 「재현 방법」). 나머지 수집분은 참고값이다.
"""

TUNING_SAMPLE = ("p041_object_cc0",)
"""파라미터를 고르는 데 쓴 판정 표본 (docs/metrics.md 「방향 정확도」).

p041 은 다음을 정할 때 비교 표본이었다 (``git show 3a8d350:docs/experiments.md``,
노션으로 옮기며 저장소에서 지운 문서).

- SAM 프리셋 — 조합 A/B/C 를 p041 (과 p053) 에서만 견줘 C 를 골랐다.
  그것이 ``sam_preset_week3`` 다
- τ = 0.05 — τ 스윕과 재측정 표에 들어 있다
- G1 면적 필터 — ``scripts/gates/g1_cycles.py`` 의 근거가 p041 영역 5 다
- 분할 절단 (L3-9) — ``pixel/split.py`` 의 동기다

**방향 정확도에서만** 뺀다. G1 · 고립 성분 · 배정 자유도는 ``JUDGED_SAMPLE`` 10장 그대로다.
"""

DIRECTION_EVAL_SAMPLE = tuple(i for i in JUDGED_SAMPLE if i not in TUNING_SAMPLE)
"""방향 정확도 평가 표본 9장 = JUDGED_SAMPLE − TUNING_SAMPLE."""
