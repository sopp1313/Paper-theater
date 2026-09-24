"""run_merge.py 가 τ 폴더에 쓰는 문서 검사 (L2-4).

τ 폴더의 regions.json 은 그 폴더의 labels.npy 와 같은 것을 말해야 한다. 병합 전
stats 를 그대로 복사하면 읽는 쪽이 병합 전 영역 수를 보고 "병합이 안 됐다" 고
잘못 읽는다. 실제로 p021 에서 그렇게 읽혔다.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_merge():
    spec = importlib.util.spec_from_file_location(
        "run_merge", ROOT / "scripts" / "run_merge.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class FakeResult:
    tau: float = 0.1
    n_before: int = 44
    n_after: int = 19
    n_merges: int = 25


def _base() -> dict:
    return {
        "image_id": "p021_indoor_cc0",
        "stats": {"n_regions": 44, "n_sam_masks": 44, "unassigned_ratio": 0.142},
        "regions": [{"id": i} for i in range(44)],
    }


def test_region_count_is_after_merge(run_merge):
    regs = [{"id": i} for i in range(19)]
    doc = run_merge.merge_doc(_base(), FakeResult(), regs)
    assert doc["stats"]["n_regions"] == 19 == len(doc["regions"])
    assert doc["stats"]["n_regions_before_merge"] == 44


def test_other_stats_are_kept(run_merge):
    doc = run_merge.merge_doc(_base(), FakeResult(), [{"id": 0}])
    # 분할 단계의 값은 출처로서 남긴다
    assert doc["stats"]["n_sam_masks"] == 44
    assert doc["stats"]["unassigned_ratio"] == 0.142


def test_merge_block_and_regions_replaced(run_merge):
    doc = run_merge.merge_doc(
        _base(), FakeResult(tau=0.05, n_after=27, n_merges=17), [{"id": 0}]
    )
    assert doc["merge"] == {"tau": 0.05, "n_before": 44, "n_after": 27, "n_merges": 17}
    assert doc["regions"] == [{"id": 0}]
    assert doc["image_id"] == "p021_indoor_cc0"
