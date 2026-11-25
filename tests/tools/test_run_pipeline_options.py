"""관통 (scripts/run_pipeline.py) 의 옵션 기본값.

빠진 영역 채우기 (``--fill-missed``) 와 병합 경계 조건 (``--merge-edge``) 은 기본으로 켜고,
``--no-…`` 로 끈다. 웹 서버 (serve.py) 는 이 두 옵션을 넘기지 않으므로 기본값이 곧 웹 결과다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "run_pipeline", ROOT / "scripts" / "run_pipeline.py"
)
run_pipeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_pipeline)


def parse(*argv: str):
    return run_pipeline.build_parser().parse_args(["p054_portrait_cc0", *argv])


def test_fill_and_edge_are_on_by_default():
    args = parse()
    assert args.fill_missed is True
    assert args.merge_edge is True


@pytest.mark.parametrize(
    ("argv", "fill", "edge"),
    [
        (("--no-fill-missed",), False, True),
        (("--no-merge-edge",), True, False),
        (("--no-fill-missed", "--no-merge-edge"), False, False),
        # 예전처럼 켜는 옵션을 줘도 그대로 돈다
        (("--fill-missed", "--merge-edge"), True, True),
    ],
)
def test_no_flags_turn_them_off(argv, fill, edge):
    args = parse(*argv)
    assert (args.fill_missed, args.merge_edge) == (fill, edge)


def test_other_defaults_unchanged():
    args = parse()
    assert args.split is False
    assert args.cycles == "greedy"
    assert args.reuse is False
