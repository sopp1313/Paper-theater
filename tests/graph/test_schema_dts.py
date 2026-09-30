"""web/src/types/schema.d.ts 의 그래프 타입 필드가 Python GRAPH_SCHEMA 와 같은지.

gen_schema.py 가 생기기 전까지 두 쪽을 손으로 맞추므로, 필드 이름 집합만
텍스트로 대조한다. 타입까지는 보지 않는다.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from paper_theater.io.schema import GRAPH_SCHEMA

DTS = Path(__file__).resolve().parents[2] / "web" / "src" / "types" / "schema.d.ts"


def dts_fields(name: str) -> set[str]:
    text = DTS.read_text(encoding="utf-8")
    m = re.search(rf"export interface {name} \{{(.*?)^\}}", text, re.S | re.M)
    assert m, f"interface {name} not found in {DTS}"
    return set(re.findall(r"^\s*(\w+)\??:", m.group(1), re.M))


def props(schema: dict) -> set[str]:
    return set(schema["properties"])


_P = GRAPH_SCHEMA["properties"]


@pytest.mark.parametrize(
    "interface, schema",
    [
        ("GraphFile", GRAPH_SCHEMA),
        ("GraphImage", _P["image"]),
        ("GraphVertex", _P["vertices"]["items"]),
        ("GraphEdge", _P["edges"]["items"]),
        ("GraphUndecided", _P["undecided"]["items"]),
    ],
)
def test_dts_fields_match_python_schema(interface, schema):
    assert dts_fields(interface) == props(schema)


def test_parser_sees_comment_lines_as_non_fields():
    # 주석 줄 "// ---- 1.1 에서 추가 ----" 가 필드로 잡히면 위 비교가 무의미하다
    assert "1" not in dts_fields("GraphVertex")
    assert "split_from" in dts_fields("GraphVertex")
