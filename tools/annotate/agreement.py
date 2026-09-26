#!/usr/bin/env python
"""3인 주석의 일치도와 G2 표 숫자 (L2-17, docs/gates.md).

    python tools/annotate/agreement.py                 data/annot 의 모든 사진
    python tools/annotate/agreement.py p003_indoor_cc0 --relation data/out/.../relation.json

계산하는 것
  - Fleiss' κ (평가자 3인). 쌍별 Cohen's κ 3개와 평균도 같이 본다
  - 「모름」 비율 — 한 명이라도 null 이면 그 쌍 전체를 제외하고, 제외 비율을 보고한다
  - 방향 정확도 — relation.json 의 direction 과 사람 정답을 비교한다

「3인 불일치」를 어떻게 셀지는 아직 팀에서 정하지 않았다 (docs/gates.md 는
"정답을 정할 수 없어 정확도에서만 제외" 라고만 적혀 있다). 그래서 두 가지를
모두 출력한다.

  majority   2:1 이면 다수를 정답으로 본다. 셋이 모두 다른 쌍만 제외
  unanimous  만장일치가 아닌 쌍은 모두 제외
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    ANNOTATORS,
    KAPPA_OK,
    KAPPA_REVISE,
    UNKNOWN_RATIO_HIGH,
    UNKNOWN_RATIO_LOW,
    annotation_path,
    load_label_set,
    prepared_ids,
    records_by_pair,
)

CATEGORIES = (1, -1, 0)
LABEL = {1: "a 가 앞", -1: "b 가 앞", 0: "가림 없음"}


# ---------------------------------------------------------------------------
# 일치도
# ---------------------------------------------------------------------------


def fleiss_kappa(rows: list[list[int]]) -> float | None:
    """rows[i] = 그 쌍에 대한 평가자들의 응답. 모두 같은 수의 평가자여야 한다."""
    if not rows:
        return None
    n = len(rows[0])
    if n < 2 or any(len(r) != n for r in rows):
        raise ValueError("평가자 수가 쌍마다 같아야 한다")
    counts = [Counter(r) for r in rows]
    p_i = [(sum(c[k] ** 2 for k in CATEGORIES) - n) / (n * (n - 1)) for c in counts]
    p_bar = sum(p_i) / len(rows)
    p_j = [sum(c[k] for c in counts) / (len(rows) * n) for k in CATEGORIES]
    pe = sum(p * p for p in p_j)
    if pe == 1.0:  # 모두 한 범주 — κ 가 정의되지 않는다
        return None
    return (p_bar - pe) / (1 - pe)


def cohen_kappa(x: list[int], y: list[int]) -> float | None:
    """두 사람 사이의 κ."""
    if not x:
        return None
    n = len(x)
    po = sum(1 for a, b in zip(x, y, strict=True) if a == b) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum((cx[k] / n) * (cy[k] / n) for k in CATEGORIES)
    if pe == 1.0:
        return None
    return (po - pe) / (1 - pe)


def consensus(responses: list[int], mode: str) -> int | None:
    """사람 정답. 정할 수 없으면 None."""
    c = Counter(responses)
    top, n = c.most_common(1)[0]
    if mode == "unanimous":
        return top if n == len(responses) else None
    if mode == "majority":
        return top if n > len(responses) / 2 else None
    raise ValueError(f"mode 는 majority · unanimous: {mode!r}")


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------


def collect(image_id: str, who_list, directory=None) -> dict:
    """사진 한 장의 응답을 모은다. 세 사람이 같은 라벨맵을 봤는지도 검사한다."""
    _, pairs_doc = load_label_set(image_id, directory)
    docs = {}
    for who in who_list:
        p = annotation_path(image_id, who, directory)
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("label_map_sha256") != pairs_doc["label_map_sha256"]:
            raise SystemExit(
                f"{p.name}: 다른 라벨맵으로 만든 주석이다. 섞어 쓰면 지표가 거짓이 된다."
            )
        docs[who] = records_by_pair(doc)

    rows = []
    for pair in pairs_doc["pairs"]:
        key = (pair["a"], pair["b"])
        got = {w: d[key] for w, d in docs.items() if key in d}
        rows.append({"pair": pair, "by": got})
    return {"pairs_doc": pairs_doc, "annotators": list(docs), "rows": rows}


def summarize(data: dict) -> dict:
    """G2 표에 필요한 숫자 + κ."""
    who_list = data["annotators"]
    rows = data["rows"]
    complete = [r for r in rows if len(r["by"]) == len(who_list)]
    unknown_excluded = [
        r for r in complete if any(v["direction"] is None for v in r["by"].values())
    ]
    usable = [r for r in complete if r not in unknown_excluded]

    responses = {w: [r["by"][w]["direction"] for r in usable] for w in who_list}
    # 평가자가 한 명이면 일치도라는 것이 없고, 그 한 명의 답을 정답이라 할 수도 없다.
    solo = len(who_list) < 2
    kappa = (
        None
        if solo
        else fleiss_kappa([[r["by"][w]["direction"] for w in who_list] for r in usable])
    )
    pairwise = {
        f"{x}-{y}": cohen_kappa(responses[x], responses[y])
        for x, y in combinations(who_list, 2)
    }
    vals = [v for v in pairwise.values() if v is not None]

    per_person_unknown = {}
    for w in who_list:
        answered = [r["by"][w] for r in rows if w in r["by"]]
        n_null = sum(1 for v in answered if v["direction"] is None)
        per_person_unknown[w] = (
            n_null,
            len(answered),
            n_null / len(answered) if answered else 0.0,
        )

    truth = {}
    for mode in ("majority", "unanimous"):
        t = {}
        if not solo:
            for r in usable:
                v = consensus([r["by"][w]["direction"] for w in who_list], mode)
                if v is not None:
                    t[(r["pair"]["a"], r["pair"]["b"])] = v
        truth[mode] = t

    return {
        "solo": solo,
        "n_pairs": data["pairs_doc"]["n_pairs"],
        "n_complete": len(complete),
        "n_unknown_excluded": len(unknown_excluded),
        "n_usable": len(usable),
        "fleiss": kappa,
        "cohen": pairwise,
        "cohen_mean": sum(vals) / len(vals) if vals else None,
        "unknown_per_person": per_person_unknown,
        "truth": truth,
    }


def accuracy(truth: dict, relation_path: Path) -> dict:
    """relation.json 의 인접 간선과 사람 정답을 비교한다.

    **두 `0` 은 뜻이 다르다.** 주석의 `0` 은 "가림 없음"(docs/annotation-guide.md),
    relation.json 의 `0` 은 "방향 미정"(run_relation.py 의 direction_convention)
    이다. 둘을 같다고 세면 알고리즘이 판정하지 못한 쌍이 정답으로 잡혀 G2 가
    실제보다 높게 나온다. 그래서 나눠서 센다.

    - **사람이 `0`** (가림 없음): relation.json 에는 이 관계를 표현할 값이 없다.
      비교할 대상이 없으므로 분모에서 빼고 ``no_occlusion`` 으로 수만 센다.
      이 수가 크면 알고리즘이 표현하지 못하는 관계가 많다는 뜻이다.
    - **알고리즘이 `0`** (방향 미정): docs/gates.md 의 유효 분모는 "주석 쌍 −
      모름 제외 − 3인 불일치 제외" 라 알고리즘 사정으로 빼지 않는다. 분모에
      남기고 맞히지 못했으므로 miss 로 세되, ``undecided`` 로 따로 센다.
    """
    doc = json.loads(Path(relation_path).read_text(encoding="utf-8"))
    pred = {
        (int(e["a"]), int(e["b"])): e["direction"]
        for e in doc["edges"]
        if e.get("kind", "adjacent") == "adjacent"
    }
    hit = miss = undecided = missing = no_occlusion = 0
    for key, want in truth.items():
        if key not in pred:
            missing += 1
        elif want == 0:
            no_occlusion += 1
        elif pred[key] == 0:
            undecided += 1
            miss += 1
        elif pred[key] == want:
            hit += 1
        else:
            miss += 1
    total = hit + miss
    return {
        "hit": hit,
        "miss": miss,
        "undecided": undecided,
        "total": total,
        "acc": hit / total if total else None,
        "not_in_relation": missing,
        "no_occlusion": no_occlusion,
    }


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def report(image_id: str, data: dict, s: dict, relation_path: Path | None) -> None:
    print(f"\n[{image_id}] 주석자 {', '.join(data['annotators'])}")
    print(f"  전체 인접 쌍            {s['n_pairs']}")
    print(f"  3인 모두 응답           {s['n_complete']}")
    print(f"  「모름」 제외            {s['n_unknown_excluded']}")
    print(f"  κ 계산 대상             {s['n_usable']}")
    print(f"  Fleiss' κ               {fmt(s['fleiss'])}", end="")
    if s["fleiss"] is not None:
        if s["fleiss"] < KAPPA_REVISE:
            print("   ← 0.40 미만. 가이드 개정 없이 진행하지 않는다")
        elif s["fleiss"] <= KAPPA_OK:
            print("   ← 0.40~0.60. 불일치 케이스를 분류해 규칙을 보강한다")
        else:
            print("   ← 0.60 초과. 진행 가능")
    else:
        print()
    print(f"  Cohen's κ 평균          {fmt(s['cohen_mean'])}")
    for k, v in s["cohen"].items():
        print(f"    {k:<22}{fmt(v)}")

    print("  「모름」 비율 (사람별)")
    for w, (n_null, n_all, ratio) in s["unknown_per_person"].items():
        note = ""
        if ratio > UNKNOWN_RATIO_HIGH:
            note = "   ← 15% 초과. 분할 입도(L2-3)를 다시 볼 것"
        elif n_all and ratio < UNKNOWN_RATIO_LOW:
            note = "   ← 2% 미만. 확신 없이 찍고 있는지 confident 비율을 볼 것"
        print(f"    {w:<22}{n_null}/{n_all} ({ratio:.1%}){note}")

    if s["solo"]:
        print("  주석자가 한 명이라 일치도와 정답을 내지 않았다 (응답 수만 본다)")
        return
    for mode in ("majority", "unanimous"):
        t = s["truth"][mode]
        line = f"  정답 확정 ({mode:<9}) {len(t)}"
        if relation_path is not None:
            a = accuracy(t, relation_path)
            line += f" · 맞힌 수 {a['hit']}/{a['total']} · 정확도 {fmt(a['acc'], 4)}"
            if a["undecided"]:
                line += f" · 알고리즘 방향 미정 {a['undecided']} (분모에 포함, miss)"
            if a["no_occlusion"]:
                line += f" · 사람이 「가림 없음」 {a['no_occlusion']} (분모에서 제외)"
            if a["not_in_relation"]:
                line += f" · relation 에 없는 쌍 {a['not_in_relation']}"
        print(line)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="image_id. 없으면 data/annot 전체")
    ap.add_argument("--who", nargs="*", default=list(ANNOTATORS))
    ap.add_argument("--relation", default=None, help="relation.json (정확도 계산용)")
    ap.add_argument("--annot-dir", default=None)
    args = ap.parse_args()

    ids = args.images or prepared_ids(args.annot_dir)
    if not ids:
        raise SystemExit("data/annot 에 pairs.json 이 없다")
    rel = Path(args.relation) if args.relation else None
    if rel is not None and len(ids) > 1:
        raise SystemExit("--relation 은 사진 한 장에만 쓴다")

    for iid in ids:
        data = collect(iid, args.who, args.annot_dir)
        if not data["annotators"]:
            print(f"\n[{iid}] 주석 파일이 없다")
            continue
        if len(data["annotators"]) < 3:
            print(
                f"\n[{iid}] 주의: {len(data['annotators'])}명 분만 있다. κ 는 그 사람들 기준이다"
            )
        report(iid, data, summarize(data), rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
