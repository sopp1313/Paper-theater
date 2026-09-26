#!/usr/bin/env python
"""주석 진행률 — 사람별·사진별 완료 쌍 수 (L2-14).

python tools/annotate/progress.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ANNOTATORS, annotation_path, prepared_ids, set_paths


def counts(image_id: str, who: str, directory=None, expected_sha: str | None = None):
    """(응답 수, 「모름」 수, 라벨맵이 어긋났는지).

    Drive 로 파일을 주고받으므로, 라벨맵을 다시 만든 뒤에 옛 주석 파일이 들어올 수
    있다. 그 응답을 진행률에 세면 다 한 것처럼 보이지만 실제로는 무효다.
    """
    p = annotation_path(image_id, who, directory)
    if not p.exists():
        return 0, 0, False
    doc = json.loads(p.read_text(encoding="utf-8"))
    if expected_sha is not None and doc.get("label_map_sha256") != expected_sha:
        return 0, 0, True
    dirs = doc.get("directions", [])
    return len(dirs), sum(1 for r in dirs if r["direction"] is None), False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--who", nargs="*", default=list(ANNOTATORS))
    ap.add_argument("--annot-dir", default=None)
    args = ap.parse_args()

    ids = prepared_ids(args.annot_dir)
    if not ids:
        raise SystemExit("data/annot 에 pairs.json 이 없다")

    head = f"{'사진':<24}{'쌍':>6}" + "".join(f"{w:>16}" for w in args.who)
    print(head)
    print("-" * len(head))
    total = dict.fromkeys(args.who, 0)
    total_pairs = 0
    for iid in ids:
        doc = json.loads(
            set_paths(iid, args.annot_dir)["pairs"].read_text(encoding="utf-8")
        )
        n = doc["n_pairs"]
        total_pairs += n
        cells = []
        for w in args.who:
            done, unknown, stale = counts(
                iid, w, args.annot_dir, doc["label_map_sha256"]
            )
            total[w] += done
            cells.append("라벨맵 다름" if stale else f"{done}/{n} (모름 {unknown})")
        print(f"{iid:<24}{n:>6}" + "".join(f"{c:>16}" for c in cells))
    print("-" * len(head))
    print(
        f"{'합계':<24}{total_pairs:>6}" + "".join(f"{total[w]:>16}" for w in args.who)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
