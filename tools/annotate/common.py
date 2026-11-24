"""주석 도구 공용 — 경로, 라벨맵 해시, 쌍 순서, 주석 파일 읽기·쓰기 (L2-14).

규칙의 정본은 ``docs/annotation-guide.md`` 다. 아래 숫자는 가이드 문구를 그대로
옮긴 것이고, 가이드를 고치면 여기도 같이 고친다. 실험 상수가 아니라서
``config.py`` 에 두지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TOOL_VERSION = "0.1"
GUIDE_VERSION = "0.2"  # docs/annotation-guide.md 머리의 버전과 같아야 한다
# 0.2 는 「의견이 갈린 쌍의 정답」 절만 더했다. 주석 범주 · 주석 방법은 0.1 과 같아 0.1 주석 파일을 그대로 쓴다
GUIDE_COMPATIBLE = ("0.1", "0.2")

ANNOTATORS = ("yungyo", "yeeun", "aram")
DIRECTIONS = (1, -1, 0, None)  # +1 a 가 앞 · -1 b 가 앞 · 0 가림 없음 · None 모름

SHORT_BOUNDARY_PX = 10  # 「모름」 표: 경계 공유 길이 10 px 미만
UNKNOWN_RATIO_HIGH = 0.15  # 넘으면 분할 입도 문제일 수 있다
UNKNOWN_RATIO_LOW = 0.02  # 밑이면 확신 없이 찍고 있을 수 있다
KAPPA_REVISE = 0.40  # 미만이면 가이드 개정 없이 진행하지 않는다
KAPPA_OK = 0.60  # 초과면 진행 가능


class LabelMapMismatch(RuntimeError):
    """주석 파일과 라벨맵이 어긋났다. 조용히 넘어가면 지표가 전부 거짓이 된다."""


# ---------------------------------------------------------------------------
# 경로
# ---------------------------------------------------------------------------


def annot_dir(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    from paper_theater.config import CFG

    return CFG.data_annot_dir


def set_paths(image_id: str, directory: str | Path | None = None) -> dict[str, Path]:
    """prepare.py 가 만드는 세 파일."""
    d = annot_dir(directory)
    return {
        "labels": d / f"{image_id}.labels.npz",
        "image": d / f"{image_id}.work.jpg",
        "pairs": d / f"{image_id}.pairs.json",
    }


def annotation_path(
    image_id: str, who: str, directory: str | Path | None = None
) -> Path:
    return annot_dir(directory) / f"{image_id}.{who}.json"


def prepared_ids(directory: str | Path | None = None) -> list[str]:
    d = annot_dir(directory)
    if not d.exists():
        return []
    return sorted(p.name[: -len(".pairs.json")] for p in d.glob("*.pairs.json"))


# ---------------------------------------------------------------------------
# 라벨맵 해시
# ---------------------------------------------------------------------------


def label_map_sha256(labels: np.ndarray) -> str:
    """라벨맵 **내용**의 해시. 모양과 int32 리틀엔디언 바이트를 넣는다.

    npz 파일 바이트로 재지 않는다. 같은 배열이어도 압축 메타데이터(시각 등)
    때문에 파일 바이트가 달라질 수 있다.
    """
    lab = np.asarray(labels)
    if lab.ndim != 2 or not np.issubdtype(lab.dtype, np.integer):
        raise ValueError(
            f"라벨맵은 2차원 정수 배열이어야 한다: {lab.dtype} {lab.shape}"
        )
    if lab.size and (lab.min() < 0 or lab.max() > np.iinfo(np.int32).max):
        raise ValueError("라벨 값이 int32 범위를 벗어났다")
    arr = np.ascontiguousarray(lab, dtype="<i4")
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}\n".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def load_label_set(image_id: str, directory: str | Path | None = None):
    """라벨맵 + 쌍 목록을 읽고 해시를 검사한다. 어긋나면 LabelMapMismatch."""
    p = set_paths(image_id, directory)
    for k in ("labels", "pairs"):
        if not p[k].exists():
            raise FileNotFoundError(
                f"{p[k]} 가 없다. prepare.py 를 먼저 돌리거나 Drive 에서 받을 것"
            )
    doc = json.loads(p["pairs"].read_text(encoding="utf-8"))
    with np.load(p["labels"]) as z:
        labels = z["label"]
    got = label_map_sha256(labels)
    if got != doc["label_map_sha256"]:
        raise LabelMapMismatch(
            f"{image_id}: 라벨맵 해시가 쌍 목록과 다르다\n"
            f"  labels.npz  {got}\n  pairs.json  {doc['label_map_sha256']}\n"
            "  라벨맵을 다시 만든 것 같다. 주석을 열지 않는다."
        )
    return labels, doc


# ---------------------------------------------------------------------------
# 쌍 순서
# ---------------------------------------------------------------------------


def pair_order(image_id: str, who: str, n: int) -> list[int]:
    """사람마다 다르고, 같은 사람은 몇 번을 다시 켜도 같은 순서.

    가이드 "같은 사진을 3명이 같은 순서로 보지 않는다". 순서가 같으면 피로
    구간이 겹쳐 일치도가 실제보다 높게 나온다.
    """
    seed = int.from_bytes(
        hashlib.sha256(f"{who}:{image_id}".encode()).digest()[:8], "big"
    )
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


# ---------------------------------------------------------------------------
# 주석 파일
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_annotation(pairs_doc: dict[str, Any], who: str) -> dict[str, Any]:
    """가이드 "파일 형식" 의 최소 내용 + annotator · tau · 도구 버전."""
    if who not in ANNOTATORS:
        raise ValueError(f"주석자 이름은 {ANNOTATORS} 중 하나: {who!r}")
    iid = pairs_doc["image_id"]
    return {
        "image_id": iid,
        "annotator": who,
        "tau": pairs_doc.get("tau"),
        "label_map": {
            "path": f"data/annot/{iid}.labels.npz",
            "dtype": "int32",
            "shape": pairs_doc["shape"],
            "key": "label",
        },
        "label_map_sha256": pairs_doc["label_map_sha256"],
        "guide_version": GUIDE_VERSION,
        "tool_version": TOOL_VERSION,
        "directions": [],
    }


def load_annotation(image_id: str, who: str, pairs_doc: dict[str, Any], directory=None):
    """있으면 읽어서 검사, 없으면 새로 만든다."""
    path = annotation_path(image_id, who, directory)
    if not path.exists():
        return new_annotation(pairs_doc, who)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("label_map_sha256") != pairs_doc["label_map_sha256"]:
        raise LabelMapMismatch(
            f"{path.name}: 이 주석은 다른 라벨맵에 대해 만든 것이다. 열지 않는다."
        )
    if doc.get("annotator") not in (None, who):
        raise ValueError(
            f"{path.name}: annotator 가 {doc.get('annotator')!r} 인데 --who {who!r}"
        )
    if doc.get("guide_version") not in GUIDE_COMPATIBLE:
        print(
            f"주의: {path.name} 은 가이드 {doc.get('guide_version')} 으로 만든 주석이다 "
            f"(지금 {GUIDE_VERSION})",
            file=sys.stderr,
        )
    return doc


def save_json_atomic(path: str | Path, doc: dict[str, Any]) -> None:
    """임시 파일에 쓰고 이름을 바꾼다. 도중에 꺼져도 기존 파일이 깨지지 않는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def records_by_pair(doc: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(int(r["a"]), int(r["b"])): r for r in doc.get("directions", [])}


def set_direction(
    doc: dict[str, Any],
    a: int,
    b: int,
    direction: int | None,
    *,
    confident: bool = True,
    note: str = "",
) -> dict[str, Any]:
    """한 쌍의 응답을 넣거나 바꾼다. a < b 로 정규화된 쌍만 받는다."""
    a, b = int(a), int(b)
    if a >= b:
        raise ValueError(f"쌍은 a < b 로 정규화한다: ({a}, {b})")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction 은 {DIRECTIONS} 중 하나: {direction!r}")
    rec = {
        "a": a,
        "b": b,
        "direction": direction,
        "annotator": doc["annotator"],
        "confident": bool(confident),
        "note": note,
        "annotated_at": now_iso(),
    }
    dirs = doc.setdefault("directions", [])
    for i, r in enumerate(dirs):
        if (int(r["a"]), int(r["b"])) == (a, b):
            dirs[i] = rec
            return rec
    dirs.append(rec)
    return rec


def toggle_note_token(note: str, token: str) -> str:
    """note 에 token 이 있으면 빼고, 없으면 넣는다 ("t-junction" 표시용)."""
    parts = [p.strip() for p in note.split(";") if p.strip()]
    if token in parts:
        parts.remove(token)
    else:
        parts.insert(0, token)
    return "; ".join(parts)


def keep_note_token(old: str, new: str, token: str) -> str:
    """메모를 새로 쓸 때 기존 token 표시를 잃지 않는다.

    가이드는 "t-junction" 근거를 note 에 남기라고 한다 (L3-3 실패 사례 분류에서
    "T-junction 이 있었으면 맞혔을 사례" 를 센다). 메모만 새로 입력했다고 그
    근거가 지워지면 안 된다.
    """
    parts_old = [x.strip() for x in old.split(";") if x.strip()]
    parts_new = [x.strip() for x in new.split(";") if x.strip()]
    if token in parts_old and token not in parts_new:
        parts_new.insert(0, token)
    return "; ".join(parts_new)
