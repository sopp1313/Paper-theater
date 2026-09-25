#!/usr/bin/env python
"""주석할 라벨맵을 고정하고 쌍 목록을 만든다 (L2-14, L2-16).

    python tools/annotate/prepare.py p003_indoor_cc0 --tau 0.10
    python tools/annotate/prepare.py p003_indoor_cc0 p007_landscape_cc0 --tau 0.10 --tag loose

주석은 **특정 라벨맵에 대해서만 유효하다**. 세 사람이 각자 SAM 을 돌리면
라벨맵이 조금씩 달라질 수 있으므로, 한 사람이 이걸 한 번 돌려 고정한 뒤
``data/annot/`` 를 Drive 로 나눈다.

입력: ``data/out/<image_id>[__tag]/tau_<τ>/labels.npy`` (run_merge.py 결과)
      ``data/raw/<image_id>.jpg``
산출: ``data/annot/`` 에

    <image_id>.labels.npz   키 'label', int32 (가이드 파일 형식)
    <image_id>.work.jpg     라벨맵과 같은 크기로 줄인 사진 (보기용)
    <image_id>.pairs.json   인접 쌍 목록 + label_map_sha256

쌍은 relation.py 의 boundary_lengths 로 센다. 그래야 주석 쌍과 relation 의
인접 간선이 1:1 로 맞는다. 비인접 쌍은 주석하지 않는다 (가이드).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    GUIDE_VERSION,
    ROOT,
    TOOL_VERSION,
    LabelMapMismatch,
    annotation_path,
    label_map_sha256,
    now_iso,
    save_json_atomic,
    set_paths,
)

IMAGE_EXT = (".jpg", ".jpeg", ".png")


def find_raw(image_id: str, raw_dir: Path) -> Path:
    for ext in IMAGE_EXT:
        p = raw_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{raw_dir}/{image_id}.jpg 가 없다")


def _has_answers(image_id: str, who: str, directory) -> bool:
    """응답이 하나라도 든 주석 파일인지. 읽을 수 없으면 있다고 본다 (보수적).

    창을 열었다 그냥 닫아도 빈 주석 파일이 생길 수 있다. 그것까지 "주석이 있다" 로
    세면, 라벨맵을 다시 만들 때 지워질 주석이 없는데도 멈춘다.
    """
    p = annotation_path(image_id, who, directory)
    if not p.exists():
        return False
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("directions"))
    except (OSError, ValueError):
        return True


def build_pairs(labels: np.ndarray) -> list[dict[str, int]]:
    from paper_theater.pixel.relation import boundary_lengths

    out = []
    for key, n in boundary_lengths(labels).items():
        a, b = (int(x) for x in key.split("-"))
        out.append({"a": a, "b": b, "boundary_len_px": int(n)})
    out.sort(key=lambda r: (r["a"], r["b"]))
    return out


def work_image(raw_path: Path, shape: tuple[int, int]) -> np.ndarray:
    """segment_image 와 같은 방식으로 줄인다 (PIL 로 읽고 resize_long_side)."""
    from PIL import Image

    from paper_theater.pixel.segment import resize_long_side

    img = resize_long_side(np.asarray(Image.open(raw_path).convert("RGB")))
    if img.shape[:2] != tuple(shape):
        raise ValueError(
            f"줄인 사진 {img.shape[:2]} 과 라벨맵 {tuple(shape)} 크기가 다르다. "
            "다른 해상도 설정으로 분할한 라벨맵인지 확인할 것"
        )
    return img


def prepare_one(
    image_id: str,
    labels: np.ndarray,
    raw_path: Path,
    *,
    tau: float | None,
    source: str,
    directory: Path,
    annotators=("yungyo", "yeeun", "aram"),
) -> dict:
    from PIL import Image

    from paper_theater.pixel.segment import check_contract

    labels = np.asarray(labels)
    check_contract(labels)
    labels = labels.astype(np.int32)
    sha = label_map_sha256(labels)
    paths = set_paths(image_id, directory)

    if paths["pairs"].exists():
        old = json.loads(paths["pairs"].read_text(encoding="utf-8"))
        if old["label_map_sha256"] != sha:
            done = [w for w in annotators if _has_answers(image_id, w, directory)]
            if done:
                raise LabelMapMismatch(
                    f"{image_id}: 라벨맵이 바뀌었는데 이미 주석이 있다 ({', '.join(done)}). "
                    "덮으면 그 주석이 전부 무효가 된다. 멈춘다."
                )
            print(f"  {image_id}: 라벨맵이 바뀌었다. 주석이 없으므로 새로 만든다")
            # 응답이 없는 주석 파일은 옛 해시를 들고 있다. 그대로 두면 해시 검사에
            # 걸려 그 사람은 이 사진을 아예 열 수 없다. 지울 내용이 없으므로 치운다.
            for w in annotators:
                stale = annotation_path(image_id, w, directory)
                if stale.exists():
                    stale.unlink()
                    print(f"    빈 주석 파일을 치웠다: {stale.name}")

    img = work_image(raw_path, labels.shape)
    pairs = build_pairs(labels)
    doc = {
        "image_id": image_id,
        "tau": tau,
        "source_labels": source,
        "shape": [int(labels.shape[0]), int(labels.shape[1])],
        "n_regions": int(labels.max()) + 1,
        "n_pairs": len(pairs),
        "label_map_sha256": sha,
        "guide_version": GUIDE_VERSION,
        "tool_version": TOOL_VERSION,
        "created_at": now_iso(),
        "pairs": pairs,
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths["labels"], label=labels)
    Image.fromarray(img).save(paths["image"], quality=95)
    save_json_atomic(paths["pairs"], doc)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="+", help="image_id (확장자 없이)")
    ap.add_argument(
        "--tau", type=float, required=True, help="확정한 τ. tau_<τ> 폴더를 읽는다"
    )
    ap.add_argument("--tag", default=None, help="run_segment/run_merge 의 --tag")
    ap.add_argument("--out", default=None, help="산출 폴더 (기본 data/annot)")
    args = ap.parse_args()

    from paper_theater.config import CFG

    directory = Path(args.out) if args.out else CFG.data_annot_dir
    for iid in args.images:
        folder = CFG.data_out_dir / (iid + (f"__{args.tag}" if args.tag else ""))
        lab_p = folder / f"tau_{args.tau:.2f}" / "labels.npy"
        if not lab_p.exists():
            raise SystemExit(
                f"{lab_p} 가 없다. run_merge.py --tau {args.tau} 를 먼저 돌릴 것"
            )
        try:
            doc = prepare_one(
                iid,
                np.load(lab_p),
                find_raw(iid, CFG.data_raw_dir),
                tau=args.tau,
                source=lab_p.relative_to(ROOT).as_posix(),
                directory=directory,
            )
        except LabelMapMismatch as e:
            # 라이브러리 함수는 예외를 올리고, 진입점인 여기서 종료로 바꾼다.
            raise SystemExit(str(e)) from e
        short = sum(p["boundary_len_px"] < 10 for p in doc["pairs"])
        print(
            f"[{iid}] 영역 {doc['n_regions']} · 인접 쌍 {doc['n_pairs']} "
            f"(경계 10px 미만 {short}) · sha256 {doc['label_map_sha256'][:12]}…"
        )
    print(f"→ {directory} 를 Drive 에 올릴 것 (labels.npz · work.jpg · pairs.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
