#!/usr/bin/env python
"""라벨맵 경계를 사진 색 경계에 맞춘다 — trimap → 매팅 → argmax (J4-3).

    python scripts/run_matting.py p021_indoor_cc0
    python scripts/run_matting.py p021_indoor_cc0 p023_indoor_cc0 --labels-dir tau_0.05
    python scripts/run_matting.py p021_indoor_cc0 --band 5
    python scripts/run_matting.py c_map/p021_indoor_cc0 --labels-dir .   윤교의 c_map 묶음

입력: ``data/out/<폴더>/<labels-dir>/labels.npy`` 와, 같은 폴더(또는 상위 폴더)
      ``regions.json`` 의 ``source`` 에 적힌 원본 사진 (run_fill_confidence.py 와 같다).
      regions.json 이 없으면 폴더 이름과 같은 ``data/raw/<폴더 이름>.jpg`` 를 쓴다.
      라벨맵·사진은 Drive 에서 받아 ``data/`` 아래 같은 구조로 둔다
산출: 같은 ``<labels-dir>`` 폴더에

    labels_matted.npy     int32 H×W. 라벨맵 계약을 지키고 id 집합이 labels.npy 와 같다
    matting.json          쓴 상수, 영역별 status, 바뀐 화소 수·비율, 되돌린 영역, 시간
    matting_preview.png   원본 | 경계 비교 (빨강 원래 · 초록 매팅 후) | 바뀐 화소

``labels.npy`` 는 덮어쓰지 않는다. 상수는 임시값이다 (geometry/matting.py 머리말).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def find_by_name(image_id: str, raw_dir: Path) -> Path | None:
    """``raw_dir`` 에서 이름이 ``image_id`` 인 사진. regions.json 없이 라벨맵만 받았을 때 쓴다."""
    for ext in (".jpg", ".jpeg", ".png"):
        if (raw_dir / f"{image_id}{ext}").is_file():
            return raw_dir / f"{image_id}{ext}"
    return None


def boundary(labels):
    """4-인접 이웃과 라벨이 다른 화소 (H×W bool)."""
    import numpy as np

    b = np.zeros(labels.shape, dtype=bool)
    dh = labels[:, :-1] != labels[:, 1:]
    dv = labels[:-1, :] != labels[1:, :]
    b[:, :-1] |= dh
    b[:, 1:] |= dh
    b[:-1, :] |= dv
    b[1:, :] |= dv
    return b


def save_preview(image, before, after, path: Path) -> None:
    """원본 | 경계 비교 | 바뀐 화소. 두 경계가 겹치면 노랑."""
    import numpy as np
    from PIL import Image, ImageDraw

    overlay = (image * 0.6).astype(np.uint8)
    b0, b1 = boundary(before), boundary(after)
    overlay[b0] = (255, 0, 0)
    overlay[b1] = (0, 255, 0)
    overlay[b0 & b1] = (255, 255, 0)
    changed = (image * 0.3).astype(np.uint8)
    changed[before != after] = (255, 255, 255)

    gap = np.full((image.shape[0], 8, 3), 255, np.uint8)
    tiles = []
    for name, im in (
        ("image", image),
        ("red before / green after", overlay),
        ("changed", changed),
    ):
        tile = Image.fromarray(im)
        ImageDraw.Draw(tile).text((8, 8), name, fill=(255, 0, 0))
        tiles.append(np.asarray(tile))
    Image.fromarray(np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])).save(path)


def main() -> int:
    """인자를 읽어 폴더마다 매팅한 라벨맵을 저장한다. 실패한 폴더가 있으면 1."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folders", nargs="+", help="data/out 아래 폴더 이름")
    ap.add_argument(
        "--labels-dir",
        default="tau_0.05",
        help="라벨맵이 있는 하위 폴더. '.' 이면 병합 전 라벨맵 (기본 tau_0.05)",
    )
    ap.add_argument("--band", type=int, default=None, help="trimap 미정 띠 반폭 [px]")
    ap.add_argument("--tile", type=int, default=None, help="타일 한 변 [px]")
    ap.add_argument(
        "--no-preview", action="store_true", help="미리보기 PNG 를 만들지 않는다"
    )
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    from run_fill_confidence import find_source_image

    from paper_theater.config import CFG
    from paper_theater.geometry.matting import TILE_PX, TRIMAP_BAND_PX, matte_labels
    from paper_theater.pixel.segment import check_contract, resize_long_side

    band = TRIMAP_BAND_PX if args.band is None else args.band
    tile = TILE_PX if args.tile is None else args.tile
    num_failed = 0
    for folder in args.folders:
        out_dir = CFG.data_out_dir / folder / args.labels_dir
        labels_path = out_dir / "labels.npy"
        if not labels_path.exists():
            print(f"[건너뜀] {folder}: 라벨맵이 없다 ({labels_path})")
            num_failed += 1
            continue
        source_path = find_source_image(out_dir, CFG.data_raw_dir) or find_by_name(
            Path(folder).name, CFG.data_raw_dir
        )
        if source_path is None:
            print(
                f"[건너뜀] {folder}: 원본 사진을 찾지 못했다"
                f" (regions.json 의 source, data/raw/{Path(folder).name}.jpg)"
            )
            num_failed += 1
            continue

        labels = np.load(labels_path)
        image = resize_long_side(np.asarray(Image.open(source_path).convert("RGB")))
        if image.shape[:2] != labels.shape:
            print(
                f"[건너뜀] {folder}: 사진 {image.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다"
            )
            num_failed += 1
            continue

        t = time.perf_counter()
        res = matte_labels(image, labels, band=band, tile=tile)
        took = time.perf_counter() - t
        check_contract(res.labels)  # matte_labels 가 보장하지만 저장 전에 한 번 더 본다

        np.save(out_dir / "labels_matted.npy", res.labels)
        changed = res.labels != labels
        counts: dict[str, int] = {}
        for s in res.status.values():
            counts[s] = counts.get(s, 0) + 1
        by_region = np.bincount(labels[changed], minlength=len(res.status))
        meta = {
            "photo": source_path.name,
            "labels": str(labels_path.relative_to(CFG.data_out_dir)),
            "params": {"band_px": band, "tile_px": tile, "provisional": True},
            "n_regions": len(res.status),
            "status_counts": counts,
            "status": {str(k): v for k, v in res.status.items()},
            "reverted": list(res.reverted),
            "changed_px": int(changed.sum()),
            "changed_frac": float(changed.mean()),
            "changed_px_by_region": {
                str(r): int(n) for r, n in enumerate(by_region) if n
            },
            "timing_s": round(took, 3),
        }
        (out_dir / "matting.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if not args.no_preview:
            save_preview(image, labels, res.labels, out_dir / "matting_preview.png")

        print(
            f"{folder}: 영역 {meta['n_regions']} ({counts}) · 바뀐 화소 {meta['changed_px']}"
            f" ({meta['changed_frac']:.2%}) · 되돌림 {len(res.reverted)} · {took:.1f}s"
        )
    return 1 if num_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
