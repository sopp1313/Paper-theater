#!/usr/bin/env python
"""관통 결과 폴더에서 시트별 인쇄 그림을 만든다 (제안서 4절).

    python scripts/run_print.py p054_portrait_cc0                       # LaMa (가중치 없으면 내려받는다)
    python scripts/run_print.py p054_portrait_cc0 --inpainter telea     # LaMa 없는 상자, 모양만
    python scripts/run_print.py p054_portrait_cc0 --mode plain          # 띠 없이 (보정 전 비교군)
    python scripts/run_print.py p054_portrait_cc0 --out data/out/print/p054_plain --mode plain

입력: ``data/out/pipeline/<id>/`` 의 labels.npy · assignment.json · z.json 과 ``data/raw/<id>.jpg``.
라벨맵은 도면과 같이 매팅해서 쓴다 (``geometry.matting.matte_labels``, 관통의 ``--no-matte`` 였으면
``--no-matte``). 관통 안에서는 ``run_pipeline.py`` 의 ``print`` 단계가 같은 일을 한다.

산출 (기본은 입력 폴더에): print_NN.png (RGBA, dpi 기록) · print_NN_flat.png (흰 바탕) · print.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG


def make_inpainter(name: str):
    if name == "none":
        return None
    if name == "telea":
        from paper_theater.pixel.print_sheet import telea_inpainter

        return telea_inpainter()
    if name == "lama":
        from paper_theater.pixel.inpaint import load_lama_inpainter

        return load_lama_inpainter()
    raise SystemExit(f"모르는 inpainter: {name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image_id")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument("--out", type=Path, default=None, help="기본은 관통 결과 폴더")
    ap.add_argument("--mode", choices=["inpaint", "plain"], default="inpaint")
    ap.add_argument("--inpainter", choices=["lama", "telea", "none"], default="lama")
    ap.add_argument(
        "--no-matte", action="store_true", help="관통을 --no-matte 로 돌렸으면"
    )
    ap.add_argument(
        "--support-px",
        type=float,
        default=None,
        help="지지대 폭 [px]. 기본 CFG.w_min_px, 0 이면 지지대 없이",
    )
    args = ap.parse_args()

    from paper_theater.io.photo import load_photo
    from paper_theater.pixel.print_sheet import compose_sheet_prints, save_sheet_prints

    src = args.pipeline_dir / args.image_id
    for name in ("labels.npy", "assignment.json", "z.json"):
        if not (src / name).exists():
            raise SystemExit(
                f"입력이 없다: {src / name} — run_pipeline.py 를 먼저 돌릴 것"
            )
    labels = np.load(src / "labels.npy")
    sheet = {
        int(k): int(v)
        for k, v in json.loads(
            (src / "assignment.json").read_text(encoding="utf-8")
        ).items()
    }
    z_mm = {
        int(k): float(v)
        for k, v in json.loads((src / "z.json").read_text(encoding="utf-8")).items()
    }
    image = load_photo(args.image_id, labels.shape)
    if not args.no_matte:
        from paper_theater.geometry.matting import matte_labels

        labels = matte_labels(image, labels).labels

    mode = "plain" if args.inpainter == "none" else args.mode
    t0 = time.perf_counter()
    prints = compose_sheet_prints(
        image,
        labels,
        sheet,
        z_mm,
        mode=mode,
        inpainter=make_inpainter(args.inpainter if mode == "inpaint" else "none"),
        support_px=args.support_px,
    )
    out = args.out or src
    written = save_sheet_prints(prints, out)
    doc = {
        "imageId": args.image_id,
        "inpainter": args.inpainter if mode == "inpaint" else None,
        "seconds": round(time.perf_counter() - t0, 2),
        **prints.to_doc(),
    }
    (out / "print.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for s in prints.sheets:
        print(
            f"시트 {s.sheet}: 영역 {len(s.region_ids)} · 영역 {s.n_region_px} px · 띠 {s.n_band_px} px · "
            f"지지대 {len(s.supports)}개 {s.n_support_px} px · 프레임 {s.n_frame_px} px"
        )
    print(f"{len(written)} 파일 · {doc['seconds']} s → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
