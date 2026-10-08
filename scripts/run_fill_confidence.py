#!/usr/bin/env python
"""화소별 채움 신뢰도 맵 (L4-3, L4-5).

    python scripts/run_fill_confidence.py p021_indoor_cc0
    python scripts/run_fill_confidence.py p021_indoor_cc0 p023_indoor_cc0 --labels-dir tau_0.05
    python scripts/run_fill_confidence.py p021_indoor_cc0 --tau-c 30

입력: ``data/out/<폴더>/<labels-dir>/labels.npy`` 와, 같은 폴더(또는 상위 폴더)
      ``regions.json`` 의 ``source`` 에 적힌 원본 사진
산출: 같은 ``<labels-dir>`` 폴더에

    c_map.npz          계산용. 키 'c_map', float32 H×W, [0, 1]. 1 이 가장 믿을 만하다.
                       띠 바깥은 NaN
    c_map.png          표시용 (웹 뷰어). 8 bit 회색+알파. 회색 = round(c·255),
                       띠 바깥은 알파 0 (회색 0)
    c_pairs.json       영역 쌍별 신뢰도 요약. ``{"pairs": {"a-b": {mean, min, n_px,
                       deficit_mm2}}}``, a 가 앞. deficit_mm2 = Σ(1 − c)·s²
                       (``inpaint.summarize_pair_confidence``, g* 띠 폭 안)
    c_map.json         쓴 τ_c, 띠 폭, H 정의, 통계(띠 안 화소 기준, 없으면 null), 영역별 H
    c_map_preview.png  원본 | c_map (밝을수록 믿을 만함)

H 의 정의는 **임시**다 (pixel/inpaint.py 머리말). 쓴 값은 c_map.json 에 그대로 적힌다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def find_source_image(out_dir: Path, raw_dir: Path) -> Path | None:
    """라벨맵을 만들 때 쓴 원본 사진의 경로. 못 찾으면 None.

    ``regions.json`` 의 ``source`` 를 본다 (라벨맵 폴더, 없으면 그 상위 폴더).
    적힌 경로가 이 컴퓨터에 없으면 같은 파일 이름을 ``raw_dir`` 에서 찾는다.
    분할을 다른 컴퓨터에서 돌렸을 때를 위한 것이다.
    """
    for folder in (out_dir, out_dir.parent):
        meta_path = folder / "regions.json"
        if not meta_path.exists():
            continue
        source = json.loads(meta_path.read_text(encoding="utf-8")).get("source")
        if not source:
            return None
        recorded = Path(source)
        for candidate in (recorded, raw_dir / recorded.name):
            if candidate.is_file():
                return candidate
        return None
    return None


def encode_display_png(c_map):
    """표시용 8 bit 회색+알파 배열 (H×W×2, uint8). 띠 바깥(NaN)은 알파 0, 회색 0."""
    import numpy as np

    inside = np.isfinite(c_map)
    gray = np.zeros(c_map.shape, np.uint8)
    gray[inside] = np.round(np.clip(c_map[inside], 0.0, 1.0) * 255).astype(np.uint8)
    alpha = np.where(inside, 255, 0).astype(np.uint8)
    return np.stack([gray, alpha], axis=2)


def build_pairs_doc(c_map, labels) -> dict:
    """c_pairs.json 내용. 실수 값은 소수 넷째 자리까지."""
    from paper_theater.config import CFG
    from paper_theater.pixel.band import compute_band_width_px
    from paper_theater.pixel.inpaint import summarize_pair_confidence

    band_px = compute_band_width_px(CFG.placement.gstar_mm)
    mm2_per_px2 = CFG.s_mm_per_px**2
    pairs = summarize_pair_confidence(c_map, labels, band_px=band_px)
    return {
        "key": "앞-뒤 (a-b: a 가 b 를 가린다)",
        "pixels": "a 안쪽에서 가장 가까운 경계가 b 와의 경계인 화소 (g* 띠 폭 안, NaN 제외)",
        "fields": {
            "mean": "평균 c",
            "min": "최솟값 c",
            "n_px": "센 화소 수",
            "deficit_mm2": "결함 면적 Σ(1 − c)·s² [mm²]",
        },
        "gstar_mm": CFG.placement.gstar_mm,
        "band_px": band_px,
        "s_mm_per_px": CFG.s_mm_per_px,
        "pairs": {
            k: {
                "mean": round(v.mean, 4),
                "min": round(v.min, 4),
                "n_px": v.n_px,
                "deficit_mm2": round(v.deficit_px2 * mm2_per_px2, 4),
            }
            for k, v in pairs.items()
        },
    }


def main() -> int:
    """인자를 읽어 폴더마다 채움 신뢰도 맵을 만들고 저장한다. 실패한 폴더가 있으면 1."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folders", nargs="+", help="data/out 아래 폴더 이름")
    ap.add_argument(
        "--labels-dir",
        default="tau_0.05",
        help="라벨맵이 있는 하위 폴더. '.' 이면 병합 전 라벨맵 (기본 tau_0.05)",
    )
    ap.add_argument("--tau-c", type=float, default=None, help="감쇠 상수 [px]. 기본은 config")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image, ImageDraw

    from paper_theater.config import CFG
    from paper_theater.pixel.inpaint import (
        compute_region_texture,
        fill_confidence,
        resolve_tau_c_px,
    )
    from paper_theater.pixel.segment import resize_long_side

    tau_px = resolve_tau_c_px(args.tau_c)
    num_failed = 0
    for folder in args.folders:
        out_dir = CFG.data_out_dir / folder / args.labels_dir
        labels_path = out_dir / "labels.npy"
        if not labels_path.exists():
            print(f"[건너뜀] {folder}: 라벨맵이 없다 ({labels_path})")
            num_failed += 1
            continue
        source_path = find_source_image(out_dir, CFG.data_raw_dir)
        if source_path is None:
            print(f"[건너뜀] {folder}: regions.json 에 적힌 원본 사진을 찾지 못했다")
            num_failed += 1
            continue

        labels = np.load(labels_path)
        image = resize_long_side(np.asarray(Image.open(source_path).convert("RGB")))
        if image.shape[:2] != labels.shape:
            print(f"[건너뜀] {folder}: 사진 {image.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다")
            num_failed += 1
            continue

        c_map = fill_confidence(image, labels, tau_c_px=tau_px)
        texture = compute_region_texture(image, labels)
        np.savez_compressed(out_dir / "c_map.npz", c_map=c_map)
        Image.fromarray(encode_display_png(c_map)).save(out_dir / "c_map.png")
        (out_dir / "c_pairs.json").write_text(
            json.dumps(build_pairs_doc(c_map, labels), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        inside = c_map[np.isfinite(c_map)]  # 띠 안 화소. 통계는 이것으로만 낸다
        meta = {
            "photo": source_path.name,
            "labels": str(labels_path.relative_to(CFG.data_out_dir)),
            "contract": {
                "shape": list(c_map.shape),
                "dtype": "float32",
                "range": [0.0, 1.0],
                "outside_band": "NaN",
            },
            "band_px": CFG.max_exposure_band_px,
            "formula": "c(p) = exp(-d(p)/tau_c) * (1 - H(p))",
            "tau_c_px": tau_px,
            "tau_c_mm": CFG.output.px_to_mm(tau_px),
            "texture_definition": "영역 안쪽 평균 기울기 크기 / 사진 전체 기울기 크기의 "
            f"{CFG.pixel.fill_texture_ref_percentile:g} 백분위수 (임시 정의)",
            "texture_provisional": True,
            "stats": {
                "mean": float(inside.mean()) if inside.size else None,
                "median": float(np.median(inside)) if inside.size else None,
                "p10": float(np.percentile(inside, 10)) if inside.size else None,
                "p90": float(np.percentile(inside, 90)) if inside.size else None,
                "frac_below_0.05": float((inside < 0.05).mean()) if inside.size else None,
                "frac_outside_band": float(np.isnan(c_map).mean()),
            },
            "region_texture": {str(k): round(v, 4) for k, v in texture.items()},
        }
        (out_dir / "c_map.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )

        shown = np.nan_to_num(c_map, nan=0.0)  # 띠 바깥은 검게 그린다
        gray = np.repeat((shown * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        gap = np.full((image.shape[0], 8, 3), 255, np.uint8)
        tiles = []
        for name, im in (("image", image), (f"c_map tau_c={tau_px:.1f}px", gray)):
            tile = Image.fromarray(im)
            ImageDraw.Draw(tile).text((8, 8), name, fill=(255, 0, 0))
            tiles.append(np.asarray(tile))
        Image.fromarray(np.hstack([tiles[0], gap, tiles[1]])).save(out_dir / "c_map_preview.png")

        stats = meta["stats"]
        if inside.size:
            summary = (
                f"mean={stats['mean']:.3f} median={stats['median']:.3f} "
                f"<0.05: {stats['frac_below_0.05']:.1%}"
            )
        else:
            summary = "띠 안 화소가 없다 (전부 NaN)"
        print(f"{folder}: tau_c={tau_px:.2f}px {summary}")
    return 1 if num_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
