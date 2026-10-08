#!/usr/bin/env python
"""
입력 (드라이브 ``data/out/c_map/`` 을 그대로 받은 것, fixtures/v1 과 같은 자리)
    data/out/c_map/<id>/labels.npy   라벨맵 (τ=0.05 병합판, int32). v1 과 같은 파일
    data/out/c_map/<id>/c_map.npz    ``run_fill_confidence.py`` 결과 (키 'c_map').
                                     예전 결과인 c_map.npy 도 읽는다
    data/out/c_map/<id>/c_map.json   그 맵을 만든 설정 (τ_c, 띠 폭)
    대상은 ``io.sources.JUDGED_SAMPLE`` 10장이다.

산출: ``tests/fixtures/v2/``

    manifest_c_pairs.json
    <id>/c_pairs.json     영역 쌍별 채움 신뢰도 요약 — mean · min · n_px · deficit_mm2
                          (run_fill_confidence.py 와 같은 형식)

화소 맵 전체(장당 약 0.7 MB)는 깃에 넣지 않는다. 드라이브 ``data/out/c_map/`` 에 있다.
v2 의 다른 파일(v1 사본, 정수계획 배정)은 각자 만든 사람이 따로 넣는다.
manifest 의 ``labels_array_sha256`` 은 라벨 배열 바이트의 해시라 v1 의
``labels.npz['labels']`` 와 같은 라벨인지 대조할 수 있다.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.pixel.band import compute_band_width_px

SRC_DIR = CFG.data_out_dir / "c_map"
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "v2"
MANIFEST_NAME = "manifest_c_pairs.json"


def load_run_fill_confidence():
    """c_pairs.json 형식을 run_fill_confidence.py 와 한 곳에서 정하려고 그 함수를 쓴다."""
    spec = importlib.util.spec_from_file_location(
        "run_fill_confidence", ROOT / "scripts" / "run_fill_confidence.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    """파일 해시. JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v1.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def load_c_map(folder: Path) -> np.ndarray:
    """c_map.npz (키 'c_map') 를 읽고, 없으면 예전 형식 c_map.npy 를 읽는다."""
    if (folder / "c_map.npz").exists():
        with np.load(folder / "c_map.npz") as z:
            return z["c_map"]
    if (folder / "c_map.npy").exists():
        return np.load(folder / "c_map.npy")
    raise SystemExit(f"c_map 이 없다: {folder}")


def build_image(image_id: str, run_fc) -> tuple[dict, dict]:
    src = SRC_DIR / image_id
    labels_path = src / "labels.npy"
    meta_path = src / "c_map.json"
    for p in (labels_path, meta_path):
        if not p.exists():
            raise SystemExit(f"입력이 없다: {p}")

    labels = np.load(labels_path)
    if labels.dtype != np.int32:
        raise SystemExit(f"{image_id}: 라벨맵 dtype 이 int32 가 아니다: {labels.dtype}")
    c_map = load_c_map(src)
    if c_map.dtype != np.float32 or c_map.shape != labels.shape:
        raise SystemExit(f"{image_id}: c_map {c_map.dtype} {c_map.shape} 이 라벨맵과 맞지 않다")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    out = FIXTURE_DIR / image_id
    out.mkdir(parents=True, exist_ok=True)
    doc = run_fc.build_pairs_doc(c_map, labels)
    write_json(out / "c_pairs.json", doc)

    h, w = labels.shape
    record = {
        "files": {
            "c_pairs.json": {
                "sha256": sha256_of(out / "c_pairs.json"),
                "bytes": (out / "c_pairs.json").stat().st_size,
            }
        },
        "size_hw": [h, w],
        "n_regions": int(np.unique(labels).size),
        "n_pairs": len(doc["pairs"]),
        "labels_array_sha256": hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest(),
    }
    used = {"tau_c_mm": meta["tau_c_mm"], "c_map_band_px": meta["band_px"]}
    return record, used


def main() -> int:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    run_fc = load_run_fill_confidence()
    images, settings = {}, set()
    for image_id in JUDGED_SAMPLE:
        images[image_id], used = build_image(image_id, run_fc)
        settings.add(tuple(sorted(used.items())))
        print(f"{image_id}: 영역 {images[image_id]['n_regions']} · 쌍 {images[image_id]['n_pairs']}")
    if len(settings) != 1:
        raise SystemExit(f"사진마다 c_map 설정이 다르다: {sorted(settings)}")
    used = dict(settings.pop())

    manifest_path = FIXTURE_DIR / MANIFEST_NAME
    created = date.today().isoformat()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("images") == images:
            created = old.get("created", created)

    manifest = {
        "fixture": "v2",
        "part": "c_pairs",
        "work_item": "L4-5",
        "created": created,
        "source": "드라이브 data/out/c_map/<id>/ (labels.npy 는 fixtures/v1 과 같은 파일)",
        "c_map": {
            "formula": "c(p) = exp(-d(p)/tau_c) * (1 - H(p))",
            "tau_c_mm": used["tau_c_mm"],
            "band_px": used["c_map_band_px"],
            "texture_H": "임시 정의 (pixel/inpaint.py)",
        },
        "pairs": {
            "gstar_mm": CFG.placement.gstar_mm,
            "band_px": compute_band_width_px(CFG.placement.gstar_mm),
        },
        "images": images,
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
