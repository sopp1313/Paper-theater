#!/usr/bin/env python
"""80 장 픽스처 ``tests/fixtures/full/`` 를 만든다 (L6-3). 형식은 fixtures/v1 과 같다.

    python scripts/build_fixtures_full.py                     # 80 장 (이미 만든 장은 건너뜀)
    python scripts/build_fixtures_full.py p001_landscape_cc0  # 그 장만 다시
    python scripts/build_fixtures_full.py --manifest-only     # 장은 그대로, manifest 만 다시

**저장소엔 manifest.json · README.md 만 올린다.** 장별 파일(수백 MB)은 드라이브로 나눈다
(.gitignore). 받는 쪽은 드라이브의 ``fixtures_full`` 을 ``tests/fixtures/full/`` 에 풀고
manifest 의 sha256 으로 확인한다.

입력 (모두 ``data/out/`` — 각자 컴퓨터의 배치 산출물)
    <id>__unc/depth.npz     L5-7 깊이 재추정 (``depth`` · ``raw`` · ``uncertainty``). 깊이는
                            L4-6 배치의 ``_shared/<id>/depth.npz`` 와 화소 단위로 같다
    판정 표본 10 장         ``c_map/<id>/labels.npy`` — fixtures/v1 · 주석과 같은 라벨맵
    나머지 70 장            ``default/<id>/labels.npy`` (L4-6 배치, SAM default 프리셋) 를
                            τ = 0.05 로 병합 (``merge_regions``). 배치는 병합 결과를 저장하지
                            않으므로 여기서 다시 계산하고, ``data/out`` 에는 쓰지 않는다

산출: ``tests/fixtures/full/``

    manifest.json        장마다 파일 해시 · 크기 · 영역 · 간선 · 순환 · 시트 수, 라벨맵 출처
    README.md            받는 법 (손으로 쓴 파일, 이 스크립트가 만들지 않는다)
    <id>/depth.npz       입력 depth.npz 의 사본 (키 그대로 — 불확실도 포함)
    <id>/labels.npz      τ = 0.05 병합 라벨맵 (키 'labels', int32)
    <id>/graph.json      graph_from_labels → io.schema.dump (fixtures/v1 과 같은 방법)
    <id>/assignment.json 최장 경로 레벨링 배정 (scope adj / all, fixtures/v1 과 같은 방법)

다시 만들기
    만든 장은 입력(깊이 · 라벨맵) 해시와 출력 해시가 manifest 와 그대로면 건너뛴다. 입력이
    바뀌었거나 출력이 지워졌으면 다시 만든다. 입력이 없거나 검사에 걸린 장은 ``failed`` 에
    이유와 함께 남기고 나머지를 계속 만든 뒤, 끝에서 실패(1)로 끝난다. 다시 만들기 시작한 장은
    옛 기록을 먼저 지우므로, 도중에 실패하거나 (어떤 예외든 · Ctrl-C 든) 끊기면 그 장은
    ``missing`` 으로 남고 manifest 가 옛 해시를 보증하는 일은 없다. manifest 는 임시 파일에
    쓴 뒤 바꿔 넣어 잘린 채 남지 않는다.

환경 기록
    장마다 만든 환경(python · numpy · scipy)을 ``built_with`` 에 남긴다. 같은 입력이어도
    numpy · scipy 가 다르면 graph.json 의 소수점 끝자리가 달라질 수 있어서다. 최상위
    ``environment`` 는 마지막으로 장을 만든 환경이고, ``--manifest-only`` 는 이것을 바꾸지 않는다.

그래프는 불확실도 없이 만든다. 불확실도 가중치가 0 (``w_depth_uncertainty``) 이라 넣어도
그래프가 같다 (#114 에서 확인). 특징이 필요하면 depth.npz 의 ``uncertainty`` 를 쓴다.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.io import schema
from paper_theater.io.sources import JUDGED_SAMPLE, load_categories
from paper_theater.pixel.merge import merge_regions


def _load_v1():
    """fixtures/v1 생성기의 도우미를 그대로 쓴다 (해시 · JSON · 배정 형식을 맞추려고)."""
    path = ROOT / "scripts" / "build_fixtures_v1.py"
    spec = importlib.util.spec_from_file_location("build_fixtures_v1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1 = _load_v1()


class ImageError(Exception):
    """한 장을 만들 수 없다 (입력이 없거나 검사에 걸렸다). 다른 장은 계속 만든다."""
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "full"
TAU = V1.TAU
SCOPES = V1.SCOPES
FILES = ("depth.npz", "labels.npz", "graph.json", "assignment.json")
SAM_PRESET = "default"


def environment() -> dict:
    """fixtures/v1 과 같은 환경 기록. 깊이 모델을 돌리지 않으므로 torch 가 없어도 된다."""
    from importlib import metadata

    real = metadata.version

    def version(name: str) -> str:
        try:
            return real(name)
        except metadata.PackageNotFoundError:
            return "not installed"

    metadata.version = version
    try:
        return V1.environment()
    finally:
        metadata.version = real


def sources(image_id: str) -> tuple[Path, Path, str]:
    """(깊이, 라벨맵, 라벨맵 출처) 경로."""
    out = CFG.data_out_dir
    depth = out / f"{image_id}__unc" / "depth.npz"
    if image_id in JUDGED_SAMPLE:
        return depth, out / "c_map" / image_id / "labels.npy", "c_map"
    return depth, out / SAM_PRESET / image_id / "labels.npy", f"{SAM_PRESET}+merge"


def input_records(image_id: str) -> dict:
    """입력 두 파일의 경로(data/out 기준)와 해시. 입력이 바뀌었는지 볼 때 쓴다."""
    src_depth, src_labels, _origin = sources(image_id)
    return {
        name: {
            "path": path.relative_to(CFG.data_out_dir).as_posix(),
            "sha256": V1.sha256_of(path) if path.exists() else None,
        }
        for name, path in (("depth", src_depth), ("labels", src_labels))
    }


def depth_upsample(depth_npz: Path) -> str | None:
    """깊이를 만들 때 쓴 업샘플 방식 (같은 폴더 depth.json 의 params). 기록이 없으면 None."""
    meta = depth_npz.with_name("depth.json")
    if not meta.exists():
        return None
    return json.loads(meta.read_text(encoding="utf-8")).get("params", {}).get("upsample")


def built_with() -> dict:
    """장을 만든 환경. graph.json 의 소수점 끝자리가 이 버전에 따라 달라질 수 있다."""
    from importlib import metadata

    return {
        "python": platform.python_version(),
        **{name: metadata.version(name) for name in ("numpy", "scipy")},
    }


def build_image(image_id: str, fixture_dir: Path = FIXTURE_DIR) -> dict:
    """한 장을 만들어 ``fixture_dir/<id>/`` 에 쓰고 manifest 기록을 돌려준다."""
    src_depth, src_labels, origin = sources(image_id)
    for p in (src_depth, src_labels):
        if not p.exists():
            raise ImageError(f"입력이 없다: {p}")
    labels = np.load(src_labels)
    if labels.dtype != np.int32:
        raise ImageError(f"라벨맵 dtype 이 int32 가 아니다: {labels.dtype}")
    with np.load(src_depth) as z:
        depth = z["depth"]
        keys = sorted(z.files)
    if depth.shape != labels.shape:
        raise ImageError(f"깊이 {depth.shape} 와 라벨맵 {labels.shape} 크기가 다르다")

    n_raw = int(labels.max()) + 1
    if origin == "c_map":
        n_remerge = merge_regions(labels, depth, TAU).n_merges
        if n_remerge:
            raise ImageError(f"c_map 라벨맵이 이 깊이에서 {n_remerge}건 더 병합된다")
        n_raw = None  # 병합 전 라벨맵은 c_map 에 없다
    else:
        labels = merge_regions(labels, depth, TAU).labels.astype(np.int32)

    out = fixture_dir / image_id
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_depth, out / "depth.npz")
    V1.save_labels(labels, out / "labels.npz")

    g = graph_from_labels(labels, depth, image_id=image_id)
    V1.dump_graph_lf(g, out / "graph.json")
    schema.validate(json.loads((out / "graph.json").read_text(encoding="utf-8")))
    schema.load(out / "graph.json")
    assign = V1.assignment_doc(g, image_id)
    V1.write_json(out / "assignment.json", assign)

    live = [e for e in g.edges if not e.deleted]
    h, w = labels.shape
    return {
        "labels_source": origin,
        "inputs": input_records(image_id),
        "depth_upsample": depth_upsample(src_depth),
        "built_with": built_with(),
        "depth_keys": keys,
        "files": {
            name: {"sha256": V1.sha256_of(out / name), "bytes": (out / name).stat().st_size}
            for name in FILES
        },
        "size_hw": [h, w],
        "n_regions_raw": n_raw,
        "n_regions": len(g),
        "n_edges": {
            "adj": sum(e.type == "adj" for e in live),
            "nonadj": sum(e.type == "nonadj" for e in live),
            "undecided": len(g.undecided),
        },
        "n_cyclic_components": {s: len(cyclic_components(scope_graph(g, s))) for s in SCOPES},
        "n_sheets": {s: assign["scopes"][s]["nSheets"] for s in SCOPES},
    }


def is_built(image_id: str, record: dict | None, fixture_dir: Path) -> bool:
    """manifest 기록이 있고 입력 · 출력 해시가 모두 그대로면 이미 만든 장이다.

    입력이 이 컴퓨터에 없으면 (드라이브에서 받기만 한 경우) 출력 해시만 본다 — 만든 장을
    지우지 않으려고.
    """
    if not record:
        return False
    current = input_records(image_id)
    has_inputs = all(r["sha256"] is not None for r in current.values())
    if has_inputs and record.get("inputs") != current:
        return False
    out = fixture_dir / image_id
    return all(
        (out / n).exists() and V1.sha256_of(out / n) == record["files"][n]["sha256"]
        for n in FILES
    )


def summary(images: dict) -> dict:
    """장 수 · 영역 · 간선 · 순환 합계 (유형별)."""
    cats = load_categories(CFG.data_raw_dir)
    by: dict[str, dict] = {}
    for image_id, r in images.items():
        for key in ("all", cats.get(image_id, "unknown")):
            s = by.setdefault(
                key,
                {"n_images": 0, "n_regions": 0, "n_adj": 0, "n_nonadj": 0, "n_with_cycles_all": 0},
            )
            s["n_images"] += 1
            s["n_regions"] += r["n_regions"]
            s["n_adj"] += r["n_edges"]["adj"]
            s["n_nonadj"] += r["n_edges"]["nonadj"]
            s["n_with_cycles_all"] += r["n_cyclic_components"]["all"] > 0
    return by


def write_manifest(
    manifest_path: Path,
    old: dict,
    images: dict,
    all_ids: list[str],
    failed: dict[str, str],
    env: dict,
) -> list[str]:
    """manifest 를 쓰고 빠진 장 목록을 돌려준다. 장마다 불러 중간에 끊겨도 기록이 남는다."""
    images = {i: images[i] for i in all_ids if i in images}
    missing = [i for i in all_ids if i not in images]
    created = old.get("created") if old.get("images") == images else date.today().isoformat()
    lock = json.loads(V1.LOCK_PATH.read_text(encoding="utf-8"))["entries"]
    lock = lock["depth_anything_v2_small"]
    upsample = sorted({r.get("depth_upsample") or "미기록" for r in images.values()})
    p, o, v = CFG.pixel, CFG.output, CFG.viewing
    manifest = {
        "fixture": "full",
        "work_item": "L6-3",
        "created": created,
        "schema_version": schema.SCHEMA_VERSION,
        "tau": TAU,
        "depth": {
            "model": CFG.models.depth_model_id,
            "revision": lock["revision"],
            "source": "data/out/<id>__unc/depth.npz (L5-7, 불확실도 포함)",
            "upsample": upsample[0] if len(upsample) == 1 else upsample,
            "normalization": p.depth_normalization,
        },
        "labels": {
            "judged": "data/out/c_map/<id>/labels.npy (fixtures/v1 · 주석과 같다)",
            "others": f"data/out/{SAM_PRESET}/<id>/labels.npy → merge_regions(τ={TAU})",
            "sam_preset": SAM_PRESET,
        },
        "config": {
            "theta_deg": v.theta_deg,
            "T_mm": o.T_mm,
            "g_min_mm": o.g_min_mm,
            "edge_weight_eps": CFG.optimization.edge_weight_eps,
            "depth_normalization": p.depth_normalization,
            "merge_hist_bins": p.merge_hist_bins,
            "max_sheets_by_thickness": CFG.max_sheets_by_thickness,
        },
        "assignment": {"method": V1.METHOD, "scopes": list(SCOPES)},
        "environment": env,
        "n_images": len(images),
        "missing": missing,
        "failed": failed,
        "summary": summary(images),
        "images": images,
    }
    write_json_atomic(manifest_path, manifest)
    return missing


def write_json_atomic(path: Path, doc: dict) -> None:
    """임시 파일에 다 쓴 뒤 이름을 바꾼다 — 쓰는 도중 끊겨도 잘린 manifest 가 남지 않는다."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    V1.write_json(tmp, doc)
    tmp.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="이 장만 다시 만든다 (없으면 80 장, 만든 장은 건너뜀)")
    parser.add_argument("--manifest-only", action="store_true", help="장은 그대로, manifest 만")
    parser.add_argument("--out", type=Path, default=FIXTURE_DIR)
    args = parser.parse_args(argv)

    all_ids = sorted(load_categories(CFG.data_raw_dir))
    if not all_ids:
        raise SystemExit(f"사진 목록이 없다: {CFG.data_raw_dir / 'SOURCES.csv'}")
    unknown = [i for i in args.ids if i not in all_ids]
    if unknown:
        raise SystemExit(f"목록에 없는 id: {unknown}")

    fixture_dir = args.out
    fixture_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = fixture_dir / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    images = dict(old.get("images", {}))
    env = old.get("environment") or environment()  # --manifest-only 는 환경 기록을 바꾸지 않는다
    failed: dict[str, str] = {}

    if not args.manifest_only:
        try:
            for image_id in all_ids:
                if args.ids and image_id not in args.ids:
                    continue
                if not args.ids and is_built(image_id, images.get(image_id), fixture_dir):
                    continue
                t = time.perf_counter()
                # 다시 만들기 시작하면 옛 기록부터 지운다. build_image 는 검사를 통과한 뒤
                # 파일을 쓰기 시작하므로, 도중에 실패하면 디스크는 새 파일 일부인데 manifest 가
                # 옛 해시를 보증하는 상태가 된다. 지워 두면 그 장은 missing 으로 잡힌다
                images.pop(image_id, None)
                try:
                    r = build_image(image_id, fixture_dir)
                except ImageError as err:  # 이 장만 건너뛰고 나머지는 계속 만든다
                    failed[image_id] = str(err)
                    print(f"{image_id}: 실패 — {err}", flush=True)
                    continue
                images[image_id] = r
                env = environment()
                print(
                    f"{image_id}: 영역 {r['n_regions']} · 간선 {r['n_edges']} · "
                    f"순환 {r['n_cyclic_components']} · {time.perf_counter() - t:.1f}s",
                    flush=True,
                )
                write_manifest(manifest_path, old, images, all_ids, failed, env)
        finally:
            # ImageError 가 아닌 예외나 중단 (Ctrl-C) 으로 빠져나가도 manifest 는 지금 상태로
            # 남긴다 — 만들다 만 장은 images 에서 이미 빠져 있어 missing 으로 기록된다
            write_manifest(manifest_path, old, images, all_ids, failed, env)

    missing = write_manifest(manifest_path, old, images, all_ids, failed, env)
    print(f"→ {manifest_path} ({len(images)} 장, 빠짐 {len(missing)}, 실패 {len(failed)})")
    return 0 if not missing and not failed else 1

if __name__ == "__main__":
    raise SystemExit(main())
