#!/usr/bin/env python
"""
입력
    data/raw/<id>.jpg 로 ``scripts/run_depth.py`` 를 기본 설정으로 돌린 결과
        data/out/<id>/depth.npz
    라벨맵 (τ=0.05 병합판, int32, 장변 1024)
        data/out/c_map/<id>/labels.npy
    대상은 ``io.sources.JUDGED_SAMPLE`` 10장이다. p052 는 넣지 않는다.

산출: ``tests/fixtures/v1/``

    manifest.json
    <id>/depth.npz        입력 depth.npz 의 사본 (키 그대로)
    <id>/labels.npz       라벨맵 (키 'labels', int32)
    <id>/graph.json       graph_from_labels → io.schema.dump (스키마 1.1)
    <id>/assignment.json  최장 경로 레벨링 배정 (scope adj / all)

배정은 ``acyclic.merge_all_sccs`` 다 — SCC 를 축약한 뒤 최장 경로 수준 (0 이 맨 앞).
시트 수가 ``CFG.max_sheets_by_thickness`` 를 넘어도 접지 않고 그대로 둔다.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.acyclic import merge_all_sccs
from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.io import schema
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.pixel.merge import merge_regions

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "v1"
LOCK_PATH = ROOT / "scripts" / "weights.lock.json"
REQUIREMENTS = ROOT / "requirements.txt"
TAU = 0.05
SCOPES = ("adj", "all")
METHOD = "longest_path_leveling_scc_condensed"
ENV_PACKAGES = ("numpy", "scipy", "torch", "transformers")

DEPTH_NOTE = "이예은 로컬에서 재추정 (윤교 원본과 동일성 미확인)"
DEPTH_EVIDENCE = (
    "받은 라벨맵에 이 깊이로 merge_regions(τ=0.05) 재실행 시 10장 모두 추가 병합 0건. "
)
SAM_PRESET = "미확인"


def sha256_of(path: Path) -> str:
    """파일 해시. JSON 은 줄바꿈을 LF 로 보고 계산한다 (체크아웃 설정에 흔들리지 않게)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def dump_graph_lf(g, path: Path) -> None:
    """``schema.dump`` 로 쓰고 줄바꿈만 LF 로 바로잡는다 (Windows 에서 CRLF 가 된다)."""
    schema.dump(g, path)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def save_labels(labels: np.ndarray, path: Path) -> None:
    """라벨맵 저장. 이미 같은 내용이면 건드리지 않는다."""
    if path.exists():
        with np.load(path) as z:
            if list(z.files) == ["labels"] and np.array_equal(z["labels"], labels):
                return
    np.savez_compressed(path, labels=labels)


def pinned_versions() -> dict[str, str]:
    pins = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", line.strip())
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def environment() -> dict:
    """실제 설치 버전과 requirements.txt 고정값. torch 의 +cpu 꼬리는 같은 버전으로 본다."""
    pins = pinned_versions()
    installed = {"python": platform.python_version()}
    installed.update({p: metadata.version(p) for p in ENV_PACKAGES})
    differs = {
        p: {"installed": installed[p], "requirements": pins[p]}
        for p in ENV_PACKAGES
        if p in pins and installed[p].split("+")[0] != pins[p]
    }
    return {
        "installed": installed,
        "requirements_pinned": {p: pins.get(p) for p in ENV_PACKAGES},
        "differs_from_requirements": differs,
    }


def assignment_doc(g, image_id: str) -> dict:
    scopes = {}
    for scope in SCOPES:
        level = merge_all_sccs(g, scope)
        scopes[scope] = {
            "imageId": image_id,
            "method": METHOD,
            "scope": scope,
            "nSheets": max(level.values(), default=-1) + 1,
            "regionToSheet": {str(rid): level[rid] for rid in sorted(level)},
        }
    return {"imageId": image_id, "method": METHOD, "scopes": scopes}


def build_image(image_id: str) -> dict:
    src_depth = CFG.data_out_dir / image_id / "depth.npz"
    src_labels = CFG.data_out_dir / "c_map" / image_id / "labels.npy"
    for p in (src_depth, src_labels):
        if not p.exists():
            raise SystemExit(f"입력이 없다: {p}")

    out = FIXTURE_DIR / image_id
    out.mkdir(parents=True, exist_ok=True)
    labels = np.load(src_labels)
    if labels.dtype != np.int32:
        raise SystemExit(f"{image_id}: 라벨맵 dtype 이 int32 가 아니다: {labels.dtype}")
    with np.load(src_depth) as z:
        depth = z["depth"]
    if depth.shape != labels.shape:
        raise SystemExit(f"{image_id}: 깊이 {depth.shape} 와 라벨맵 {labels.shape} 크기가 다르다")

    # 깊이 동일성 근거 — 받은 라벨맵이 이 깊이에서도 병합이 끝난 상태인지
    n_remerge = merge_regions(labels, depth, TAU).n_merges
    if n_remerge:
        raise SystemExit(f"{image_id}: 재병합 {n_remerge}건 — manifest 의 근거 문구와 어긋난다")

    shutil.copyfile(src_depth, out / "depth.npz")
    save_labels(labels, out / "labels.npz")

    g = graph_from_labels(labels, depth, image_id=image_id)
    dump_graph_lf(g, out / "graph.json")
    # 왕복 확인 — 스키마 통과와 load 가 되는 파일만 남긴다
    schema.validate(json.loads((out / "graph.json").read_text(encoding="utf-8")))
    schema.load(out / "graph.json")

    assign = assignment_doc(g, image_id)
    write_json(out / "assignment.json", assign)

    live = [e for e in g.edges if not e.deleted]
    h, w = labels.shape
    return {
        "files": {
            name: {"sha256": sha256_of(out / name), "bytes": (out / name).stat().st_size}
            for name in ("depth.npz", "labels.npz", "graph.json", "assignment.json")
        },
        "size_hw": [h, w],
        "n_regions": len(g),
        "n_edges": {
            "adj": sum(e.type == "adj" for e in live),
            "nonadj": sum(e.type == "nonadj" for e in live),
            "undecided": len(g.undecided),
        },
        "n_cyclic_components": {
            s: len(cyclic_components(scope_graph(g, s))) for s in SCOPES
        },
        "n_sheets": {s: assign["scopes"][s]["nSheets"] for s in SCOPES},
        "remerge_tau005_n_merges": n_remerge,
    }


def main() -> int:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    images = {}
    for image_id in JUDGED_SAMPLE:
        images[image_id] = build_image(image_id)
        r = images[image_id]
        print(
            f"{image_id}: 영역 {r['n_regions']} · 간선 {r['n_edges']} · "
            f"순환 {r['n_cyclic_components']} · 시트 {r['n_sheets']}"
        )

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["entries"]["depth_anything_v2_small"]
    manifest_path = FIXTURE_DIR / "manifest.json"
    created = date.today().isoformat()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("images") == images:
            created = old.get("created", created)

    o, v, p = CFG.output, CFG.viewing, CFG.pixel
    manifest = {
        "fixture": "v1",
        "work_item": "C-1",
        "created": created,
        "schema_version": schema.SCHEMA_VERSION,
        "tau": TAU,
        "depth": {
            "model": CFG.models.depth_model_id,
            "revision": lock["revision"],
            "source": DEPTH_NOTE,
            "identity_evidence": DEPTH_EVIDENCE,
            "upsample": "guided_filter",
            "normalization": p.depth_normalization,
        },
        "sam_preset": SAM_PRESET,
        "config": {
            "theta_deg": v.theta_deg,
            "T_mm": o.T_mm,
            "g_min_mm": o.g_min_mm,
            "edge_weight_eps": CFG.optimization.edge_weight_eps,
            "depth_normalization": p.depth_normalization,
            "max_sheets_by_thickness": CFG.max_sheets_by_thickness,
        },
        "assignment": {"method": METHOD, "scopes": list(SCOPES)},
        "environment": environment(),
        "images": images,
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
