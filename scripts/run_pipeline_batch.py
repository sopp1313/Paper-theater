#!/usr/bin/env python
"""관통 (``run_pipeline.py``) 을 data/raw 의 사진 전부에 차례로 돌린다 — 밤새 걸어 두는 용도.

    python scripts/run_pipeline_batch.py --no-print                 # 80장, 이미 끝난 사진은 건너뜀
    python scripts/run_pipeline_batch.py --no-print --force         # 끝난 사진도 다시
    python scripts/run_pipeline_batch.py --ids p054_portrait_cc0,p078_portrait_cc0 --no-print
    python scripts/run_pipeline_batch.py --dry-run                  # 무엇을 돌릴지만
    python scripts/run_pipeline_batch.py --no-print -- --no-fill-missed --no-merge-edge   # -- 뒤는 run_pipeline.py 에 그대로

사진마다 ``run_pipeline.py <id> --reuse [옵션]`` 을 **새 프로세스**로 부른다 (한 장이 죽어도 다음 장으로
간다, 모델 메모리가 쌓이지 않는다). 분할 · 깊이는 있으면 다시 쓴다 (``--reuse``).

옵션
    --no-print   인쇄 그림 단계를 끈다. E7 (지지대) · fab_pass (제조 유효성) 는 labels · assignment · z ·
                 SVG 만 쓰므로 끄면 LaMa 시간을 아낀다. 실물용 사진은 따로 인쇄까지 돌린다.
    --timeout    한 장 시간 한도 [s] (기본 1800). 넘으면 그 장을 죽이고 ``timeout`` 으로 적는다.

건너뛰기: ``pipeline_report.json`` 의 모든 단계가 ok · off 면 끝난 사진으로 본다 (``--force`` 면 다시).
중간에 죽은 장 (단계가 running · skipped 로 남음) 은 다시 돈다.
같은 옵션으로 돌렸는지는 보지 않는다 — 옵션을 바꿨으면 ``--force``. 그 장이 어떤 옵션으로 돌았는지는
``pipeline_report.json`` 의 ``options`` 에 남는다. ``run_pipeline.py`` 는 빠진 영역 채우기 · 병합 경계 조건이 기본 켬이라,
그 전 기본값 (둘 다 끔) 으로 만든 결과를 다시 내려면 위 예처럼 ``--no-fill-missed --no-merge-edge`` 를 넘긴다.

산출 (``data/out/pipeline/``, 커밋하지 않는다)
    <id>/...                관통 결과 (run_pipeline.py 그대로)
    _logs/<id>.log          그 장의 표준 출력 · 오류
    _batch/runs.csv         한 줄 = 한 장 (imageId, status, exit_code, seconds, failed_stages, n_mismatches,
                            started). 다시 돌리면 그 장의 줄만 바뀐다
상태: ok (종료 코드 0) · contract (단계는 돌았지만 계약 불일치 · 실패 단계가 있음, 종료 코드 1) ·
error (그 밖의 종료 코드) · timeout · skipped (이미 끝남).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG

OUT = CFG.data_out_dir / "pipeline"
COLUMNS = [
    "imageId",
    "status",
    "exit_code",
    "seconds",
    "failed_stages",
    "n_mismatches",
    "started",
]


def report(image_id: str) -> dict | None:
    path = OUT / image_id / "pipeline_report.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def failed_stages(rep: dict | None) -> list[str]:
    """ok · off 가 아닌 단계 (failed · 중간에 죽어 running · 앞 단계 실패로 skipped)."""
    if rep is None:
        return []
    return [
        s
        for s, r in rep.get("stages", {}).items()
        if r.get("status") not in ("ok", "off")
    ]


def done(image_id: str) -> bool:
    """모든 단계가 ok · off — run_pipeline.py 의 ``Report.ok`` 에서 계약 불일치만 뺀 것."""
    rep = report(image_id)
    return rep is not None and bool(rep.get("stages")) and not failed_stages(rep)


def load_runs(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["imageId"]: r for r in csv.DictReader(f)}


def save_runs(path: Path, runs: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for k in sorted(runs):
            w.writerow({c: runs[k].get(c, "") for c in COLUMNS})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ids", default="", help="쉼표로 구분한 사진 id (기본 data/raw/*.jpg 전부)"
    )
    ap.add_argument("--no-print", action="store_true", help="인쇄 그림 단계를 끈다")
    ap.add_argument("--force", action="store_true", help="끝난 사진도 다시 돌린다")
    ap.add_argument("--timeout", type=float, default=1800.0, help="한 장 시간 한도 [s]")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "extra", nargs="*", help="-- 뒤에 주면 run_pipeline.py 에 그대로 넘긴다"
    )
    args = ap.parse_args()

    ids = (
        [s.strip() for s in args.ids.split(",") if s.strip()]
        if args.ids
        else sorted(p.stem for p in CFG.data_raw_dir.glob("*.jpg"))
    )
    flags = ["--reuse"] + (["--no-print"] if args.no_print else []) + args.extra
    todo = [i for i in ids if args.force or not done(i)]
    print(
        f"사진 {len(ids)}장 중 돌릴 것 {len(todo)}장 (건너뜀 {len(ids) - len(todo)}) · 옵션 {' '.join(flags)}"
    )
    if args.dry_run:
        for i in todo:
            print(f"  {i}")
        return 0

    runs_path = OUT / "_batch" / "runs.csv"
    runs = load_runs(runs_path)
    for i in ids:
        if i not in todo and i not in runs:
            runs[i] = {"imageId": i, "status": "skipped"}
    (OUT / "_logs").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    for n, image_id in enumerate(todo, 1):
        started = datetime.now().astimezone().isoformat(timespec="seconds")
        log = OUT / "_logs" / f"{image_id}.log"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            image_id,
            *flags,
        ]
        t0 = time.perf_counter()
        with log.open("w", encoding="utf-8") as f:
            f.write(f"$ {' '.join(cmd)}\n[started {started}]\n")
            f.flush()
            try:
                code = subprocess.run(
                    cmd,
                    check=False,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    timeout=args.timeout,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                ).returncode
                status = {0: "ok", 1: "contract"}.get(code, "error")
            except subprocess.TimeoutExpired:
                code, status = None, "timeout"
        sec = round(time.perf_counter() - t0, 1)
        rep = report(image_id) if status != "timeout" else None
        bad = failed_stages(rep)
        runs[image_id] = {
            "imageId": image_id,
            "status": status,
            "exit_code": "" if code is None else code,
            "seconds": sec,
            "failed_stages": ";".join(bad),
            "n_mismatches": len(rep.get("mismatches", [])) if rep else "",
            "started": started,
        }
        save_runs(runs_path, runs)  # 중간에 끊겨도 여기까지는 남는다
        elapsed = time.perf_counter() - t_all
        eta = elapsed / n * (len(todo) - n)
        print(
            f"[{n}/{len(todo)}] {image_id}: {status} ({sec:.0f} s)"
            f"{' — 안 끝난 단계 ' + ', '.join(bad) if bad else ''} · 남은 시간 약 {eta / 60:.0f}분",
            flush=True,
        )

    by: dict[str, int] = {}
    for r in runs.values():
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(
        f"끝 ({(time.perf_counter() - t_all) / 60:.0f}분): "
        + " · ".join(f"{k} {v}" for k, v in sorted(by.items()))
        + f" → {runs_path}"
    )
    return 0 if all(r["status"] in ("ok", "skipped") for r in runs.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
