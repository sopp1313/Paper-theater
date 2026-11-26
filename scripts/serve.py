#!/usr/bin/env python
"""웹 뷰어용 서버 — 사진 업로드 → ``run_pipeline.py`` 실행 → 진행 상태 · 결과 파일 (J6-8).

    python scripts/serve.py                     # http://127.0.0.1:8000
    python scripts/serve.py --port 8001 --print-inpainter telea
    python scripts/serve.py --max-queue 3 --keep-hours 24     # 공개 서버 (deploy/paper-theater.service)
    python scripts/serve.py --max-queue 5       # 대기 작업은 5개까지, 그다음 업로드는 503
    python scripts/serve.py --workers 2         # 파이프라인을 동시에 2개까지 돌린다

의존성 없이 표준 라이브러리만 쓴다. 파이프라인은 기본으로 한 번에 하나씩 돈다 (나머지는 줄을 선다).
작업마다 run_pipeline.py 가 따로 떠서 SAM · Depth · LaMa 를 각자 메모리에 올리므로, ``--workers N`` 으로
동시 실행을 늘리면 메모리도 대략 N 배 든다. N > 1 이면 CPU 스레드를 작업마다 (코어 수 / N) 개로 나눠
작업끼리 코어를 다투지 않게 한다 (OMP_NUM_THREADS 등).
기본 주소는 127.0.0.1 이다. 공개 배포에서는 Caddy 가 HTTPS 로 받아 ``/api/*`` 만 여기로 넘긴다 (docs/deploy.md).

공개용 제한
    대기열 상한 ``--max-queue`` (기본 3): 기다리는 작업 (queued) 이 상한만큼 있으면 POST 가 503 + 한국어 error.
                                           처리 중인 작업은 세지 않는다.
    동시 실행 ``--workers`` (기본 1)       : 동시에 도는 run_pipeline 수.
    결과 정리 ``--keep-hours`` (기본 0 = 지우지 않는다. 공개 서버 유닛은 24): 0 보다 크면 서버를 시작할 때와
                                           작업이 끝날 때마다
                                           ``data/out/uploads`` · ``data/out/pipeline`` 에서 이름이 업로드 작업 id
                                           (``u`` + 16진 12자리) 인 폴더 중 마지막 수정이 그보다 오래된 것을 지운다.
                                           대기 · 처리 중인 작업과 다른 이름의 폴더 (data/raw 사진의 결과 등) 는 건드리지 않는다.

작업 목록은 메모리에만 있다. 서버를 다시 시작하면 대기 · 처리 중이던 작업은 사라진다 (돌던 run_pipeline 도
함께 끝난다). 이미 끝난 작업은 결과 폴더가 남아 있는 동안 ``pipeline_report.json`` 으로 다시 읽힌다.

API
    POST /api/jobs?name=<파일명>       요청 본문 = 사진 바이트 (jpg · png). → {"id": ...}
                                       대기(queued) 작업이 --max-queue 개 이상이면 503 {"error": ...}
    POST /api/jobs/<id>/rerun          요청 본문 = 설정 JSON {thetaDeg, gapMm, k, lambda: {d, s, c, w}} → {"id": 새 작업}
                                       같은 사진을 그 설정으로 다시 돌린다 (웹 세부 조절). 범위는 PARAM_RANGES,
                                       k 가 null 이면 K 를 고르고 λ 는 config 기본값에 곱하는 배율이다.
                                       설정은 분할 · 깊이에 영향이 없어서 그 결과를 새 작업 폴더로 복사해 다시 쓴다
                                       (--reuse). 원본 사진이 정리돼 없으면 410, 대기열이 꽉 차면 503
    GET  /api/jobs/<id>                {status, stages: {단계: {status, seconds}}, current, mismatches, error}
                                       status: queued · running · done · failed
    GET  /api/jobs/<id>/files/<파일>    index.json · graph.json · centroids.json · photo.jpg · assign.json · place.json · validity.json ·
                                       params.json · sheet_NN.svg · base.svg · top.svg · side_wall.svg · print_NN.png · print_ready.pdf
    GET  /api/jobs/<id>/download.zip   절단 SVG + 인쇄 PNG + print_ready.pdf 묶음
    GET  /api/status                   {running, queued, maxQueue, keepHours, workers} — 지금 처리 · 대기 중인 작업 수
                                       (deploy/update.sh 가 재시작 전에 확인한다)

작업 폴더: 사진 ``data/out/uploads/<id>/<id>.<ext>``, 결과 ``data/out/pipeline/<id>/`` (커밋하지 않는다).
웹 개발 서버 (``npm run dev`` in web/) 는 ``/api`` 를 이 서버로 넘긴다 (web/vite.config.ts).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG, OptimizationSpec

PIPELINE_DIR = CFG.data_out_dir / "pipeline"
UPLOAD_DIR = CFG.data_out_dir / "uploads"
MAX_UPLOAD = 30 * 1024 * 1024
MAX_PARAMS = 4096
PHOTO_EXTS = {".jpg", ".jpeg", ".png"}
JOB_RE = re.compile(r"^u[0-9a-f]{12}$")
FILE_RE = re.compile(
    r"^(index|graph|centroids|assign|place|validity|params|pipeline_report)\.json$|^sheet_\d+\.svg$"
    r"|^(base|top|side_wall)\.svg$|^print_\d+\.png$|^photo\.jpg$|^print_ready\.pdf$"
)
TYPES = {
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".pdf": "application/pdf",
}

QUEUE_FULL = "지금은 기다리는 사진이 많아요. 몇 분 뒤에 다시 올려 주세요."
PHOTO_GONE = "원본 사진이 지워져서 다시 돌릴 수 없어요. 사진을 새로 올려 주세요."

# 다시 돌리기 설정의 허용 범위 (웹 세부 조절 슬라이더와 같다). λ 는 config 기본값에 곱하는 배율
PARAM_RANGES = {
    "thetaDeg": (5.0, 45.0),
    "gapMm": (2 * CFG.output.g_min_mm, 15.0),  # 시트 하나 건너뛰는 가림 쌍 (2·g_min) 은 놓일 수 있게
    "k": (1, CFG.max_sheets_by_thickness),
    "lambda": (0.0, 2.0),
}
LAMBDA_ENV = {  # 슬라이더 키 → (환경변수, OptimizationSpec 필드). config._load_overrides 가 읽는다
    "d": ("PT_LAMBDA_D", "depth_distortion_weight"),
    "s": ("PT_LAMBDA_S", "seam_weight"),
    "c": ("PT_LAMBDA_C", "support_weight"),
    "w": ("PT_LAMBDA_W", "min_width_weight"),
}
# 설정이 바꾸지 않는 단계 (분할 · 깊이) 의 캐시. 다시 돌릴 때 새 작업 폴더로 복사하고 --reuse 로 읽힌다
REUSE_FILES = ("labels_raw_fill.npy", "labels_raw.npy", "depth.npz")

_run_slots = threading.BoundedSemaphore(1)  # 동시에 도는 파이프라인 수 (--workers, configure_workers)
_workers = 1
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_jobs_lock = threading.Lock()  # _jobs 를 읽고 쓰는 쪽 (대기열 상한 검사와 등록을 한 번에)
_jobs: dict[str, dict] = {}  # id → {"state": queued|running|done|failed, "error": str|None}


def configure_workers(n: int) -> None:
    """동시 실행 수를 정한다. 서버를 띄우기 전에 한 번 부른다."""
    global _run_slots, _workers
    if n < 1:
        raise ValueError("workers 는 1 이상")
    _workers = n
    _run_slots = threading.BoundedSemaphore(n)


def threads_per_job(workers: int, cpus: int | None = None) -> int:
    """작업 하나가 쓸 CPU 스레드 수 = 코어 수 / 동시 실행 수 (최소 1)."""
    cpus = cpus or os.cpu_count() or 1
    return max(1, cpus // max(1, workers))


def _env(overrides: dict[str, str] | None = None) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    if _workers > 1:  # 1 이면 지금까지처럼 라이브러리 기본값 (코어 전부) 을 쓴다
        n = str(threads_per_job(_workers))
        for k in _THREAD_VARS:
            env.setdefault(k, n)
    env.update(overrides or {})
    return env


def parse_params(doc) -> tuple[dict | None, str | None]:
    """다시 돌리기 설정 JSON 을 검사한다. (정리한 설정, None) 또는 (None, 한국어 오류)."""
    if not isinstance(doc, dict):
        return None, "설정은 JSON 객체여야 해요"

    def number(v, lo, hi, name, integer=False):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise TypeError(f"{name} 는 숫자여야 해요")
        if integer and v != int(v):
            raise ValueError(f"{name} 는 정수여야 해요")
        if not lo <= v <= hi:
            raise ValueError(f"{name} 는 {lo:g} ~ {hi:g} 사이여야 해요")
        return int(v) if integer else float(v)

    try:
        out = {
            "thetaDeg": number(doc.get("thetaDeg"), *PARAM_RANGES["thetaDeg"], "thetaDeg"),
            "gapMm": number(doc.get("gapMm"), *PARAM_RANGES["gapMm"], "gapMm"),
            "k": None
            if doc.get("k") is None
            else number(doc["k"], *PARAM_RANGES["k"], "k", integer=True),
        }
        lam = doc.get("lambda")
        if not isinstance(lam, dict):
            raise TypeError("lambda 는 {d, s, c, w} 객체여야 해요")
        out["lambda"] = {
            key: number(lam.get(key), *PARAM_RANGES["lambda"], f"lambda.{key}")
            for key in LAMBDA_ENV
        }
    except (TypeError, ValueError) as e:
        return None, str(e)
    return out, None


def params_env(params: dict) -> dict[str, str]:
    """설정 → run_pipeline 환경변수 (config._load_overrides). λ 배율은 기본값을 곱해 절댓값으로 넘긴다."""
    base = OptimizationSpec()
    env = {"PT_THETA_DEG": repr(params["thetaDeg"]), "PT_GSTAR_MM": repr(params["gapMm"])}
    for key, (var, name) in LAMBDA_ENV.items():
        env[var] = repr(params["lambda"][key] * getattr(base, name))
    return env


def params_args(params: dict) -> list[str]:
    """설정 → run_pipeline 인자. 분할 · 깊이는 복사해 둔 캐시를 다시 쓴다."""
    return ["--reuse", *([] if params["k"] is None else ["--k", str(params["k"])])]


def source_photo(job_id: str) -> Path | None:
    """작업의 원본 사진 ``uploads/<id>/<id>.<ext>``. 정리돼 없으면 None."""
    d = UPLOAD_DIR / job_id
    for ext in sorted(PHOTO_EXTS):
        if (d / f"{job_id}{ext}").is_file():
            return d / f"{job_id}{ext}"
    return None


def prepare_rerun(src_id: str, job_id: str) -> Path:
    """새 작업 폴더에 원본 사진과 분할 · 깊이 캐시를 복사한다. 새 사진 경로를 돌려준다.

    run_pipeline 은 사진 이름 (stem) 을 결과 폴더 이름으로 쓰므로 사진도 새 id 로 복사한다.
    """
    src = source_photo(src_id)
    if src is None:
        raise FileNotFoundError(src_id)
    d = UPLOAD_DIR / job_id
    d.mkdir(parents=True)
    photo = d / f"{job_id}{src.suffix}"
    shutil.copyfile(src, photo)
    out = PIPELINE_DIR / job_id
    out.mkdir(parents=True, exist_ok=True)
    for name in REUSE_FILES:
        if (PIPELINE_DIR / src_id / name).is_file():
            shutil.copyfile(PIPELINE_DIR / src_id / name, out / name)
    return photo


def counts() -> dict[str, int]:
    """대기 · 처리 중인 작업 수."""
    with _jobs_lock:
        states = [j["state"] for j in _jobs.values()]
    return {"running": states.count("running"), "queued": states.count("queued")}


def admit(max_queue: int) -> str | None:
    """대기열에 자리가 있으면 새 작업 id 를 ``queued`` 로 등록해 돌려준다. 꽉 찼으면 None.

    상한은 기다리는 작업 (queued) 수다. 처리 중인 하나는 세지 않는다.
    """
    with _jobs_lock:
        waiting = sum(j["state"] == "queued" for j in _jobs.values())
        if waiting >= max_queue:
            return None
        job_id = "u" + secrets.token_hex(6)
        _jobs[job_id] = {"state": "queued", "error": None}
        return job_id


def stale_job_dirs(
    roots: Iterable[Path], keep_seconds: float, now: float, active: Iterable[str] = ()
) -> list[Path]:
    """지울 업로드 작업 폴더. 이름이 ``JOB_RE`` (u + 16진 12자리) 인 폴더만 본다.

    마지막 수정이 ``keep_seconds`` 보다 오래됐고 ``active`` (대기 · 처리 중 id) 가 아닌 것.
    심볼릭 링크 · 파일 · 다른 이름은 고르지 않는다.
    """
    active = set(active)
    out = []
    for root in roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not JOB_RE.match(d.name) or d.name in active:
                continue
            if d.is_symlink() or not d.is_dir():
                continue
            if now - d.stat().st_mtime > keep_seconds:
                out.append(d)
    return out


def cleanup(keep_hours: float) -> list[Path]:
    """오래된 업로드 작업 폴더를 지우고, 지운 작업은 메모리 목록에서도 뺀다. ``keep_hours <= 0`` 이면 끈다."""
    if keep_hours <= 0:
        return []
    with _jobs_lock:
        active = {i for i, j in _jobs.items() if j["state"] in ("queued", "running")}
    gone = stale_job_dirs((UPLOAD_DIR, PIPELINE_DIR), keep_hours * 3600, time.time(), active)
    for d in gone:
        shutil.rmtree(d, ignore_errors=True)
    with _jobs_lock:
        for d in gone:
            if _jobs.get(d.name, {}).get("state") in ("done", "failed"):
                del _jobs[d.name]
    if gone:
        print(f"정리: {keep_hours:g} 시간 지난 작업 폴더 {len(gone)}개를 지웠다", flush=True)
    return gone


def _run_job(
    job_id: str,
    photo: Path,
    extra: list[str],
    keep_hours: float = 0,
    env: dict[str, str] | None = None,
) -> None:
    try:
        _run_one(job_id, photo, extra, env)
    finally:
        cleanup(keep_hours)


def _run_one(
    job_id: str, photo: Path, extra: list[str], env: dict[str, str] | None = None
) -> None:
    with _run_slots:
        with _jobs_lock:
            _jobs[job_id]["state"] = "running"
        cmd = [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), str(photo), *extra]
        out = PIPELINE_DIR / job_id
        out.mkdir(parents=True, exist_ok=True)
        with (out / "run.log").open("w", encoding="utf-8") as f:
            code = subprocess.run(
                cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=_env(env)
            ).returncode
        # 종료 코드 1 은 계약 불일치가 있다는 뜻이다. 결과 파일이 있으면 보여 준다.
        done = (out / "index.json").is_file()
        with _jobs_lock:
            _jobs[job_id]["state"] = "done" if done else "failed"
            _jobs[job_id]["error"] = (
                None if done else f"파이프라인이 중간에 멈췄다 (종료 코드 {code})"
            )


def _start(
    job_id: str,
    photo: Path,
    extra: list[str],
    keep_hours: float,
    env: dict[str, str] | None = None,
) -> None:
    threading.Thread(
        target=_run_job, args=(job_id, photo, extra, keep_hours, env), daemon=True
    ).start()


def _status(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    out = PIPELINE_DIR / job_id
    if job is None and not (out / "pipeline_report.json").is_file():
        return None
    stages, mismatches = {}, []
    try:
        doc = json.loads((out / "pipeline_report.json").read_text(encoding="utf-8"))
        stages, mismatches = doc["stages"], doc["mismatches"]
    except (OSError, ValueError, KeyError):  # 아직 없거나 쓰는 도중 — 다음 폴링에 맞는다
        pass
    current = next((s for s, r in stages.items() if r.get("status") == "running"), None)
    if job is not None:
        state = job["state"]
    else:
        state = "done" if (out / "index.json").is_file() else "failed"
    failed = [s for s, r in stages.items() if r.get("status") == "failed"]
    error = (job or {}).get("error")
    if error is None and failed:
        error = f"{failed[0]} 단계 실패: {stages[failed[0]].get('error')}"
    return {
        "id": job_id,
        "status": state,
        "current": current,
        "stages": {
            s: {"status": r["status"], "seconds": r.get("seconds")} for s, r in stages.items()
        },
        "mismatches": mismatches,
        "error": error,
    }


def make_handler(extra: list[str], max_queue: int = 3, keep_hours: float = 0, workers: int = 1):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype="application/json", headers=None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, doc: dict) -> None:
            self._send(code, json.dumps(doc, ensure_ascii=False).encode("utf-8"))

        def _rerun(self, src_id: str) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_PARAMS:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "설정 JSON 이 비었거나 너무 커요"})
            try:
                doc = json.loads(self.rfile.read(n))
            except ValueError:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "설정이 JSON 이 아니에요"})
            params, err = parse_params(doc)
            if err:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": err})
            if source_photo(src_id) is None:
                return self._json(HTTPStatus.GONE, {"error": PHOTO_GONE})
            job_id = admit(max_queue)
            if job_id is None:
                return self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": QUEUE_FULL})
            try:
                photo = prepare_rerun(src_id, job_id)
            except OSError:  # 그 사이 정리됐거나 디스크 문제 — 등록을 되돌린다
                with _jobs_lock:
                    _jobs.pop(job_id, None)
                return self._json(HTTPStatus.GONE, {"error": PHOTO_GONE})
            _start(job_id, photo, [*extra, *params_args(params)], keep_hours, params_env(params))
            self._json(HTTPStatus.ACCEPTED, {"id": job_id})

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            parts = url.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "rerun":
                if not JOB_RE.match(parts[2]):
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "없는 작업"})
                return self._rerun(parts[2])
            if url.path != "/api/jobs":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "없는 경로"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"사진은 1 B ~ {MAX_UPLOAD >> 20} MB"},
                )
            name = parse_qs(url.query).get("name", ["photo.jpg"])[0]
            ext = Path(name).suffix.lower()
            if ext not in PHOTO_EXTS:
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "jpg · png 만 받는다"})
            data = self.rfile.read(n)
            job_id = admit(max_queue)
            if job_id is None:
                return self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": QUEUE_FULL})
            try:
                d = UPLOAD_DIR / job_id
                d.mkdir(parents=True)
                photo = d / f"{job_id}{ext}"
                photo.write_bytes(data)
            except OSError:
                with _jobs_lock:
                    _jobs.pop(job_id, None)
                raise
            _start(job_id, photo, extra, keep_hours)
            self._json(HTTPStatus.ACCEPTED, {"id": job_id})

        def do_GET(self) -> None:  # noqa: N802
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts == ["api", "status"]:
                return self._json(
                    HTTPStatus.OK,
                    {
                        **counts(),
                        "maxQueue": max_queue,
                        "keepHours": keep_hours,
                        "workers": workers,
                    },
                )
            if len(parts) < 3 or parts[:2] != ["api", "jobs"] or not JOB_RE.match(parts[2]):
                return self._json(HTTPStatus.NOT_FOUND, {"error": "없는 경로"})
            job_id = parts[2]
            st = _status(job_id)
            if st is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "없는 작업"})
            if len(parts) == 3:
                return self._json(HTTPStatus.OK, st)
            out = PIPELINE_DIR / job_id
            if len(parts) == 5 and parts[3] == "files" and FILE_RE.match(parts[4]):
                f = out / parts[4]
                if not f.is_file():
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "아직 없는 파일"})
                return self._send(HTTPStatus.OK, f.read_bytes(), TYPES[f.suffix])
            if len(parts) == 4 and parts[3] == "download.zip":
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for f in sorted(out.iterdir()):
                        if FILE_RE.match(f.name) and f.name != "pipeline_report.json":
                            z.write(f, f.name)
                return self._send(
                    HTTPStatus.OK,
                    buf.getvalue(),
                    "application/zip",
                    {"Content-Disposition": f'attachment; filename="{job_id}.zip"'},
                )
            self._json(HTTPStatus.NOT_FOUND, {"error": "없는 경로"})

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--print-inpainter",
        choices=["lama", "telea", "none"],
        default="lama",
        help="run_pipeline.py 의 인쇄 띠 인페인터 (기본 lama, 가중치 없는 상자는 telea)",
    )
    ap.add_argument(
        "--max-queue",
        type=int,
        default=3,
        help="기다릴 수 있는 작업 수 (처리 중인 작업 제외). 꽉 차면 POST 가 503 (기본 %(default)s)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="파이프라인을 동시에 몇 개까지 돌릴지. 늘리면 메모리도 그만큼 든다 (기본 %(default)s)",
    )
    ap.add_argument(
        "--keep-hours",
        type=float,
        default=0.0,
        help="업로드 작업 폴더를 이 시간 뒤에 지운다. 0 이면 지우지 않는다"
        " (기본 %(default)g = 지우지 않음, 공개 서버 유닛은 24)",
    )
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers 는 1 이상")
    configure_workers(args.workers)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cleanup(args.keep_hours)
    handler = make_handler(
        ["--print-inpainter", args.print_inpainter], args.max_queue, args.keep_hours, args.workers
    )
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    keep = f"{args.keep_hours:g} 시간" if args.keep_hours > 0 else "지우지 않음"
    print(
        f"http://{args.host}:{args.port}  (업로드 → run_pipeline.py, 동시 {args.workers}개"
        f" · 작업당 스레드 {threads_per_job(args.workers) if args.workers > 1 else '기본'},"
        f" 대기 상한 {args.max_queue},"
        f" 결과 보관 {keep})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
