#!/usr/bin/env python
"""웹 뷰어용 서버 — 사진 업로드 → ``run_pipeline.py`` 실행 → 진행 상태 · 결과 파일 (J6-8).

    python scripts/serve.py                     # http://127.0.0.1:8000
    python scripts/serve.py --port 8001 --print-inpainter telea

의존성 없이 표준 라이브러리만 쓴다. 파이프라인은 한 번에 하나씩 돈다 (모델 메모리 때문에, 나머지는 줄을 선다).

API
    POST /api/jobs?name=<파일명>       요청 본문 = 사진 바이트 (jpg · png). → {"id": ...}
    GET  /api/jobs/<id>                {status, stages: {단계: {status, seconds}}, current, mismatches, error}
                                       status: queued · running · done · failed
    GET  /api/jobs/<id>/files/<파일>    index.json · graph.json · centroids.json · photo.jpg · assign.json · place.json · validity.json ·
                                       sheet_NN.svg · base.svg · side_wall.svg · print_NN.png
    GET  /api/jobs/<id>/download.zip   절단 SVG + 인쇄 PNG 묶음

작업 폴더: 사진 ``data/out/uploads/<id>/<id>.<ext>``, 결과 ``data/out/pipeline/<id>/`` (커밋하지 않는다).
웹 개발 서버 (``npm run dev`` in web/) 는 ``/api`` 를 이 서버로 넘긴다 (web/vite.config.ts).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG

PIPELINE_DIR = CFG.data_out_dir / "pipeline"
UPLOAD_DIR = CFG.data_out_dir / "uploads"
MAX_UPLOAD = 30 * 1024 * 1024
PHOTO_EXTS = {".jpg", ".jpeg", ".png"}
JOB_RE = re.compile(r"^u[0-9a-f]{12}$")
FILE_RE = re.compile(
    r"^(index|graph|centroids|assign|place|validity|pipeline_report)\.json$|^sheet_\d+\.svg$"
    r"|^(base|side_wall)\.svg$|^print_\d+\.png$|^photo\.jpg$"
)
TYPES = {
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}

_run_lock = threading.Lock()  # 파이프라인은 한 번에 하나
_jobs: dict[str, dict] = {}  # id → {"state": queued|running|done|failed, "error": str|None}


def _env() -> dict:
    return {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}


def _run_job(job_id: str, photo: Path, extra: list[str]) -> None:
    with _run_lock:
        _jobs[job_id]["state"] = "running"
        cmd = [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), str(photo), *extra]
        out = PIPELINE_DIR / job_id
        out.mkdir(parents=True, exist_ok=True)
        with (out / "run.log").open("w", encoding="utf-8") as f:
            code = subprocess.run(
                cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=_env()
            ).returncode
        # 종료 코드 1 은 계약 불일치가 있다는 뜻이다. 결과 파일이 있으면 보여 준다.
        done = (out / "index.json").is_file()
        _jobs[job_id]["state"] = "done" if done else "failed"
        _jobs[job_id]["error"] = None if done else f"파이프라인이 중간에 멈췄다 (종료 코드 {code})"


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


def make_handler(extra: list[str]):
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

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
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
            job_id = "u" + secrets.token_hex(6)
            d = UPLOAD_DIR / job_id
            d.mkdir(parents=True)
            photo = d / f"{job_id}{ext}"
            photo.write_bytes(data)
            _jobs[job_id] = {"state": "queued", "error": None}
            threading.Thread(target=_run_job, args=(job_id, photo, extra), daemon=True).start()
            self._json(HTTPStatus.ACCEPTED, {"id": job_id})

        def do_GET(self) -> None:  # noqa: N802
            parts = urlparse(self.path).path.strip("/").split("/")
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
    args = ap.parse_args()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    handler = make_handler(["--print-inpainter", args.print_inpainter])
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"http://{args.host}:{args.port}  (업로드 → run_pipeline.py)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
