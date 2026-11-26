"""업로드 서버 공개용 보강 테스트 — 대기열 상한 · 정리 대상 선택 (scripts/serve.py).

정리는 data/out 아래 폴더를 지우므로 고르는 규칙이 핵심이다. 업로드 작업 id 형식 (u + 16진 12자리)
이 아닌 폴더 — data/raw 사진의 파이프라인 결과 등 — 는 아무리 오래돼도 고르지 않아야 한다.
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("serve", ROOT / "scripts" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)

HOUR = 3600.0
NOW = 1_000_000_000.0


@pytest.fixture(autouse=True)
def _fresh_jobs(tmp_path, monkeypatch):
    """작업 목록 · 폴더를 테스트마다 비운다. 실제 파이프라인은 돌리지 않는다."""
    monkeypatch.setattr(serve, "_jobs", {})
    monkeypatch.setattr(serve, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(serve, "PIPELINE_DIR", tmp_path / "pipeline")
    monkeypatch.setattr(serve, "_start", lambda *a, **k: None)  # 대기 상태로 남긴다


def _mkdir(root: Path, name: str, age_h: float) -> Path:
    d = root / name
    d.mkdir(parents=True)
    t = NOW - age_h * HOUR
    os.utime(d, (t, t))
    return d


# ---------------------------------------------------------------------------
# 대기열 상한


def test_admit_counts_only_waiting_jobs():
    a = serve.admit(2)
    b = serve.admit(2)
    assert a and b and a != b
    assert serve.JOB_RE.match(a) and serve.JOB_RE.match(b)
    assert serve.admit(2) is None  # 대기 2개 = 상한

    serve._jobs[a]["state"] = "running"  # 처리 중은 세지 않는다
    c = serve.admit(2)
    assert c is not None
    assert serve.counts() == {"running": 1, "queued": 2}
    assert serve.admit(2) is None

    for j in (b, c):
        serve._jobs[j]["state"] = "done"  # 끝난 작업도 세지 않는다
    assert serve.admit(2) is not None


def test_admit_zero_rejects_everything():
    assert serve.admit(0) is None
    assert serve._jobs == {}


def test_admit_is_atomic_under_threads():
    got: list[str | None] = []
    lock = threading.Lock()

    def go():
        r = serve.admit(3)
        with lock:
            got.append(r)

    ts = [threading.Thread(target=go) for _ in range(20)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sum(r is not None for r in got) == 3
    assert serve.counts()["queued"] == 3


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0), serve.make_handler([], max_queue=1, keep_hours=24)
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(base: str, body: bytes = b"\xff\xd8fake") -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{base}/api/jobs?name=a.jpg", data=body, method="POST"
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"{base}{path}") as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_queue_full_is_503_with_korean_error(server):
    code, doc = _post(server)
    assert code == 202 and serve.JOB_RE.match(doc["id"])
    assert (serve.UPLOAD_DIR / doc["id"] / f"{doc['id']}.jpg").is_file()

    code, doc2 = _post(server)
    assert code == 503
    assert doc2 == {"error": serve.QUEUE_FULL}
    assert len(list(serve.UPLOAD_DIR.iterdir())) == 1  # 거절한 사진은 저장하지 않는다

    # 기존 API 는 그대로
    code, st = _get(server, f"/api/jobs/{doc['id']}")
    assert code == 200 and st["status"] == "queued"


def test_http_status(server):
    assert _get(server, "/api/status") == (
        200,
        {"running": 0, "queued": 0, "maxQueue": 1, "keepHours": 24, "workers": 1},
    )
    _post(server)
    assert _get(server, "/api/status")[1]["queued"] == 1


# ---------------------------------------------------------------------------
# 정리 대상 선택


def test_stale_selects_only_old_upload_job_dirs(tmp_path):
    up, pipe = tmp_path / "uploads", tmp_path / "pipeline"
    old_up = _mkdir(up, "u0123456789ab", 30)
    old_pipe = _mkdir(pipe, "u0123456789ab", 25)
    _mkdir(pipe, "ufedcba987654", 1)  # 최근
    # 형식이 다르면 아무리 오래돼도 고르지 않는다
    for name in (
        "p054_portrait_cc0",  # data/raw 사진 결과
        "u0123456789a",  # 11자리
        "u0123456789abc",  # 13자리
        "U00000000000c",  # 대문자 U
        "u00000000000D",  # 대문자 16진
        "u0123456789ag",  # 16진 아님
        "x0123456789ab",
        "u0123456789ab.bak",
        "u0123456789ab_old",
    ):
        _mkdir(pipe, name, 1000)
    f = pipe / "u00000000000f"  # 같은 형식이라도 파일은 고르지 않는다
    f.write_text("x")
    os.utime(f, (NOW - 1000 * HOUR,) * 2)

    got = serve.stale_job_dirs([up, pipe], 24 * HOUR, NOW)
    assert got == [old_up, old_pipe]


def test_stale_skips_active_jobs_and_missing_roots(tmp_path):
    pipe = tmp_path / "pipeline"
    _mkdir(pipe, "u111111111111", 48)
    keep = _mkdir(pipe, "u222222222222", 48)
    got = serve.stale_job_dirs(
        [tmp_path / "nope", pipe], 24 * HOUR, NOW, active={"u111111111111"}
    )
    assert got == [keep]


def test_cleanup_removes_dirs_and_forgets_finished_jobs(tmp_path):
    up = serve.UPLOAD_DIR
    pipe = serve.PIPELINE_DIR
    t = time.time() - 48 * HOUR
    for root in (up, pipe):
        for name in ("u0000000000aa", "u0000000000bb", "p001_landscape_cc0"):
            (root / name).mkdir(parents=True)
            os.utime(root / name, (t, t))
    serve._jobs["u0000000000aa"] = {"state": "done", "error": None}
    serve._jobs["u0000000000bb"] = {"state": "running", "error": None}

    gone = serve.cleanup(24)
    assert sorted(d.name for d in gone) == ["u0000000000aa", "u0000000000aa"]
    for root in (up, pipe):
        assert sorted(p.name for p in root.iterdir()) == [
            "p001_landscape_cc0",
            "u0000000000bb",
        ]
    assert list(serve._jobs) == ["u0000000000bb"]

    assert serve.cleanup(0) == []  # 0 이면 끈다


# ---------------------------------------------------------------------------
# 동시 실행 (--workers)


def test_threads_per_job_splits_cores():
    assert serve.threads_per_job(1, cpus=8) == 8
    assert serve.threads_per_job(2, cpus=8) == 4
    assert serve.threads_per_job(3, cpus=2) == 1  # 최소 1


def test_env_sets_thread_limits_only_when_parallel(monkeypatch):
    for k in serve._THREAD_VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(serve, "_workers", 1)
    assert not any(k in serve._env() for k in serve._THREAD_VARS)
    monkeypatch.setattr(serve, "_workers", 2)
    monkeypatch.setattr(serve.os, "cpu_count", lambda: 8)
    env = serve._env()
    assert all(env[k] == "4" for k in serve._THREAD_VARS)


def test_workers_two_runs_two_jobs_at_once(tmp_path, monkeypatch):
    """--workers 2 면 두 작업이 동시에 running 이 되고, 세 번째는 기다린다."""
    serve.configure_workers(2)
    try:
        gate = threading.Event()
        started = []

        def fake_run(cmd, cwd, stdout, stderr, env):
            started.append(cmd)
            gate.wait(5)
            out = serve.PIPELINE_DIR / Path(cmd[2]).stem
            (out / "index.json").write_text("{}")
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(serve.subprocess, "run", fake_run)
        ids = []
        for _ in range(3):
            j = serve.admit(5)
            ids.append(j)
            photo = tmp_path / f"{j}.jpg"
            photo.write_bytes(b"x")
            threading.Thread(target=serve._run_one, args=(j, photo, []), daemon=True).start()
        for _ in range(100):
            if serve.counts()["running"] == 2:
                break
            time.sleep(0.02)
        assert serve.counts() == {"running": 2, "queued": 1}
        gate.set()
        for _ in range(200):
            if all(serve._jobs[j]["state"] == "done" for j in ids):
                break
            time.sleep(0.02)
        assert all(serve._jobs[j]["state"] == "done" for j in ids)
    finally:
        serve.configure_workers(1)


def test_configure_workers_rejects_zero():
    with pytest.raises(ValueError):
        serve.configure_workers(0)


# ---------------------------------------------------------------------------
# 다시 돌리기 (웹 세부 조절)

PARAMS = {"thetaDeg": 25, "gapMm": 8.5, "k": None, "lambda": {"d": 1, "s": 1.4, "c": 0.9, "w": 1}}


def test_parse_params_accepts_slider_values():
    p, err = serve.parse_params({**PARAMS, "k": 4})
    assert err is None
    assert p == {
        "thetaDeg": 25.0,
        "gapMm": 8.5,
        "k": 4,
        "lambda": {"d": 1.0, "s": 1.4, "c": 0.9, "w": 1.0},
    }
    assert serve.parse_params(PARAMS)[0]["k"] is None  # null = K 를 고른다


@pytest.mark.parametrize(
    "bad",
    [
        {**PARAMS, "thetaDeg": 90},  # tan 이 터진다
        {**PARAMS, "gapMm": 1},
        {**PARAMS, "k": 2.5},
        {**PARAMS, "k": 0},
        {**PARAMS, "k": True},
        {**PARAMS, "lambda": {"d": 1, "s": 1, "c": 1}},  # w 없음
        {**PARAMS, "lambda": {"d": -0.1, "s": 1, "c": 1, "w": 1}},
        {**PARAMS, "gapMm": "8"},
        [],
    ],
)
def test_parse_params_rejects_out_of_range(bad):
    p, err = serve.parse_params(bad)
    assert p is None and err


def test_params_env_scales_lambda_by_config_default():
    p, _ = serve.parse_params(PARAMS)
    env = serve.params_env(p)
    base = serve.OptimizationSpec()
    assert float(env["PT_THETA_DEG"]) == 25.0
    assert float(env["PT_GSTAR_MM"]) == 8.5
    assert float(env["PT_LAMBDA_D"]) == pytest.approx(base.depth_distortion_weight)
    assert float(env["PT_LAMBDA_S"]) == pytest.approx(1.4 * base.seam_weight)
    assert float(env["PT_LAMBDA_C"]) == pytest.approx(0.9 * base.support_weight)
    assert serve.params_args(p) == ["--reuse"]
    assert serve.params_args({**p, "k": 3}) == ["--reuse", "--k", "3"]


def _post_json(base: str, path: str, doc) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{base}{path}", data=json.dumps(doc).encode(), method="POST"
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_rerun_copies_photo_and_caches(server, monkeypatch):
    started = []
    monkeypatch.setattr(serve, "_start", lambda *a: started.append(a))
    src = "u" + "a" * 12
    (serve.UPLOAD_DIR / src).mkdir(parents=True)
    (serve.UPLOAD_DIR / src / f"{src}.png").write_bytes(b"photo")
    (serve.PIPELINE_DIR / src).mkdir(parents=True)
    (serve.PIPELINE_DIR / src / "depth.npz").write_bytes(b"d")
    (serve.PIPELINE_DIR / src / "labels_raw_fill.npy").write_bytes(b"l")
    (serve.PIPELINE_DIR / src / "labels.npy").write_bytes(b"x")  # 설정에 따라 바뀌는 것은 복사하지 않는다

    code, doc = _post_json(server, f"/api/jobs/{src}/rerun", {**PARAMS, "k": 3})
    assert code == 202
    new = doc["id"]
    assert serve.JOB_RE.match(new) and new != src
    assert (serve.UPLOAD_DIR / new / f"{new}.png").read_bytes() == b"photo"
    assert sorted(p.name for p in (serve.PIPELINE_DIR / new).iterdir()) == [
        "depth.npz",
        "labels_raw_fill.npy",
    ]
    (job_id, photo, extra, _keep, env), = started
    assert job_id == new and photo.stem == new
    assert extra == ["--reuse", "--k", "3"]
    assert float(env["PT_GSTAR_MM"]) == 8.5
    assert serve._jobs[new]["state"] == "queued"


def test_http_rerun_errors(server):
    gone = "u" + "b" * 12
    assert _post_json(server, f"/api/jobs/{gone}/rerun", PARAMS) == (410, {"error": serve.PHOTO_GONE})
    code, doc = _post_json(server, f"/api/jobs/{gone}/rerun", {**PARAMS, "gapMm": 99})
    assert code == 400 and "gapMm" in doc["error"]
    assert _post_json(server, "/api/jobs/nope/rerun", PARAMS)[0] == 404
    assert serve._jobs == {}  # 거절한 요청은 대기열에 올리지 않는다
