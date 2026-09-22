#!/usr/bin/env python
"""모델 가중치를 ``models/`` 로 내려받는다 (0-11c).

    python scripts/download_weights.py            받고 해시 검증
    python scripts/download_weights.py --pin      받고 해시를 잠금 파일에 기록
    python scripts/download_weights.py --verify    받지 않고 이미 있는 것만 검증
    python scripts/download_weights.py --only sam_vit_b

왜 잠금 파일을 쓰는가
--------------------
3인이 서로 다른 체크포인트를 쓰면 분할 결과가 달라져 지표 비교가
무의미해진다 (0-11b). URL만 적어두면 상류가 파일을 바꿔도 알 수 없으므로
``scripts/weights.lock.json`` 에 해시를 고정한다.

처음 한 번은 누군가 ``--pin`` 으로 해시를 기록해 커밋해야 한다. 그 전까지
SAM은 파일명에 박힌 앞 6자리(``sam_vit_b_01ec64`` → ``01ec64``)만 검증한다.
이것도 검증이지만 충돌 저항은 없으므로, 3주차 스키마 동결과 함께 전체
해시를 고정하는 것을 목표로 한다.

가중치는 Git에 올리지 않는다 (README 규칙 1). Drive에도 올리지 않는다.
각자 이 스크립트로 받는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LOCK_PATH = ROOT / "scripts" / "weights.lock.json"
MODELS_DIR = ROOT / "models"
CHUNK = 1 << 20


# ---------------------------------------------------------------------------


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _fail(msg: str) -> None:
    print(f"\n[실패] {msg}", file=sys.stderr, flush=True)


def load_lock() -> dict[str, Any]:
    if not LOCK_PATH.exists():
        raise SystemExit(f"잠금 파일이 없다: {LOCK_PATH}")
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def save_lock(lock: dict[str, Any]) -> None:
    LOCK_PATH.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log(f"  잠금 파일 갱신: {LOCK_PATH.relative_to(ROOT).as_posix()}")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# ---------------------------------------------------------------------------
# URL 방식 (SAM)
# ---------------------------------------------------------------------------


def download_url(url: str, dest: Path) -> None:
    """진행률을 보여주며 내려받는다. 중간에 끊기면 부분 파일을 지운다."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    _log(f"  다운로드: {url}")
    try:
        with urllib.request.urlopen(url) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            with open(tmp, "wb") as f:
                while block := resp.read(CHUNK):
                    f.write(block)
                    got += len(block)
                    if total:
                        pct = got / total * 100
                        print(
                            f"\r    {human(got)} / {human(total)} ({pct:5.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(f"\r    {human(got)}", end="", flush=True)
            print()
    except (urllib.error.URLError, OSError) as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"다운로드 실패: {e}\n"
            "  기관 네트워크나 프록시가 호스트를 막는 경우가 있다. "
            "다른 네트워크에서 받아 models/ 에 직접 두고 --verify 로 검증해도 된다."
        ) from e
    shutil.move(str(tmp), str(dest))


def handle_url_entry(name: str, entry: dict[str, Any], *, pin: bool, verify_only: bool) -> bool:
    dest = MODELS_DIR / entry["filename"]
    expected = entry.get("sha256")
    md5_prefix = entry.get("md5_prefix")

    if not dest.exists():
        if verify_only:
            _fail(f"{name}: 파일이 없다 ({dest.relative_to(ROOT).as_posix()})")
            return False
        _log(f"  약 {entry.get('approx_mb', '?')}MB 받는다")
        download_url(entry["url"], dest)
    else:
        _log(f"  이미 있다: {dest.relative_to(ROOT).as_posix()} ({human(dest.stat().st_size)})")

    actual = sha256_of(dest)

    if expected:
        if actual != expected:
            _fail(
                f"{name}: 해시 불일치\n"
                f"    기대: {expected}\n"
                f"    실제: {actual}\n"
                "    파일을 지우고 다시 받을 것. 그래도 다르면 상류가 바뀐 것이므로 "
                "3인이 함께 확인하고 잠금 파일을 고친다."
            )
            return False
        _log(f"  해시 검증 통과: {actual[:16]}…")
        return True

    if md5_prefix:
        md5 = hashlib.md5(dest.read_bytes()).hexdigest()
        if not md5.startswith(md5_prefix):
            _fail(
                f"{name}: 파일명 접두어 불일치 (기대 MD5 {md5_prefix}…, 실제 {md5[:6]}…)\n"
                "    받은 파일이 의도한 체크포인트가 아니다."
            )
            return False

    if pin:
        entry["sha256"] = actual
        _log(f"  해시 고정: {actual}")
    else:
        _log("  해시 미고정. 파일명의 MD5 접두어만 확인했다")
        _log(f"    전체 해시: {actual}")
        _log("    --pin 으로 한 번 기록하고 커밋할 것.")
    return True


# ---------------------------------------------------------------------------
# Hugging Face 방식 (Depth Anything V2)
# ---------------------------------------------------------------------------


def handle_hf_entry(name: str, entry: dict[str, Any], *, pin: bool, verify_only: bool) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        _fail(
            f"{name}: huggingface-hub 이 없다. "
            "pip install -r requirements.txt 를 먼저 실행할 것."
        )
        return False

    repo_id = entry["repo_id"]
    revision = entry.get("revision")
    target = MODELS_DIR / repo_id.replace("/", "__")

    if revision is None and verify_only:
        _fail(f"{name}: revision 이 고정되지 않았다. --pin 을 먼저 실행할 것.")
        return False

    if revision is None:
        _log("  revision 이 미고정이다. main 을 해결해 기록한다.")
        _log("    main 은 움직이므로 고정하지 않으면 3인이 다른 가중치를 쓸 수 있다.")

    try:
        path = snapshot_download(
            repo_id=repo_id,
            revision=revision or "main",
            local_dir=str(target),
            allow_patterns=entry.get("allow_patterns"),
            local_files_only=verify_only,
        )
    except Exception as e:
        _fail(
            f"{name}: 다운로드 실패 — {type(e).__name__}: {e}\n"
            "    네트워크가 huggingface.co 를 막는 경우가 있다. "
            "다른 네트워크에서 받아 models/ 에 두고 --verify 로 검증해도 된다."
        )
        return False

    _log(f"  받았다: {Path(path).relative_to(ROOT).as_posix()}")

    resolved = _resolve_hf_commit(target, repo_id)
    if revision is None:
        if pin and resolved:
            entry["revision"] = resolved
            _log(f"  revision 고정: {resolved}")
        elif resolved:
            _log(f"  해결된 commit: {resolved}")
            _log("    --pin 으로 한 번 기록하고 커밋할 것.")
        else:
            _log("  commit SHA를 읽지 못했다. 잠금 파일의 revision 을 손으로 채울 것.")
    return True


def _resolve_hf_commit(target: Path, repo_id: str) -> str | None:
    """local_dir 로 받은 스냅숏에서 커밋 SHA를 알아낸다."""
    marker = target / ".cache" / "huggingface" / "download"
    if marker.exists():
        for meta in marker.rglob("*.metadata"):
            first = meta.read_text(encoding="utf-8").splitlines()
            if first:
                return first[0].strip()
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:
        return None


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pin", action="store_true", help="해시·revision 을 잠금 파일에 기록한다")
    ap.add_argument("--verify", action="store_true", help="받지 않고 이미 있는 것만 검증한다")
    ap.add_argument("--only", metavar="NAME", help="한 항목만 처리한다")
    args = ap.parse_args()

    lock = load_lock()
    entries: dict[str, Any] = lock["entries"]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    names = [args.only] if args.only else list(entries)
    unknown = [n for n in names if n not in entries]
    if unknown:
        raise SystemExit(f"잠금 파일에 없는 항목: {unknown}. 있는 것: {list(entries)}")

    ok = True
    for name in names:
        entry = entries[name]
        kind = entry.get("kind")
        _log(f"\n[{name}]  ({kind})")

        if kind == "lazy":
            _log(f"  건너뛴다 — {entry.get('note', '')}")
            continue
        if kind == "url":
            ok &= handle_url_entry(name, entry, pin=args.pin, verify_only=args.verify)
        elif kind == "hf_snapshot":
            ok &= handle_hf_entry(name, entry, pin=args.pin, verify_only=args.verify)
        else:
            _fail(f"{name}: 모르는 kind '{kind}'")
            ok = False

    if args.pin:
        save_lock(lock)

    _log()
    if ok:
        _log("가중치 준비 완료. 다음: python scripts/check_env.py")
        return 0
    _log("일부 항목이 실패했다. 위 메시지를 확인할 것.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
