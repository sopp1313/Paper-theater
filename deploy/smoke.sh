#!/usr/bin/env bash
# paper-theater — 배포 후 확인. 서버에서도, 내 PC (Git Bash) 에서도 돈다 (curl · python 만 쓴다).
#
#   bash deploy/smoke.sh 3.38.12.34.sslip.io                     data/raw 의 첫 사진을 올린다
#   bash deploy/smoke.sh 3.38.12.34.sslip.io --photo a.jpg       이 사진을 올린다
#   bash deploy/smoke.sh 3.38.12.34.sslip.io --no-upload         페이지 · API 만 본다 (작업을 만들지 않는다)
#
# data/raw 의 사진은 커밋되지 않으므로 서버의 clone 에는 없다. 서버에서 돌릴 때는 --photo 로 준다.
#
# 확인하는 것
#   1 https://<도메인>/ 이 200 이고 index.html 인지     2 SPA 경로 (/no/such/route) 도 index.html 인지
#   3 GET /api/status 가 JSON                         4 사진 업로드 → 202 + id
#   5 완료까지 폴링 (기본 15 분 한도)                  6 index.json 받기 (시트 수 출력)

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

DOMAIN=""
PHOTO=""
UPLOAD=1
TIMEOUT=900
POLL=5

while [ $# -gt 0 ]; do
  case $1 in
    --photo) PHOTO=$2; shift 2 ;;
    --no-upload) UPLOAD=0; shift ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    -h | --help) sed -n '2,13p' "$0"; exit 0 ;;
    -*) echo "모르는 인자: $1" >&2; exit 2 ;;
    *) DOMAIN=$1; shift ;;
  esac
done
[ -n "$DOMAIN" ] || { echo "도메인이 필요하다: bash deploy/smoke.sh <공인IP>.sslip.io" >&2; exit 2; }
DOMAIN=${DOMAIN%/}
case $DOMAIN in
  http://* | https://*) BASE=$DOMAIN ;; # 주소를 통째로 줘도 된다 (로컬 시험: http://127.0.0.1:8000)
  *) BASE="https://$DOMAIN" ;;
esac
export PYTHONIOENCODING=utf-8 # Windows 에서 한국어 JSON 을 읽고 쓰게

# python3 이 없거나 Windows 의 스토어 안내 껍데기면 python 을 쓴다
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null && "$c" -c 'import json' >/dev/null 2>&1; then PY=$c; break; fi
done
[ -n "$PY" ] || { echo "python 이 필요하다 (JSON 읽기)" >&2; exit 2; }

ok() { printf '  \033[32mOK\033[0m  %s\n' "$*"; }
fail() { printf '  \033[31m실패\033[0m %s\n' "$*" >&2; exit 1; }
json() { "$PY" -c "import json, sys; d = json.load(sys.stdin); print($1)"; }

TMP=$(mktemp -d)
trap 'rm -rf "${TMP:?}"' EXIT

echo "[1] $BASE/"
code=$(curl -sS -o "$TMP/index.html" -w '%{http_code}' --max-time 30 "$BASE/") || fail "접속 실패 (DNS · 443 · 인증서?)"
[ "$code" = 200 ] || fail "HTTP $code"
grep -q '<div id="root">' "$TMP/index.html" || fail "index.html 이 아니다"
ok "200, index.html"

echo "[2] SPA 대체"
code=$(curl -sS -o "$TMP/spa.html" -w '%{http_code}' --max-time 30 "$BASE/no/such/route") || fail "접속 실패"
[ "$code" = 200 ] && grep -q '<div id="root">' "$TMP/spa.html" || fail "HTTP $code — index.html 로 대체되지 않았다"
ok "200, index.html"

echo "[3] $BASE/api/status"
code=$(curl -sS -o "$TMP/status.json" -w '%{http_code}' --max-time 30 "$BASE/api/status") || fail "접속 실패"
[ "$code" = 200 ] || fail "HTTP $code (serve.py 가 꺼져 있으면 502)"
st=$(json '"처리 중 %(running)s · 대기 %(queued)s · 대기 상한 %(maxQueue)s · 보관 %(keepHours)s 시간" % d' <"$TMP/status.json") \
  || fail "JSON 이 아니다: $(head -c 200 "$TMP/status.json")"
ok "$st"

if [ "$UPLOAD" = 0 ]; then
  echo "끝 (--no-upload)"
  exit 0
fi

if [ -z "$PHOTO" ]; then
  PHOTO=$(find "$REPO/data/raw" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) 2>/dev/null | sort | head -1)
  [ -n "$PHOTO" ] || fail "data/raw 에 사진이 없다. --photo <사진> 으로 줄 것"
fi
[ -f "$PHOTO" ] || fail "사진이 없다: $PHOTO"
name=$(basename "$PHOTO")

echo "[4] 업로드 $name ($(($(wc -c <"$PHOTO") / 1024)) KB)"
code=$(curl -sS -o "$TMP/post.json" -w '%{http_code}' --max-time 300 \
  -H 'Content-Type: application/octet-stream' --data-binary "@$PHOTO" \
  "$BASE/api/jobs?name=$("$PY" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$name")")   || fail "업로드 접속 실패"
[ "$code" = 202 ] || fail "HTTP $code: $(cat "$TMP/post.json")"
id=$(json 'd["id"]' <"$TMP/post.json")
ok "id $id"

echo "[5] 완료까지 폴링 (최대 ${TIMEOUT}초)"
t0=$SECONDS
last=""
while :; do
  curl -fsS --max-time 30 -o "$TMP/job.json" "$BASE/api/jobs/$id" || fail "상태를 읽지 못했다"
  line=$(json 'd["status"] + " " + (d["current"] or "-")' <"$TMP/job.json")
  if [ "$line" != "$last" ]; then
    printf '  %4d초  %s\n' $((SECONDS - t0)) "$line"
    last=$line
  fi
  case ${line%% *} in
    done) break ;;
    failed) fail "작업 실패: $(json 'd["error"]' <"$TMP/job.json")" ;;
  esac
  [ $((SECONDS - t0)) -lt "$TIMEOUT" ] || fail "${TIMEOUT}초 안에 끝나지 않았다"
  sleep "$POLL"
done
ok "done ($((SECONDS - t0))초)"
json '"  단계: " + ", ".join("%s %ss" % (s, r["seconds"]) for s, r in d["stages"].items() if r["status"] == "ok")' <"$TMP/job.json" || true
n=$(json 'len(d["mismatches"])' <"$TMP/job.json")
[ "$n" = 0 ] || echo "  (계약 불일치 ${n}건 — 결과는 나왔다. pipeline_report.json 참고)"

echo "[6] index.json"
code=$(curl -sS -o "$TMP/index.json" -w '%{http_code}' --max-time 30 "$BASE/api/jobs/$id/files/index.json") || fail "접속 실패"
[ "$code" = 200 ] || fail "HTTP $code"
ok "$(json '"시트 %d장" % len(d["sheets"])' <"$TMP/index.json")"

echo
echo "모두 통과. 브라우저: $BASE/"
