#!/usr/bin/env bash
# paper-theater — 배포 갱신 (수동). 사용자가 없을 때 돌린다.
#
#   sudo bash deploy/update.sh            처리 · 대기 중인 작업이 있으면 묻는다
#   sudo bash deploy/update.sh --yes      묻지 않는다
#
# 순서
#   0 처리 · 대기 중인 작업 확인 (GET /api/status) — 있으면 경고 후 계속할지 묻는다
#   1 git pull --ff-only
#   2 requirements.txt · pyproject.toml 이 바뀌었을 때만 파이썬 패키지 재설치 (torch CPU 순서 그대로)
#   3 weights.lock.json 이 바뀌었을 때만 가중치 다시 받기
#   4 web/package-lock.json 이 바뀌었을 때만 npm ci → npm run build → /srv/paper-theater 로 복사
#   5 Caddyfile · 서비스 유닛이 바뀌었으면 반영
#   6 서비스 재시작 (처리 · 대기 중이던 작업은 사라진다) → /api/status 응답 확인
#
# "바뀌었는지" 는 마지막으로 설치에 성공했을 때의 해시 (도장 파일) 와 비교한다 (deploy/lib.sh).
# 그래서 앞선 갱신이 중간에 실패했어도 다음 실행에서 빠짐없이 다시 설치한다.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=deploy/lib.sh
. "$HERE/lib.sh"

REPO=$(cd "$HERE/.." && pwd)
RUN_USER=$(stat -c %U "$REPO")
YES=0
PULLED=0
DOMAIN=""  # 비워 두면 install_configs 가 지금 Caddy 도메인을 그대로 둔다

while [ $# -gt 0 ]; do
  case $1 in
    -y | --yes) YES=1; shift ;;
    --pulled) PULLED=1; shift ;; # 안에서만 쓴다: pull 한 뒤 새 스크립트로 다시 들어왔다
    -h | --help) sed -n '2,17p' "$0"; exit 0 ;;
    *) die "모르는 인자: $1 (--help)" ;;
  esac
done

need_root
T_ALL=$SECONDS

check_jobs() {
  local st running queued
  if ! st=$(curl -fsS --max-time 3 http://127.0.0.1:8000/api/status); then
    echo "[경고] serve.py 가 응답하지 않는다 (꺼져 있거나 시작 중). 작업 수를 확인하지 못했다."
    return
  fi
  read -r running queued < <(printf '%s' "$st" | python3 -c \
    'import json, sys; d = json.load(sys.stdin); print(d["running"], d["queued"])')
  echo "처리 중 $running · 대기 $queued"
  if [ "$running" -gt 0 ] || [ "$queued" -gt 0 ]; then
    printf '\n[경고] 처리 · 대기 중인 작업이 있다. 재시작하면 이 작업들은 사라진다 (사용자 화면에 오류).\n'
    if [ "$YES" = 1 ]; then
      echo "--yes — 계속한다"
      return
    fi
    if [ ! -t 0 ]; then
      die "터미널이 아니라 물어볼 수 없다. 계속하려면 --yes"
    fi
    local ans
    read -r -p "그래도 계속할까요? [y/N] " ans
    case $ans in
      y | Y | yes) ;;
      *) echo "멈췄다. 아무것도 바꾸지 않았다."; exit 0 ;;
    esac
  fi
}

git_pull() {
  local before after
  before=$(as_user git -C "$REPO" rev-parse --short HEAD)
  as_user git -C "$REPO" pull --ff-only
  after=$(as_user git -C "$REPO" rev-parse --short HEAD)
  if [ "$before" = "$after" ]; then
    echo "새 커밋 없음 ($after)"
  else
    echo "$before → $after"
    as_user git -C "$REPO" log --oneline "$before..$after" | head -20
  fi
}

web_build() {
  npm_ci_if_changed
  build_web
}

if [ "$PULLED" = 0 ]; then
  step "0 작업 확인" check_jobs
  step "1 git pull" git_pull
  print_times
  # pull 로 deploy/*.sh 자체가 바뀌었을 수 있으니 새 스크립트로 나머지를 돌린다
  export UPDATE_T0=$T_ALL UPDATE_SECONDS0=$SECONDS
  exec bash "$HERE/update.sh" --pulled
fi
# 앞 단계 (작업 확인 · pull) 에 걸린 시간을 합계에 넣는다
SECONDS=${UPDATE_SECONDS0:-$SECONDS}
T_ALL=${UPDATE_T0:-0}
step "2 파이썬 패키지 (바뀌었을 때만)" python_deps_if_changed
step "3 가중치 (바뀌었을 때만)" weights_if_changed
step "4 웹 빌드" web_build
step "5 Caddyfile · 서비스 유닛" install_configs
step "6 서비스 재시작" restart_service

print_times
echo
echo "끝났다 ($((SECONDS - T_ALL))초). 확인: bash deploy/smoke.sh <도메인> --photo <사진>"
