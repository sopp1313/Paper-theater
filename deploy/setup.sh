#!/usr/bin/env bash
# paper-theater — EC2 (Ubuntu 24.04 LTS, x86_64) 처음 설치. 다시 실행해도 안전하다 (이미 된 것은 건너뛴다).
#
#   sudo bash deploy/setup.sh --domain 3.38.12.34.sslip.io
#   sudo bash deploy/setup.sh --domain 3.38.12.34.sslip.io --repo /home/ubuntu/paper-theater --user ubuntu
#
# 인자
#   --domain D   필수. <공인IP>.sslip.io (탄력적 IP 의 점 표기 그대로)
#   --repo DIR   저장소를 clone 해 둔 위치 (기본: 이 스크립트가 있는 저장소)
#   --user U     저장소 주인 = 서비스 실행 사용자 (기본: sudo 를 부른 사용자, 보통 ubuntu)
#   --node N     Node.js 주 버전 (기본 22 — 팀 로컬과 같은 LTS. vite 8 은 20.19+ / 22.12+ 필요)
#
# 순서
#   1 apt 패키지 (python3-venv · git · rsync · curl · build-essential)
#   2 스왑 4 GB (스왑이 없을 때만)
#   3 Caddy (공식 apt 저장소)          4 Node.js LTS (NodeSource apt 저장소)
#   5 .venv → torch CPU → requirements.txt → simple-lama --no-deps → pip install -e .  (바뀌었을 때만)
#   6 가중치: download_weights.py (해시 검증) + LaMa big-lama.pt 미리 받기
#   7 web: npm ci → npm run build → /srv/paper-theater 로 복사
#   8 Caddyfile · systemd 유닛 설치    9 서비스 시작 · /api/status 응답 확인
#
# 파이썬: Ubuntu 24.04 기본 python3 은 3.12 다. pyproject (>=3.10) 와 requirements.txt 의 고정 버전
# (torch 2.14.0+cpu 포함) 은 모두 cp312 manylinux x86_64 휠이 있다 (2026-11-20 pip --dry-run 으로 확인).
# 안 되면: deadsnakes PPA 의 python3.11 로 바꾸고 아래 PYTHON=python3.11 (python3.11-venv 설치) 로 돌린다.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=deploy/lib.sh
. "$HERE/lib.sh"

DOMAIN=""
REPO=$(cd "$HERE/.." && pwd)
RUN_USER=${SUDO_USER:-}
NODE_MAJOR=22
PYTHON=${PYTHON:-python3}

while [ $# -gt 0 ]; do
  case $1 in
    --domain) DOMAIN=$2; shift 2 ;;
    --repo) REPO=$(cd "$2" && pwd); shift 2 ;;
    --user) RUN_USER=$2; shift 2 ;;
    --node) NODE_MAJOR=$2; shift 2 ;;
    -h | --help) sed -n '2,13p' "$0"; exit 0 ;;
    *) die "모르는 인자: $1 (--help)" ;;
  esac
done

need_root
[ -n "$DOMAIN" ] || die "--domain <공인IP>.sslip.io 가 필요하다"
[ -n "$RUN_USER" ] && [ "$RUN_USER" != root ] || die "--user 를 주거나 일반 사용자에서 sudo 로 실행할 것"
id "$RUN_USER" >/dev/null 2>&1 || die "없는 사용자: $RUN_USER"
[ -f "$REPO/scripts/serve.py" ] || die "저장소가 아니다: $REPO (--repo)"
[ "$(stat -c %U "$REPO")" = "$RUN_USER" ] || die "$REPO 의 주인이 $RUN_USER 가 아니다 (clone 은 $RUN_USER 로 할 것)"
. /etc/os-release
[ "${VERSION_ID:-}" = "24.04" ] || echo "[경고] Ubuntu 24.04 가 아니다 (${PRETTY_NAME:-?}). 계속한다."
[ "$(uname -m)" = x86_64 ] || echo "[경고] x86_64 가 아니다 ($(uname -m)). torch CPU 휠이 없을 수 있다."

echo "저장소 $REPO · 사용자 $RUN_USER · 도메인 $DOMAIN"
export DEBIAN_FRONTEND=noninteractive
T_ALL=$SECONDS

apt_packages() {
  apt-get update -q
  apt-get install -y -q python3-venv python3-dev git rsync curl ca-certificates gnupg \
    build-essential debian-keyring debian-archive-keyring apt-transport-https
}

swap_4g() {
  if [ -n "$(swapon --show --noheadings)" ]; then
    echo "스왑이 이미 있다 — 건너뜀"; swapon --show; return
  fi
  if [ ! -f /swapfile ]; then
    fallocate -l 4G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=4096
    chmod 600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >>/etc/fstab
  swapon --show
}

caddy_install() {
  if ! command -v caddy >/dev/null; then
    # https://caddyserver.com/docs/install#debian-ubuntu-raspbian
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
      | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
      >/etc/apt/sources.list.d/caddy-stable.list
    chmod o+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -q
    apt-get install -y -q caddy
  fi
  caddy version
}

node_install() {
  if command -v node >/dev/null && [ "$(node -p 'process.versions.node.split(".")[0]')" = "$NODE_MAJOR" ]; then
    echo "Node $(node --version) 이미 있음"
    return
  fi
  # https://github.com/nodesource/distributions
  curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" -o /tmp/nodesource_setup.sh
  bash /tmp/nodesource_setup.sh
  apt-get install -y -q nodejs
  node --version
  npm --version
}

venv_and_python() {
  if [ ! -x "$REPO/.venv/bin/python" ]; then
    as_user "$PYTHON" -m venv "$REPO/.venv"
  fi
  as_user "$REPO/.venv/bin/python" --version
  as_user "$REPO/.venv/bin/python" -m pip install -q --upgrade pip
  python_deps_if_changed
  # 환경 점검 (numpy · ximgproc 등). 실패해도 설치는 계속하고 출력만 남긴다
  (cd "$REPO" && as_user "$REPO/.venv/bin/python" scripts/check_env.py) \
    || echo "[경고] check_env.py 가 실패를 보고했다 — 위 출력을 확인할 것"
}

web_build() {
  npm_ci_if_changed
  build_web
}

step "1 apt 패키지" apt_packages
step "2 스왑 4 GB" swap_4g
step "3 Caddy 설치" caddy_install
step "4 Node.js $NODE_MAJOR 설치" node_install
step "5 파이썬 환경 (.venv · torch CPU · requirements)" venv_and_python
step "6 가중치 (SAM · Depth · LaMa)" weights_if_changed
step "7 웹 빌드 (npm ci · build)" web_build
step "8 Caddyfile · systemd 유닛" install_configs
step "9 서비스 시작" restart_service

print_times
cat <<EOF

끝났다 ($((SECONDS - T_ALL))초). 확인:
  https://$DOMAIN/                       (인증서 발급에 처음 몇십 초 걸릴 수 있다)
  bash deploy/smoke.sh $DOMAIN --photo <사진>   (docs/deploy.md 3)
  journalctl -u $SERVICE -f              serve.py 로그
  journalctl -u caddy -f                 Caddy 로그 (인증서 발급 오류는 여기에)
EOF
