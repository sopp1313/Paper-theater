# shellcheck shell=bash
# setup.sh · update.sh 가 함께 쓰는 함수. 직접 실행하지 않는다 (source 한다).
#
# 부르는 쪽이 정해 두는 변수
#   REPO      저장소 절대 경로
#   RUN_USER  저장소 · .venv · node_modules 주인 (서비스도 이 사용자로 돈다)

SITE_ROOT=/srv/paper-theater          # Caddy 가 내보내는 web/dist 사본 (홈 폴더는 caddy 사용자가 못 읽는다)
SERVICE=paper-theater
UNIT_PATH=/etc/systemd/system/$SERVICE.service
CADDY_DROPIN=/etc/systemd/system/caddy.service.d/paper-theater.conf
TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
SIMPLE_LAMA="simple-lama-inpainting==0.1.2"

# ---- 걸린 시간 --------------------------------------------------------------

STEP_NAMES=()
STEP_SECS=()

# step "이름" 명령 인자...   — 명령을 돌리고 걸린 시간을 적는다. 실패하면 그 자리에서 끝낸다 (set -e).
step() {
  local name=$1
  shift
  local t0=$SECONDS
  printf '\n\033[1m==> %s\033[0m\n' "$name"
  "$@"
  local dt=$((SECONDS - t0))
  STEP_NAMES+=("$name")
  STEP_SECS+=("$dt")
  printf '    (%s: %d분 %02d초)\n' "$name" $((dt / 60)) $((dt % 60))
}

print_times() {
  local i total=0
  printf '\n단계별 걸린 시간\n'
  for i in "${!STEP_NAMES[@]}"; do
    printf '  %4d초  %s\n' "${STEP_SECS[$i]}" "${STEP_NAMES[$i]}"
    total=$((total + STEP_SECS[i]))
  done
  printf '  %4d초  합계 (%d분 %02d초)\n' "$total" $((total / 60)) $((total % 60))
}

die() {
  printf '\n[실패] %s\n' "$*" >&2
  exit 1
}

need_root() {
  [ "$(id -u)" -eq 0 ] || die "sudo 로 실행해야 한다: sudo bash $0 $*"
}

# as_user 명령...   — 저장소 주인으로 돌린다 (root 가 만든 파일이 섞이지 않게)
as_user() {
  sudo -u "$RUN_USER" -H --preserve-env=PIP_DISABLE_PIP_VERSION_CHECK "$@"
}

export PIP_DISABLE_PIP_VERSION_CHECK=1

# ---- 바뀐 것만 다시 설치 (도장 파일) ---------------------------------------
# 설치가 끝까지 성공했을 때만 도장에 해시를 적는다. 중간에 실패하면 다음 실행 때 다시 설치한다.

hash_of() { cat "$@" | sha256sum | cut -d' ' -f1; }

PY_STAMP() { echo "$REPO/.venv/.paper-theater-deps.sha256"; }
PY_INPUTS() { echo "$REPO/requirements.txt $REPO/pyproject.toml"; }
NPM_STAMP() { echo "$REPO/web/node_modules/.paper-theater-lock.sha256"; }
WEIGHTS_STAMP() { echo "$REPO/models/.paper-theater-weights.sha256"; }

stamp_matches() { # stamp_matches 도장파일 입력파일...
  local stamp=$1
  shift
  [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$(hash_of "$@")" ]
}

write_stamp() { # write_stamp 도장파일 입력파일...
  local stamp=$1
  shift
  hash_of "$@" | as_user tee "$stamp" >/dev/null
}

# ---- 파이썬 ---------------------------------------------------------------

# requirements.txt 머리말의 순서 그대로:
#   1) torch · torchvision 을 CPU 인덱스로  2) -r requirements.txt  3) simple-lama --no-deps
# 그다음 pip install -e . — pyproject 에만 있는 jsonschema (io/schema.py, run_pipeline 이 쓴다) 를 넣는다.
# pyproject 는 torch 를 적지 않으므로 CUDA 빌드가 끌려오지 않는다.
install_python_deps() {
  local py="$REPO/.venv/bin/python"
  local torch_pins
  torch_pins=$(grep -E '^(torch|torchvision)==' "$REPO/requirements.txt" | tr '\n' ' ')
  [ -n "$torch_pins" ] || die "requirements.txt 에서 torch==… 줄을 찾지 못했다"
  # shellcheck disable=SC2086  # torch_pins 는 일부러 낱말로 나눈다
  as_user "$py" -m pip install $torch_pins --index-url "$TORCH_CPU_INDEX"
  as_user "$py" -m pip install -r "$REPO/requirements.txt"
  as_user "$py" -m pip install "$SIMPLE_LAMA" --no-deps
  as_user "$py" -m pip install -e "$REPO"
  # CPU 빌드인지 확인 (CUDA 빌드가 섞이면 결과가 달라진다 — requirements.txt 머리말)
  as_user "$py" -c 'import torch, sys; v = torch.__version__; print("torch", v); sys.exit(0 if v.endswith("+cpu") else "torch 가 CPU 빌드가 아니다: " + v)'
  # shellcheck disable=SC2046
  write_stamp "$(PY_STAMP)" $(PY_INPUTS)
}

python_deps_if_changed() {
  # shellcheck disable=SC2046
  if stamp_matches "$(PY_STAMP)" $(PY_INPUTS); then
    echo "requirements.txt · pyproject.toml 그대로 — 파이썬 패키지 재설치 생략"
  else
    install_python_deps
  fi
}

# ---- 가중치 ---------------------------------------------------------------

# SAM · Depth Anything 은 download_weights.py 가 models/ 로 받고 해시를 검증한다.
# LaMa (big-lama.pt) 는 simple-lama 가 첫 호출 때 torch hub 캐시로 받는 구조라서 여기서 미리 한 번 불러 둔다.
# 캐시 위치는 TORCH_HOME=$REPO/models/torch_hub (서비스 유닛도 같은 값)
#   → models/torch_hub/hub/checkpoints/big-lama.pt. models/* 는 커밋되지 않는다.
download_weights() {
  local py="$REPO/.venv/bin/python"
  (cd "$REPO" && as_user "$py" scripts/download_weights.py)
  (cd "$REPO" && as_user env TORCH_HOME="$REPO/models/torch_hub" PYTHONPATH="$REPO/src" "$py" -c \
    'from paper_theater.pixel.inpaint import load_lama_inpainter; load_lama_inpainter("cpu"); print("LaMa 가중치 준비됨")')
  write_stamp "$(WEIGHTS_STAMP)" "$REPO/scripts/weights.lock.json"
}

weights_if_changed() {
  if stamp_matches "$(WEIGHTS_STAMP)" "$REPO/scripts/weights.lock.json" \
    && [ -f "$REPO/models/torch_hub/hub/checkpoints/big-lama.pt" ]; then
    echo "weights.lock.json 그대로 — 가중치 받기 생략"
  else
    download_weights
  fi
}

# ---- 웹 ------------------------------------------------------------------

npm_ci() {
  (cd "$REPO/web" && as_user npm ci --no-audit --no-fund)
  write_stamp "$(NPM_STAMP)" "$REPO/web/package-lock.json"
}

npm_ci_if_changed() {
  if [ -d "$REPO/web/node_modules" ] && stamp_matches "$(NPM_STAMP)" "$REPO/web/package-lock.json"; then
    echo "web/package-lock.json 그대로 — npm ci 생략"
  else
    npm_ci
  fi
}

# 빌드한 뒤 /srv 로 옮긴다. 빌드가 실패하면 지금 공개 중인 사본은 그대로 남는다.
build_web() {
  (cd "$REPO/web" && as_user npm run build)
  [ -f "$REPO/web/dist/index.html" ] || die "web/dist/index.html 이 없다"
  mkdir -p "$SITE_ROOT"
  rsync -a --delete "$REPO/web/dist/" "$SITE_ROOT/"
  chmod -R a+rX "$SITE_ROOT"
}

# ---- 설정 파일 설치 (바뀌었을 때만 반영) ----------------------------------

# install_if_changed 원본 대상   — 내용이 다를 때만 복사하고 0 (바뀜) 을 돌려준다
install_if_changed() {
  if [ -f "$2" ] && cmp -s "$1" "$2"; then
    return 1
  fi
  install -D -m 0644 "$1" "$2"
  return 0
}

render_unit() { # 서비스 유닛의 자리표시자를 채워 표준출력으로
  sed -e "s|@REPO@|$REPO|g" -e "s|@USER@|$RUN_USER|g" "$REPO/deploy/paper-theater.service"
}

# 유닛 · Caddyfile 을 설치한다. DOMAIN 이 비어 있으면 지금 설치된 값을 그대로 둔다.
install_configs() {
  local tmp changed_unit=0 changed_caddy=0
  tmp=$(mktemp)
  render_unit >"$tmp"
  if install_if_changed "$tmp" "$UNIT_PATH"; then changed_unit=1; fi

  if [ -n "${DOMAIN:-}" ]; then
    printf '[Service]\nEnvironment=DOMAIN=%s\nEnvironment=SITE_ROOT=%s\n' "$DOMAIN" "$SITE_ROOT" >"$tmp"
    if install_if_changed "$tmp" "$CADDY_DROPIN"; then changed_caddy=1; fi
  fi
  rm -f "$tmp"
  if install_if_changed "$REPO/deploy/Caddyfile" /etc/caddy/Caddyfile; then changed_caddy=1; fi

  systemctl daemon-reload
  if [ "$changed_caddy" = 1 ]; then
    # shellcheck disable=SC2046  # drop-in 의 KEY=VALUE 줄을 env 인자로 넘긴다
    env $(sed -n 's/^Environment=//p' "$CADDY_DROPIN") \
      caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile \
      || die "Caddyfile 검사 실패"
    # 환경 변수 (DOMAIN) 가 바뀌면 reload 로는 안 들어가므로 restart 한다
    systemctl enable caddy
    systemctl restart caddy
    echo "Caddy 설정 반영 (restart)"
  else
    echo "Caddyfile 그대로"
  fi
  if [ "$changed_unit" = 1 ]; then echo "서비스 유닛 갱신"; else echo "서비스 유닛 그대로"; fi
}

# ---- 서비스 ---------------------------------------------------------------

restart_service() {
  systemctl enable "$SERVICE" >/dev/null 2>&1 || true
  systemctl restart "$SERVICE"
  wait_api
}

# serve.py 가 /api/status 에 답할 때까지 (최대 60초)
wait_api() {
  local i
  for i in $(seq 1 60); do
    if curl -fsS --max-time 2 http://127.0.0.1:8000/api/status >/dev/null 2>&1; then
      echo "serve.py 응답함 (${i}초)"
      return 0
    fi
    sleep 1
  done
  journalctl -u "$SERVICE" -n 30 --no-pager || true
  die "serve.py 가 60초 안에 응답하지 않았다 (위 로그)"
}
