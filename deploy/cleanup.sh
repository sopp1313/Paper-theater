#!/usr/bin/env bash
# 웹 업로드 작업 폴더 중 N일 지난 것을 지운다.
#
#   bash deploy/cleanup.sh            # 7일 지난 것 삭제
#   bash deploy/cleanup.sh 3          # 3일
#   DRY_RUN=1 bash deploy/cleanup.sh  # 지울 목록만 출력
#
# 대상: data/out/uploads/u<12자리 16진수>, data/out/pipeline/u<12자리 16진수>
# (scripts/serve.py 의 JOB_RE 와 같은 이름). 그 밖의 폴더(실험 산출물 등)는 건드리지 않는다.

set -euo pipefail

DAYS="${1:-7}"
[[ $DAYS =~ ^[0-9]+$ ]] || { echo "일 수는 0 이상의 정수: $DAYS" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for dir in "$ROOT/data/out/uploads" "$ROOT/data/out/pipeline"; do
    [[ -d $dir ]] || continue
    # -maxdepth 1: 작업 폴더 자체만 본다. 이름은 serve.py 가 만드는 형식만.
    find "$dir" -mindepth 1 -maxdepth 1 -type d \
        -regextype posix-extended -regex '.*/u[0-9a-f]{12}' \
        -mtime +"$DAYS" -print0 |
    while IFS= read -r -d '' job; do
        if [[ -n ${DRY_RUN:-} ]]; then
            echo "[dry-run] $job"
        else
            rm -rf -- "$job"
            echo "삭제 $job"
        fi
    done
done
