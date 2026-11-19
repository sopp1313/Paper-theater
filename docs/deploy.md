# 배포 — 업로드 기능 상시 공개 (EC2 1대)

사진을 올리면 서버가 `run_pipeline.py` 를 돌려 도면 · 인쇄 그림 · 3D 를 보여 주는 웹을 인터넷에 상시 공개한다.

```
브라우저 ──HTTPS──▶ Caddy (:443, 인증서 자동)
                     ├─ /api/*  ──▶ scripts/serve.py (127.0.0.1:8000, systemd 서비스)
                     │                └─ 업로드마다 run_pipeline.py (CPU, 한 번에 하나)
                     └─ 나머지  ──▶ /srv/paper-theater  (web/dist 사본, SPA)
```

- 도메인은 따로 사지 않는다. `<공인IP>.sslip.io` 가 그 IP 를 가리킨다 (예: `3.38.12.34.sslip.io`).
- 프론트는 `/api` 상대 경로를 그대로 쓴다. 같은 주소라 CORS 설정이 없다.
- 갱신은 수동 (`deploy/update.sh`). 자동 배포는 없다.

| 파일 | 하는 일 |
|---|---|
| `deploy/setup.sh` | 처음 한 번. 패키지 · 스왑 · Caddy · Node · .venv · 가중치 · 웹 빌드 · 서비스 등록 (다시 실행해도 안전) |
| `deploy/update.sh` | 갱신. `git pull` → 바뀐 것만 재설치 → 웹 빌드 → 서비스 재시작 |
| `deploy/smoke.sh` | 배포 확인. 페이지 · API · 사진 한 장 업로드 → 완료 → `index.json` |
| `deploy/lib.sh` | 위 두 스크립트가 함께 쓰는 함수 |
| `deploy/Caddyfile` | Caddy 설정 (`/etc/caddy/Caddyfile` 로 복사됨) |
| `deploy/paper-theater.service` | systemd 유닛 (`@REPO@` · `@USER@` 를 setup.sh 가 채움) |

---

## 1. EC2 만들기 (AWS 콘솔)

1. 오른쪽 위 리전을 **아시아 태평양 (서울) ap-northeast-2** 로 바꾼다.
2. EC2 → **인스턴스 시작**
   - 이름: `paper-theater`
   - AMI: **Ubuntu Server 24.04 LTS (HVM), SSD Volume Type**, 아키텍처 **64비트 (x86)** — Arm 이 아니다
   - 인스턴스 유형: **「(측정 후 기입)」**
     <!-- 메모리 기준: SAM vit_b + Depth Anything + LaMa 를 CPU 로 돌린다. setup.sh 가 스왑 4 GB 를 만들지만
          스왑에 기대면 느려진다. 정하는 법: 작업 하나를 돌리는 동안 다른 창에서 `free -h` 를 보고 최대 사용량 + 여유. -->
   - 키 페어: **새 키 페어 생성** → 이름 `paper-theater`, RSA, `.pem` → 내려받은 파일을 잘 보관 (다시 못 받는다)
   - 네트워크 설정 → **편집** → 보안 그룹 생성, 인바운드 규칙 3개:

     | 유형 | 포트 | 소스 |
     |---|---|---|
     | SSH | 22 | **내 IP** |
     | HTTP | 80 | 0.0.0.0/0 (위치 무관) — 인증서 발급에 필요 |
     | HTTPS | 443 | 0.0.0.0/0 (위치 무관) |

   - 스토리지: **30 GiB, gp3**
   - **인스턴스 시작**
3. **탄력적 IP** (왼쪽 메뉴 네트워크 및 보안 → 탄력적 IP) → **탄력적 IP 주소 할당** → 할당된 주소 선택 →
   작업 → **탄력적 IP 주소 연결** → 인스턴스 `paper-theater` 선택 → 연결.
   이 주소가 앞으로 쓸 `<공인IP>` 다 (인스턴스를 껐다 켜도 바뀌지 않는다).

> 집 · 학교처럼 내 IP 가 바뀌면 SSH 가 막힌다. 그때는 보안 그룹의 22 규칙을 다시 **내 IP** 로 고친다.

---

## 2. 접속 → 설치

아래 `<공인IP>` 는 탄력적 IP (예: `3.38.12.34`) 로 바꾼다.

### 2-1. 내 PC 에서 접속 (PowerShell)

```powershell
# 키 파일 권한 (처음 한 번 — 다른 사용자가 읽을 수 있으면 ssh 가 거부한다)
icacls $HOME\Downloads\paper-theater.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
ssh -i $HOME\Downloads\paper-theater.pem ubuntu@<공인IP>
```

### 2-2. 저장소 받기 — 배포 키 (서버에서, 처음 한 번)

저장소가 비공개라 서버가 읽기 전용 키로 받는다.

```bash
ssh-keygen -t ed25519 -N "" -C "paper-theater EC2" -f ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

출력된 한 줄을 복사해 GitHub → `sopp1313/Paper-theater` → **Settings → Deploy keys → Add deploy key** 에 붙인다
(제목 `EC2`, **Allow write access 는 끈다**). 그다음:

```bash
ssh-keyscan github.com >> ~/.ssh/known_hosts
git clone git@github.com:sopp1313/Paper-theater.git ~/paper-theater
cd ~/paper-theater
git checkout main        # 배포할 브랜치
```

### 2-3. 설치 (서버에서)

```bash
cd ~/paper-theater
sudo bash deploy/setup.sh --domain <공인IP>.sslip.io
```

20~40 분쯤 걸린다 (대부분 torch · 가중치 내려받기와 웹 빌드). 단계마다 걸린 시간이 나오고 마지막에 표로 모아 보여 준다.
중간에 끊기면 같은 명령을 다시 치면 된다 — 끝난 단계는 건너뛴다.

setup.sh 가 하는 일 (순서대로):

1. apt 패키지: `python3-venv` `python3-dev` `git` `rsync` `curl` `build-essential` 등
2. 스왑 4 GB (`/swapfile`, 스왑이 이미 있으면 건너뜀)
3. Caddy — 공식 apt 저장소
4. Node.js 22 LTS — NodeSource apt 저장소 (웹 빌드용. 서버가 Node 를 돌리지는 않는다)
5. `.venv` → torch · torchvision **CPU 인덱스** → `requirements.txt` → `simple-lama-inpainting --no-deps` → `pip install -e .`
   (requirements.txt 머리말 순서 그대로. 마지막 줄은 pyproject 에만 있는 `jsonschema` 를 넣는다) → `check_env.py`
6. 가중치: `scripts/download_weights.py` (SAM · Depth Anything, 해시 검증) + LaMa `big-lama.pt` 를 미리 한 번 불러 받아 둔다
   (`models/torch_hub/`, 원래는 첫 업로드 때 받는 구조)
7. 웹: `npm ci` → `npm run build` → `/srv/paper-theater` 로 복사 (Caddy 가 홈 폴더를 못 읽어서)
8. `/etc/caddy/Caddyfile`, Caddy 환경 변수 (`DOMAIN`), `/etc/systemd/system/paper-theater.service` 설치
9. 서비스 시작 → `/api/status` 응답 확인

파이썬은 Ubuntu 24.04 기본 `python3` (3.12) 을 쓴다. 고정된 패키지는 모두 cp312 리눅스 휠이 있다 (torch `2.14.0+cpu` 포함).

---

## 3. 확인 — smoke.sh

사진은 저장소에 커밋되지 않으므로 서버에는 `data/raw` 사진이 없다. **내 PC 의 Git Bash** 에서 돌리는 것이 가장 쉽다:

```bash
cd ~/project/paper-theater          # 내 PC 의 저장소 (data/raw 에 사진이 있는 곳)
bash deploy/smoke.sh <공인IP>.sslip.io
```

확인하는 것: `https://<공인IP>.sslip.io/` 200 · SPA 경로 대체 · `/api/status` · 사진 한 장 업로드 → 완료까지 폴링 → `index.json`.
작업 하나가 끝나야 하므로 몇 분 걸린다. 마지막에 `모두 통과` 가 나오면 된다.

- 서버에서 돌리려면 사진을 올려 두고 `--photo` 로 준다:
  `scp -i paper-theater.pem a.jpg ubuntu@<공인IP>:~` → 서버에서 `bash deploy/smoke.sh <공인IP>.sslip.io --photo ~/a.jpg`
- 작업을 만들지 않고 페이지 · API 만: `bash deploy/smoke.sh <공인IP>.sslip.io --no-upload`
- 마지막으로 브라우저에서 `https://<공인IP>.sslip.io/` 를 열어 사진을 올려 본다.

첫 접속이 인증서 오류면 Caddy 가 아직 인증서를 받는 중이다 (보통 1 분 안). 계속되면 `journalctl -u caddy -n 50` —
80 포트가 막혀 있거나 탄력적 IP 가 아닌 주소로 도메인을 적은 경우가 대부분이다.

---

## 4. 운영

### 갱신 (새 커밋 반영)

사용자가 없을 때 한다. **재시작하면 처리 · 대기 중인 작업은 사라진다** (화면에 오류가 뜬다).

```bash
cd ~/paper-theater
sudo bash deploy/update.sh
```

처리 · 대기 중인 작업이 있으면 경고하고 계속할지 묻는다 (`--yes` 면 묻지 않는다).
순서: 작업 확인 → `git pull --ff-only` → `requirements.txt` · `pyproject.toml` 이 바뀌었을 때만 파이썬 패키지 재설치 →
`weights.lock.json` 이 바뀌었을 때만 가중치 → `web/package-lock.json` 이 바뀌었을 때만 `npm ci` → `npm run build` →
Caddyfile · 유닛이 바뀌었으면 반영 → 서비스 재시작. 단계별 걸린 시간을 출력한다.
웹 빌드가 실패하면 지금 공개 중인 화면은 그대로 남는다.

다른 브랜치로 바꿀 때: `git -C ~/paper-theater checkout <브랜치>` 후 `sudo bash deploy/update.sh`.

### 로그

```bash
journalctl -u paper-theater -f              # serve.py (요청 · 정리 기록) 실시간
journalctl -u paper-theater --since "1 hour ago"
journalctl -u caddy -n 100                  # Caddy (인증서 등)
cat ~/paper-theater/data/out/pipeline/<작업id>/run.log   # 작업 하나의 run_pipeline 출력
curl -s localhost:8000/api/status           # 처리 · 대기 중인 작업 수
```

### 디스크 · 메모리

```bash
df -h /                                      # 디스크 (30 GB 중)
du -sh ~/paper-theater/data/out/* ~/paper-theater/models ~/paper-theater/.venv
free -h                                      # 메모리 · 스왑
systemctl status paper-theater caddy
```

업로드 결과는 24 시간 뒤 자동으로 지워진다 (서비스 시작 · 작업 종료 때마다).
이것은 서비스 유닛이 `--keep-hours 24` 를 주기 때문이다. `serve.py` 의 기본값은 0 (지우지 않음) 이라서
로컬에서 그냥 `python scripts/serve.py` 로 띄우면 아무것도 지우지 않는다.
지우는 것은 `data/out/uploads/u…` · `data/out/pipeline/u…` (u + 16진 12자리) 뿐이다.

### 서비스 다루기

```bash
sudo systemctl restart paper-theater         # 재시작 (작업 소실)
sudo systemctl stop paper-theater            # 업로드만 멈춤 (웹 화면은 뜨지만 업로드가 실패)
```

대기열 상한 · 보관 시간을 바꾸려면 `deploy/paper-theater.service` 의 `ExecStart` 줄 (`--max-queue 3 --keep-hours 24`) 을
고쳐 커밋하고 update.sh 를 돌린다. `--keep-hours` 를 빼거나 0 으로 두면 결과를 지우지 않는다 (디스크가 찬다).

---

## 5. 끄기 · 비용 정리

| 하고 싶은 것 | 방법 | 요금 |
|---|---|---|
| 잠깐 쉬기 | EC2 → 인스턴스 → **인스턴스 중지** | 인스턴스 요금은 멈춘다. **디스크 (EBS 30 GB) 와 탄력적 IP 요금은 계속 나온다** |
| 다시 켜기 | **인스턴스 시작** | 탄력적 IP 라 주소 그대로. 서비스 · Caddy 는 부팅 때 자동 시작 |
| 완전히 끝내기 | ① **인스턴스 종료** ② **탄력적 IP 해제** | 둘 다 해야 0 원 |

- **탄력적 IP 는 인스턴스를 종료해도 남아서 요금이 나온다.** 탄력적 IP → 주소 선택 → 작업 → **탄력적 IP 주소 해제**.
  (연결된 상태라면 먼저 **연결 해제**.) 퍼블릭 IPv4 주소는 사용 중이든 아니든 시간당 요금이 붙는다.
- 인스턴스 종료 시 루트 디스크는 기본 설정이면 함께 지워진다. EC2 → 볼륨 에서 남은 것이 없는지 확인.
- 키 페어 · 보안 그룹은 요금이 없다. GitHub 의 **Deploy key** 는 지운다 (Settings → Deploy keys).
- 결제 대시보드 (Billing) 에서 다음 날 요금이 0 으로 떨어졌는지 본다.

---

## 6. 알려진 한계

- **한 번에 하나.** 파이프라인은 동시에 하나만 돈다. 나머지는 줄을 서고, 기다리는 작업이 3개면 새 업로드는
  "지금은 기다리는 사진이 많아요…" 로 거절된다 (HTTP 503).
- **한 장에 3~5 분** (팀 PC 기준). EC2 CPU 에서는 인스턴스 유형에 따라 더 걸릴 수 있다.
- **재시작하면 진행 중 작업이 사라진다.** 작업 목록은 메모리에만 있다 (갱신 · 서버 재부팅 · 서비스 오류 재시작 모두).
  이미 끝난 결과는 폴더가 남아 있으면 다시 열린다.
- **결과는 24 시간 뒤 삭제된다.** 그 뒤 같은 결과 주소는 "없는 작업" 이 된다.
- **서버가 꺼지면 웹도 안 보인다.** 프론트를 따로 배포하지 않으므로 인스턴스를 중지하면 화면 자체가 안 뜬다.
- 누구나 올릴 수 있다 (인증 없음). 올린 사진은 결과와 함께 24 시간 서버에 남는다.
- `sslip.io` 는 외부 무료 서비스다. 그 서비스가 멈추면 주소가 풀리지 않는다.
