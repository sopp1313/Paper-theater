# 기여 규약

## 브랜치

`main`에 직접 push하지 않는다. 항상 브랜치를 파고 PR을 올린다.

```
feat/<디렉터리>-<내용>      기능      feat/pixel-depth-wrapper, feat/graph-scc-detect
fix/<디렉터리>-<내용>       버그      fix/pixel-labelmap-gap
docs/<내용>                 문서      docs/constants-theta
chore/<내용>                설정·잡일 chore/gitignore-npz
```

`<디렉터리>`는 `src/paper_theater/` 아래 디렉터리 이름과 **일치시킨다**
(`pixel`, `graph`, `geometry`, `metrics`, `io`, `baselines`, `ablation`, `web`).

## 커밋 메시지

```
<type>(<scope>): <한 줄 요약>

필요하면 본문. 왜 고쳤는지를 쓴다. 무엇을 고쳤는지는 diff가 말한다.
```

`<scope>`는 브랜치와 같은 규칙, 즉 디렉터리 이름과 일치한다.

```
feat(pixel): guided filter 적용
fix(graph): SCC 크기 1을 순환으로 세던 문제
docs(constants): θ = 20° 근거 표 추가
chore(deps): opencv-python 제거, contrib만 유지
```

`<type>`은 `feat` `fix` `docs` `chore` `test` `refactor` `perf` 중 하나.

## PR

- `main` 보호: 직접 push 금지, **1인 이상 승인** 후 머지
- GitHub Student Developer Pack 승인 전에는 private 저장소의 브랜치 보호가
  걸리지 않으므로 **구두 규약으로 운영한다**. Pack이 승인되면 0-3을 실제 설정으로 바꾼다
- 제목은 커밋 메시지 규칙과 같게
- 본문에 대응하는 작업 항목 번호를 적는다 (예: `L1-5`, `Y1-12`, `J1-9`)
- 정본 파일을 건드리는 PR은 **3인 전원 확인**. 정본은 다른 두 사람의 코드를
  동시에 깨뜨린다. 지금 정해진 정본은 상수(`src/paper_theater/config.py`)이고,
  JSON 스키마와 지표 정의의 정본은 0-8b 에서 확정한다

## 코드 스타일

```bash
black .
ruff check --fix .
```

pre-commit 훅을 쓰면 자동으로 걸린다.

```bash
pre-commit install
```

## 하지 않는 일

- 정본에서 생성되는 파일을 손으로 고치기
- 코드에 상수 숫자를 직접 쓰기 → `src/paper_theater/config.py`
- 가중치·사진·주석을 커밋하기 → README 규칙 1
- `*.png`, `*.svg` 를 `.gitignore`에 전역으로 추가하기
