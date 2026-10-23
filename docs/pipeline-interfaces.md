# 파이프라인 관통 결과와 단계 사이 계약 (J6-1 · J6-2)

사진 1장 → 깊이 → 그래프 → 순환 처리 → 배정 → 배치 → 절단 SVG 를 `scripts/run_pipeline.py` 로
끝까지 돌려, 단계 사이 인터페이스가 맞물리는지 본 기록이다. 목적은 결과의 질이 아니라
**인터페이스 오류를 11주차 전에 찾는 것**이다.

```
python scripts/run_pipeline.py p054_portrait_cc0            # 한 장
python scripts/run_pipeline.py p054_portrait_cc0 --reuse    # 분할 · 깊이는 있으면 다시 쓴다
```

산출은 `data/out/pipeline/<id>/` (커밋하지 않는다). `pipeline_report.json` 에 단계별 시간 ·
성공 여부와 계약 불일치 (`mismatches`) 가 들어 있다. 조건: 판정 표본 10장, τ = 0.05,
순환 처리 그리디, 매팅 켬, scope = all.

## 1. 결과 요약

**10장 모두 끝까지 통과했다.** 단계 실패 0건, 계약 불일치 0건, 조립 정합 검사 10/10 통과,
`place` 실패로 스텁 z 를 쓴 경우 0건.

| 사진 | 분할 영역 | 병합 후 | 순환 성분 | 삭제 간선 | 병합 그룹 | 시트 | 지지 안 되는 조각 | 최소 IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p021 | 44 | 27 | 1 | 1 | 0 | 5 | 2 | 0.9960 |
| p023 | 59 | 45 | 1 | 11 | 0 | 3 | 4 | 0.9960 |
| p025 | 86 | 65 | 2 | 26 | 0 | 5 | 24 | 0.9956 |
| p029 | 82 | 64 | 1 | 15 | 0 | 4 | 22 | 0.9947 |
| p035 | 13 | 13 | 1 | 1 | 0 | 3 | 1 | 0.9983 |
| p039 | 30 | 29 | 1 | 1 | 0 | 3 | 5 | 0.9965 |
| p041 | 142 | 67 | 1 | 11 | 0 | 3 | 24 | 0.9924 |
| p046 | 65 | 58 | 1 | 3 | 0 | 4 | 28 | 0.9934 |
| p049 | 47 | 26 | 1 | 2 | 0 | 5 | 8 | 0.9960 |
| p054 | 19 | 19 | 0 | 0 | 0 | 3 | 2 | 0.9975 |

시간 (한 장, CPU): 분할 80~125 s, 깊이 13~24 s, 배정 3~110 s (p041 이 가장 느림),
도면 8~43 s. 한 장에 3~5 분이다.

## 2. 단계 사이 계약

관통에서 검사한 것과 그 결과다. 검사는 `run_pipeline.py` 가 단계 경계마다 한다.

| 경계 | 계약 | 결과 |
| --- | --- | --- |
| segment → depth | 라벨맵과 깊이맵이 같은 작업 해상도 (장변 1024) | 맞음 |
| depth | float32, [0, 1], 클수록 멂 | 맞음 |
| segment/merge | `check_contract` — id 0..N-1 연속, 한 라벨 한 연결 성분 | 맞음 |
| merge → graph | 그래프 정점 id 집합 = 라벨 id 집합 | 맞음 |
| graph | relation 방향이 `structures.is_in_front` 규약과 같다 (`DepthConventionError`) | 위반 없음 |
| cycles → assign | 해소되지 않은 순환 없음 | 없음 |
| assign | 배정의 id 집합 = 라벨 id 집합 (**병합 전 id**), 시트 번호 0..n-1 연속 | 맞음 |
| assign → place | 같은 `resolved` 그래프와 scope 로 `place` | 10장 모두 배치됨 |
| place → drawings | z 의 키 = 도면의 시트 번호 | 맞음 |
| drawings → assembly | 시트 · 슬롯 · z 정합 (`check_assembly`) | 10/10 통과 |

### id 의 두 가지 뜻 — 오류는 아니지만 틀리기 쉽다

- 배정 파일 (`assignment.json`) 의 `regionToSheet` 는 **축약 전** id (라벨맵 · v1 graph.json 과 같다).
- 비용표 (`assign_cost.json`) 와 `local_search` 의 시트 맵은 **축약 후** id (병합 그룹의 대표 = 최솟값).
- 축약 후 시트 맵은 `expand_sheet(resolved, groups, compact_sheets(sheet))` 를 거쳐야 축약 전 id 가 된다.
  `run_pipeline.py` 는 이를 거쳐서 `place` · 도면에 넘긴다. 이 변환을 빼고 넘기면 병합 그룹이 있는
  사진에서만 id 가 어긋난다 (아래 3-2 때문에 지금은 드러나지 않는다).

## 3. 불일치 · 미검증 목록

**스키마 · id 불일치는 한 건도 나오지 않았다.** 아래는 계약이 아니라 설계 · 검증 범위의 문제다.

### 3-1. 지지 안 되는 조각이 많다 (예은 확인)

도면이 `floating` 으로 센 조각 (프레임에 닿지 않고 아래 시트로 지지되지 않는 연결 성분)이
영역 수가 많은 사진에서 크다: p025 24, p029 22, p041 24, p046 28. 배정은 지지 비용
(`SupportLength`, λ_c) 을 넣고 풀었는데도 남는다.

- 가설 A: 배정의 지지 비용 정의 (`graph/assign_local.py`) 와 도면의 `floating` 판정
  (`geometry/drawing.py` → `graph/connectivity.find_unanchored`) 이 다른 기준이다.
- 가설 B: 비용의 가중 (λ_c) 이 낮아 다른 항에 밀린다.
- 해야 할 일: 같은 사진에서 `SupportLength.n_floating(sheet)` 과 도면의 `floating` 개수를 견준다.
  `run_assign.py` 가 이미 `n_floating` 을 manifest 에 적으니, 같은 시트 맵이면 두 값이 같아야 한다.

### 3-2. 병합 경로가 검증되지 않았다

10장 모두 순환 처리가 **간선 삭제**를 골랐고 병합 그룹은 0개다. 그래서 `contract_merge_groups` ·
`expand_sheet` · 병합 그룹이 낀 id 변환은 이 관통에서 실행되지 않았다. 합성 입력 (`graph/synth.py`)
으로 병합을 강제해 관통을 한 번 더 봐야 한다.

### 3-3. 삭제 간선 수가 크다

p025 26개, p029 15개, p023 11개, p041 11개. 그리디 순환 처리의 비용이 큰 장에서
정확해 (`--cycles ilp`) 와 얼마나 다른지는 J6-4 비교와 이어서 본다. 이 관통은 그리디만 돌렸다.

### 3-4. `boundary.npz` 경로 미검증

`graph_from_labels` 는 `boundary` 를 안 주면 라벨맵에서 경계를 직접 센다 (`adjacency.boundary_by_key`).
이 관통은 그 경로만 탔다. 예은 Y1-12 가 만든 CSR · 쌍별 키 파일을 `run_relation.py --boundary` 로
읽는 경로와 값이 같은지는 확인하지 못했다.

### 3-5. 배정이 그리디 순환 처리 + 국소 탐색뿐

정수계획 정확해 (`assignment_exact.json`), 구간 DP (`baselines/interval_dp.py`) 는 관통에 넣지 않았다.
관통은 파이프라인 기본 경로만 본다. 방법 비교는 `docs/compare.md` 의 별도 입력이다.

### 3-6. 경고

- p021 도면 단계에서 `Thresholded incomplete Cholesky decomposition failed ... PERFORMANCE WARNING`
  (매팅 쪽 선형계 풀이, 성능 경고. 결과는 정상: 최소 IoU 0.9960).
- 나머지 8장의 로그에는 `warning` · `Traceback` 이 없다 (p054 는 로그를 저장하지 않았고 화면 출력에는 없었다).

### 3-7. 이 관통이 보지 않은 것

- 단계 **내용**의 옳음 (분할이 사람이 보기에 맞는지, 깊이 방향이 맞는지) 은 다루지 않았다.
  깊이 방향은 `direction_probe` 와 `DepthConventionError` 가 형식만 본다.
- 절단 SVG 의 제조 유효성 (`run_validity.py`) 은 관통에 넣지 않았다. 정합 검사는 탭 · 슬롯 · z 만 본다.
- 한 PC (CPU) 에서만 돌렸다. 컴퓨터가 다르면 부동소수 끝자리 때문에 비용이 달라질 수 있다.

## 4. 정할 것

1. 3-1: 지지 비용과 `floating` 의 기준을 같게 맞출지, 어느 쪽이 맞는지 (예은).
2. 3-2: 병합 강제 합성 입력으로 관통을 추가할지 (정아람 · 예은).
3. 3-4: `boundary.npz` 를 관통의 기본 입력으로 쓸지 (윤교 · 예은).
4. 이 관통을 CI 나 회귀 확인에 넣을지. 한 장에 3~5 분이라 10장은 40분쯤이다. `--reuse` 로 분할 · 깊이를 건너뛰면 단축된다.
