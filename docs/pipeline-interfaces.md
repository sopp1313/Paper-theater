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
| depth → segment (`--fill-missed`, 기본 켬) | 놓친 화소를 깊이로 채울 때는 깊이가 먼저다. 같은 작업 해상도 | 맞음 (#172) |
| depth | float32, [0, 1], 클수록 멂 | 맞음 |
| segment/merge | `check_contract` — id 0..N-1 연속, 한 라벨 한 연결 성분 | 맞음 |
| merge → graph | 그래프 정점 id 집합 = 라벨 id 집합 | 맞음 |
| graph | relation 방향이 `structures.is_in_front` 규약과 같다 (`DepthConventionError`) | 위반 없음 |
| cycles → assign | 해소되지 않은 순환 없음 | 없음 |
| assign | 배정의 id 집합 = 라벨 id 집합 (**병합 전 id**), 시트 번호 0..n-1 연속 | 맞음 |
| assign → place | 같은 `resolved` 그래프와 scope 로 `place` | 10장 모두 배치됨 |
| drawings → print | 인쇄 시트 = z 시트, 도면 시트 마스크 ⊆ 인쇄 마스크 (영역 ∪ 띠 ∪ 지지대 ∪ 프레임), 같은 매팅 라벨맵 | p054 맞음 (띠 47,459 px) |
| place → drawings | z 의 키 = 도면의 시트 번호 | 맞음 |
| drawings → assembly | 시트 · 슬롯 · z 정합 (`check_assembly`) | 10/10 통과 |
| place → drawings (J6-6) | `build_sheet_drawings(z_mm=…)` 가 시트 마스크에 노출 띠 · 지지대를 더한다. 인쇄가 `plain` (`--print-inpainter none`) 이면 띠는 더하지 않는다 | p054 맞음 |
| assembly → validity (J6-9) | 마스크 (`SheetDrawing.mask`, 띠 · 지지대 포함) · 탭 달린 SVG 두 단계 모두 `run_validity` 와 같은 규칙으로 잰다 → `validity.json` | p054 마스크 0.579 → SVG 0.632 (19 영역, 위반 7) |
| 전 단계 → export (J6-7) | `index.json` 의 시트 번호 · SVG · z 가 `z.json` 과 같다 | p054 맞음 |

### 웹 뷰어 입력 (J6-7)

관통 폴더 (`data/out/pipeline/<id>/`) 가 그대로 뷰어 입력이다. `export` 단계가 아래를 더 쓴다.

| 파일 | 내용 |
| --- | --- |
| `index.json` | `{imageId, unit, sheets: [{sheet, file, print, zMm}], base, sideWall, graph, validity}` — `web/src/lib/drawing.ts` 의 `IndexFile`. 인쇄 그림이 없으면 `print: null` |
| `assign.json` · `place.json` · `graph.json` | `AssignFile` · `PlaceFile` · `GraphFile` (`web/src/types/schema.d.ts`). 그래프는 배정과 같은 id (순환을 푼 `resolved`) |
| `validity.json` | 두 단계 통과율 · 위반 목록 (시트 mm 좌표) |

### 웹 업로드 (J6-8)

```bash
python scripts/serve.py --print-inpainter telea    # 서버 :8000 (표준 라이브러리만)
cd web && npm run dev                              # /api 를 :8000 으로 넘긴다
```

`POST /api/jobs?name=<파일명>` (본문 = 사진) → `GET /api/jobs/<id>` 를 폴링 (`pipeline_report.json` 을
단계마다 써서 진행 상태를 읽는다) → `GET /api/jobs/<id>/files/<파일>` · `download.zip`.
결과 화면의 세부 조절은 `POST /api/jobs/<id>/rerun` (본문 = `params.json` 과 같은 모양의 설정 JSON) 으로
같은 사진을 새 작업으로 다시 돌린다. θ · g* · λ 는 `PT_*` 환경변수, K 는 `--k` 로 넘기고 분할 · 깊이는 복사한
캐시를 `--reuse` 로 다시 쓴다. 웹은 결과를 열 때 `params.json` 을 읽어 슬라이더를 그 값에 놓는다. 파이프라인은
한 번에 하나만 돈다. 한 장에 3~5 분이고 SAM 이 메모리를 많이 쓴다 — 여유 메모리가 모자라면 `segment` 에서
네이티브 크래시 (종료 코드 3221225477) 로 죽을 수 있다 (이 경우 서버는 `failed` 로 알린다).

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

참고: 순환 처리를 정확해로 한 fixtures v3 (`build_fixtures_v3.py`) 에서는 p049 가 병합 그룹 1개
(34 영역 → 30) 를 골랐다. `run_place_v1.py --fixture v3` 가 그 장에서 배치 · 노출까지 문제없이 돌았으므로
`expand_sheet` 이후의 id 는 맞다. 다만 이 관통 (`run_pipeline.py`, 그리디) 으로 병합 경로를 탄 것은 아니다.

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

### 3-8. 고립 영역 하나가 z 를 상자 끝까지 민다 (p035, v3 배정)

`run_place_v1.py --fixture v3` 에서 p035 만 z 최대가 **50.0 mm** (= T) 다. 나머지 9장은 7~14 mm.

- 시트 0~2 는 가림 쌍 제약 (g* = 7 mm) 이 있고 z = 0 / 3.5 / 7.0 mm 로 정해졌다
  (g* 를 인접 간선에만 걸게 바뀐 뒤로는 0 / 7 / 14 mm).
- 시트 3 은 **region 29 하나** (760 px, 깊이 1.0 = 가장 멂, 프레임에 닿음) 뿐이다.
  이웃 쌍 (21-29, 28-29) 의 신뢰도가 0.0 이라 방향 미정으로 남았고, 방향 미정 쌍은 `place` 가 제약으로 쓰지 않는다.
  그래서 region 29 를 지나는 살아 있는 간선이 0개다.
- 시트 2→3 간격에는 `g ≥ g_min` 과 `Σg ≤ T` 말고는 제약이 없다. `place_sheets` 는 `Σ log g_k` 를
  최대화하므로 남은 폭 (약 43 mm) 을 그 간격이 전부 가져간다 (7.0 → 50.0).
- 영향: region 29 는 노출 · 결함 계산의 가림 쌍에 들어가지 않고 시트 0~2 의 간격은 그대로이므로
  p035 의 노출 · 결함 수치는 영향받지 않았을 것으로 본다 (z 를 바꿔 다시 계산해 확인하지는 않았다).
  물리적으로는 760 px 조각 하나 때문에 상자 깊이를 끝까지 쓴다.
- 이 보고에서는 **코드를 바꾸지 않고** 주석으로만 남긴다 (J6-3). 고치려면 두 가지가 있다.
  - A: `place_sheets` 에서 가림 쌍이 없는 간격에 상한을 둔다 (예: g* 를 넘지 못하게). 상수 해석을 합의해야 한다.
  - B: 간선 없는 시트 (고립 영역) 를 배정 단계에서 이웃 시트에 합친다. 배정 쪽 변경 (예은).
- **A 로 정했다** (2026-11-15, 정아람 · 예은 동의). `place` 가 인접 가림 쌍이 하나도 걸치지 않는 간격에
  g* 상한을 건다 (`place.cap_free_gaps`). 근거:
  - v3 배정 10장에서 그런 간격은 p035 의 시트 2→3 하나뿐이다. 영역이 1개인 시트는 p049 시트 0 에도
    있지만 가림 간선이 있어 문제가 없다 — 문제는 영역 수가 아니라 간선 없는 간격이다.
  - B 는 정수계획 · 비용표를 다시 풀어야 하는데 표본에서 한 건뿐이다.
  - 다시 돌린 결과 (`run_place_v1.py --fixture v3`): p035 z = 0 / 7 / 14 / **50 → 21** mm. 노출 1,673.7 mm² ·
    결함 913.6 mm² · 최악 쌍 (11, 9) 는 그대로다 — 위의 「영향받지 않았을 것」 이 맞았다. 나머지 9장은 z · 노출 · 결함이 모두 같다.
  - 760 px 조각 하나에 시트 한 장을 쓰는 것은 그대로 남는다. 필요하면 B 를 따로 본다.

## 4. 정할 것

1. 3-1: 지지 비용과 `floating` 의 기준을 같게 맞출지, 어느 쪽이 맞는지 (예은).
2. 3-2: 병합 강제 합성 입력으로 관통을 추가할지 (정아람 · 예은).
3. 3-4: `boundary.npz` 를 관통의 기본 입력으로 쓸지 (윤교 · 예은).
4. 이 관통을 CI 나 회귀 확인에 넣을지. 한 장에 3~5 분이라 10장은 40분쯤이다. `--reuse` 로 분할 · 깊이를 건너뛰면 단축된다.
5. ~~3-8: p035 처럼 가림 간선이 없는 시트의 z 를 어떻게 다룰지~~ — A 로 적용했다. 빈 간격에 g* 를 쓰는
   해석 (`docs/constants.md` g* 절) 은 예은 동의 (2026-11-15). **완료.**
