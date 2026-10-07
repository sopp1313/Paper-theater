# 상수

> **이 문서는 사본이다.** 정본은 `src/paper_theater/config.py`다.
> 값을 바꿀 때는 `src/paper_theater/config.py`를 고치고 이 문서를 따라 고친다.
> 반대 방향은 없다. 코드에 숫자를 직접 쓰지 않는다.
>
> ```bash
> PYTHONPATH=src python -m paper_theater.config      # 현재 값과 유도값을 출력한다
> ```
>
> `tests/test_config.py`가 이 문서의 숫자를 검증한다. 이 문서를 고치고
> 테스트가 깨지면, 고친 쪽이 틀린 것이 아니라 코드를 같이 고치지 않은 것이다.

## 출력 사양 (제안서 1.1)

깊이 추정은 스케일과 오프셋을 모르는 상대 깊이를 내놓으므로, 물리 단위는
장면 깊이가 아니라 여기서 정의된다.

| 상수 | 값 | 뜻 |
| --- | --- | --- |
| `W_mm` | 148 mm | 시트 인쇄 폭. A5 단변 |
| `T_mm` | 50 mm | 상자 두께. 시트 간격 총합의 상한 |
| `g_min` | 3 mm | 최소 시트 간격. 탭·슬롯 두께 기준 |
| `w_f` | 5 mm | 프레임 테두리 띠 폭 (제안서 1.2) |
| `long_side_px` | 1024 px | 깊이 추정·분할 작업 해상도. 장변 기준 |
| `s` | 148 / 1024 = **0.144531 mm/px** | 픽셀 스케일 |

### 단위 규약

| 대상 | 단위 |
| --- | --- |
| 경계 길이, 영역 거리 | px → `× s` 로 mm 환산 |
| 시트 z, 간격 g | mm |
| 허용 노출 E | mm² |

장면의 상대 깊이는 가림 방향 결정, 관계 신뢰도, 병합 기준, 깊이 왜곡
비용에만 쓰인다. **물리 z로 직접 변환하지 않는다.** 시트의 z는 3.3의 볼록
최적화만이 결정한다.

## 관람 반각 θ = 20° — 확정 (0-19)

| θ | 검사 반경 `T_mm·tanθ/s` | 이미지 폭 대비 |
| --- | --- | --- |
| 15° | 93 px | 9.1 % |
| **20°** | **126 px** | **12.3 %** |
| 30° | 200 px | 19.5 % |

θ가 30°이면 검사 반경이 화면 폭의 20 %가 되어 거의 모든 영역 쌍이 간선
후보가 된다. 그래프가 조밀해지면 다음 세 가지가 동시에 망가진다.

1. 강결합 성분이 하나로 뭉쳐 순환 처리가 무의미해진다
2. 정확해 가능 규모(정점 30개)를 크게 벗어난다
3. G1이 100 %로 나와 판별력을 잃는다

실제 관람 각도로도 18~20°가 현실적이므로 **20°에서 출발해 3주차 표본에서
조정한다.** 조정하면 이 표와 `src/paper_theater/config.py`를 함께 고치고, 그 시점 이전에
산출한 지표는 θ가 다르므로 재측정 대상임을 `docs/gates.md`에 적는다.

θ 하나가 세 최적화 문제의 제약 집합을 동시에 결정한다. 그래서 θ는
알고리즘 파라미터이면서 웹 뷰어의 카메라 제한이기도 하다. 지표와 화면이
같은 대상을 가리키게 하려는 것이다 (제안서 6절).

### θ에서 유도되는 값

| 유도값 | 식 | θ=20°에서 |
| --- | --- | --- |
| 비인접 쌍 검사 반경 | `T_mm·tanθ/s` | 126 px |
| 인페인팅 최대 띠 폭 | `T_mm·tanθ/s` | 126 px (같은 식) |
| 노출 띠 폭 (간격 g에서) | `g·tanθ/s` | g=3mm에서 7.6 px |

검사 반경이 `T_mm`(간격 총합 상한)을 쓰는 것은 **보수적** 상한이다. 어떤
배정·배치에서도 발생 가능한 시차 겹침을 모두 포함하는 상위집합이다. 3.3에서
z가 확정되면 실제 간격으로 1회 재검사하여, 불필요했던 간선 수를 보고한다
(제안서 2.3, 스키마 `OcclusionEdge.redundant_after_placement`).

## 모델 체크포인트 — 확정 (0-11b)

| 대상 | 값 | 근거 |
| --- | --- | --- |
| 깊이 추정 | `depth-anything/Depth-Anything-V2-Small-hf` | Small로 시작. 정확도 부족이 관측되면 Base 검토 |
| 영역 분할 | **SAM `vit_b`** (`sam_vit_b_01ec64.pth`, 375 MB) | 정점 30~80개 목표면 충분하다 |
| 인페인팅 | `simple-lama-inpainting` 0.1.2 | `--no-deps` 로 설치한다. 방법은 `requirements.txt` |
| 벡터화 | **미정** | 0-11e = 정아람 J1-9. 벡터화 담당이 정한다 |
| 추론 장치 | **CPU** | 팀 환경에 NVIDIA GPU 없음 (Intel Iris Xe) |

**버전이 다르면 3인의 분할 결과가 달라져 지표 비교가 무의미해진다.**
해시는 `scripts/weights.lock.json`에 고정한다.

### potrace 백엔드 — 미정 (0-11e)

**0-11e 는 정아람 J1-9 와 같은 항목이므로 한 번만 한다.** 벡터화 담당이
정하고 그 결과를 이 표에 적는다.

| 방법 | 참고 |
| --- | --- |
| `pypotrace` | 빠르다. libpotrace 헤더가 필요해 Windows 설치가 까다롭다 |
| `potracer` (순수 파이썬) | 설치가 쉽다. 느리다 |
| 시스템 `potrace` + subprocess | 설치가 쉽다. 배포 시 외부 의존성이 남는다 |

3인이 Windows를 쓴다는 점과, 시트 수가 한 자릿수라 속도가 병목이 아니라는
점이 판단 재료다. 정해지면 `src/paper_theater/config.py` 의
`potrace_backend` 와 이 표를 함께 고친다.

### 장치 선택 근거 (0-14)

팀 기본 환경은 Intel Iris Xe 내장 그래픽 + CPU다. CUDA가 없으므로 CPU
빌드로 통일한다. **CPU판과 CUDA판을 섞어 깔면 추론 결과가 미세하게
달라진다.** NVIDIA GPU를 쓰게 되는 사람이 생기면 임의로 바꾸지 말고 3인이
합의한 뒤 `src/paper_theater/config.py`와 이 문서를 함께 고친다. `check_env.py`가
CUDA가 있는데 config가 cpu인 상태를 실패로 잡는다.

CPU 추론 시간은 `python scripts/check_env.py --bench`로 측정한다. 측정값이
장당 수 분을 넘으면 1024px 작업 해상도를 재검토한다.

## 픽셀 도메인 파라미터

| 상수 | 값 | 뜻 |
| --- | --- | --- |
| `guided_filter_radius` | **0 = 자동** | `max(2, round(업샘플 배율))`. 고정 8 은 배율 1.38 배에서 오히려 뭉갰다 |
| `guided_filter_eps` | **1e-2** | guide 를 [0,1] RGB 로 쓸 때. 1e-3 이하면 공분산이 특이해져 오히려 뭉갠다 |
| `depth_raw_larger_is_near` | True | Depth Anything 원출력은 클수록 가깝다. **L1-3 에서 확인** (p001: 위 0.17, 아래 4.81) |
| `depth_normalization` | **log** | -log(시차) 후 [0,1]. 선형은 p001 에서 화소 85% 가 0.7 이상에 몰려 τ 병합이 무너졌다 |
| `depth_clip_percentile` | 1 ~ 99 | 로그에서 하늘 쪽이 발산하지 않게 자른다 |
| `jbu_diameter` / `jbu_sigma_color` / `jbu_sigma_space` | 9 / 0.1 / 8 | joint bilateral 비교군 (L1-11) |
| `naive_downscale` | 4 | ablation 1/4 다운·업샘플 (L1-10). 경계 보존 없는 대조군. 옛 프로토타입이 남아 있지 않아 현 구현으로 확정 |
| `min_region_area_px` | 400 px | 이보다 작은 성분은 이웃에 흡수 (L1-6) |
| `min_region_width_px` | 4 px | 이보다 가는 성분도 흡수. 면적으로 못 잡는 가장자리 띠용 |
| `region_connectivity` | 4 | 한 라벨 = 4-연결 단일 성분. 예은과 합의 |
| `sam_points_per_side` | 32 | L1-8에서 3조합 실험 후 확정 |
| `sam_pred_iou_thresh` | 0.88 | 위와 같음 |
| `sam_min_mask_region_area` | 400 px | 위와 같음 |
| `target_vertices` | 30 ~ 80 | 미달이 많으면 L2-6(SLIC 세분) 착수 |
| `boundary_band_px` | 3 px | 공유 경계 ±k px 밴드. 이 밴드의 깊이 중앙값으로 방향 결정 (L2-8) |
| `sam_stability_score_thresh` | 0.95 | SAM 기본값. 경계 불확실한 마스크를 여기서 버림 (L1-8) |
| `sam_crop_n_layers` | 0 | 1 이상이면 여러 배율로 재시도. 느려짐 |
| `sam_sweep` | 3조합 | L1-8 파라미터 스윕 후보 (points/iou/stability/min_area) |
| `sam_preset_week3` | 48 / 0.80 / 0.88 / 400 px | 이름 붙은 프리셋 `week3` (points/iou/stability/min_area). 3주차 잠정 판정의 명령줄 값. min_area 는 기본값 그대로이고 앞의 세 값만 다르다. **기본값 아님** — 게이트는 `default` 와 `week3` 둘 다 통과해야 한다 (docs/gates.md) |
| `merge_tau_sweep` | 0.05 / 0.10 / 0.15 / 0.20 | L2-4 τ 스윕 후보 |
| `merge_hist_bins` | 256 | 병합 판정에서 깊이 백분위를 근사하는 히스토그램 구간 수 |
| `direction_min_depth_diff` | 0.005 | 밴드 중앙값 차가 이보다 작으면 방향 미정 (L2-8) |
| `depth_uncertainty_method` | **tta_std** | 입력 변환 추론의 화소별 표준편차 (L2-1a 확정). 근거는 아래 「깊이 불확실도 방식」 |
| `depth_uncertainty_variants` | identity / hflip / gamma 0.85 / gamma 1.15 | tta_std 의 입력 변환 4 개. 추론 4 회 (CPU 2 코어에서 회당 약 1.4 s) |
| `confidence_scale` | 0.8 | L2-11 임시 신뢰도 c = x/(x+scale), x = \|Δd\|·L. p001 인접 간선 x 중앙값. 중앙값 간선이 0.5 |

## 깊이 불확실도 방식 (L2-1a, 2026-10-04 확정)

**`tta_std` 로 확정한다.** 입력을 조금씩 바꿔 (원본 · 좌우 반전 · gamma 0.85 · gamma 1.15) 네 번
추론하고, 변환을 되돌린 뒤 정규화 · 업샘플까지 거친 깊이맵들의 화소별 표준편차를 쓴다.
구현은 L4-1 이다.

후보는 둘이었다. (a) 입력 미세 변환 추론 분산 = `tta_std`, (b) guidedFilter 전후 잔차 =
`guided_residual`.

**측정** — 초기 주석 10장(`docs/dataset.md`)의 인접 쌍 1,263개(「모름」 1개 제외). 쌍마다
경계 밴드(±3 px) 화소의 불확실도 평균을 내고, 그 값이 아래 두 가지를 가려내는지 AUC 로
쟀다. 0.5 는 무작위, 1.0 은 완전 분리다. 예측은 L2-8 그대로다 (밴드 중앙값 차, δ = 0.005).

| 특징 | 예측이 틀린 쌍 (전체 1,263) | 방향을 낸 쌍 중 정답이 「가림 없음」 (1,045 중 259) | 깊이 차와의 상관 |
| --- | ---: | ---: | ---: |
| (a) `tta_std` | 0.575 | **0.642** | 0.14 |
| (b) `guided_residual` | 0.377 | 0.399 | 0.82 |
| 깊이 차 (작을수록 오류, 현재 특징) | 0.666 | 0.599 | — |
| 경계 길이 (짧을수록 오류, 현재 특징) | 0.469 | 0.473 | — |

- (b) 는 불확실도가 아니다. 깊이 차와 상관 0.82 라 깊이 경계가 셀수록 커지는 값이고,
  AUC 가 0.5 아래다 (클수록 오히려 덜 틀린다). 이미 있는 「깊이 차」 특징과 겹친다.
- (a) 는 깊이 차와 거의 독립(상관 0.14)이다. 방향을 냈고 정답에 앞뒤가 있는 786쌍을
  깊이 차 3분위로 나눠도 각 분위 안에서 AUC 0.60 / 0.59 / 0.72 로 정보를 더한다.
- 비용: 추론 1 회 약 1.4 s (CPU 2 코어, Small). 4 회면 장당 약 6 s 로 분할(SAM)보다 작다.

**한계** — 사진 10장, 주석자 1명(3인 주석 전)이다. 변환 조합은 이 측정에서 고른 것이라
다른 조합은 재지 않았다. AUC 0.6 안팎은 약한 신호이므로 가중치는 0 으로 두고
9~10주차 학습에서 정한다. 3인 주석(40장)이 끝나면 이 표를 다시 잰다.

## 채움 신뢰도 (L4-3)

`c(p) = exp(-d(p)/τ_c) · (1 - H(p))`. `d` 는 가장 가까운 영역 경계까지의 거리 [px],
`H` 는 경계 건너편 영역의 질감 복잡도다 (`pixel/inpaint.py`).

| 상수 | 값 | 비고 |
| --- | --- | --- |
| `placement.fill_confidence_tau_c_mm` | 1.44 mm | 2026-10-04 확정 (정아람). mm 로 저장하고 쓸 때 `CFG.fill_confidence_tau_c_px` 로 바꾼다 |
| `pixel.fill_texture_ref_percentile` | 99 | **임시**. `H` 의 정규화 기준. 제안서에 `H` 정의가 없어 영역 안쪽 평균 기울기 크기 ÷ 사진 전체 기울기 크기의 이 백분위수로 잡았다 |

## 시트 간격 상한 g* (3.3)

`z_b − z_a ≤ g*` — 가림 관계가 있는 두 시트 a < b 사이 간격의 상한 (`geometry/place.py`).

| 상수 | 값 | 비고 |
| --- | --- | --- |
| `placement.gstar_mm` | 7 mm | 4주차 손 절단 표본 2호 실측 (정아람). 3주차 1호 실측값 5 mm 를 대체했다. **전역 상수**다. 원래 설계인 허용 노출 E 기반 쌍별 g*_ij 이분 탐색(J4-1)이 오면 대체한다. E(`allowed_exposure_mm2`)는 여전히 미정 |

`g_min` = 3 mm 이므로 시트를 하나 건너뛰는 가림 간선(`2·g_min = 6 mm ≤ g*`)까지는 배치되고,
둘 이상 건너뛰면 `(b−a)·g_min ≥ 9 mm > g*` 가 되어 배치가 불가능하다 (`PlacementInfeasible`). 배정 쪽 제약으로 넣을지는 예은과 협의 중이다.

## 관계 신뢰도 가중치 (제안서 2.3)

2주차에는 두 특징만 쓴다. 나머지 둘은 4주차 항목이므로 **가중치 0으로 두고
스키마 필드만 유지한다.** 제안서 21쪽: "신뢰도 설계가 덜 끝나도 스키마
필드는 먼저 확정한다."

| 특징 | 2주차 가중치 | 비고 |
| --- | --- | --- |
| 깊이 차 크기 | 1.0 | |
| 공유 경계 길이 | 1.0 | |
| 깊이 불확실도 | **0.0** | 방식 확정 (L2-1a, `tta_std`). 구현은 L4-1, 가중치 학습은 9~10주차 |
| T-junction 증거 | **0.0** | 4주차 (L2-9) |

40장에 대해 이미지 단위 5-fold 교차검증으로 학습·검증한다. 학습 전까지
위 값은 임시 초기값이며 `ConfidenceSpec.learned = False`가 그것을 표시한다.

측정하지 않은 특징은 "없음"으로 두고 **`0.0`으로 채우지 않는다.**
`0.0`은 "측정했고 0이었다"는 뜻이라 구별되어야 한다. 이 구분이 입출력
형식에 어떻게 반영될지는 0-8b(스키마 정본, 담당 이예은)에서 정한다.

## 최적화 파라미터 (제안서 3.1~3.2)

`config.OptimizationSpec`. 간선 가중치 w의 정의는 `graph/from_relation.py` `edge_weight`
에 있다.

| 이름 | 값 | 근거 |
| --- | --- | --- |
| `edge_weight_eps` (ε) | 1e-3 | 간선 가중치 w = ε·\|Δd\| 계수 (비인접, confidence 없는 인접). 인접은 w = boundary_len × confidence. 2026-09-30 확정 |

## 순환 통계 CSV 열 (Y2-2 ~ Y2-6)

정본은 `graph/cycle_stats.py` 의 `CSV_COLUMNS` · `EXTRA_COLUMNS` 와 각 값을 계산하는
`cycle_row` · `extra_row` · `classify_cycles` 다. 열이 바뀌면 코드와 이 절을 함께 고친다.
두 파일 모두 이미지 × 간선 범위(`edge_scope`)마다 한 줄이고, 배치(`scripts/run_g1_batch.py`)가
모든 이미지를 모아 `data/out/` 에 쓴다. 배치가 끝에 붙이는 열은 아래 「배치가 붙이는 열」.

간선 범위는 `graph/cycles.py` `scope_graph` 하나로 정한다. 살아 있는(deleted 가 아닌) 간선만 보고
방향 미정 쌍은 애초에 없다. 순환 성분은 **크기 2 이상이거나 self-loop 가 있는 SCC** 이고,
성분 순서는 최솟값 오름차순이다 (JSON `scc_id_*` 번호와 같다).

### cycle_stats.csv (`CSV_COLUMNS`)

| 열 | 뜻 |
| --- | --- |
| `image_id` | 사진 ID |
| `edge_scope` | `adj` 인접 간선만 (**G1 판정값**), `all` 비인접 포함 (참고값) |
| `n_vertices` | 그래프의 영역(정점) 수. 간선 범위와 무관하다 |
| `n_edges` | 그 범위의 살아 있는 간선 수 |
| `n_scc_ge2` | 순환 성분 수 (크기 2 이상 또는 self-loop) |
| `n_scc_ge3` | 그중 크기 `MIN_SCC`(3) 이상인 성분 수 |
| `max_scc_size` | 가장 큰 SCC 의 크기. 순환이 없어도 정점이 있으면 1, 정점이 없으면 0 |
| `scc_sizes` | 순환 성분 크기를 `;` 로 이은 것 (성분 순서). 순환이 없으면 빈 칸 |
| `scc_members` | 성분마다 region_id 를 `,` 로, 성분끼리 `\|` 로 이은 것. 순환이 없으면 빈 칸 |
| `has_scc_ge3` | 크기 3 이상 SCC 가 있으면 1, 아니면 0 (**G1 판정은 `adj` 줄의 이 열**) |
| `has_cycle_ge3` | 길이 3 이상 순환이 있으면 1, 아니면 0. SCC 와 따로 구해 서로 검산하며 어긋나면 `CycleInvariantError` |

### cycle_extra.csv (`EXTRA_COLUMNS`)

G1 에 함께 기록할 값 (`docs/gates.md` G1). 원인 분류는 τ 마다 따로 내므로 배치는 스윕 τ
마다 `adj` / `all` 두 줄씩, 병합 전 그래프 기준으로 쓴다. 판정값이 아니라 참고값이다.

| 열 | 뜻 |
| --- | --- |
| `image_id`, `edge_scope` | 위와 같다 |
| `min_sheets` | 순환 성분을 한 시트로 축약한 뒤 필요한 최소 시트 수 (최장 경로 + 1, 빈 그래프면 0) |
| `longest_path` | `max(min_sheets - 1, 0)` |
| `cause_tau` | 원인 분류에 쓴 τ. 분류하지 않았으면 빈 칸 |
| `n_region_depth_variation` | 영역 내부 깊이 변화 기인 성분 수. `cause_tau` 가 없으면 빈 칸 |
| `n_estimation` | 추정 오류 기인 성분 수. `cause_tau` 가 없으면 빈 칸 |
| `scc_causes` | 성분마다 원인을 `\|` 로 이은 것 (성분 순서, `cycle_stats.csv` 의 `scc_members` 와 같다). `cause_tau` 가 없으면 빈 칸 |
| `scc_max_range_area_pct` | 성분마다 `max_range` 를 낸 영역의 면적이 이미지 전체에서 차지하는 비율 [%] 를 `\|` 로 이은 것 (소수 둘째 자리). `cause_tau` 가 없으면 빈 칸 |

**원인 분류.** 성분 안에 내부 깊이 범위(p90 − p10)가 τ 를 **넘는** 영역이 하나라도 있으면
`region_depth_variation`(영역 내부 깊이 변화 기인), 없으면 `estimation`(추정 오류 기인).
범위가 정확히 τ 이면 `estimation` 이다. 범위는 정확한 백분위이고 병합(`pixel/merge.py`)은
히스토그램 근사라 병합 영역이 여기서 τ 를 살짝 넘을 수 있다.

이 분류는 **분할 입도 문제라고 단정하지 않는다.** 깊이 범위 필터와 같은 기준이라 실제 물체도
들어간다 — 합성 표본의 손바닥(범위 0.505, 면적 8.3 %)과 p041 영역 5(범위 0.569, 분할 실패,
면적 52.3 %)가 모두 `region_depth_variation` 이고, 둘을 가른 것은 면적이었다. 그래서
`scc_max_range_area_pct` 를 함께 기록하고, 면적으로 분류를 나누는 임계값은 두지 않는다
(근거 표본이 둘뿐). 보고서에 원인 비율을 적을 때 이 한계를 같이 적는다.

### 배치가 붙이는 열

`scripts/run_g1_batch.py` 가 두 CSV 끝에 `sam_preset`, `category`, `judged` 를 붙인다.
`category` 는 사진 폴더 `SOURCES.csv` 의 `type`(없으면 빈 칸), `judged` 는 판정 표본이면 1.

## 미정 상수

`src/paper_theater/config.py`에서 `Tbd` 센티넬로 두었다. 산술에 쓰이면 그 자리에서
예외가 난다. 0.0 같은 그럴듯한 기본값을 넣어두면 아무도 모르는 사이에 그
값으로 실험이 돌아간다.

| 상수 | 뜻 | 확정 시점 | 확정 방법 |
| --- | --- | --- | --- |
| `τ` (`merge_depth_range_tau`) | 인접 영역 병합 후 허용 깊이 범위 상한 | 2주차 | L2-4에서 3~4값 스윕 |
| `w_min` (`min_sheet_width_mm`) | 재료 최소 폭 | 3주차 | 손 절단 표본 1호에서 실측 |
| `E` (`allowed_exposure_mm2`) | 허용 노출 면적 | 3주차 | 손 절단 표본 1호, 간격별 노출 면적 실측 |
| `potrace_backend` | 벡터화 백엔드 | 0-11e | 정아람 J1-9 |

목적 함수 가중치 λ_d, λ_s, λ_c, λ_w 는 제안서가 값을 정해두지 않았고 시트
배정(3.2) 담당이 정하므로 `config.py` 에 아직 넣지 않았다. 정해지면 위 표에
함께 올린다.

확정할 때 세 곳을 함께 고친다: `src/paper_theater/config.py`, 이 문서, 그리고 그 값을
쓰기 시작한 커밋의 PR 본문에 근거.

## 유도값 (계산하지 말고 가져다 쓸 것)

| 이름 | 식 | θ=20°에서 |
| --- | --- | --- |
| `CFG.s_mm_per_px` | `W_mm / 1024` | 0.144531 mm/px |
| `CFG.nonadjacent_radius_px` | `T_mm·tanθ / s` | 125.9 px |
| `CFG.max_exposure_band_px` | 같은 식 | 125.9 px |
| `CFG.g_min_px` | `g_min / s` | 20.8 px |
| `CFG.fill_confidence_tau_c_px` | `τ_c / s` | 9.96 px |
| `CFG.w_f_px` | `w_f / s` | 34.6 px |
| `CFG.max_sheets_by_thickness` | `T_mm // g_min + 1` | 17 |

시트 수 상한은 두께 제약(위)과 Mirsky 정리 기반 상한(가림 그래프 최장 경로
길이 + 1, `O(V+E)`)의 **min**을 취해 쓴다 (제안서 3.2).
