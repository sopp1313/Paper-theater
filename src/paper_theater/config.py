"""상수 단일 출처 (0-8c).

코드 어디에서도 숫자를 직접 쓰지 않는다. 전부 여기서 가져온다.

    from paper_theater.config import CFG
    radius_px = CFG.nonadjacent_radius_px

``docs/constants.md``는 사람이 읽는 **사본**이다. 값을 바꿀 때는 이 파일을
고치고 ``docs/constants.md``를 따라 고친다. 반대 방향은 없다.

아직 정하지 못한 값은 :data:`TBD`로 둔다. ``TBD``를 실수처럼 쓰면
그 자리에서 예외가 난다. 0.0 같은 그럴듯한 기본값을 넣어두면 아무도
모르는 사이에 그 값으로 실험이 돌아간다.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

__all__ = ["CFG", "PROJECT_ROOT", "TBD", "Config", "Tbd"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""저장소 루트. src/paper_theater/config.py 에서 두 단계 위다."""


class Tbd:
    """아직 정해지지 않은 상수.

    산술에 쓰이면 예외를 낸다. 언제 정하기로 했는지를 함께 들고 있다.
    """

    __slots__ = ("due", "name", "note")

    def __init__(self, name: str, due: str, note: str = "") -> None:
        self.name = name
        self.due = due
        self.note = note

    def _fail(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError(
            f"상수 {self.name}가 아직 정해지지 않았다 (확정 예정: {self.due}). "
            f"{self.note} src/config.py 와 docs/constants.md 를 함께 고칠 것."
        )

    __float__ = _fail
    __int__ = _fail
    __add__ = __radd__ = _fail
    __sub__ = __rsub__ = _fail
    __mul__ = __rmul__ = _fail
    __truediv__ = __rtruediv__ = _fail
    __lt__ = __le__ = __gt__ = __ge__ = _fail

    def __repr__(self) -> str:
        return f"<TBD {self.name} due={self.due}>"

    def __bool__(self) -> bool:
        raise NotImplementedError(
            f"상수 {self.name}가 미정이다. 값의 존재 여부는 " f"is_tbd({self.name!r}) 로 검사할 것."
        )


def is_tbd(value: Any) -> bool:
    """미정 상수인지 검사한다. ``bool()``이 예외를 내므로 이걸 쓴다."""
    return isinstance(value, Tbd)


TBD = Tbd  # 편의 별칭

SAM_PRESETS = ("default", "week3")
"""이름 붙은 SAM 설정 (``PixelSpec.sam_preset``). 게이트 판정은 둘 다 통과해야 한다."""

SHARED_OUT_DIR = "_shared"
"""``data/out/`` 아래 프리셋과 무관한 산출물(깊이) 폴더. 라벨맵은 ``data/out/<preset>/<id>/``,
깊이는 ``data/out/_shared/<id>/`` 다 (scripts/run_g1_batch.py)."""


# ---------------------------------------------------------------------------
# 출력 사양 — 제안서 1.1. 물리 단위는 장면 깊이가 아니라 여기서 정의된다.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputSpec:
    """사용자 지정 출력 사양. 괄호 안이 기본값."""

    W_mm: float = 148.0
    """시트 인쇄 폭 [mm]. A5 단변."""

    T_mm: float = 50.0
    """상자 두께 [mm]. 시트 간격의 총합 상한."""

    g_min_mm: float = 3.0
    """최소 시트 간격 [mm]. 탭·슬롯 두께 기준."""

    w_f_mm: float = 5.0
    """프레임 테두리 띠 폭 [mm]. 제안서 1.2."""

    long_side_px: int = 1024
    """깊이 추정·분할의 작업 해상도. 장변 기준."""

    @property
    def s_mm_per_px(self) -> float:
        """픽셀 스케일 [mm/px]. s = W_mm / long_side_px."""
        return self.W_mm / self.long_side_px

    def px_to_mm(self, px: float) -> float:
        return px * self.s_mm_per_px

    def mm_to_px(self, mm: float) -> float:
        return mm / self.s_mm_per_px


# ---------------------------------------------------------------------------
# 관람 조건 — θ 하나가 세 최적화 문제의 제약 집합을 동시에 결정한다.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ViewingSpec:
    """관람 반각과 그로부터 유도되는 값."""

    theta_deg: float = 20.0
    """관람 반각 [도]. 관람자가 정면에서 좌우로 벗어날 수 있는 최대 각도.

    0-19에서 20°로 확정. 근거는 docs/constants.md 의 표.
    요지: 30°이면 검사 반경이 화면 폭의 20%가 되어 거의 모든 영역 쌍이
    간선 후보가 된다. 그래프가 조밀해지면 강결합 성분이 하나로 뭉쳐 순환
    처리가 무의미해지고, 정확해 가능 규모(정점 30개)를 크게 벗어나며,
    G1이 100%로 나와 판별력을 잃는다. 실제 관람 각도로도 18~20°가
    현실적이다. 3주차 표본에서 조정한다.
    """

    @property
    def theta_rad(self) -> float:
        return math.radians(self.theta_deg)

    @property
    def tan_theta(self) -> float:
        return math.tan(self.theta_rad)


# ---------------------------------------------------------------------------
# 모델 체크포인트 — 3인이 같은 버전을 쓰지 않으면 지표 비교가 무의미해진다.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """체크포인트 고정 (0-11b). 값을 바꾸면 3인이 동시에 바꿔야 한다."""

    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    """Depth Anything V2. transformers 허브 ID."""

    sam_variant: Literal["vit_b", "vit_l", "vit_h"] = "vit_b"
    """SAM 변종. 정점 30~80개 목표면 vit_b(375MB)로 충분하다 (0-11b)."""

    sam_checkpoint_name: str = "sam_vit_b_01ec64.pth"

    lama_model_id: str = "simple-lama-inpainting"
    """LaMa 인페인팅. 4주차 연결 예정."""

    potrace_backend: str = "potracer"
    """벡터화 백엔드. potracer 0.0.4 (순수 파이썬). 0-11e = 정아람 J1-9 에서 확정 (2026-10-13).

    3인 모두 Windows 라 pip 하나로 설치되는 것을 골랐다. 시트 수가 한 자릿수라 속도는
    병목이 아니다. 근거는 docs/constants.md.
    """

    @property
    def sam_checkpoint_path(self) -> Path:
        return PROJECT_ROOT / "models" / self.sam_checkpoint_name


# ---------------------------------------------------------------------------
# 픽셀 도메인 파라미터 — 이윤교
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PixelSpec:
    """깊이 추정·분할·관계 추출 파라미터."""

    guided_filter_radius: int = 0
    """cv2.ximgproc.guidedFilter 반경 [px]. **0 이면 업샘플 배율에서 자동으로 정한다.**

    반경은 키우는 폭에 맞춰야 한다. 고정 8 을 쓰다가 실제 사진에서 guided 가
    joint bilateral·naive 보다 흐려졌다. 원인은 Depth Anything 원출력이 518x742,
    작업 해상도가 709x1024 라 배율이 1.38 배뿐인데 반경 8 로 뭉갰던 것이다.
    자동값은 max(2, round(배율)) 이다.
    """
    """cv2.ximgproc.guidedFilter 반경 [px]. 원본 컬러를 guide로 쓴다."""

    guided_filter_eps: float = 1e-2
    """guide 를 [0,1] RGB 로 정규화했을 때의 값이다.

    1e-3 이하로 두면 안 된다. RGB 세 채널이 비슷한 곳(평탄한 하늘, 회색 벽)에서
    3x3 공분산이 거의 특이해져, guidedFilter 가 경계를 보존하기는커녕 반경 전체를
    선형 경사로 뭉갠다. naive 블러보다 흐려진다. 실제로 테스트에서 잡혔다
    (tests/pixel/test_depth.py::test_guided_filter_survives_gray_guide).
    """

    depth_raw_larger_is_near: bool = True
    """Depth Anything V2 원출력의 방향. True 면 값이 클수록 가깝다(disparity).

    depth.py 가 이걸 보고 뒤집어 "클수록 멀다" 로 저장한다. 공식 문서에 명시가
    없어 **L1-3 육안 확인으로 확정**한다. 틀렸으면 이 값만 바꾼다.
    """

    depth_normalization: str = "log"
    """원출력(시차) → [0,1] 변환. "log" 또는 "linear".

    "linear" 는 시차를 선형으로 뒤집는데, 가까운 물체 하나가 값 범위를 다 차지해
    먼 쪽이 0.7~1.0 에 몰린다. p001 에서 화소의 85% 가 0.7 이상이었고 τ=0.2 병합이
    61 영역을 5 개로 뭉갰다. "log" 는 -log(시차) 라 거리 비율을 같은 간격으로 펼친다.
    제안서 3.3 이 지각 깊이를 log 로 정의한 것과 같은 생각이다.
    """

    depth_clip_percentile: tuple[float, float] = (1.0, 99.0)
    """정규화 전에 이 백분위 밖을 잘라낸다. 하늘처럼 시차가 0 에 가까운 곳이
    로그에서 발산해 범위를 다 차지하는 걸 막는다.
    """

    jbu_diameter: int = 9
    """joint bilateral 비교군 (L1-11) 이웃 지름 [px]."""

    jbu_sigma_color: float = 0.1
    """joint bilateral 색 표준편차. guide [0,1] 기준."""

    jbu_sigma_space: float = 8.0
    """joint bilateral 공간 표준편차 [px]."""

    naive_downscale: int = 4
    """ablation (L1-10) — 경계 보존 없이 1/4 다운·업샘플 하는 대조군의 배율."""

    sam_points_per_side: int = 32
    """SamAutomaticMaskGenerator. L1-8에서 3조합 실험 후 확정."""

    sam_pred_iou_thresh: float = 0.88
    sam_min_mask_region_area: int = 400

    sam_stability_score_thresh: float = 0.95
    """SAM 기본값. 나뭇잎처럼 경계가 불확실한 마스크가 여기서 대거 버려진다 (L1-8)."""

    sam_crop_n_layers: int = 0
    """1 이상이면 이미지를 잘라 여러 배율로 다시 돌린다. 작은 물체가 잡히지만 수 배 느리다."""

    min_region_area_px: int = 400
    """이보다 작은 연결 성분은 경계를 가장 길게 공유하는 이웃에 흡수한다 [px].

    작업 해상도(장변 1024) 기준. 겹침 해소 뒤 남은 부스러기, SAM 이 덮지 않은
    작은 빈틈, 나뭇잎 사이로 보이는 하늘 조각이 전부 이 한 규칙으로 처리된다.
    L1-8 실험에서 조정한다.
    """

    min_region_width_px: int = 4
    """이보다 가는 성분도 흡수한다 [px]. 면적만으로는 길고 가는 띠를 못 잡는다.

    판정은 성분 안에서 경계까지의 최대 거리(내접 반지름) 기준이다.
    사진 가장자리 1~3줄짜리 띠가 400px 을 넘겨 살아남는 일을 막는다.
    """

    fill_missed_grid_px: int = 24
    """SAM 이 놓친 화소 재질문 (#172, ``segment_image(fill_missed=True)``) 의 격자 간격 [px]."""

    fill_missed_min_radius_px: int = 6
    """재질문 점은 미배정 덩어리 안쪽 반지름이 이 이상인 곳에만 찍는다 [px]. 윤곽선 · 가는 틈 제외."""

    fill_missed_min_score: float = 0.85
    """재질문 마스크의 SAM 점수 하한."""

    fill_missed_min_unassigned: float = 0.6
    """재질문 마스크의 이 비율 이상이 미배정 화소여야 보탠다. 이미 잡힌 물체를 다시 덮지 않게."""

    fill_missed_max_area_frac: float = 0.25
    """재질문 마스크 면적 상한 (사진 대비). 배경 전체를 덮는 마스크를 거른다."""

    fill_missed_nms_overlap: float = 0.3
    """이미 고른 재질문 마스크와 이 비율 넘게 겹치면 버린다."""

    fill_missed_depth_tau: float = 0.05
    """남은 미배정 화소를 깊이로 채울 때, 이웃 영역 깊이 중앙값과의 차 상한 [0,1].

    병합 τ (``merge_depth_range_tau``) 와 같은 값으로 둔다 — 그보다 멀면 어차피 합치지 않을 쌍이다.
    """

    region_connectivity: int = 4
    """영역 연결성. 한 라벨 = 4-연결 단일 성분 (예은과 합의한 계약).

    인접 판정도 같은 값을 쓴다. 8 이면 대각선만 닿은 영역도 인접이 되어
    경계 길이가 부푼다.
    """

    fill_texture_ref_percentile: float = 99.0
    """질감 복잡도 H 의 정규화 기준 (L4-3, **임시 정의**).

    사진 전체 기울기 크기의 이 백분위수를 1 로 본다. 제안서가 H(p) 를 정의하지
    않아 영역 안쪽 평균 기울기 크기로 임시로 잡았다 (pixel/inpaint.py).
    """

    split_smooth_weight: float = 3.0
    """분할 절단(``pixel/split.py``)의 평활항 무게. ``split_region`` 의 기본값 (L5-1).

    판정 표본 10장에서 깊이 범위가 τ 를 넘는 영역 318개로 0.1 · 0.3 · 1 · 3 · 10 을
    견줬다 (2026-10-09). 잘리는 영역 수는 0.1~3 에서 거의 같고(184~180) 10 에서
    줄어든다(168). 3 은 그 안에서 절단선이 가장 짧고(평균 93 px, 1 의 절반) 조각이
    가장 적다. 주석(L2-16)으로 정답이 생기면 다시 본다. ``split_mask`` 와
    ``split_labels`` 는 여전히 값을 직접 받는다.
    """

    split_min_depth_gap: float = 0.05
    """``split_region`` 이 자른 두 쪽의 대표 깊이(중앙값) 차 하한 (L5-1).

    이보다 덜 갈리면 자르지 않는다 — 병합 규칙이 다시 합칠 두 영역을 만드는 셈이라서다.
    그래서 병합 τ (``merge_depth_range_tau`` = 0.05) 와 같은 값이다. 따로 둔 것은 자르는
    쪽 하한을 τ 와 독립으로 조절해 볼 여지를 남기려는 것이고, 지금은 같다.
    """

    sam_sweep: tuple[tuple[int, float, float, int], ...] = (
        (32, 0.88, 0.95, 400),
        (32, 0.80, 0.88, 400),
        (48, 0.80, 0.88, 1000),
    )
    """L1-8 세 조합 — (points_per_side, pred_iou_thresh, stability_score_thresh,
    min_region_area_px). A 는 기본값, B 는 p001 에서 61영역이 나온 조합, C 는 점을
    늘리고 흡수 기준을 키운 조합이다. C 는 week3 프리셋과 앞의 세 값이 같지만
    min_area 가 1000 으로 다른, 별개의 스윕 후보다.
    """

    sam_preset_week3: tuple[int, float, float, int] = (48, 0.80, 0.88, 400)
    """week3 프리셋 — (points_per_side, pred_iou_thresh, stability_score_thresh,
    min_region_area_px). 3주차 G1·G3 잠정 판정(origin/docs/gates-week3 「재현 방법」)에
    쓴 명령줄 값이다. **기본값이 아니다** — 기본값과 다른 것은 앞의 세 값뿐이고
    min_region_area_px 는 기본값 400 그대로다. 게이트 판정은 default 와 week3 두 프리셋
    모두로 낸다 (docs/gates.md).
    """

    def sam_preset(self, name: str) -> dict[str, Any]:
        """프리셋 이름 → ``segment_image`` 인자. ``default`` 는 위 기본값 그대로."""
        if name == "default":
            values = (
                self.sam_points_per_side,
                self.sam_pred_iou_thresh,
                self.sam_stability_score_thresh,
                self.min_region_area_px,
            )
        elif name == "week3":
            values = self.sam_preset_week3
        else:
            raise ValueError(f"SAM 프리셋은 {SAM_PRESETS} 중 하나다, got {name!r}")
        pps, iou, stability, min_area = values
        return {
            "points_per_side": pps,
            "pred_iou_thresh": iou,
            "stability_score_thresh": stability,
            "min_area": min_area,
        }

    target_vertices_min: int = 30
    """정점 수 목표 하한. 미달이 많으면 L2-6(SLIC 세분) 착수."""

    target_vertices_max: int = 80
    """정점 수 목표 상한. 초과하면 L2-3(병합)으로 줄인다."""

    boundary_band_px: int = 3
    """공유 경계 ±k px 밴드. 이 밴드의 깊이 중앙값을 비교해 방향을 정한다 (L2-8)."""

    direction_min_depth_diff: float = 0.005
    """밴드 중앙값 차가 이보다 작으면 방향을 정하지 않는다 (direction = 0).

    깊이는 [0,1] 정규화 단위다. 합성 표본의 3→5 간선이 0.006 차이라
    이보다 크게 잡으면 그 표본의 순환이 사라진다. L3-1 정확도 측정 후 조정한다.
    """

    confidence_scale: float = 0.8
    """L2-11 임시 신뢰도 c = x / (x + scale), x = |Δd| · L.

    Δd 는 밴드 중앙값 차 [0,1], L 은 공유 경계 길이 [px]. "깊이 차 × 경계 길이"
    두 특징만 쓴다. 불확실도·T-junction 은 4주차라 쓰지 않는다. 5-fold 학습
    (ConfidenceSpec) 으로 대체되기 전까지의 임시식이다.

    0.8 은 p001 인접 간선 116개의 x 중앙값(0.82)이다. 중앙값 간선이 c = 0.5 가 된다.
    같은 데이터에서 x 는 p10 0.04 / p50 0.82 / p90 14.7 이고, c 는 0.04 / 0.5 / 0.95 로
    퍼진다. 순환을 끊을 때 c 가 낮은 간선부터 고르므로 동률이 없어야 한다.
    """

    merge_tau_sweep: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
    """L2-4 τ 스윕 후보. τ 는 0.05 로 확정했고 (아래), 비교 실험에서만 이 값들을 돌린다."""

    merge_hist_bins: int = 256
    """병합 판정에서 깊이 백분위를 히스토그램으로 근사할 때의 구간 수 (정밀도 1/256)."""

    merge_edge_max: float = 250.0
    """병합 경계 조건 (``merge_regions(edge_max=…)``, ``run_pipeline`` 기본 켬 · 함수 기본 끔).

    합칠 두 그룹의 공유 경계 평균 기울기 (Lab Sobel 크기, ``merge.boundary_gradient``) 가 이 값을
    넘으면 합치지 않는다. 깊이가 비슷한 서로 다른 물체가 합쳐지는 것을 막으려는 것이다.
    판정 10 장에서 잘못 합쳐지는 쌍과 80 장 영역 수 · 방향 미정 쌍 수를 함께 보고, 빠진 영역 채우기
    (``--fill-missed``) 를 켠 상태에서도 쓸 수 있게 250 으로 둔다 (2026-11-15, 이윤교, 판정 10 장으로
    고른 값). 수치는 노션 실험 기록.
    """

    merge_depth_range_tau: float = 0.05
    """τ — 병합 깊이 범위 상한. 상대 깊이 단위 (0~1 정규화). 2026-10-28 확정 (이윤교).

    L2-4 스윕 (80 장, SAM default, ``data/out/merge_sweep.csv``) 에서 τ 별 이미지당 영역 수는
    0.05 → 33.3, 0.10 → 26.9, 0.15 → 23.6, 0.20 → 21.4 (병합 전 49.0) 이고, 영역이
    ``target_vertices`` 하한 30 개 아래로 떨어지는 사진이 0.05 에서 41 장, 0.10 부터 52 장
    이상이다. 순환 성분은 0.96 → 0.75 (0.05) 로 줄고 더 키워도 0.47 까지만이다. 그래서 정점을
    가장 덜 잃으면서 순환을 줄이는 0.05 를 골랐고, 2 주차부터 판정 표본 라벨맵 · 주석 · fixtures/v1 ·
    게이트 판정 (G1 · G3) · ablation · 관통 (``run_pipeline --tau``) 이 모두 이 값으로 돌았다.
    판정 표본의 라벨맵 · 주석이 이 값으로 만든 것이라 (``docs/annotation-guide.md``), 바꾸면 주석을
    다시 달아야 한다.

    읽는 곳 — ``PT_TAU`` 로 덮어쓰면 둘이 함께 바뀐다:

    - 관통 병합: ``scripts/run_pipeline.py`` ``--tau`` 기본값
    - 분할 후보: ``pixel.split.is_split_needed`` 기본 기준 (``split_min_depth_gap`` 의 근거)

    읽지 않는 곳 — τ 를 직접 받는다:

    - 스윕 · 게이트 도구 (``run_merge.py`` · ``run_g1_batch.py`` · ``scripts/gates/``): ``merge_tau_sweep``
      또는 ``--tau``
    - 주석 준비 (``tools/annotate/prepare.py``): ``--tau`` 필수
    - fixtures 빌드 (``build_fixtures_v1`` · ``build_fixtures_full``): 판정 라벨맵을 재현하려고 0.05 상수
    - 병합 함수 ``pixel.merge.merge_regions``: τ 를 인자로 받는다
    """

    depth_uncertainty_method: Literal["tta_std", "guided_residual"] = "tta_std"
    """화소별 깊이 불확실도 산출 방식 (L2-1a, 2026-10-04 확정). 구현은 L4-1.

    "tta_std" (채택)
        입력을 ``depth_uncertainty_variants`` 로 조금씩 바꿔 추론하고, 변환을 되돌린 뒤
        정규화 · 업샘플까지 거친 깊이맵들의 화소별 표준편차.
    "guided_residual" (기각, 비교용으로 이름만 남긴다)
        guidedFilter 전후 잔차 ``|depth − 선형 업샘플|``.

    주석 10장 인접 쌍 1,263개에서 "경계 밴드의 불확실도 평균이 방향 오류를 가려내는가" 를
    AUC 로 쟀다 (근거 표는 docs/constants.md 「깊이 불확실도 방식」).
    guided_residual 은 깊이 차와 상관 0.82 라 깊이 경계 세기의 대용일 뿐이었고 AUC 가
    0.5 아래였다. tta_std 는 깊이 차와 상관 0.14 로 독립적이고 AUC 0.58~0.64 였다.
    """

    depth_uncertainty_variants: tuple[str, ...] = ("identity", "hflip", "gamma_0.85", "gamma_1.15")
    """tta_std 에 쓰는 입력 변환. 추론 횟수 = 길이 (4 회, CPU 2 코어에서 회당 약 1.4 s).

    hflip 은 추론 뒤 다시 뒤집는다. gamma_x 는 ``255·(v/255)^x`` 밝기 변환이다.
    L2-1a 근거 측정에 쓴 조합 그대로다. 바꾸면 근거 표를 다시 잰다.
    """


# ---------------------------------------------------------------------------
# 관계 신뢰도 — L2-11. 두 특징만 살리고 나머지는 가중치 0으로 필드만 유지한다.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceSpec:
    """관계 신뢰도 로지스틱 회귀 가중치 (제안서 2.3).

    2주차에는 깊이 차와 경계 길이 두 특징만 쓴다. 불확실도와 T-junction은
    4주차로 미뤘으므로 가중치 0으로 두고 스키마 필드만 유지한다.
    제안서 21쪽: "신뢰도 설계가 덜 끝나도 스키마 필드는 먼저 확정한다."
    """

    w_depth_diff: float = 1.0
    w_boundary_len: float = 1.0
    w_depth_uncertainty: float = 0.0  # 4주차
    w_t_junction: float = 0.0  # 4주차
    bias: float = 0.0

    learned: bool = False
    """5-fold 교차검증으로 학습된 가중치인지. False면 위 값은 임시 초기값."""


# ---------------------------------------------------------------------------
# 최적화 — 이예은
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizationSpec:
    """순환 처리·시트 배정 파라미터 (제안서 3.1~3.2)."""

    # 목적 함수 가중치는 제안서가 값을 정해두지 않아 시트 배정(3.2) 담당인
    # 이예은이 정했다. λ_d 는 아래 depth_distortion_weight, λ_c 는 support_weight,
    # λ_w 는 min_width_weight, λ_s 는 seam_weight 다.

    depth_distortion_weight: float = 0.1
    """λ_d — 깊이 왜곡 Σ area·(d − 시트 중심 깊이)² 에 곱하는 계수 (graph/assign_cost.py).

    같은 시트 가림 쌍의 w 합 [px] 과 더한다. 단위가 달라 (px² × 깊이²) 원리로 정해지는 값이
    아니고, 판정 표본 3 장에서 깊이 왜곡이 보조 항이 되는 크기로 골랐다 (2026-10-12).
    근거와 민감도는 docs/assign-cost.md.
    """

    support_weight: float = 1.0
    """λ_c — 지지 길이 [px] 에 곱하는 계수 (graph/assign_local.py).

    지지 길이도 같은 시트 가림 쌍의 w 도 px 라서 1 이면 「지지 1 px = 가림 경계 1 px」 이다.
    2026-10-12 확정.
    """

    min_width_weight: float = 1.0
    """λ_w — 최소 폭 위반 길이 [px] 에 곱하는 계수 (graph/assign_local.py).

    위반 길이 (가늘다고 판정된 넓이 / w_min, graph/assign_penalty.py) 도 px 라서 λ_c 와 같은
    근거로 1 이다. 10 장에서 0.5 · 1 · 2 의 결과가 거의 같았다. 2026-10-12 확정.
    """

    seam_weight: float = 1.0
    """λ_s — 분절 길이 [px] 에 곱하는 계수 (graph/assign_cost.py ``seam_pairs``).

    분절 길이는 가림이 아닌데 시트가 갈라져 생기는 절단선의 길이다 — 방향 미정 인접 쌍과
    분할로 생긴 형제 조각 쌍 (``split_from`` 이 같다) 이 서로 다른 시트에 놓이면 그 경계
    길이를 낸다 (metrics/seam_length.py 의 분자와 같은 쌍). 같은 시트 가림 쌍의 w 도 px 라서
    λ_c · λ_w 와 같은 근거로 1 이면 「절단선 1 px = 가림 경계 1 px」 이다. 2026-10-28 잠정 —
    10 장 민감도 (0.5 · 1 · 2) 를 본 뒤 확정한다 (docs/assign-cost.md).
    """

    split_max_candidates: int = 5
    """순환 성분마다 분할 선택지로 볼 영역 수 상한 (graph/acyclic_split.py, Y6-5).

    깊이 범위가 τ 를 넘는 영역을 면적 큰 순으로 이만큼 본다. 후보마다 자르기 + 그래프 갱신 +
    삭제 풀이를 하므로 시간을 묶어 두려는 상한이다 — 결과를 보고 고른 값이 아니다. 2026-10-28.
    """

    edge_weight_eps: float = 1e-3
    """ε — 간선 가중치 w = ε·|Δd| 의 계수. 비인접 간선과 confidence 가 없는 인접 간선에 쓴다.

    인접 간선 w = boundary_len × confidence (px 단위) 보다 작게 두어 비인접을 먼저
    끊되, 깊이 차가 큰 관계는 더 보존한다. 2026-09-30 확정 (graph/from_relation.py).
    """

    merge_loss_scale: float = 1.0
    """λ — 순환 해소에서 병합 비용 = λ·(내부 깊이 범위 × 내부 가림 경계 길이 px) 의 계수.

    삭제 비용 Σw (px) 와 같은 단위로 맞추는 환산 계수다. 깊이가 [0, 1] 로 정규화돼 있어
    깊이 범위 1.0 이 경계 1 px 당 1 px 손실에 해당한다. 경험적 근거 없는 관례값이며
    결과를 보기 전에 2026-10-06 고정했다. 인자로 바꿔 보는 것은 민감도 확인(참고값)이고
    판정값은 항상 이 값이다 (graph/acyclic.py).
    """

    exact_solve_max_vertices: int = 60
    """정확해를 시도하는 정점 수 상한 (G5). 초과하면 근사만 보고한다.

    연결성을 넣어 풀 때는 같은 시트에 놓일 수밖에 없는 영역을 합친 뒤의 수에 건다
    (graph/assign_ilp.py). 30 → 50 (2026-10-11) → 60 (2026-10-12), 근거는 docs/constants.md.
    """

    exact_solve_timeout_s: int = 600
    """장당 10분. G5 기준."""

    exact_solve_threads: int = 1
    """정확해 풀이의 CBC 스레드 수. 다중 스레드는 같은 입력에 다른 해를 낼 수 있어 1 로 고정한다."""

    exact_solve_seed: int = 0
    """정확해 풀이의 CBC 난수 시드 (graph/assign_ilp.py)."""

    exact_solve_mip_gap: float = 1e-9
    """CBC 상대 최적성 간격. 0 이 아닌 것은 w 가 부동소수라서다. 이 안이면 「증명됨」으로 본다."""

    exact_solve_stage2_tol: float = 1e-6
    """2단계 (동률 정리) 의 「cost ≤ C* + tol」 허용 오차 [px] 의 상한. 쓰는 값은 min(이 값, 양수 w 최솟값/2). 근거는 docs/constants.md."""

    min_sheet_width_mm: float = 1.0
    """w_min — 재료 최소 폭 [mm]. 이보다 가는 다리는 손 절단에서 찢어진다.

    다리 실험 실측 (정아람, 2026-10-12 확정). 국소 폭 검사 (geometry/width.py) 와 연결 기준
    (graph/connectivity.py — 영역끼리 · 프레임과 맞닿은 폭의 하한) 이 같은 값을 쓴다.
    """


# ---------------------------------------------------------------------------
# 깊이 배치 — 정아람
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlacementSpec:
    """시트 z 좌표 볼록 최적화 (제안서 3.3)."""

    allowed_exposure_mm2: Any = Tbd(
        "allowed_exposure_mm2",
        due="3주차 (손 절단 표본 1호, 간격별 노출 면적 실측)",
        note="E. 전역 상수다. 쌍별 g*_ij 이분 탐색의 기준값.",
    )
    """E — 허용 노출 면적 [mm²]."""

    gstar_mm: float = 7.0
    """g* — 가림 관계가 있는 두 시트 사이 간격 상한 [mm]. z_b − z_a ≤ g*.

    4주차 손 절단 표본 2호 실측 (정아람, 3주차 1호의 5 mm 를 대체). E 기반 쌍별 g*_ij 이분 탐색이 오기
    전까지 모든 쌍에 같은 값을 쓰는 전역 상수다. g_min = 3 mm 라서 시트를 하나
    건너뛰는 가림 간선(2·g_min = 6 mm)까지는 되고, 둘 이상 건너뛰면
    (b−a)·g_min ≥ 9 mm > g* 로 배치가 불가능하다. 가림 쌍이 걸치지 않는 빈 간격에도
    같은 값을 상한으로 쓴다 (``place.cap_free_gaps``).
    """

    fill_confidence_tau_c_mm: float = 1.44
    """τ_c — 채움 신뢰도 경계 거리 감쇠 상수 [mm]. c(p) = exp(-d(p)/τ_c)·(1 - H(p)).

    mm 로 잰 값이라 mm 로 둔다 (정아람, 2026-10-04). px 로 쓸 때는
    ``CFG.fill_confidence_tau_c_px`` 를 가져다 쓴다.
    """

    slot_clearance_mm: float = 0.5
    """슬롯 여유. 슬롯 폭 = 시트 두께 + 이 값 (제안서 5절 기본 +0.5mm)."""

    kerf_offset_mm: float = 0.0
    """커프 오프셋. 손 절단(커터칼) 기준 0. 자동 절단 장비 미확정."""


# ---------------------------------------------------------------------------
# 도면 — 매팅 · 벡터화 (정아람)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DrawingSpec:
    """시트 마스크 → 매팅 → potrace → SVG (J4-3, J5-1)."""

    trimap_band_px: int = 8
    """trimap 미정 띠의 반폭 [px]. **임시** — J1-10 툴체인 검증 때 쓴 값이며 실측 근거가 없다."""

    alpha_threshold: float = 0.5
    """마스크 하나를 매팅할 때 alpha ≥ 이 값이면 전경. **임시** (위와 같다)."""

    matting_tile_px: int = 128
    """매팅을 푸는 타일 한 변 [px]. 결과에는 거의 영향이 없고 시간 · 메모리를 정한다."""

    potrace_alphamax: float = 1.0
    """potrace 모서리 판정 문턱. 0 이면 다각형, 클수록 매끄럽다. potrace 기본값 그대로다."""

    flatten_tol_px: float = 0.1
    """베지어 곡선을 꺾은선으로 바꿀 때 허용 오차 [px] (≈ 0.014 mm). 칼날 폭보다 훨씬 작다."""

    vector_iou_min: float = 0.99
    """J5-1 완료 기준. 시트 SVG 를 다시 래스터화한 것과 시트 마스크의 IoU 하한.

    실물 사진을 돌리기 **전에** 정했다 (2026-10-13). 합성 도형 (지름 120 px 원 0.992,
    구멍 있는 고리 0.986) 보다 높은 것은 시트가 프레임 띠를 포함해 훨씬 크기 때문이다.
    어긋난 화소가 모두 마스크 경계 1 px 안이어야 한다는 조건과 함께 본다.
    """

    support_route: str = "straight"
    """지지대 경로 (#197). ``straight`` 는 최소 신장 트리 직선 (``graph.assign_local.SupportLength``),
    ``occluded`` 는 앞 시트에 가려진 화소를 싸게 치는 최단 경로 (``pixel.print_sheet.support_paths``).
    기본은 직선 — 사전등록 E7 결과를 보고 바꾼다."""

    support_hidden_cost: float = 0.05
    """``occluded`` 경로에서 가려진 화소 한 걸음의 비용 α (보이는 화소 β = 1). 사전등록 E7 에 고정한 값.
    α = 0.05 면 가려진 우회가 직선보다 20배 길어도 고른다."""


# ---------------------------------------------------------------------------
# 조립 — 탭 · 슬롯 · 바닥판 (정아람)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssemblySpec:
    """시트 하단 탭과 바닥판 슬롯 (J5-2). 슬롯 여유는 ``placement.slot_clearance_mm`` 이다.

    슬롯 폭 (z 방향) = 종이 두께 + 슬롯 여유, 슬롯 길이 (x 방향) = 탭 폭 + 슬롯 여유.
    """

    sheet_thickness_mm: float = 0.24
    """시트 종이 두께 [mm]. 실측 (정아람, 2026-10-13). g_min (시트 간격) 과 다른 값이다."""

    tab_width_mm: float = 10.0
    """하단 탭 한 개의 폭 (x 방향) [mm]. **임시** — 실측 근거 없음."""

    tab_height_mm: float = 5.0
    """하단 탭이 시트 아래로 나온 길이 [mm]. **임시** — 실측 근거 없음."""

    tab_count: int = 2
    """시트 하나의 하단 탭 수. 폭 W 를 tab_count 등분한 칸의 가운데에 놓는다."""

    base_margin_mm: float = 5.0
    """바닥판에서 맨 앞 · 맨 뒤 슬롯과 좌우 끝 바깥에 두는 여백 [mm]. **임시** (w_f 와 같게 둠)."""

    side_tab_ratio: float | None = None
    """시트 높이 / 하단 탭 폭 합 이 이 값을 넘으면 좌우 측면 지지 탭을 단다 (좌굴 방지).

    None 이면 달지 않는다. 임계는 표본에서 확인한다 — 지금은 인자로만 연다.
    """

    top_tabs: bool = True
    """시트 위 가장자리에도 하단 탭과 같은 x 에 탭을 달고, 그 탭을 끼우는 위판 (top.svg) 을 만든다.

    페이퍼 시어터처럼 시트를 위아래 두 판 사이에 끼워 세운다. 옆벽이 있으면 옆벽 위에도 탭을 단다.
    """

    z_tol_mm: float = 0.01
    """바닥판 슬롯 중심과 배치 z 의 허용 오차 [mm]. z 를 그대로 쓰므로 수치 오차 수준이다."""


# ---------------------------------------------------------------------------
# 실행 환경
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeSpec:
    """장치와 경로."""

    device: Literal["cpu", "cuda", "auto"] = "cpu"
    """추론 장치.

    팀 기본 환경은 Intel Iris Xe 내장 그래픽 + CPU이므로 CUDA가 없다.
    CPU로 고정해 3인의 추론 결과를 일치시킨다. NVIDIA GPU가 있는 사람이
    생기면 'auto'가 아니라 이 값을 명시적으로 바꾸고 3인이 합의한다.
    CPU판과 CUDA판을 섞어 쓰면 추론 결과가 미세하게 달라진다.
    """

    seed: int = 20224729
    """난수 시드. 재현성을 위해 고정."""

    num_threads: int = 0
    """torch 스레드 수. 0이면 torch 기본값을 쓴다."""


# ---------------------------------------------------------------------------
# 묶음
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    output: OutputSpec = field(default_factory=OutputSpec)
    viewing: ViewingSpec = field(default_factory=ViewingSpec)
    models: ModelSpec = field(default_factory=ModelSpec)
    pixel: PixelSpec = field(default_factory=PixelSpec)
    confidence: ConfidenceSpec = field(default_factory=ConfidenceSpec)
    optimization: OptimizationSpec = field(default_factory=OptimizationSpec)
    placement: PlacementSpec = field(default_factory=PlacementSpec)
    drawing: DrawingSpec = field(default_factory=DrawingSpec)
    assembly: AssemblySpec = field(default_factory=AssemblySpec)
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)

    # ---- 유도값. 손으로 계산해 적지 않는다 -----------------------------

    @property
    def s_mm_per_px(self) -> float:
        """s = W_mm / 1024 ≈ 0.1445 [mm/px]."""
        return self.output.s_mm_per_px

    @property
    def nonadjacent_radius_px(self) -> float:
        """비인접 쌍 겹침 후보 검사 반경 [px].

        T_mm · tanθ / s. θ=20°, T=50mm, s=0.1445 에서 약 126 px.
        이 값은 시트 간격의 총합 상한 T_mm를 쓰는 **보수적** 상한이다.
        3.3에서 z가 확정되면 실제 간격으로 1회 재검사한다 (제안서 2.3).
        """
        return self.output.T_mm * self.viewing.tan_theta / self.s_mm_per_px

    @property
    def max_exposure_band_px(self) -> float:
        """인페인팅 최대 띠 폭 [px]. 비인접 검사 반경과 같은 식이다.

        제안서 4절: 채울 범위를 가림 경계에서 최대 띠 폭 T_mm·tanθ/s 까지로
        한정하고, 이 결과 한 번으로 3.3의 모든 간격 후보 신뢰도를 계산한다.
        """
        return self.nonadjacent_radius_px

    @property
    def fill_confidence_tau_c_px(self) -> float:
        """채움 신뢰도 감쇠 상수 τ_c 를 픽셀로 [px]. 작업 해상도에서 약 9.96 px."""
        return self.output.mm_to_px(self.placement.fill_confidence_tau_c_mm)

    @property
    def g_min_px(self) -> float:
        """최소 시트 간격을 픽셀로 [px]."""
        return self.output.mm_to_px(self.output.g_min_mm)

    @property
    def w_f_px(self) -> float:
        """프레임 테두리 띠 폭을 픽셀로 [px]."""
        return self.output.mm_to_px(self.output.w_f_mm)

    @property
    def w_min_px(self) -> float:
        """재료 최소 폭을 픽셀로 [px]."""
        return self.output.mm_to_px(self.optimization.min_sheet_width_mm)

    @property
    def potrace_turdsize(self) -> int:
        """potrace turdsize [px²]. 지름 w_min 원판의 넓이 (내림) — 1 mm 에서 37.

        넓이 기준이라 가늘고 긴 조각은 지우지 못한다. 폭 검사를 대체하지 않는다
        (geometry/vectorize.py 머리말).
        """
        return math.floor(math.pi * (self.w_min_px / 2) ** 2)

    @property
    def max_sheets_by_thickness(self) -> int:
        """두께 제약만으로 정해지는 시트 수 상한.

        Σ g_k ≤ T_mm, g_k ≥ g_min 에서 K - 1 ≤ T_mm / g_min.
        Mirsky 정리 기반 상한(최장 경로 + 1)과 함께 min을 취해 쓴다.
        """
        return int(self.output.T_mm // self.output.g_min_mm) + 1

    def resolve_device(self) -> str:
        """'auto'를 실제 장치 이름으로 바꾼다."""
        if self.runtime.device != "auto":
            return self.runtime.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ---- 경로 ----------------------------------------------------------

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "models"

    @property
    def data_raw_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "raw"

    @property
    def data_annot_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "annot"

    @property
    def data_out_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "out"

    def summary(self) -> str:
        """docs/constants.md 와 대조하기 위한 요약. check_env.py가 출력한다."""
        o, v, m = self.output, self.viewing, self.models
        lines = [
            f"W_mm = {o.W_mm:g}    T_mm = {o.T_mm:g}    "
            f"g_min = {o.g_min_mm:g}mm    w_f = {o.w_f_mm:g}mm",
            f"s = {o.W_mm:g}/{o.long_side_px} = {self.s_mm_per_px:.6f} mm/px",
            "",
            f"theta = {v.theta_deg:g} deg",
            f"T_mm*tan(theta)/s = {self.nonadjacent_radius_px:.1f} px"
            f"  ({self.nonadjacent_radius_px / o.long_side_px * 100:.1f}% of width)",
            f"g_min = {self.g_min_px:.1f} px    w_f = {self.w_f_px:.1f} px",
            f"max sheets by thickness = {self.max_sheets_by_thickness}",
            "",
            f"depth model = {m.depth_model_id}",
            f"SAM         = {m.sam_variant} ({m.sam_checkpoint_name})",
            f"potrace     = {'미정' if is_tbd(m.potrace_backend) else m.potrace_backend}",
            f"device      = {self.runtime.device} -> {self.resolve_device()}",
            "",
            "TBD:",
        ]
        for group_name in (
            "models",
            "pixel",
            "optimization",
            "placement",
        ):
            group = getattr(self, group_name)
            for fname in group.__dataclass_fields__:
                val = getattr(group, fname)
                if is_tbd(val):
                    lines.append(f"  {val.name:26s} due {val.due}")
        return "\n".join(lines)


def _load_overrides() -> dict[str, Any]:
    """환경변수로 값을 덮어쓴다. 실험용이며 커밋되는 값은 아니다.

    PT_THETA_DEG, PT_DEVICE, PT_TAU 와 웹 다시 돌리기 (scripts/serve.py) 가 넘기는
    PT_GSTAR_MM, PT_LAMBDA_D · PT_LAMBDA_S · PT_LAMBDA_C · PT_LAMBDA_W (λ 절댓값) 만
    지원한다. 덮어쓴 값으로 지표를 보고하면 안 된다.
    """
    out: dict[str, Any] = {}
    if (val := os.environ.get("PT_THETA_DEG")) is not None:
        out["theta_deg"] = float(val)
    if (val := os.environ.get("PT_DEVICE")) is not None:
        out["device"] = val
    if (val := os.environ.get("PT_TAU")) is not None:
        out["tau"] = float(val)
    if (val := os.environ.get("PT_GSTAR_MM")) is not None:
        out["gstar_mm"] = float(val)
    for env, name in _LAMBDA_ENV.items():
        if (val := os.environ.get(env)) is not None:
            out[name] = float(val)
    return out


_LAMBDA_ENV = {
    "PT_LAMBDA_D": "depth_distortion_weight",
    "PT_LAMBDA_S": "seam_weight",
    "PT_LAMBDA_C": "support_weight",
    "PT_LAMBDA_W": "min_width_weight",
}
"""λ 덮어쓰기 환경변수 → :class:`OptimizationSpec` 필드."""


def _build() -> Config:
    ov = _load_overrides()
    viewing = ViewingSpec(theta_deg=ov.get("theta_deg", ViewingSpec.theta_deg))
    runtime = RuntimeSpec(device=ov.get("device", RuntimeSpec.device))
    pixel = PixelSpec(merge_depth_range_tau=ov["tau"]) if "tau" in ov else PixelSpec()
    placement = PlacementSpec(gstar_mm=ov.get("gstar_mm", PlacementSpec.gstar_mm))
    optimization = replace(
        OptimizationSpec(), **{n: ov[n] for n in _LAMBDA_ENV.values() if n in ov}
    )
    return Config(
        viewing=viewing,
        runtime=runtime,
        pixel=pixel,
        placement=placement,
        optimization=optimization,
    )


CFG: Config = _build()
"""프로세스 전역 설정. 이것만 import한다."""


if __name__ == "__main__":
    print(CFG.summary())
