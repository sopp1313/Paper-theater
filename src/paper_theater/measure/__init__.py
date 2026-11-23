"""실물 측정 (R4) — 인쇄 시험편, 사진 정사영, 노출 띠 측정, 예측 대 실물.

담당: 정아람 · 사전등록 ``docs/preregistration.md`` E4 · 장치 ``docs/r4-rig.md``

- :mod:`.aruco` — 기준 마커 그리기 · 찾기 · 사진을 mm 평면으로 펴기
- :mod:`.geom_specimen` — E4 기하 검증 시험편 (앞 창 · 뒤 체커 + 빗금) 과 촬영 계획표
- :mod:`.band_edge` — 펴진 뒤 시트 사진에서 노출 띠 폭 재기
- :mod:`.geom_fit` — 실측 대 예측 회귀와 E4 판정
- :mod:`.parallax` — 배치 결과의 비껴본 모습 예측 · 측정용 인쇄 · 실물 비교
"""
