# fixtures/full — 판정 표본을 포함한 80 장 (L6-3)

형식은 `fixtures/v1` 과 같다. 장마다 `depth.npz` · `labels.npz` · `graph.json` · `assignment.json`.
다른 점은 장 수(10 → 80)와, `depth.npz` 에 불확실도(`uncertainty`) 키가 들어 있다는 것뿐이다.

## 받기

장별 파일은 합쳐 약 450 MB 라 저장소에 올리지 않는다 (`.gitignore`). 드라이브의
`fixtures_full` 폴더를 이 폴더(`tests/fixtures/full/`)에 그대로 풀면 된다.
`manifest.json` 의 `images.<id>.files.<이름>.sha256` 으로 받은 파일을 확인한다.

## 읽기

fixtures/v1 과 형식이 같아서 v1 읽기 함수에 폴더만 바꿔 주면 된다.

```python
from pathlib import Path
from paper_theater.io.fixtures import load_fixture_v1

FULL = Path("tests/fixtures/full")
fx = load_fixture_v1("p001_landscape_cc0", "all", root=FULL)  # graph · labels · 최장 경로 배정
```

깊이와 불확실도는 `np.load(FULL / "<id>" / "depth.npz")` 의 `depth` · `uncertainty` 키다.

## 다시 만들기

```bash
python scripts/build_fixtures_full.py          # 80 장, 이미 만든 장은 건너뜀
python scripts/build_fixtures_full.py <id>     # 그 장만
```

입력(깊이 · 라벨맵)과 출력의 해시가 manifest 와 같은 장은 건너뛰고, 하나라도 바뀌면 다시
만든다. 입력이 없거나 검사에 걸린 장은 manifest 의 `failed` 에 이유를 남기고 나머지를 계속
만든다. 장마다 만든 환경(python · numpy · scipy)은 `built_with` 에 있다 — 버전이 다르면
`graph.json` 의 소수점 끝자리가 달라질 수 있다.

입력은 각자 컴퓨터의 `data/out/` 배치 산출물이다.

| 무엇 | 어디서 |
| --- | --- |
| 깊이 · 불확실도 | `data/out/<id>__unc/depth.npz` (L5-7). 깊이는 L4-6 배치 `_shared` 와 화소 단위로 같다 |
| 판정 표본 10 장 라벨맵 | `data/out/c_map/<id>/labels.npy` — fixtures/v1 · 주석과 같은 라벨맵 |
| 나머지 70 장 라벨맵 | `data/out/default/<id>/labels.npy` (L4-6 배치) 를 τ = 0.05 로 병합 |

## fixtures/v1 과의 차이 (판정 표본 10 장)

라벨맵, 간선 목록(방향 · 종류 · 삭제), 방향 미정 쌍 목록은 10 장 모두 같다. v1 의 깊이는 예은
컴퓨터에서 다시 추정한 것이라 이쪽(윤교 배치)과 화소당 최대 7e-5 다르고, 그 때문에
`graph.json` 의 깊이 · 가중치 · 신뢰도 값이 소수점 아래에서 조금 다르다. 10 장 개발은 계속 v1 을
쓰고, 80 장이 필요한 실험만 이 폴더를 쓴다.
