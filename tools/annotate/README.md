# 주석 도구 (L2-14)

인접한 두 영역 중 **어느 쪽이 앞인지** 사람이 직접 매기는 도구다. 규칙의 정본은
[`docs/annotation-guide.md`](../../docs/annotation-guide.md) 이고, 이 폴더는 그 규칙을 그대로 구현한다.

## 예은·아람에게 — 이것만 하면 된다

1. Drive 의 `data/annot/` 폴더를 받아 저장소의 `data/annot/` 에 그대로 넣는다.
2. 아래를 실행한다. `--who` 는 `yungyo` · `yeeun` · `aram` 중 본인 것.

   ```bash
   python tools/annotate/annotate.py --who yeeun
   ```

3. 다 하면 `data/annot/<사진>.<이름>.json` 을 Drive 에 올린다. (응답은 누를 때마다 저장되므로
   중간에 꺼도 된다. 다시 켜면 이어서 나온다.)

### 키

| 키 | 뜻 |
| --- | --- |
| `1` / `2` / `3` | A(파랑)가 앞 / B(주황)가 앞 / 가림 없음 |
| `0` · `Space` | 모름 |
| `c` | 확신 없음 토글 |
| `t` | 근거가 T-junction 이었다고 표시 |
| `n` | 터미널에 메모 입력 |
| `h` | 색칠 끄기 (원본 보기) |
| `u` | 아직 답하지 않은 쌍으로 |
| `←` `→` (또는 `a` `d`) | 이전 · 다음 쌍 |
| `q` · `Esc` | 저장하고 종료 |

**판정 규칙이 기억나지 않으면** 가이드의 "판정 규칙" 과 "「모름」 으로 두는 경우" 를 볼 것.
특히 `0`(가림 없음)과 `모름`은 다르다. 같은 물체가 둘로 나뉜 것 같으면 `0` 이 아니라 **모름**이다.

## 창이 뜨는지만 먼저 보고 싶으면

SAM·깊이를 돌리지 않고 합성 장면(하늘·집·나무)으로 세트를 만들어 볼 수 있다.

```bash
python tools/annotate/make_demo.py
python tools/annotate/annotate.py --who yungyo --image demo
```

확인이 끝나면 `data/annot/demo.*` 를 지운다. 실제 주석에는 쓰지 않는다.

## 윤교 — 준비와 집계

```bash
# 1. 주석할 라벨맵을 고정한다 (τ 확정 후, run_merge 결과를 읽는다)
python tools/annotate/prepare.py p003_indoor_cc0 --tau 0.10
#    → data/annot/*.labels.npz · *.work.jpg · *.pairs.json  → Drive 에 올린다

# 2. 진행률
python tools/annotate/progress.py

# 3. 일치도와 G2 표 숫자 (세 사람 파일을 모은 뒤)
python tools/annotate/agreement.py p003_indoor_cc0 --relation data/out/p003_indoor_cc0/tau_0.10/relation.json
```

## 왜 이렇게 만들었나

- **라벨맵을 고정해서 나눈다** — 각자 SAM 을 돌리면 라벨 번호가 달라져 주석이 서로 안 맞는다.
  `prepare.py` 가 만든 `labels.npz` 를 셋이 공유한다.
- **해시를 검사한다** — 주석 파일은 `label_map_sha256` 을 들고 있고, 어긋나면 도구가 열리지 않는다.
  조용히 넘어가면 지표가 전부 거짓이 된다 (가이드 "라벨맵 고정").
- **사람마다 쌍 순서를 섞는다** — 순서가 같으면 피로 구간이 겹쳐 일치도가 실제보다 높게 나온다.
  순서는 이름으로 정해지므로 다시 켜도 같다.
- **쌍은 `relation.py` 와 같은 정의로 센다** — 주석 쌍과 평가 대상 간선이 1:1 로 맞아야 한다.
