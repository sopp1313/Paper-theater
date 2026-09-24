#!/usr/bin/env python
"""가림 방향 주석 창 (L2-14). 3인이 각자 돌린다.

    python tools/annotate/annotate.py --who yungyo
    python tools/annotate/annotate.py --who yeeun --image p003_indoor_cc0

Drive 에서 받은 ``data/annot/`` 이 있어야 한다 (prepare.py 산출물).
응답은 누를 때마다 ``data/annot/<image_id>.<who>.json`` 에 저장된다.

키
--
  1  A(파랑)가 앞        2  B(주황)가 앞        3  가림 없음
  0 · Space  모름        c  확신 없음 토글      t  근거 t-junction 토글
  n  메모 입력(터미널)   h  색칠 끄기/켜기      u  다음 미응답으로
  ← →(또는 a d)  이전·다음 쌍                  q · Esc  저장하고 종료
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    SHORT_BOUNDARY_PX,
    LabelMapMismatch,
    annotation_path,
    load_annotation,
    load_label_set,
    pair_order,
    prepared_ids,
    records_by_pair,
    keep_note_token,
    save_json_atomic,
    set_direction,
    set_paths,
    toggle_note_token,
)

WINDOW = "paper-theater annotate"
PANEL = 620  # 왼쪽·오른쪽 패널 한 변 [px]
STATUS_H = 96
COLOR_A = (60, 120, 255)  # RGB 파랑
COLOR_B = (255, 150, 40)  # RGB 주황
COLOR_SEAM = (255, 255, 0)
TINT = 0.45

FONT_CANDIDATES = (
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/Library/Fonts/AppleGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


# ---------------------------------------------------------------------------
# 쌍별 경계 화소
# ---------------------------------------------------------------------------


def pair_boundaries(labels: np.ndarray) -> dict[str, np.ndarray]:
    """쌍마다 경계에 닿은 화소 좌표 (양쪽 모두). 키는 "a-b" (a < b)."""
    lab = np.asarray(labels).astype(np.int64)
    h, w = lab.shape
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    pairs_px = []
    dh = lab[:, :-1] != lab[:, 1:]
    pairs_px.append(
        (
            lab[:, :-1][dh],
            lab[:, 1:][dh],
            rr[:, :-1][dh],
            cc[:, :-1][dh],
            rr[:, 1:][dh],
            cc[:, 1:][dh],
        )
    )
    dv = lab[:-1, :] != lab[1:, :]
    pairs_px.append(
        (
            lab[:-1, :][dv],
            lab[1:, :][dv],
            rr[:-1, :][dv],
            cc[:-1, :][dv],
            rr[1:, :][dv],
            cc[1:, :][dv],
        )
    )

    la, lb, r1, c1, r2, c2 = (
        np.concatenate([p[i] for p in pairs_px]) for i in range(6)
    )
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    n = int(lab.max()) + 1
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    key = key[order]
    side_a = np.stack([r1, c1], axis=1)[order]
    side_b = np.stack([r2, c2], axis=1)[order]

    out: dict[str, np.ndarray] = {}
    bounds = np.flatnonzero(np.diff(key)) + 1
    for s, e in zip(
        np.concatenate([[0], bounds]), np.concatenate([bounds, [key.size]])
    ):
        k = int(key[s])
        both = np.concatenate([side_a[s:e], side_b[s:e]], axis=0)
        out[f"{k // n}-{k % n}"] = np.unique(both, axis=0).astype(np.int32)
    return out


def crop_box(
    pts: np.ndarray, shape: tuple[int, int], *, min_size: int = 160, pad: float = 0.8
):
    """경계 화소를 감싸는 정사각형 크롭 (r0, c0, r1, c1). 끝은 배타적."""
    h, w = shape
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0) + 1
    side = max(int((r1 - r0) * (1 + pad)), int((c1 - c0) * (1 + pad)), min_size)
    side = min(side, min(h, w))
    cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
    r0 = int(np.clip(cr - side // 2, 0, h - side))
    c0 = int(np.clip(cc - side // 2, 0, w - side))
    return r0, c0, r0 + side, c0 + side


# ---------------------------------------------------------------------------
# 그리기
# ---------------------------------------------------------------------------


def tint(img: np.ndarray, mask: np.ndarray, color, alpha: float = TINT) -> np.ndarray:
    out = img.astype(np.float32)
    col = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1 - alpha) + col * alpha
    return out.astype(np.uint8)


def draw_pair(
    img: np.ndarray, labels: np.ndarray, a: int, b: int, pts: np.ndarray, overlay: bool
):
    """쌍 한 개를 칠한 그림. overlay=False 면 경계선만 남긴다.

    경계선은 3x3 으로 두껍게 찍는다. 한 화소로 찍으면 왼쪽 전체 보기에서 축소될 때
    사라져 어느 쪽을 보는 쌍인지 알 수 없다.
    """
    out = img.copy()
    if overlay:
        out = tint(out, labels == a, COLOR_A)
        out = tint(out, labels == b, COLOR_B)
    h, w = labels.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr = np.clip(pts[:, 0] + dr, 0, h - 1)
            cc = np.clip(pts[:, 1] + dc, 0, w - 1)
            out[rr, cc] = COLOR_SEAM
    return out


def fit(img: np.ndarray, size: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    s = size / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST
    out = cv2.resize(
        img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp
    )
    pad = np.zeros((size, size, 3), np.uint8)
    y, x = (size - out.shape[0]) // 2, (size - out.shape[1]) // 2
    pad[y : y + out.shape[0], x : x + out.shape[1]] = out
    return pad


def find_font(size: int = 19):
    from PIL import ImageFont

    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return None


def status_panel(lines: list[str], width: int, font) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, STATUS_H), (24, 24, 28))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines[:3]):
        if font is None:  # 한글 글꼴이 없으면 네모로 보이므로 그대로 두되 자리는 유지
            d.text((14, 12 + i * 28), line, fill=(235, 235, 235))
        else:
            d.text((14, 10 + i * 28), line, font=font, fill=(235, 235, 235))
    return np.asarray(img)


def compose(
    image, labels, pair, pts, overlay: bool, lines: list[str], font
) -> np.ndarray:
    import cv2

    a, b = pair["a"], pair["b"]
    painted = draw_pair(image, labels, a, b, pts, overlay)
    r0, c0, r1, c1 = crop_box(pts, labels.shape)
    left = fit(painted, PANEL)
    s = PANEL / max(labels.shape)
    oy, ox = (PANEL - round(labels.shape[0] * s)) // 2, (
        PANEL - round(labels.shape[1] * s)
    ) // 2
    cv2.rectangle(
        left,
        (ox + round(c0 * s), oy + round(r0 * s)),
        (ox + round(c1 * s), oy + round(r1 * s)),
        (60, 230, 60),
        2,
    )
    right = fit(painted[r0:r1, c0:c1], PANEL)
    top = np.concatenate([left, np.full((PANEL, 2, 3), 40, np.uint8), right], axis=1)
    return np.concatenate([top, status_panel(lines, top.shape[1], font)], axis=0)


# ---------------------------------------------------------------------------
# 키
# ---------------------------------------------------------------------------

ACTIONS = {
    ord("1"): "front_a",
    ord("2"): "front_b",
    ord("3"): "no_occlusion",
    ord("0"): "unknown",
    ord(" "): "unknown",
    ord("c"): "confident",
    ord("t"): "tjunction",
    ord("n"): "note",
    ord("h"): "overlay",
    ord("u"): "unanswered",
    ord("a"): "prev",
    ord("d"): "next",
    ord(","): "prev",
    ord("."): "next",
    ord("q"): "quit",
    27: "quit",
    2424832: "prev",  # Windows ←
    2555904: "next",  # Windows →
    65361: "prev",  # Linux ←
    65363: "next",  # Linux →
    63234: "prev",  # macOS ←
    63235: "next",  # macOS →
    81: "prev",
    83: "next",
}

ANSWER = {"front_a": 1, "front_b": -1, "no_occlusion": 0, "unknown": None}


def decode_key(code: int) -> str | None:
    if code == -1:
        return None
    return ACTIONS.get(code) or ACTIONS.get(code & 0xFF)


# ---------------------------------------------------------------------------
# 세션
# ---------------------------------------------------------------------------


class Session:
    def __init__(self, image_id: str, who: str, directory=None, image=None):
        self.image_id, self.who = image_id, who
        self.image = image
        self.labels, self.pairs_doc = load_label_set(image_id, directory)
        self.pairs = self.pairs_doc["pairs"]
        self.doc = load_annotation(image_id, who, self.pairs_doc, directory)
        self.path = annotation_path(image_id, who, directory)
        self.order = pair_order(image_id, who, len(self.pairs))
        self.seams = pair_boundaries(self.labels)
        self.overlay = True
        self.pos = 0
        self.goto_unanswered()

    # -- 상태 ------------------------------------------------------------
    @property
    def pair(self):
        return self.pairs[self.order[self.pos]]

    def record(self, pair=None):
        p = pair or self.pair
        return records_by_pair(self.doc).get((p["a"], p["b"]))

    def answered(self) -> int:
        return len(self.doc.get("directions", []))

    def unknown_count(self) -> int:
        return sum(1 for r in self.doc.get("directions", []) if r["direction"] is None)

    def goto_unanswered(self) -> bool:
        done = set(records_by_pair(self.doc))
        for i, j in enumerate(self.order):
            p = self.pairs[j]
            if (p["a"], p["b"]) not in done:
                self.pos = i
                return True
        return False

    def move(self, step: int) -> None:
        self.pos = max(0, min(len(self.order) - 1, self.pos + step))

    # -- 응답 ------------------------------------------------------------
    def answer(self, direction, *, confident=None, note=None) -> None:
        old = self.record()
        set_direction(
            self.doc,
            self.pair["a"],
            self.pair["b"],
            direction,
            confident=(
                old["confident"]
                if confident is None and old
                else True if confident is None else confident
            ),
            note=(old["note"] if old else "") if note is None else note,
        )
        self.save()

    def update_current(self, *, confident=None, note=None) -> bool:
        """이미 답한 쌍의 확신·메모만 고친다. 아직 안 답했으면 False."""
        rec = self.record()
        if rec is None:
            return False
        set_direction(
            self.doc,
            rec["a"],
            rec["b"],
            rec["direction"],
            confident=rec["confident"] if confident is None else confident,
            note=rec["note"] if note is None else note,
        )
        self.save()
        return True

    def save(self) -> None:
        save_json_atomic(self.path, self.doc)

    # -- 화면 ------------------------------------------------------------
    def status_lines(self) -> list[str]:
        p = self.pair
        rec = self.record()
        label = {1: "A가 앞", -1: "B가 앞", 0: "가림 없음", None: "모름"}
        ans = "아직" if rec is None else label[rec["direction"]]
        mark = "" if rec is None else ("" if rec["confident"] else " · 확신 없음")
        note = "" if not (rec and rec["note"]) else f" · {rec['note']}"
        short = (
            "  ← 10px 미만, 모름 권장"
            if p["boundary_len_px"] < SHORT_BOUNDARY_PX
            else ""
        )
        return [
            (
                f"{self.image_id} · {self.who} · "
                f"{self.answered()}/{len(self.pairs)} (모름 {self.unknown_count()})"
            ),
            (
                f"A {p['a']}(파랑) · B {p['b']}(주황) · 경계 {p['boundary_len_px']}px{short}"
                f" · 답: {ans}{mark}{note}"
            ),
            "1 A앞  2 B앞  3 가림없음  0/Space 모름  c 확신  t T자  n 메모  h 색칠  u 미응답  q 종료",
        ]

    def frame(self, font):
        p = self.pair
        return compose(
            self.image,
            self.labels,
            p,
            self.seams[f"{p['a']}-{p['b']}"],
            self.overlay,
            self.status_lines(),
            font,
        )


def load_work_image(image_id: str, directory=None) -> np.ndarray:
    from PIL import Image

    p = set_paths(image_id, directory)["image"]
    if not p.exists():
        raise FileNotFoundError(f"{p} 가 없다. Drive 에서 data/annot 를 받을 것")
    return np.asarray(Image.open(p).convert("RGB"))


def pick_image(who: str, directory=None) -> str:
    """아직 다 못 끝낸 사진 중 첫 번째."""
    ids = prepared_ids(directory)
    if not ids:
        raise SystemExit(
            "data/annot 에 pairs.json 이 없다. prepare.py 를 돌리거나 Drive 에서 받을 것"
        )
    for iid in ids:
        _, doc = load_label_set(iid, directory)
        ann = load_annotation(iid, who, doc, directory)
        if len(ann.get("directions", [])) < doc["n_pairs"]:
            return iid
    return ids[-1]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--who", required=True, help="yungyo · yeeun · aram")
    ap.add_argument("--image", default=None, help="image_id. 없으면 덜 끝낸 사진부터")
    ap.add_argument("--annot-dir", default=None)
    args = ap.parse_args()

    import cv2

    directory = args.annot_dir
    try:
        image_id = args.image or pick_image(args.who, directory)
        ses = Session(
            image_id, args.who, directory, load_work_image(image_id, directory)
        )
    except LabelMapMismatch as e:
        raise SystemExit(f"{e}\n라벨맵이 어긋나 주석을 열지 않았다.") from None
    font = find_font()
    if font is None:
        print(
            "주의: 한글 글꼴을 찾지 못했다. 상태바 글자가 깨질 수 있다.",
            file=sys.stderr,
        )

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow(WINDOW, cv2.cvtColor(ses.frame(font), cv2.COLOR_RGB2BGR))
        code = cv2.waitKeyEx(30)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        act = decode_key(code)
        if act is None:
            continue
        if act == "quit":
            break
        elif act in ANSWER:
            ses.answer(ANSWER[act])
            if ses.pos < len(ses.order) - 1:
                ses.move(1)
        elif act == "prev":
            ses.move(-1)
        elif act == "next":
            ses.move(1)
        elif act == "unanswered":
            if not ses.goto_unanswered():
                print("모두 답했다.")
        elif act == "overlay":
            ses.overlay = not ses.overlay
        elif act == "confident":
            rec = ses.record()
            if rec is not None:
                ses.update_current(confident=not rec["confident"])
            else:
                print("아직 답하지 않은 쌍이다. 답을 먼저 고를 것.")
        elif act == "tjunction":
            rec = ses.record()
            if rec is not None:
                ses.update_current(note=toggle_note_token(rec["note"], "t-junction"))
            else:
                print("아직 답하지 않은 쌍이다. 답을 먼저 고를 것.")
        elif act == "note":
            rec = ses.record()
            if rec is None:
                print("아직 답하지 않은 쌍이다. 답을 먼저 고를 것.")
            else:
                print(
                    f"[{ses.pair['a']}-{ses.pair['b']}] 메모 (그대로 두려면 Enter): ",
                    end="",
                    flush=True,
                )
                text = sys.stdin.readline().strip()
                if text:
                    ses.update_current(
                        note=keep_note_token(rec["note"], text, "t-junction")
                    )
    cv2.destroyAllWindows()
    # 한 번도 답하지 않았으면 파일을 만들지 않는다. 빈 주석 파일이 남으면
    # prepare.py 의 "이미 주석이 있다" 검사가 헛돈다.
    if ses.answered() or ses.path.exists():
        ses.save()
    print(f"{ses.answered()}/{len(ses.pairs)} 저장 → {ses.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
