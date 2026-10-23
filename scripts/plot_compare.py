#!/usr/bin/env python
"""제안 방법 (국소 탐색) vs 구간 DP 비교 그림 1장 — SVG (J6-4).

    python scripts/run_compare_metrics.py   # 먼저
    python scripts/plot_compare.py

입력: ``data/out/compare/metrics.json`` (``run_compare_metrics.py``)
산출: ``data/out/compare/compare_figure.svg`` (커밋하지 않는다)

표준 라이브러리만으로 SVG 를 직접 그린다 (matplotlib 은 requirements.txt 에 없다).
세 방법 (그리디 · 제안 = 국소 탐색 · 구간 DP) 을 막대로, 정수계획 (연결성 없음 · 최적) 을 검은 눈금으로 겹친다.

    (a) 가림 위반 [px] / 정수계획   로그 축, 1 이 최적. 낮을수록 좋다 — 주 지표
    (b) 지지 안 되는 조각 수         낮을수록 좋다
    (c) 면적 가중 깊이 분산          구간 DP 는 이 지표를 직접 줄이는 방법이 아니다 (참고)
    (d) 표본 합 표                   깊이 배치 가능 장 수 · 구간 DP 가 못 지키는 간선

(a) 의 정수계획은 같은 K 에서 가림 위반의 하한이라 늘 1 이다. 연결성을 넣은 정수계획은 그림에서 뺐다
(metrics.csv 에 있다). 판정 기준은 ``docs/compare.md``.
"""

from __future__ import annotations

import json
import math
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG

COMPARE_DIR = CFG.data_out_dir / "compare"
OUT = COMPARE_DIR / "compare_figure.svg"

BARS = ("greedy", "local", "interval_dp")
LABEL = {
    "greedy": "그리디",
    "local": "제안 (국소 탐색)",
    "interval_dp": "구간 DP",
    "exact": "정수계획 (최적)",
}
# 방법마다 색 하나. 밝은 배경 · 어두운 배경 모두에서 구분되는 세 색 (CSS 변수)
CSS = """
:root{--bg:#fff;--fg:#1f2328;--mut:#656d76;--grid:#d8dee4;--c-greedy:#9a6700;--c-local:#0969da;--c-interval_dp:#bf3989;--c-exact:#1f2328}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#8b949e;--grid:#30363d;--c-greedy:#d4a72c;--c-local:#58a6ff;--c-interval_dp:#ff7eb6;--c-exact:#e6edf3}}
text{font-family:'Malgun Gothic','Apple SD Gothic Neo','Noto Sans CJK KR',sans-serif;fill:var(--fg);font-size:12px}
.mut{fill:var(--mut)}.t{font-size:14px;font-weight:600}.grid{stroke:var(--grid);stroke-width:1}
"""
W, H = 1180, 820
M = {"l": 62, "r": 18, "t": 46, "b": 64}


def nice_ticks(hi: float, n: int = 4) -> list[float]:
    step = 10 ** math.floor(math.log10(hi / n)) if hi > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if hi / (step * m) <= n:
            step *= m
            break
    return [i * step for i in range(math.ceil(hi / step) + 1)]


def panel(
    x0, y0, w, h, title, ids, series, *, log=False, ref=None, unit="", fmt="{:.0f}"
):
    """막대 패널. ``series[method]`` = 장마다 값 (없으면 None), ``ref`` = 장마다 정수계획 값."""
    out = [f'<text class="t" x="{x0}" y="{y0 - 28}">{escape(title)}</text>']
    px0, px1 = x0 + M["l"], x0 + w - M["r"]
    py0, py1 = y0 + h - M["b"], y0  # 아래 · 위
    vals = [v for s in series.values() for v in s if v is not None]
    if ref:
        vals += [v for v in ref if v is not None]
    if log:
        top = 2 ** math.ceil(math.log2(max(max(vals), 2)))
        ticks = [2**k for k in range(int(math.log2(top)) + 1)]
        y_of = lambda v: py0 - (py0 - py1) * math.log2(max(v, 1)) / math.log2(top)
    else:
        ticks = nice_ticks(max(max(vals), 1) * 1.05)
        top = ticks[-1] if ticks[-1] > 0 else 1
        y_of = lambda v: py0 - (py0 - py1) * v / top
    for t in ticks:
        out.append(
            f'<line class="grid" x1="{px0}" x2="{px1}" y1="{y_of(t):.1f}" y2="{y_of(t):.1f}"/>'
        )
        out.append(
            f'<text class="mut" x="{px0 - 6}" y="{y_of(t) + 4:.1f}" text-anchor="end">{fmt.format(t)}{unit}</text>'
        )
    n, k = len(ids), len(series)
    gw = (px1 - px0) / n
    bw = gw * 0.78 / k
    for i, image_id in enumerate(ids):
        gx = px0 + gw * i + gw * 0.11
        for j, (m, s) in enumerate(series.items()):
            v = s[i]
            if v is None:
                continue
            x, y = gx + bw * j, y_of(v)
            out.append(
                f'<rect x="{x:.1f}" y="{min(y, py0):.1f}" width="{bw - 1:.1f}" '
                f'height="{abs(py0 - y):.1f}" fill="var(--c-{m})"><title>{escape(image_id)} · '
                f"{LABEL[m]} {fmt.format(v)}{unit}</title></rect>"
            )
        if ref and ref[i] is not None:
            y = y_of(ref[i])
            out.append(
                f'<line x1="{gx - 2:.1f}" x2="{gx + bw * k + 2:.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                f'stroke="var(--c-exact)" stroke-width="2.5"><title>{escape(image_id)} · 정수계획 '
                f"{fmt.format(ref[i])}{unit}</title></line>"
            )
        out.append(
            f'<text class="mut" x="{gx + bw * k / 2:.1f}" y="{py0 + 16}" text-anchor="middle">'
            f'{escape(image_id.split("_")[0])}</text>'
        )
    out.append(
        f'<line class="grid" x1="{px0}" x2="{px1}" y1="{py0}" y2="{py0}" style="stroke:var(--mut)"/>'
    )
    return out


def legend(x, y) -> list[str]:
    out = []
    for i, m in enumerate((*BARS, "exact")):
        xx = x + i * 170
        if m == "exact":
            out.append(
                f'<line x1="{xx}" x2="{xx + 16}" y1="{y + 6}" y2="{y + 6}" stroke="var(--c-exact)" stroke-width="2.5"/>'
            )
        else:
            out.append(
                f'<rect x="{xx}" y="{y}" width="14" height="12" fill="var(--c-{m})"/>'
            )
        out.append(f'<text x="{xx + 22}" y="{y + 11}">{escape(LABEL[m])}</text>')
    return out


def table(x, y, totals, rows) -> list[str]:
    cols = [
        ("방법", 150),
        ("가림 위반 합 [px]", 130),
        ("깊이 배치", 80),
        ("시간 합 [s]", 90),
    ]
    out = [f'<text class="t" x="{x}" y="{y - 28}">(d) 표본 합 (10 장)</text>']
    cx = x
    for name, cw in cols:
        out.append(f'<text class="mut" x="{cx}" y="{y}">{name}</text>')
        cx += cw
    for i, m in enumerate((*BARS, "exact")):
        t = totals[m]
        yy = y + 24 + i * 22
        out.append(
            f'<rect x="{x}" y="{yy - 11}" width="10" height="10" fill="var(--c-{m})"/>'
        )
        vals = [
            LABEL[m],
            f"{t['violated_w']:,.0f}",
            f"{t['n_place_ok']}/{t['n_images']}",
            f"{t['time_s']:.1f}",
        ]
        cx = x + 16
        for (name, cw), v in zip(cols, vals):
            out.append(f'<text x="{cx}" y="{yy}">{escape(v)}</text>')
            cx += cw if name != "방법" else cw - 16
    dp = [r for r in rows if r["method"] == "interval_dp"]
    proven = [r for r in dp if "minus_exact" in r]
    yy = y + 24 + 4 * 22 + 22
    ex = totals["exact"]["violated_w"]
    lines = [
        (
            f"구간 DP − 정수계획 (구간 제약의 대가): {sum(r['minus_exact'] for r in proven):,.0f} px "
            f"({sum(r['minus_exact'] for r in proven) / ex:+.0%}, 증명된 {len(proven)} 장)"
        ),
        (
            f"구간 DP 가 못 지키는 간선: {sum(r['n_reversed'] for r in dp)} 개 "
            f"(w 합 {sum(r['reversed_w'] for r in dp):,.0f} px) — 깊이 순서와 거꾸로 된 가림"
        ),
    ]
    for line in lines:
        out.append(f'<text class="mut" x="{x}" y="{yy}">{escape(line)}</text>')
        yy += 20
    return out


def main() -> int:
    path = COMPARE_DIR / "metrics.json"
    if not path.exists():
        raise SystemExit(
            f"{path} 가 없다. 먼저 `python scripts/run_compare_metrics.py` 를 돌린다"
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["rows"]
    ids = list(dict.fromkeys(r["image_id"] for r in rows))
    by = {(r["image_id"], r["method"]): r for r in rows}

    def get(method, key):
        return [by[(i, method)].get(key) if (i, method) in by else None for i in ids]

    exact_w = get("exact", "violated_w")
    ratio = {
        m: [
            None if (v is None or not e) else v / e
            for v, e in zip(get(m, "violated_w"), exact_w)
        ]
        for m in BARS
    }
    ratio_ref = [1.0 if e else None for e in exact_w]
    pw, ph = (W - 40) / 2, 330
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f"<style>{CSS}</style>",
        '<rect width="100%" height="100%" fill="var(--bg)"/>',
        '<text class="t" x="20" y="26" style="font-size:16px">시트 배정 방법 비교 — 제안 (국소 탐색) vs 구간 DP</text>',
        '<text class="mut" x="20" y="44">판정 표본 10 장 · 같은 입력 · 같은 K · scope = all · 순환 처리 정확해 (docs/compare.md)</text>',
    ]
    svg += legend(20, 62)
    svg += panel(
        20,
        120,
        pw,
        ph,
        "(a) 가림 위반 / 정수계획 (낮을수록 좋음, 로그 축)",
        ids,
        ratio,
        log=True,
        ref=ratio_ref,
        unit="×",
        fmt="{:g}",
    )
    svg += panel(
        20 + pw,
        120,
        pw,
        ph,
        "(b) 지지 안 되는 조각 수 (낮을수록 좋음)",
        ids,
        {m: get(m, "n_floating") for m in BARS},
        ref=get("exact", "n_floating"),
    )
    svg += panel(
        20,
        120 + ph + 60,
        pw,
        ph,
        "(c) 면적 가중 깊이 분산 (참고)",
        ids,
        {m: get(m, "depth_var") for m in BARS},
        ref=get("exact", "depth_var"),
        fmt="{:,.0f}",
    )
    svg += table(20 + pw + 62, 120 + ph + 60 + 20, doc["totals"], rows)
    svg.append("</svg>")
    OUT.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")
    print(f"→ {OUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
