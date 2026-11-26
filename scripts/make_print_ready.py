#!/usr/bin/env python
"""관통 결과를 바로 인쇄할 수 있게 — 인쇄 그림 + 절단선 (탭 포함) 을 한 장에 겹친다.

    python scripts/make_print_ready.py p078_portrait_cc0
    python scripts/make_print_ready.py data/out/pipeline/<폴더>            # 폴더를 직접
    python scripts/make_print_ready.py p078_portrait_cc0 --no-image        # 절단선만 (그림 없이)

입력: ``data/out/pipeline/<id>/`` 의 ``print_NN_flat.png`` (관통 ``print`` 단계) 과 ``sheet_NN.svg`` ·
``base.svg`` · ``top.svg`` · ``side_wall.svg`` (있으면). 인쇄 그림은 사진 영역만 (원점 = 사진 왼쪽 위) 이고 절단 SVG 는
같은 mm 좌표에 탭이 사진 밖으로 나온다 (``geometry/assembly.py`` 머리말). 그래서 원점만 맞춰 겹친다.

관통 (``run_pipeline.py``) 의 export 단계도 :func:`build_print_ready` 로 ``<결과 폴더>/print_ready.pdf`` 를
만든다 — 웹에서 받는 인쇄용 PDF 다.

산출 ``<입력 폴더>/print_ready/``
    print_ready.pdf        A4 세로, 실제 크기 (300 dpi). 시트 순서대로 쌓고 바닥판 · 옆벽은 절단선만.
                           쪽마다 100 mm 막대 — 인쇄 후 자로 재서 배율을 확인한다
    sheet_NN_print.svg     시트 하나씩, 그림 (PNG 내장) + 절단선 벡터. Inkscape · 커팅기용

인쇄: 「실제 크기 (100 %)」, 「용지에 맞춤」 끔. 빨강 = 절단선, 파랑 숫자 = 시트 번호 (탭).
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw, ImageFont

from paper_theater.config import CFG
from paper_theater.geometry.validity import _rings_from_path

DPI = 300
A4_MM = (210.0, 297.0)
MARGIN_MM = 10.0
GAP_MM = 8.0
LABEL_MM = 5.0
BAR_MM = 100.0
CUT_RGB = (220, 30, 30)
MARK_RGB = (0, 0, 255)


def font(mm: float) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=px(mm))


def px(mm: float) -> int:
    return round(mm / 25.4 * DPI)


def read_cut(path: Path) -> tuple[tuple[float, float, float, float], list, list, str]:
    """viewBox, 절단 고리들, 표시 글자 [(x, y, 글자)], 원본 SVG 글."""
    text = path.read_text(encoding="utf-8")
    vb = tuple(float(v) for v in re.search(r'viewBox="([^"]+)"', text).group(1).split())
    m = re.search(r'<path[^>]*id="cut"[^>]*\sd="([^"]*)"', text) or re.search(
        r'<path[^>]*\sd="([^"]*)"', text
    )
    rings = _rings_from_path(m.group(1)) if m else []
    marks = [
        (float(x), float(y), t)
        for x, y, t in re.findall(
            r'<text x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)</text>', text
        )
    ]
    return vb, rings, marks, text


def item(path: Path, png: Path | None, label: str) -> dict:
    vb, rings, marks, text = read_cut(path)
    return {
        "svg": path,
        "png": png,
        "label": label,
        "vb": vb,
        "rings": rings,
        "marks": marks,
        "text": text,
    }


def draw_item(page: Image.Image, it: dict, ox_mm: float, oy_mm: float, size_mm) -> None:
    """viewBox 왼쪽 위를 쪽 위의 (ox, oy) mm 에 둔다."""
    x0, y0, _, _ = it["vb"]
    if it["png"] is not None:
        img = Image.open(it["png"]).convert("RGB")
        w_mm, h_mm = size_mm
        img = img.resize((px(w_mm), px(h_mm)), Image.Resampling.LANCZOS)
        page.paste(img, (px(ox_mm - x0), px(oy_mm - y0)))
    d = ImageDraw.Draw(page)
    for ring in it["rings"]:
        pts = [(px(ox_mm + x - x0), px(oy_mm + y - y0)) for x, y in ring]
        d.line([*pts, pts[0]], fill=CUT_RGB, width=max(1, px(0.25)))
    for x, y, t in it["marks"]:
        d.text(
            (px(ox_mm + x - x0), px(oy_mm + y - y0)),
            t,
            fill=MARK_RGB,
            anchor="mm",
            font=font(2.5),
        )
    d.text(
        (px(ox_mm), px(oy_mm - LABEL_MM / 2)),
        it["label"],
        fill=(0, 0, 0),
        anchor="lm",
        font=font(3.5),
    )


def new_page() -> Image.Image:
    page = Image.new("RGB", (px(A4_MM[0]), px(A4_MM[1])), "white")
    d = ImageDraw.Draw(page)
    y = A4_MM[1] - MARGIN_MM / 2
    x0, x1 = px(MARGIN_MM), px(MARGIN_MM + BAR_MM)
    d.line([(x0, px(y)), (x1, px(y))], fill=(0, 0, 0), width=px(0.3))
    for t in range(11):
        xt = px(MARGIN_MM + t * BAR_MM / 10)
        d.line(
            [(xt, px(y - (2 if t % 5 == 0 else 1))), (xt, px(y))],
            fill=(0, 0, 0),
            width=px(0.3),
        )
    d.text(
        (x1 + px(3), px(y)),
        "100 mm - print at 100 % (actual size)",
        fill=(0, 0, 0),
        anchor="lm",
        font=font(3),
    )
    return page


def write_svg(it: dict, size_mm, out: Path) -> None:
    """원본 절단 SVG 에 인쇄 그림을 맨 아래 깔고 절단선을 빨강으로."""
    text = it["text"]
    body = text[text.index(">", text.index("<svg")) + 1 : text.rindex("</svg>")]
    body = body.replace(
        'stroke="#000000"', f'stroke="#{"".join(f"{c:02x}" for c in CUT_RGB)}"'
    )
    head = text[: text.index(">", text.index("<svg")) + 1]
    if "xmlns:xlink" not in head:
        head = head.replace(
            "<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1
        )
    image = ""
    if it["png"] is not None:
        b64 = base64.b64encode(it["png"].read_bytes()).decode("ascii")
        image = (
            f'<image x="0" y="0" width="{size_mm[0]:.3f}" height="{size_mm[1]:.3f}" '
            f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64}"/>'
        )
    out.write_text(head + image + body + "</svg>\n", encoding="utf-8", newline="\n")


def build_print_ready(
    src: Path, pdf: Path | None = None, no_image: bool = False
) -> Path | None:
    """관통 결과 폴더 ``src`` 에서 print_ready.pdf 와 시트별 SVG (``src/print_ready/``) 를 만든다.

    ``pdf`` 를 주면 PDF 는 그 자리에 쓴다 (관통 export 는 ``src/print_ready.pdf`` — 웹이 받는 자리).
    절단 SVG 가 하나도 없으면 아무것도 쓰지 않고 None.
    """
    meta = {}
    if (src / "print.json").is_file():
        meta = json.loads((src / "print.json").read_text(encoding="utf-8"))
    size_mm = tuple(meta.get("size_mm", ()))
    z = meta.get("z_mm", {})

    items = []
    for svg in sorted(src.glob("sheet_*.svg")):
        k = int(re.search(r"sheet_(\d+)", svg.stem).group(1))
        png = src / f"print_{k:02d}_flat.png"
        if no_image:
            png = None
        elif not png.is_file():
            print(
                f"{png.name} 가 없다 — 관통을 인쇄 단계까지 돌린다 (--no-print 없이). 절단선만 넣는다"
            )
            png = None
        if png is not None and not size_mm:
            w, h = Image.open(png).size
            size_mm = (w * CFG.s_mm_per_px, h * CFG.s_mm_per_px)
        zk = z.get(str(k))
        label = (
            f"sheet {k}"
            + (" (front)" if k == 0 else "")
            + (f"  z = {zk:.1f} mm" if zk is not None else "")
        )
        items.append(item(svg, png, label))
    for name, label in (
        ("base.svg", "base (cut only)"),
        ("top.svg", "top (cut only)"),
        ("side_wall.svg", "side wall (cut only, x2)"),
    ):
        if (src / name).is_file():
            items.append(item(src / name, None, label))
    if not items:
        return None

    out = src / "print_ready"
    out.mkdir(exist_ok=True)
    pages, page, y = [], new_page(), MARGIN_MM
    usable_h = A4_MM[1] - MARGIN_MM * 1.5
    for it in items:
        _, _, w, h = it["vb"]
        need = LABEL_MM + h
        if w > A4_MM[0] - 2 * MARGIN_MM or need > usable_h - MARGIN_MM:
            print(
                f"{it['svg'].name}: A4 에 들어가지 않는다 ({w:.0f} × {h:.0f} mm) — SVG 로만 낸다"
            )
        else:
            if y + need > usable_h:
                pages.append(page)
                page, y = new_page(), MARGIN_MM
            draw_item(page, it, MARGIN_MM, y + LABEL_MM, size_mm)
            y += need + GAP_MM
        if it["svg"].name.startswith("sheet_"):
            write_svg(it, size_mm, out / f"{it['svg'].stem}_print.svg")
    pages.append(page)
    pdf = pdf or out / "print_ready.pdf"
    pages[0].save(pdf, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    print(f"{len(items)}개 → {pdf} ({len(pages)}쪽) · 시트별 SVG {out}")
    return pdf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", help="data/out/pipeline 의 id 또는 관통 결과 폴더")
    ap.add_argument("--no-image", action="store_true", help="절단선만")
    args = ap.parse_args()

    src = Path(args.target)
    if not src.is_dir():
        src = CFG.data_out_dir / "pipeline" / args.target
    if not src.is_dir():
        print(f"관통 결과 폴더가 없다: {args.target}")
        return 1
    if build_print_ready(src, no_image=args.no_image) is None:
        print(f"절단 SVG 가 없다: {src}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
