"""이진 마스크 -> potrace 윤곽선 -> SVG.

potrace 방식: potracer (순수 파이썬, `import potrace`).
"""

from __future__ import annotations

import numpy as np


def trace_paths(mask: np.ndarray, turdsize: int = 2, alphamax: float = 1.0):
    """이진 마스크(H×W, bool)의 윤곽선 목록(potrace PathList)을 돌려준다."""
    import potrace

    # potracer 의 Bitmap 은 입력을 내부에서 반전한다(True = 배경). 전경을 추적하려면 미리 뒤집는다.
    return potrace.Bitmap(~mask.astype(bool)).trace(turdsize=turdsize, alphamax=alphamax)


def paths_to_svg(paths, width: int, height: int) -> str:
    """potrace 윤곽선을 SVG 문자열로 만든다. 좌표 단위는 px."""
    parts: list[str] = []
    for curve in paths:
        s = curve.start_point
        d = [f"M{s.x:.2f},{s.y:.2f}"]
        for seg in curve.segments:
            if seg.is_corner:
                d.append(f"L{seg.c.x:.2f},{seg.c.y:.2f}L{seg.end_point.x:.2f},{seg.end_point.y:.2f}")
            else:
                d.append(
                    f"C{seg.c1.x:.2f},{seg.c1.y:.2f} "
                    f"{seg.c2.x:.2f},{seg.c2.y:.2f} "
                    f"{seg.end_point.x:.2f},{seg.end_point.y:.2f}"
                )
        d.append("Z")
        parts.append("".join(d))
    path_d = "".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<path d="{path_d}" fill="none" stroke="black" stroke-width="1" fill-rule="evenodd"/>'
        "</svg>"
    )


def mask_to_svg(mask: np.ndarray) -> str:
    h, w = mask.shape
    return paths_to_svg(trace_paths(mask), w, h)
