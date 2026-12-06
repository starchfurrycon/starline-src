"""画路线图：把闭环画在底图上，标出三段攻略线与连接段。

    python tools/route_map.py                 # 两张图都出，写到 docs/img/
    python tools/route_map.py --region fls --size 1600 --out 自定义路径.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                          # noqa: E402
import numpy as np                                                  # noqa: E402

from starline import mapdata, routefix                              # noqa: E402

NAMES = {"xysg": "新芽山谷", "fls": "弗利斯城邦"}
# OpenCV 用 BGR：青 #22D3EE / 浅绿 #7BE38B / 淡紫 #C9A8FF
SEG_COLORS = [(238, 211, 34), (139, 227, 123), (255, 168, 201)]
LINK_COLOR = (40, 140, 250)                                          # 连接段（橙，BGR）
INK = (245, 250, 252)
DIM = (170, 186, 196)


def _canvas_points(region: str, route) -> np.ndarray:
    proj = mapdata.MapData().projection(region)
    return np.array([proj.to_canvas(x, y) for x, y in route.points], float)


def _base(region: str) -> np.ndarray:
    maps = mapdata.MapData()
    level = maps.level(region, 2)                        # 4096²，2 canvas px / 格
    gray = level.gray if hasattr(level, "gray") else np.asarray(level)
    if gray.ndim == 2:
        gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # level2 的格子是 2 canvas px，放大到 8192 再裁，线才细腻
    return cv2.resize(gray, (8192, 8192), interpolation=cv2.INTER_LINEAR)


def render(region: str, size: int) -> np.ndarray:
    base = _base(region)
    loop = routefix.load(region)
    if loop is None:
        raise SystemExit("没有闭环数据：%s" % region)
    parts = [routefix.load(region, key) for key in ("1", "2", "3")]
    parts = [p for p in parts if p is not None]

    allpts = [_canvas_points(region, p) for p in parts] + [_canvas_points(region, loop)]
    stacked = np.vstack(allpts)
    lo = stacked.min(0) - 260
    hi = stacked.max(0) + 260
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, base.shape[1])
    x0, y0, x1, y1 = int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])
    crop = base[y0:y1, x0:x1].copy()

    scale = size / max(crop.shape[:2])
    out = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                     interpolation=cv2.INTER_AREA)
    out = cv2.convertScaleAbs(out, alpha=0.55, beta=18)              # 压暗底图，让线跳出来

    def to_px(pts: np.ndarray) -> np.ndarray:
        p = (pts - [x0, y0]) * scale
        return p.astype(np.int32)

    # 先画整条闭环（细线）：连接段在图上怎么绕一目了然
    loop_px = to_px(_canvas_points(region, loop))
    cv2.polylines(out, [loop_px], loop.loop, LINK_COLOR, 3, cv2.LINE_AA)

    # 三段攻略线
    for color, part in zip(SEG_COLORS, parts):
        pts = to_px(_canvas_points(region, part))
        cv2.polylines(out, [pts], False, (8, 12, 16), 9, cv2.LINE_AA)   # 描边
        cv2.polylines(out, [pts], False, color, 4, cv2.LINE_AA)
        head = pts[0]
        cv2.circle(out, tuple(head), 13, (10, 14, 18), -1, cv2.LINE_AA)
        cv2.circle(out, tuple(head), 11, color, 2, cv2.LINE_AA)
        label = part.label
        cv2.putText(out, label, (head[0] - 7, head[1] + 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, INK, 1, cv2.LINE_AA)

    # 行进方向：沿闭环每 700 m 画一个小箭头
    loop_px = to_px(_canvas_points(region, loop))
    step = max(2, int(len(loop_px) * 700.0 / max(loop.length, 1.0)))
    for i in range(step // 2, len(loop_px) - 2, step):
        p0 = loop_px[i].astype(float)
        p1 = loop_px[min(i + 3, len(loop_px) - 1)].astype(float)
        d = p1 - p0
        n = np.hypot(*d)
        if n < 6:
            continue
        d /= n
        tip = p0 + d * 12
        left = p0 - d * 5 + np.array([-d[1], d[0]]) * 7
        right = p0 - d * 5 - np.array([-d[1], d[0]]) * 7
        cv2.fillConvexPoly(out, np.array([tip, left, right], np.int32), INK, cv2.LINE_AA)

    # 比例尺：投影里 px/m 就是 lng_scale（1:1 时两者相同）
    proj = mapdata.MapData().projection(region)
    px_per_m = abs(proj.lng_scale)
    bar_px = max(20, int(500 * px_per_m * scale))
    bar_y = out.shape[0] - 40
    cv2.line(out, (40, bar_y), (40 + bar_px, bar_y), INK, 3, cv2.LINE_AA)
    cv2.putText(out, "500 m", (40, bar_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)

    # 标题与图例
    cv2.rectangle(out, (0, 0), (out.shape[1], 76), (12, 18, 24), -1)
    cv2.putText(out, "%s   loop %.0f m" % (NAMES.get(region, region), loop.length),
                (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2, cv2.LINE_AA)
    legend = "彩色粗线 = 攻略图上的三条线    橙色细线 = 连接段（在图上绕行，不出图）"
    cv2.putText(out, legend, (28, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, DIM, 1, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="画路线图")
    ap.add_argument("--region", choices=("xysg", "fls"))
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out_dir = ROOT / "docs" / "img"
    out_dir.mkdir(parents=True, exist_ok=True)
    for region in ([args.region] if args.region else ["xysg", "fls"]):
        img = render(region, args.size)
        target = Path(args.out) if args.out else out_dir / ("route_%s.png" % region)
        cv2.imwrite(str(target), img)
        print("写出 %s  %dx%d" % (target, img.shape[1], img.shape[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
