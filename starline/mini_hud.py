"""小地图叠图：只画"接下来这一小段"，并把将要经过的目标点标出来。

为什么改
--------
以前把**整条剩余路线**都投到小地图上。可小地图视窗只有 90 米见方
（盘面半径 ≈104px，1px ≈ 0.43m），而环线有 7.5 公里——投射下来就是几根
随机方向的直线穿过盘面，看不出起点、方向、也没法判断"这条线通向什么"。

现在只画三样东西，每一样都回答一个问题：

    青色渐隐线  ← 接下来 ~140 米怎么走（越远越淡，方向由箭头指示）
    金色小点    ← 前面要经过的目标（宝箱/奇波/蛋），带一圈淡淡的半径
    箭头        ← 这条线往哪边走

颜色沿用罗盘：主路线青，偏离时回程线金。
"""
from __future__ import annotations

import math

import numpy as np
import skia

from . import mapdata as md

CYAN = "#8FE9F2"
GOLD = "#FFD37A"
CENTER = (153.0, 145.0)
CLIP_R = 104.0
WINDOW_M = 140.0        # 只画接下来这么长的一段（约 20 秒）
FADE_M = 120.0          # 超过这个距离的线段淡到 0.25
MINISTEP = 1.0
WIDTH_PX = 3.2
TARGET_MAX = 6          # 最多标几个目标点，多了会糊


def _argb(rgb: str, alpha: float) -> int:
    r, g, b = int(rgb[1:3], 16), int(rgb[3:5], 16), int(rgb[5:7], 16)
    a = max(0, min(255, int(round(alpha * 255))))
    return (a << 24) | (r << 16) | (g << 8) | b


FALLBACK_SCALE = 2.3          # 查不到区域时的兜底（实测真值 2.322，差 1%）


def _scale(region: str | None) -> float:
    """小地图像素/米 = 底图像素/米 ÷ 小地图放大倍数（实测 1.68）。

    只是一个查表除法，所以不再为此建一个 MapData（以前那样会在绘制线程里白读
    两份 level8 缓存 + 起线程池）。
    """
    if not region:
        return FALLBACK_SCALE
    try:
        return float(md.px_per_metre(region)) / float(md.DEFAULT_SCALE)
    except KeyError:
        return FALLBACK_SCALE


def project(points, pose, region: str | None, width: int, height: int) -> list[tuple[float, float]]:
    k = _scale(region)
    cx = CENTER[0] * width / 310.0
    cy = CENTER[1] * height / 290.0
    out = []
    for x, y in points:
        px = cx + (float(x) - float(pose.x)) * k
        py = cy - (float(y) - float(pose.y)) * k
        out.append((px, py))
    return out


def _clip_disc(pts: list[tuple[float, float]], cx: float, cy: float,
               radius: float) -> list[list[tuple[float, float]]]:
    runs: list[list[tuple[float, float]]] = []
    run: list[tuple[float, float]] = []
    for px, py in pts:
        inside = (px - cx) ** 2 + (py - cy) ** 2 <= radius * radius
        if inside:
            run.append((px, py))
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return [r for r in runs if len(r) >= 2]


def window(points, pose, limit_m: float = WINDOW_M) -> list[tuple[float, float]]:
    """从离玩家最近的位置开始，取接下来 limit_m 米的一段折线。

    玩家不在路线上时，先接一条到最近点的直线（那段由偏离色单独画）。
    """
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 2:
        return pts
    px, py = float(pose.x), float(pose.y)

    # 最近点：段内投影
    best_i, best_t, best_d = 0, 0.0, float("inf")
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        den = dx * dx + dy * dy
        t = 0.0 if den < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / den))
        qx, qy = ax + dx * t, ay + dy * t
        d = (px - qx) ** 2 + (py - qy) ** 2
        if d < best_d:
            best_i, best_t, best_d = i, t, d

    ax, ay = pts[best_i]
    bx, by = pts[best_i + 1]
    head = (ax + (bx - ax) * best_t, ay + (by - ay) * best_t)

    out = [head, (bx, by)]
    acc = math.hypot(bx - head[0], by - head[1])
    i = best_i + 1
    while acc < limit_m and i + 1 < len(pts):
        i += 1
        acc += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        out.append(pts[i])
    if acc > limit_m:                       # 截断到最后一段的 limit_m 处
        a, b = out[-2], out[-1]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        overshoot = acc - limit_m
        if seg > overshoot > 0:
            f = (seg - overshoot) / seg
            out[-1] = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
    return out


def render(points, pose, region: str | None, width: int, height: int,
           off_route: bool = False, buf: np.ndarray | None = None,
           targets=None) -> np.ndarray:
    """画一帧小地图叠加。

    points  : 剩余路线（世界米）
    targets : 目标点（世界米），只标窗口内最近的几个
    """
    width, height = max(8, int(width)), max(8, int(height))
    if buf is None or buf.shape != (height, width, 4):
        buf = np.zeros((height, width, 4), np.uint8)
    else:
        buf.fill(0)
    if not points or pose is None or pose.x is None or pose.y is None:
        return buf

    k = _scale(region)
    cx = CENTER[0] * width / 310.0
    cy = CENTER[1] * height / 290.0
    radius = CLIP_R * min(width / 310.0, height / 290.0)

    info = skia.ImageInfo.Make(width, height, skia.ColorType.kBGRA_8888_ColorType,
                               skia.AlphaType.kPremul_AlphaType)
    surface = skia.Surface.MakeRasterDirect(info, buf, width * 4)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorTRANSPARENT)

    seg = window(points, pose, WINDOW_M)
    if len(seg) < 2:
        return buf

    proj = project(seg, pose, region, width, height)
    head = (cx, cy)                        # 玩家在小地图圆心
    base_w = max(1.8, WIDTH_PX * width / 310.0)

    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)

    # 偏离：从圆心指向回归点的金色射线。
    #
    # 为什么不能只画"圆心→最近路点"：偏 40m 以上时那个点已经在圆盘外（圆盘半径
    # ≈104px，1px≈0.43m，只装得下 ≈45m），线被裁掉——玩家看到的是"什么都没有"，
    # 而这正是最需要方向的时候。这里把射线裁到盘边并在盘边画箭头：只要知道方向，
    # 玩家就够用了。
    if off_route:
        near = proj[1] if len(proj) >= 2 else proj[0]
        dx, dy = near[0] - head[0], near[1] - head[1]
        dist = math.hypot(dx, dy)
        if dist > 4.0:
            ux, uy = dx / dist, dy / dist
            reach = radius * 0.94
            paint.setColor(_argb(GOLD, 0.9))
            paint.setStrokeWidth(base_w)
            path = skia.Path()
            path.moveTo(head[0], head[1])
            path.lineTo(head[0] + ux * reach, head[1] + uy * reach)
            canvas.drawPath(path, paint)
            tip = (head[0] + ux * reach, head[1] + uy * reach)
            ang = math.atan2(uy, ux)
            size = max(4.0, 6.0 * width / 310.0)
            tri = skia.Path()
            tri.moveTo(tip[0] + math.cos(ang) * size, tip[1] + math.sin(ang) * size)
            tri.lineTo(tip[0] + math.cos(ang + 2.5) * size, tip[1] + math.sin(ang + 2.5) * size)
            tri.lineTo(tip[0] + math.cos(ang - 2.5) * size, tip[1] + math.sin(ang - 2.5) * size)
            tri.close()
            marker = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
            marker.setColor(_argb(GOLD, 0.92))
            canvas.drawPath(tri, marker)

    # 主线段：按实际距离渐隐（近处实、远处淡），画在圆盘内
    inside_runs = _clip_disc(proj, cx, cy, radius)
    for run in inside_runs:
        for (x0, y0), (x1, y1) in zip(run[:-1], run[1:]):
            d = math.hypot((x0 - cx) / k, (cy - y0) / k)
            alpha = 0.95 if d < 40.0 else max(0.22, 0.95 - (d - 40.0) / FADE_M * 0.75)
            paint.setColor(_argb(CYAN, alpha))
            paint.setStrokeWidth(base_w * (1.0 if d < 60.0 else 0.8))
            path = skia.Path()
            path.moveTo(x0, y0)
            path.lineTo(x1, y1)
            canvas.drawPath(path, paint)

    # 方向箭头：窗口末端指向下一段的方向
    tail = proj[-1]
    prev = proj[-2] if len(proj) >= 2 else tail
    ang = math.atan2(tail[1] - prev[1], tail[0] - prev[0])
    tri = skia.Path()
    size = max(4.0, 5.5 * width / 310.0)
    tri.moveTo(tail[0] + math.cos(ang) * size, tail[1] + math.sin(ang) * size)
    tri.lineTo(tail[0] + math.cos(ang + 2.5) * size, tail[1] + math.sin(ang + 2.5) * size)
    tri.lineTo(tail[0] + math.cos(ang - 2.5) * size, tail[1] + math.sin(ang - 2.5) * size)
    tri.close()
    fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
    fill.setColor(_argb(CYAN, 0.9))
    canvas.drawPath(tri, fill)

    # 目标点：只标圆盘内最近的几个，金色实心 + 淡环
    if targets:
        tp = project(list(targets), pose, region, width, height)
        cand = []
        for (tx, ty) in tp:
            if (tx - cx) ** 2 + (ty - cy) ** 2 <= (radius * 0.98) ** 2:
                cand.append((math.hypot(tx - cx, ty - cy), tx, ty))
        cand.sort()
        ring = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1.2)
        for _d, tx, ty in cand[:TARGET_MAX]:
            fill.setColor(_argb(GOLD, 0.95))
            canvas.drawCircle(tx, ty, max(2.4, 2.8 * width / 310.0), fill)
            ring.setColor(_argb(GOLD, 0.35))
            canvas.drawCircle(tx, ty, max(5.0, 6.0 * width / 310.0), ring)
    return buf


__all__ = ["render", "project", "window"]
