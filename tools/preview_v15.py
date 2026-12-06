"""v15 视觉验收：把「固定路线 + 偏航回归」的几种状态渲染成一张对照图。

跑：
    python tools/preview_v15.py            # xysg
    python tools/preview_v15.py fls

产物：scratch/preview_v15_<region>.png（罗盘 + 小地图叠图各一排）。
用途：改完导航/定位后先看这张图——它是唯一能同时看到"指针方向"和"小地图那条线"
是否自洽的东西。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                # noqa: E402
import cv2                                                        # noqa: E402

from starline import hud, mini_hud, routefix                     # noqa: E402
from starline.follow import Follow                                # noqa: E402
from starline.pose import Pose                                    # noqa: E402

BAR_W, BAR_H = 1600, 136
MINI_W, MINI_H = 310, 290
DT = 0.05


def _pose(x, y, yaw, speed=6.0, region="xysg"):
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed, score=0.92,
                state="locked", yaw_src="arrow")


def _walk(nav, route, *, frames, lateral=None, speed=6.0):
    """沿路线推进并喂给 nav，返回每帧 (pose, guidance, slice)。"""
    pts, cum = route.arrays
    total = float(cum[-1])
    s = 0.0
    out = []
    for i in range(frames):
        s = min(total, s + speed * DT)
        px, py = route.point(s)
        ax, ay = route.point(min(total, s + 12.0))
        head = math.degrees(math.atan2(ax - px, ay - py)) % 360.0
        off = lateral(i * DT) if lateral else 0.0
        nx, ny = math.cos(math.radians(head + 90.0)), math.sin(math.radians(head + 90.0))
        pose = _pose(px + nx * off, py + ny * off, head, speed, route.region)
        g = nav.update(pose, DT * (i + 1))
        out.append((pose, g, nav.slice_m(mini_hud.WINDOW_M + 20.0)))
    return out


def _over(bgra, bg_color=(28, 32, 38)) -> np.ndarray:
    """BGRA（预乘）叠加到深色背景上 —— 模拟游戏画面。"""
    img = np.ascontiguousarray(bgra, np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        # HUD 用预乘 alpha 输出：直接按 alpha 混合即可
        bg = np.full_like(rgb, np.asarray(bg_color, np.float32))
        out = rgb + bg * (1.0 - a)
        return np.clip(out, 0, 255).astype(np.uint8)
    return img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _open_stretch(route, span: float = 500.0, probe_m: float = 25.0) -> float:
    """找一段"周围没有别的路段"的直道，用来演示偏航（自交/并行路段会让 30m 侧偏
    在几何上离另一条分支更近，演示就不成立）。"""
    total = route.length
    if total <= span * 2:
        return 0.0
    pts, cum = route.arrays
    best_s, best_gap = 0.0, -1.0
    s = span
    while s < total - span:
        px, py = route.point(s)
        lo = s - span * 0.4
        hi = s + span * 0.4
        far = pts[(cum < lo) | (cum > hi)]
        if len(far) == 0:
            s += probe_m
            continue
        gap = float(np.min(np.hypot(far[:, 0] - px, far[:, 1] - py)))
        if gap > best_gap:
            best_s, best_gap = s, gap
        s += probe_m
    return best_s


def _label(img, text):
    cv2.putText(img, text, (12, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (40, 40, 40), 3, cv2.LINE_AA)
    cv2.putText(img, text, (12, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (235, 235, 235), 1, cv2.LINE_AA)
    return img


def main(argv: list[str] | None = None) -> int:
    region = (argv or sys.argv[1:] or ["xysg"])[0]
    # 每个区域只有一条路线（从攻略图里抠出来的那条）
    route = routefix.load(region)
    if route is None:
        print("没有固定路线：%s" % region)
        return 2
    print("路线 %s：%d 点 / %.0fm / loop=%s" % (region, len(route.points), route.length,
                                              route.loop))
    # 从"最开阔的一段"切入（同时演示 routefix.slice_from：路线不变，只换起点）
    entry_s = _open_stretch(route, span=900.0)
    start_route = routefix.slice_from(route, entry_s) or route
    print("切入点 s=%.0fm（该处 500m 内最小间距最远）" % entry_s)
    nav = Follow(region, start_route)

    # 一条连续时间线（不要每段都从 s=0 重来：那会让 nav 看到"传送"，相位不可信）
    def lateral(t: float) -> float:
        """走一段 → 突然偏 30m 并保持 → 再偏到 55m → 直接走回路线。"""
        if t < 3.5:
            return 0.0
        if t < 4.5:
            return (t - 3.5) * 30.0
        if t < 10.0:
            return 30.0
        if t < 11.0:
            return 30.0 + (t - 10.0) * 25.0
        if t < 17.0:
            return 55.0
        return max(0.0, 55.0 - (t - 17.0) * 45.0)

    timeline = _walk(nav, start_route, frames=520, lateral=lateral)

    def at(sec: float):
        idx = min(len(timeline) - 1, max(0, int(round(sec / DT))))
        return timeline[idx]

    panels = [("沿路线", at(3.0)), ("偏 30m：指回路线", at(9.0)),
              ("偏 55m：大角度回归", at(16.0)), ("回到路线：续走", at(23.0))]
    bars, minis = [], []
    for i, (title, (pose, g, sl)) in enumerate(panels):
        bar = _over(hud.render(g, BAR_W, BAR_H, t=float(i) * 0.7))
        bars.append(_label(bar, title))
        buf = mini_hud.render(sl, pose, region, MINI_W, MINI_H,
                              off_route=bool(getattr(g, "off_route", False)))
        mini_bg = np.zeros((MINI_H, MINI_W, 3), np.uint8)
        yy, xx = np.ogrid[:MINI_H, :MINI_W]
        disc = ((xx - 153) ** 2 + (yy - 145) ** 2) <= 104 ** 2
        mini_bg[disc] = (36, 44, 40)
        mini_bg[~disc] = (18, 20, 22)
        mini = _over(buf)
        if mini.shape != mini_bg.shape:
            mini = cv2.resize(mini, (MINI_W, MINI_H))
        cv2.addWeighted(mini_bg, 1.0, mini, 1.0, 0, mini_bg)
        minis.append(_label(mini_bg, title))

    def stack(imgs, gap=8):
        h = sum(im.shape[0] for im in imgs) + gap * (len(imgs) - 1)
        w = max(im.shape[1] for im in imgs)
        canvas = np.full((h, w, 3), 18, np.uint8)
        y = 0
        for im in imgs:
            canvas[y:y + im.shape[0], :im.shape[1]] = im
            y += im.shape[0] + gap
        return canvas

    bar_all = stack(bars)
    mini_all = stack(minis)
    h = max(bar_all.shape[0], mini_all.shape[0])
    sheet = np.full((h, bar_all.shape[1] + mini_all.shape[1] + 16, 3), 18, np.uint8)
    sheet[:bar_all.shape[0], :bar_all.shape[1]] = bar_all
    sheet[:mini_all.shape[0], bar_all.shape[1] + 16:] = mini_all

    out_dir = ROOT.parent / "scratch"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("preview_v15_%s.png" % region)
    cv2.imwrite(str(out), sheet)
    print("写出 %s" % out)
    for title, (pose, g, _sl) in panels:
        print("  %-16s off_route=%-5s dev=%5.1fm rel=%+6.1f° progress=%5.1f%%"
              % (title, bool(getattr(g, "off_route", False)), g.deviation,
                 g.rel if g.rel is not None else float("nan"), 100 * g.progress))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
