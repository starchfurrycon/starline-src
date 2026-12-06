"""把攻略图的三条线整理成**一条闭环**（离线一次性）。

两件事
------
1. **去锯齿**：抠图时线贴着像素边缘走，8 m 一个点会忽左忽右。这里先 4 m 加密、
   40 m 窗加权平滑、3 m 容差 Douglas-Peucker、再 8 m 重采样。真实拐弯（那些 Z）
   保留，像素级抖动去掉。
2. **连接段不许出图**：三条线之间要接起来，直连会横穿水面/空气墙（弗利斯的
   ③→① 1770 m 就是这种）。这里改成在**已绘制底图的可行走格**上做最短路：
   只在有地形的格子里走，绕开空白区域。

用法
----
    python tools/build_loop.py                 # 两张图都做
    python tools/build_loop.py --region fls
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                            # noqa: E402
import numpy as np                                                    # noqa: E402

from starline import mapdata, routefix                                 # noqa: E402

ORDER = ("1", "2", "3")
KEY = "loop"
RESAMPLE_M = 4.0
SMOOTH_WINDOW = 11
TOLERANCE_M = 3.0
OUT_STEP_M = 8.0
GRID = 256                # 寻路栅格边长（1024 的 coverage8 再降 4 倍 = 32 m/格）


# ---------------------------------------------------------------- 平滑
def _resample(points: np.ndarray, step: float) -> np.ndarray:
    pts = np.asarray(points, float)
    if len(pts) < 2:
        return pts
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return pts
    out = []
    for t in np.arange(0.0, total, step):
        i = int(np.searchsorted(cum, t, side="right") - 1)
        i = min(max(i, 0), len(pts) - 2)
        span = cum[i + 1] - cum[i]
        k = 0.0 if span <= 0 else (t - cum[i]) / span
        out.append(pts[i] + (pts[i + 1] - pts[i]) * k)
    out.append(pts[-1])
    return np.asarray(out)


def _smooth(points: np.ndarray, window: int) -> np.ndarray:
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return pts
    half = max(1, window // 2)
    padded = np.vstack([pts[half:0:-1], pts, pts[-2:-half - 2:-1]])
    weights = np.hanning(window)
    weights /= weights.sum()
    out = np.empty_like(pts)
    for axis in (0, 1):
        out[:, axis] = np.convolve(padded[:, axis], weights, mode="valid")[:len(pts)]
    out[0], out[-1] = pts[0], pts[-1]
    return out


def _dp(points: np.ndarray, tol: float) -> np.ndarray:
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        a, b = pts[lo], pts[hi]
        ab = b - a
        norm = math.hypot(*ab)
        if norm < 1e-9:
            dist = np.hypot(*(pts[lo + 1:hi] - a).T)
        else:
            ap = pts[lo + 1:hi] - a
            dist = np.abs(ap[:, 0] * ab[1] - ap[:, 1] * ab[0]) / norm
        k = int(np.argmax(dist))
        if dist[k] > tol:
            idx = lo + 1 + k
            keep[idx] = True
            stack.append((lo, idx))
            stack.append((idx, hi))
    return pts[keep]


def tidy(points: np.ndarray) -> np.ndarray:
    pts = _resample(points, RESAMPLE_M)
    pts = _smooth(pts, SMOOTH_WINDOW)
    pts = _dp(pts, TOLERANCE_M)
    return _resample(pts, OUT_STEP_M)


def zigzag(points: np.ndarray) -> int:
    p = np.asarray(points, float)
    seg = np.diff(p, axis=0)
    if len(seg) < 3:
        return 0
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    ang = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    dang = np.abs((np.diff(ang) + 180.0) % 360.0 - 180.0)
    return int(((dang > 20.0) & (lengths[:-1] < 12.0) & (lengths[1:] < 12.0)).sum())


# ---------------------------------------------------------------- 寻路
class _Field:
    """寻路栅格 = **官方区域轮廓围起来的可探索区域**。

    "有画面"不等于"能到达"：底图在区域外也有画面（云、装饰、俯视远景），
    拿覆盖率当可走区域会让连接段横穿地图边界。这里改用 map 数据自带的
    区域轮廓（assets/regions/<region>.json，来自 promilia.wiki 的区域探索数据），
    轮廓之外一律不可走。
    """

    def __init__(self, region: str) -> None:
        maps = mapdata.MapData()
        self.proj = maps.projection(region)
        self.cell_px = 8192.0 / GRID
        mask = np.zeros((GRID, GRID), np.uint8)
        path = mapdata.ROOT / "assets" / "regions" / ("%s.json" % region)
        data = json.loads(path.read_text("utf-8-sig"))
        scale = GRID / 8192.0
        for part in data.get("parts", ()):
            outline = np.asarray(part.get("outline") or [], float)
            if len(outline) >= 3:
                cv2.fillPoly(mask, [(outline * scale).astype(np.int32)], 255)
        # 扣除已知不可达区域（坑体/空气墙）：宁可绕远，也别把直线拉过坑里
        blocked = mapdata.ROOT / "assets" / "ap" / "blocked.json"
        holes = 0
        if blocked.is_file():
            try:
                spec = json.loads(blocked.read_text("utf-8-sig"))
                for poly in (spec.get("regions", {}).get(region, {}) or {}).get("polygons", ()):
                    shape = poly.get("shape") or {}
                    if shape.get("type") != "circle":
                        continue
                    cx, cy = shape.get("center", (0, 0))
                    r = float(shape.get("r", 0.0)) * scale
                    cv2.circle(mask, (int(cx * scale), int(cy * scale)), int(r), 0, -1)
                    holes += 1
            except (OSError, ValueError):
                holes = 0
        # 往内收 2 格（约 30~60 m）：贴着边界走容易卡在空气墙上
        eroded = cv2.erode(mask, np.ones((5, 5), np.uint8))
        self.passable = eroded > 0
        self.holes = holes

    def cell(self, x: float, y: float) -> tuple[int, int]:
        cx, cy = self.proj.to_canvas(x, y)
        ix = min(max(int(cx / self.cell_px), 0), GRID - 1)
        iy = min(max(int(cy / self.cell_px), 0), GRID - 1)
        return ix, iy

    def world(self, ix: int, iy: int) -> tuple[float, float]:
        return self.proj.to_world((ix + 0.5) * self.cell_px, (iy + 0.5) * self.cell_px)

    def nearest_free(self, ix: int, iy: int, radius: int = 12) -> tuple[int, int]:
        if self.passable[iy, ix]:
            return ix, iy
        best, best_d = (ix, iy), 1e9
        lo_x, hi_x = max(0, ix - radius), min(GRID, ix + radius + 1)
        lo_y, hi_y = max(0, iy - radius), min(GRID, iy + radius + 1)
        for yy in range(lo_y, hi_y):
            for xx in range(lo_x, hi_x):
                if not self.passable[yy, xx]:
                    continue
                d = (xx - ix) ** 2 + (yy - iy) ** 2
                if d < best_d:
                    best, best_d = (xx, yy), d
        return best


def route_inside(field: _Field, start: tuple[float, float],
                 goal: tuple[float, float]) -> list[tuple[float, float]]:
    """在可行走格上做 8 邻域 A*，返回世界坐标点列（含首尾）。"""
    sx, sy = field.nearest_free(*field.cell(*start))
    gx, gy = field.nearest_free(*field.cell(*goal))
    if (sx, sy) == (gx, gy):
        return [start, goal]
    open_heap = [(0.0, sx, sy)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    cost = {(sx, sy): 0.0}
    steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while open_heap:
        _, cx, cy = heapq.heappop(open_heap)
        if (cx, cy) == (gx, gy):
            break
        base = cost[(cx, cy)]
        for dx, dy in steps:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < GRID and 0 <= ny < GRID) or not field.passable[ny, nx]:
                continue
            step = 1.4142 if dx and dy else 1.0
            nxt = base + step
            if nxt < cost.get((nx, ny), 1e9):
                cost[(nx, ny)] = nxt
                came[(nx, ny)] = (cx, cy)
                h = math.hypot(gx - nx, gy - ny)
                heapq.heappush(open_heap, (nxt + h, nx, ny))
    if (gx, gy) not in came and (gx, gy) != (sx, sy):
        return [start, goal]                     # 走不通：退回直线（总比没有好）
    path = [(gx, gy)]
    while path[-1] != (sx, sy):
        path.append(came[path[-1]])
    path.reverse()
    pts = [field.world(ix, iy) for ix, iy in path]
    return [start] + pts + [goal]


# ---------------------------------------------------------------- 组装
def build(region: str, overrides: dict[str, list[tuple[float, float]]] | None = None) -> int:
    """overrides：{"3-1": [世界坐标点]} —— 用这段替换自动寻路的连接段。"""
    parts = [routefix.load(region, key) for key in ORDER]
    if any(p is None for p in parts):
        print("%s: 缺少 1/2/3 某一条" % region)
        return 2
    field = _Field(region)
    field_name = region
    cleaned = [tidy(np.asarray(p.points, float)) for p in parts]
    chain: list[tuple[float, float]] = []
    connectors: list[float] = []
    raw_zz = sum(zigzag(np.asarray(p.points, float)) for p in parts)
    overrides = overrides or {}
    for index, pts in enumerate(cleaned):
        chain.extend([tuple(v) for v in pts])
        nxt = cleaned[(index + 1) % len(cleaned)]
        a = str(index + 1)
        b = str((index + 1) % len(cleaned) + 1)
        manual = overrides.get("%s-%s" % (a, b))
        link = ([(float(x), float(y)) for x, y in manual] if manual
                else route_inside(field, tuple(pts[-1]), tuple(nxt[0])))
        link_pts = tidy(np.asarray(link, float))
        closed = index + 1 == len(cleaned)
        if closed:
            chain.pop()                      # 最后一段的终点就是起点，避免重复点
            link_pts = link_pts[:-1]
        chain.extend([tuple(v) for v in link_pts])
        connectors.append(round(float(np.sum(np.hypot(*np.diff(np.asarray(link), axis=0).T))), 1))
    loop = routefix.from_points(region, chain, loop=True, name="闭环 %s" % region,
                                label=KEY, source="build_loop.py")
    if loop is None:
        print("%s: 闭环构造失败" % region)
        return 2

    # 校验：整条闭环必须落在官方区域轮廓内（"有画面≠能到达"）
    bad = 0
    total_pts = 0
    for x, y in loop.points:
        cx, cy = field.proj.to_canvas(x, y)
        ix, iy = int(cx / field.cell_px), int(cy / field.cell_px)
        total_pts += 1
        if not (0 <= ix < GRID and 0 <= iy < GRID) or not field.passable[iy, ix]:
            bad += 1
    print("%s: 闭环 %.0f m / %d 点；连接段 %s；出界 %.1f%%；扣掉坑体 %d 个；锯齿 %d → %d"
          % (region, loop.length, len(loop.points),
             " / ".join("%.0fm" % c for c in connectors),
             100.0 * bad / max(1, total_pts), field.holes, raw_zz, zigzag(loop.points)))

    target = routefix.ROUTES_DIR / ("%s.json" % region)
    data = {}
    if target.is_file():
        try:
            data = json.loads(target.read_text("utf-8-sig"))
        except ValueError:
            data = {}
    data["region"] = region
    data["default"] = KEY
    data.setdefault("routes", {})
    data["routes"][KEY] = {
        "name": loop.name, "label": KEY,
        "points": [[round(x, 2), round(y, 2)] for x, y in loop.points],
        "total_m": round(loop.total_m, 1), "loop": True,
        "corridor_m": loop.corridor_m, "source": loop.source,
        "stats": {"connectors_m": connectors,
                  "outside_ratio": round(bad / max(1, total_pts), 4)},
    }
    for index, pts in enumerate(cleaned, 1):
        data["routes"][str(index)] = {
            "name": "路线 %d" % index, "label": str(index),
            "points": [[round(x, 2), round(y, 2)] for x, y in pts],
            "total_m": round(float(np.sum(np.hypot(*np.diff(pts, axis=0).T))), 1),
            "loop": False, "corridor_m": loop.corridor_m, "source": loop.source,
        }
    target.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    print("   写入 %s（默认 %s）" % (target, KEY))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="整理闭环（去锯齿 + 连接段不出图）")
    ap.add_argument("--region", choices=("xysg", "fls"))
    args = ap.parse_args(argv)
    worst = 0
    for region in ([args.region] if args.region else ["xysg", "fls"]):
        worst = max(worst, build(region))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
