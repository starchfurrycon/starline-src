"""固定路线：运行期的唯一路线形态（v15）。

设计约束（改这个文件前先读）
--------------------------
1. **路线是常量。** FixedRoute 一旦构造就冻结：不重建、不改写、不重采样、
   不按玩家位置裁剪。运行期只有投影（读），没有规划（写）。
2. **点列必须是等距、无重复、无 NaN。** 8 米重采样是实测折中：更密只是多算，
   更疏会让"沿路线前进"的切线在拐角处变成折线跳变。
3. **坐标是世界米**（Pose.x 东向、Pose.y 北向）。画布像素只在导入层出现
   （routeimport.py 用它读 APbetterMap 的攻略图路线）。

为什么不再让运行期规划
----------------------
v14 的做法是"偏了就重建路线"（needs_rebuild → CETSP → set_route）。重建出来的
新折线与旧折线在玩家附近并不重合，于是小地图叠层、进度、罗盘目标点在同一帧里
一起换成了另一条线——玩家看到的就是"路线一直在跳"。固定路线把这件事从根上删掉：
偏离只改变"胡萝卜点取哪儿"，路线本身不动。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUTES_DIR = ROOT / "assets" / "routes"

STEP_M = 8.0              # 重采样步长（米）
MIN_POINTS = 2
DEFAULT_CORRIDOR_M = 35.0  # 走廊半宽：与 v14 保持一致，供 HUD 画"在路上"的浓淡
_EPS = 1e-9


# ---------------------------------------------------------------- 基础几何
def cumulative(points: Sequence[tuple[float, float]] | np.ndarray) -> np.ndarray:
    """折线弧长（含首点 0）。"""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64)
    seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    return np.concatenate(([0.0], np.cumsum(seg)))


def _dedupe(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in points:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if out and abs(x - out[-1][0]) < 1e-6 and abs(y - out[-1][1]) < 1e-6:
            continue
        out.append((x, y))
    return out


def resample(points: Sequence[tuple[float, float]], step: float = STEP_M) -> list[tuple[float, float]]:
    """把折线重采样成步长 ≈step 的等距点列（保留拐点精度）。

    与"直接按弧长插值扔掉原顶点"不同，这里在每段上按 step 打点，段末端不足一个
    step 时把段终点保留下来——拐角不会被"截断"到 8 米外，路面走向仍然准。
    """
    pts = _dedupe(points)
    if len(pts) < MIN_POINTS:
        return pts
    step = float(step)
    if not (step > 0.5) or not math.isfinite(step):
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        seg = math.hypot(bx - ax, by - ay)
        if seg <= _EPS:
            continue
        n = max(1, int(math.ceil(seg / step - 1e-9)))
        if n == 1:
            out.append((bx, by))
            continue
        for i in range(1, n + 1):
            f = i / n
            out.append((ax + (bx - ax) * f, ay + (by - ay) * f))
    return _dedupe(out)


def length_of(points: Sequence[tuple[float, float]]) -> float:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))


def point_at(points: np.ndarray, cum: np.ndarray, s: float) -> tuple[float, float]:
    """弧长 s 处的点（越界自动夹紧）。"""
    n = len(points)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(points[0, 0]), float(points[0, 1])
    total = float(cum[-1])
    s = min(max(float(s), 0.0), total) if math.isfinite(total) else 0.0
    k = int(np.searchsorted(cum, s, side="right") - 1)
    k = min(max(k, 0), n - 2)
    seg = float(cum[k + 1] - cum[k])
    t = 0.0 if seg <= 1e-9 else (s - float(cum[k])) / seg
    return (float(points[k, 0]) + (float(points[k + 1, 0]) - float(points[k, 0])) * t,
            float(points[k, 1]) + (float(points[k + 1, 1]) - float(points[k, 1])) * t)


def segment_at(cum: np.ndarray, s: float) -> int:
    """弧长 s 落在第几段（用于限定投影窗口）。"""
    n = len(cum) - 1
    if n < 1:
        return 0
    k = int(np.searchsorted(cum, float(s), side="right") - 1)
    return min(max(k, 0), n - 1)


# ---------------------------------------------------------------- 数据模型
@dataclass(frozen=True)
class FixedRoute:
    """一条不可变的路线。构造后任何字段都不许再改（frozen）。"""

    region: str
    points: tuple[tuple[float, float], ...]
    total_m: float = 0.0
    loop: bool = False
    corridor_m: float = DEFAULT_CORRIDOR_M
    name: str = ""
    source: str = ""
    label: str = ""                                  # 短标签（UI 列表用）
    stops: tuple[tuple[int, str], ...] = ()          # (点下标, 点位 id)
    targets: tuple[tuple[float, float], ...] = ()    # 沿途目标点（世界米）

    @cached_property
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        return pts, cumulative(pts)

    @cached_property
    def length(self) -> float:
        return float(self.arrays[1][-1]) if len(self.points) >= 2 else 0.0

    def point(self, s: float) -> tuple[float, float]:
        pts, cum = self.arrays
        return point_at(pts, cum, s)


def from_points(region: str, points: Sequence[tuple[float, float]], *,
                name: str = "", loop: bool = False, step: float = STEP_M,
                corridor_m: float = DEFAULT_CORRIDOR_M, source: str = "",
                label: str = "", stops: Sequence[tuple[int, str]] = (),
                targets: Sequence[tuple[float, float]] = ()) -> "FixedRoute | None":
    """点列 → FixedRoute。点数不足/全 NaN 时返回 None（调用方据此报"没有路线"）。"""
    pts = resample(points, step)
    if loop and len(pts) >= 3:
        # 闭环**显式收口**：末点就是首点，弧长里包含最后那条闭合边。
        # （以前把重复末点删掉、长度只算开口部分，数据看起来就不是闭环了。）
        if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > 1e-3:
            pts.append(pts[0])
    if len(pts) < MIN_POINTS:
        return None
    total = length_of(pts)
    if not math.isfinite(total) or total <= 0.0:
        return None
    return FixedRoute(region=str(region), points=tuple(pts), total_m=float(total),
                      loop=bool(loop), corridor_m=float(corridor_m), name=str(name),
                      source=str(source), label=str(label or name),
                      stops=tuple(stops),
                      targets=tuple((float(x), float(y)) for x, y in targets))


def as_fixed(region: str, route: Any, *, step: float = STEP_M) -> "FixedRoute | None":
    """把任意"有点列的东西"（Route / _Line / 点列表）统一成 FixedRoute。

    已经是 FixedRoute 时原样返回（identity 不变 → 导航层可以据此判断"路线没换"）。
    """
    if route is None:
        return None
    if isinstance(route, FixedRoute):
        return route
    raw = getattr(route, "points", None)
    if raw is None:
        try:
            raw = tuple(route)
        except TypeError:
            return None
    try:
        pts = tuple(raw)
    except TypeError:
        return None
    return from_points(str(region or getattr(route, "region", "") or ""), pts,
                       name=str(getattr(route, "note", "") or ""),
                       loop=bool(getattr(route, "loop", False)),
                       step=step,
                       corridor_m=float(getattr(route, "corridor_m", DEFAULT_CORRIDOR_M)
                                        or DEFAULT_CORRIDOR_M),
                       targets=tuple(getattr(route, "targets", ()) or ()),
                       stops=tuple(getattr(route, "stops", ()) or ()))


# ---------------------------------------------------------------- 资源读取
# 路线 JSON 是只读常量，但以前 load/nearest/routes/default_key 每次都重新读盘 +
# json.loads + 重新构造 FixedRoute（87 KB、几千点重采样）。nearest() 更狠：routes()
# 里每条路线各读一遍，一次调用四次解析。这里按 (路径, mtime, 大小) 记一层，文件被
# 改过（开发时重跑工具）自然失效。
_JSON_CACHE: dict[Path, tuple[str, dict]] = {}
_ROUTE_CACHE: dict[tuple[Path, str, str], "FixedRoute"] = {}


def _load_json(path: Path) -> tuple[dict | None, str]:
    """读路线 JSON，返回 (内容, 指纹)。指纹变了（开发时重跑工具）就重新解析。"""
    try:
        stat = path.stat()
    except OSError:
        _JSON_CACHE.pop(path, None)
        return None, ""
    sig = "%d:%d" % (stat.st_mtime_ns, stat.st_size)
    hit = _JSON_CACHE.get(path)
    if hit is not None and hit[0] == sig:
        return hit[1], sig
    try:
        data = json.loads(path.read_text("utf-8-sig"))
    except (OSError, ValueError):
        return None, sig
    if not isinstance(data, dict):
        return None, sig
    _JSON_CACHE[path] = (sig, data)
    return data, sig


def route_keys(region: str) -> tuple[str, ...]:
    data, _sig = _load_json(ROUTES_DIR / f"{region}.json")
    if not data or not isinstance(data.get("routes"), dict):
        return ()
    return tuple(sorted(data["routes"]))


def default_key(region: str) -> str | None:
    """该区域的默认路线键：JSON 的 "default" 字段 > 任务组合键 > 第一条。"""
    data, _sig = _load_json(ROUTES_DIR / f"{region}.json")
    if not data or not isinstance(data.get("routes"), dict) or not data["routes"]:
        return None
    routes = data["routes"]
    want = data.get("default")
    if isinstance(want, str) and want in routes:
        return want
    return next(iter(routes))


def routes(region: str) -> tuple["FixedRoute", ...]:
    """该区域的全部路线（攻略图里有几条就是几条，互不相连）。"""
    data, _sig = _load_json(ROUTES_DIR / f"{region}.json")
    if not data or not isinstance(data.get("routes"), dict):
        return ()
    out = []
    for key in data["routes"]:
        route = load(region, key)
        if route is not None:
            out.append(route)
    return tuple(out)


def nearest(region: str, x: float, y: float,
            *, prefer: str | None = None, slack: float = 0.15) -> "FixedRoute | None":
    """按"离玩家最近的折线"挑一条路线。

    攻略图里每张图是**三条互不相连**的路线（各有自己的起点/终点，靠传送衔接）。
    把它们用长直线接起来，导航就会让人横穿整张地图去下一段的起点——这正是
    "让我走到地图边界之外"的来源。所以这里按距离挑最近的**那一条**，
    走完就到终点收工。
    """
    items = routes(region)
    if not items:
        return None
    if prefer:
        for item in items:
            if item.label == prefer or item.name == prefer:
                return item
    # 闭环里包含了每一条独立路线，按"最近"会打平；打平时优先闭环（一张图跑一整圈）
    best, best_key = None, None
    for item in items:
        pts = item.arrays[0]
        d = float(np.min(np.hypot(pts[:, 0] - float(x), pts[:, 1] - float(y))))
        if not math.isfinite(d):        # 查询点含 NaN/inf：跳过，别拿它去 round()
            continue
        key = (round(d / 10.0), 0 if item.loop else 1, d)
        if best_key is None or key < best_key:
            best, best_key = item, key
    return best


def load(region: str, key: str | None = None) -> "FixedRoute | None":
    """读 assets/routes/<region>.json 里的一条固定路线（key=None 时取默认）。

    解析结果按 (文件, 路线键, 文件指纹) 缓存：FixedRoute 是不可变对象，缓存不会让
    "路线是常量"这条约束变松；好处是 nearest()/方向重切/切图时不再重采样几千个点。
    """
    path = ROUTES_DIR / f"{region}.json"
    data, sig = _load_json(path)
    if not data or not isinstance(data.get("routes"), dict):
        return None
    routes = data["routes"]
    if not routes:
        return None
    if key is None:
        key = default_key(region) or next(iter(routes))
    entry = routes.get(key)
    if not isinstance(entry, dict):
        return None
    cached = _ROUTE_CACHE.get((path, str(key), sig))
    if cached is not None:
        return cached
    try:
        pts = tuple((float(p[0]), float(p[1])) for p in entry["points"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    route = from_points(region, pts, name=str(entry.get("name") or key),
                        loop=bool(entry.get("loop")), step=STEP_M,
                        corridor_m=float(entry.get("corridor_m") or DEFAULT_CORRIDOR_M),
                        source=str(entry.get("source") or ""),
                        label=str(entry.get("label") or key),
                        targets=tuple((float(t[0]), float(t[1]))
                                      for t in entry.get("targets") or ()))
    if route is not None:
        _ROUTE_CACHE[(path, str(key), sig)] = route
    return route


def enter_at(route: "FixedRoute", x: float, y: float, *, lead_m: float = 8.0,
             name: str | None = None) -> "FixedRoute | None":
    """从 (x,y) 最近的位置切入这条固定路线，返回**同一条路线**的后半段。

    为什么要有这个：导入的攻略路线是从某个传送点开始的开放折线（最长 13km）。
    玩家站在地图另一头时，"先去起点"是没有意义的。切片不改变路线几何，
    只把"起点"换成玩家脚下 —— 之后照旧按固定路线走、偏了就指回来。
    """
    if route is None or len(route.points) < 2:
        return None
    pts, cum = route.arrays
    a = pts[:-1]
    ab = pts[1:] - a
    den = np.einsum("ij,ij->i", ab, ab)
    den = np.where(den < 1e-12, 1e-12, den)
    ap = np.stack([float(x) - a[:, 0], float(y) - a[:, 1]], axis=1)
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / den, 0.0, 1.0)
    seg = np.hypot(a[:, 0] + ab[:, 0] * t - x, a[:, 1] + ab[:, 1] * t - y)
    k = int(np.argmin(seg))
    s0 = float(cum[k] + t[k] * (cum[k + 1] - cum[k]))
    return slice_from(route, s0, lead_m=lead_m, name=name)


def slice_from(route: "FixedRoute", s0: float, *, lead_m: float = 8.0,
               name: str | None = None) -> "FixedRoute | None":
    """把路线从弧长 s0 处切开，返回 [s0-lead_m, 末端] 那一段（首点落在 s0-lead 上）。"""
    if route is None or not route.points:
        return None
    total = route.total_m or route.length
    start = max(0.0, min(float(s0), total))
    out: list[tuple[float, float]] = [route.point(start)]
    s = start + STEP_M
    while s < total:
        out.append(route.point(s))
        s += STEP_M
    out.append(route.point(total))
    if len(out) < 2:
        return None
    return from_points(route.region, out, name=name or route.name, loop=False,
                       corridor_m=route.corridor_m, source=route.source,
                       label=route.label, targets=route.targets)



__all__ = ["FixedRoute", "ROUTES_DIR", "STEP_M", "DEFAULT_CORRIDOR_M", "as_fixed",
           "cumulative", "default_key", "enter_at", "from_points", "length_of", "load",
           "nearest", "point_at", "resample", "route_keys", "routes",
           "segment_at", "slice_from"]
