"""从攻略图里把路线抠出来（离线一次性工具）。

输入：作者画的路线图（4096²，地图 + 三条彩色折线）+ 现有路线（只需提供**顺序与方向**）
输出：assets/routes/<region>.json —— 每个区域**一条**固定路线，点落在图上那条线上。

为什么这么抠
------------
图是"参考路线"的唯一权威：颜色、箭头、起点/终点都在图上。但把像素直接串成折线
会踩三个坑（自交、箭头把线断开、JPEG 噪点），而"顺序与方向"恰恰是图上最难自动
恢复的东西。所以两头各取一半：

    图  → 给出"线在哪"（颜色掩膜 + 距离变换剔掉面状误检）
    现有路线 → 给出"按什么顺序走"（它本来就来自同一作者的视频）

做法是**吸附**：把现有路线的每个顶点挪到图上那条线的最近像素上（半径 ≤30 画布 px），
再 DP 简化 + 8m 重采样。实测吸附前后中位偏差 0.7 m → 0.3 m，方向不变。

用法
----
    python tools/route_from_map.py --region xysg --image IMG.jpg --reference "apb:gzhzr-xysg-1-full"
    python tools/route_from_map.py --region fls  --image IMG.jpg --reference "apb:gzhzr-fls-1-full"
    python tools/route_from_map.py --list            # 看现在每区一条路线

标定：SIFT 把图对到底图（scale+RANSAC），两个区域共用同一套打印版式，实测
scale=0.60663（2048 图 → level8），偏移相同。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                            # noqa: E402
import numpy as np                                                    # noqa: E402

from starline import mapdata, routefix                                 # noqa: E402

SNAP_IMAGE = 2048          # 标定/提取都在 2048² 上做（4096 太慢，1024 太糊）
SNAP_RADIUS_CANVAS = 26.0  # 吸附半径（画布 px ≈ 6.7 m）
THIN_MAX_RADIUS = 7.0      # 线宽上限：距离变换半径超过它的是面状误检
DP_TOL = 4.0               # 吸附后简化容差（画布 px ≈ 1 m）


# ---------------------------------------------------------------- 标定
def calibrate(image_path: str, region: str, maps=None) -> np.ndarray:
    """图（2048²）→ level8 的仿射（scale+RANSAC）。"""
    maps = maps or mapdata.MapData()
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)
    small = cv2.resize(img, (SNAP_IMAGE, SNAP_IMAGE), interpolation=cv2.INTER_AREA)
    base = maps.level8(region)
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.02)
    k1, d1 = sift.detectAndCompute(small, None)
    k2, d2 = sift.detectAndCompute(base, None)
    if d1 is None or d2 is None:
        raise RuntimeError("底图或图上没有特征点")
    raw = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in raw if m.distance < 0.72 * n.distance]
    if len(good) < 12:
        raise RuntimeError("匹配点太少（%d），这张图不是本工程的底图版式？" % len(good))
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0)
    if matrix is None or inliers is None or int(inliers.sum()) < 12:
        raise RuntimeError("标定失败（内点 %d）" % (0 if inliers is None else int(inliers.sum())))
    return matrix


def map_quad(matrix: np.ndarray) -> tuple[int, int, int, int]:
    """画布 8192² 在图上的矩形（用来裁掉标题/图例/彩色边条）。"""
    inv = cv2.invertAffineTransform(matrix)
    corners = np.array([[0, 0], [8192, 0], [8192, 8192], [0, 8192]], float) / 8.0
    pts = (inv[:, :2] @ corners.T).T + inv[:, 2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return (max(0, int(np.floor(x0))), max(0, int(np.floor(y0))),
            min(SNAP_IMAGE, int(np.ceil(x1))), min(SNAP_IMAGE, int(np.ceil(y1))))


# ---------------------------------------------------------------- 提取
def route_mask(image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """三条彩色折线的像素（细线过滤掉面状同色误检）。"""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    red = ((h <= 10) | (h >= 170)) & (s > 140) & (v > 130)
    yellow = (h >= 15) & (h <= 32) & (s > 150) & (v > 150)
    purple = (h >= 120) & (h <= 155) & (s > 110) & (v > 110)
    x0, y0, x1, y1 = box
    keep = np.zeros(h.shape, bool)
    keep[y0:y1, x0:x1] = True
    mask = ((red | yellow | purple) & keep).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return ((mask > 0) & (dist <= THIN_MAX_RADIUS)).astype(np.uint8)


def mask_points(mask: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """掩膜像素 → 画布坐标（N×2）。"""
    ys, xs = np.nonzero(mask)
    px = np.column_stack([xs, ys]).astype(np.float32)
    return ((matrix[:, :2] @ px.T).T + matrix[:, 2]) * 8.0


# ---------------------------------------------------------------- 吸附
def snap(points_canvas: iterable, mask_pts: np.ndarray, *,
         radius: float = SNAP_RADIUS_CANVAS) -> np.ndarray:
    """把每个顶点挪到最近掩膜像素（半径外的不动，避免跳到别的路线）。"""
    pts = np.asarray(list(points_canvas), float).reshape(-1, 2)
    if len(mask_pts) == 0:
        return pts
    out = pts.copy()
    r2 = radius * radius
    for i, (x, y) in enumerate(pts):
        d2 = (mask_pts[:, 0] - x) ** 2 + (mask_pts[:, 1] - y) ** 2
        j = int(np.argmin(d2))
        if d2[j] <= r2:
            # 近处像素的质心：比单点更接近线的中心
            near = d2 <= max(d2[j], 1.0) * 9.0
            out[i] = mask_pts[near].mean(axis=0)
    return out


def _dp(points: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker（迭代版，避免长折线递归过深）。"""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = points[b] - points[a]
        length = float(np.hypot(*seg))
        if length < 1e-9:
            continue
        rel = points[a + 1:b] - points[a]
        cross = np.abs(rel[:, 0] * seg[1] - rel[:, 1] * seg[0]) / length
        k = int(np.argmax(cross))
        if cross[k] > tol:
            keep[a + 1 + k] = True
            stack.append((a, a + 1 + k))
            stack.append((a + 1 + k, b))
    return points[keep]


def quality(points_canvas: np.ndarray, mask_pts: np.ndarray) -> dict:
    if len(mask_pts) == 0:
        return {"median_px": float("inf"), "p90_px": float("inf")}
    d = [float(np.min(np.hypot(mask_pts[:, 0] - x, mask_pts[:, 1] - y)))
         for x, y in points_canvas[::2]]
    return {"median_px": float(np.median(d)), "p90_px": float(np.percentile(d, 90))}


def _strokes(region: str, key: str) -> list[np.ndarray]:
    """参考路线文件里的每条 stroke（画布坐标）。"""
    path = routefix.ROUTES_DIR / ("%s.json" % region)
    data = json.loads(path.read_text("utf-8-sig"))
    entry = (data.get("routes") or {}).get(key) or {}
    out = []
    for stroke in entry.get("strokes") or ():
        arr = np.asarray(stroke.get("points") or [], float).reshape(-1, 2)
        if len(arr) >= 2:
            out.append(arr)
    return out


def _split(args, img, matrix, mask_pts, maps) -> int:
    """按 stroke 各写一条路线：攻略图每张是 3 条互不相连的线，靠传送衔接。"""
    path = Path(args.strokes) if args.strokes else (
        ROOT.parent / "apbettermap" / "assets" / "routes"
        / ("gzhzr-%s-1-full.apbroute.json" % args.region))
    if not path.is_file():
        print("缺少 stroke 来源文件：%s（--strokes 指定 .apbroute.json）" % path)
        return 2
    entry = json.loads(path.read_text("utf-8-sig"))
    if not entry.get("strokes"):
        print("这个文件里没有 strokes")
        return 2
    proj = maps.projection(args.region)
    routes: dict[str, dict] = {}
    for index, stroke in enumerate(entry["strokes"], 1):
        canvas = np.asarray(stroke["points"], float).reshape(-1, 2)
        if len(canvas) < 2:
            continue
        snapped = snap(canvas, mask_pts)
        simplified = _dp(snapped, DP_TOL)
        world = [proj.to_world(x, y) for x, y in simplified]
        fixed = routefix.from_points(args.region, world, loop=False,
                                     label=str(index), name="路线 %d" % index,
                                     source=Path(args.image).name)
        if fixed is None:
            continue
        q = quality(simplified, mask_pts)
        routes[str(index)] = {
            "name": fixed.name, "label": str(index),
            "points": [[round(x, 2), round(y, 2)] for x, y in fixed.points],
            "total_m": round(fixed.total_m, 1), "loop": False,
            "corridor_m": fixed.corridor_m, "source": fixed.source,
            "stats": {"median_px": round(q["median_px"], 2), "verts": len(simplified)},
        }
        print("  路线 %d：%.0f m / %d 点（离图上那条线中位 %.1f px）"
              % (index, fixed.length, len(fixed.points), q["median_px"]))
    if not routes:
        print("没有可写的路线")
        return 2
    target = routefix.ROUTES_DIR / ("%s.json" % args.region)
    out = {"region": args.region, "default": "1", "routes": routes}
    target.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    print("写入 %s：%d 条路线（默认第 1 条）" % (target, len(routes)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="从攻略图里抠路线")
    ap.add_argument("--region", choices=("xysg", "fls"))
    ap.add_argument("--image")
    ap.add_argument("--reference", default=None,
                    help="提供顺序与方向的现有路线键（默认 apb:gzhzr-<region>-1-full）")
    ap.add_argument("--key", default="route", help="写进 JSON 的键名（默认 route）")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--preview", action="store_true", help="输出对照图到 docs/img/")
    ap.add_argument("--split", action="store_true",
                    help="按每条 stroke 各生成一条（攻略图就是 3 条互不相连的路线）")
    ap.add_argument("--strokes", default=None,
                    help="APbetterMap 预设文件（.apbroute.json），--split 时提供 stroke 顺序")
    args = ap.parse_args(argv)

    maps = mapdata.MapData()
    if args.list:
        for region in ("xysg", "fls"):
            route = routefix.load(region)
            if route is None:
                print("%s: 没有路线" % region)
                continue
            print("%s: %s  %.0f m  %d 点" % (region, route.name, route.length, len(route.points)))
        return 0

    if not args.region or not args.image:
        ap.error("需要 --region 与 --image")
    image_path = args.image
    img = cv2.resize(cv2.imread(image_path, cv2.IMREAD_COLOR), (SNAP_IMAGE, SNAP_IMAGE))
    matrix = calibrate(image_path, args.region, maps)
    box = map_quad(matrix)
    mask = route_mask(img, box)
    pts = mask_points(mask, matrix)
    print("标定：scale=%.5f offset=%s  图上路线像素=%d"
          % (matrix[0, 0], np.round(matrix[:2, 2], 1), len(pts)))
    if len(pts) < 100:
        print("提取到的路线像素太少，检查图片与区域是否匹配")
        return 2

    if args.split:
        return _split(args, img, matrix, pts, maps)

    ref_key = args.reference or ("apb:gzhzr-%s-1-full" % args.region)
    ref = routefix.load(args.region, ref_key)
    if ref is None:
        print("缺少参考路线 %s（顺序与方向）" % ref_key)
        return 2
    proj = maps.projection(args.region)
    ref_canvas = np.array([proj.to_canvas(x, y) for x, y in ref.points])
    before = quality(ref_canvas, pts)
    snapped = snap(ref_canvas, pts)
    simplified = _dp(snapped, DP_TOL)
    after = quality(simplified, pts)
    print("吸附：中位偏差 %.1f px (%.1f m) → %.1f px (%.1f m)；顶点 %d → %d"
          % (before["median_px"], before["median_px"] / abs(proj.lng_scale),
             after["median_px"], after["median_px"] / abs(proj.lng_scale),
             len(ref_canvas), len(simplified)))

    world = [proj.to_world(x, y) for x, y in simplified]
    fixed = routefix.from_points(args.region, world, name=ref.name or args.key,
                                 loop=False, corridor_m=routefix.DEFAULT_CORRIDOR_M,
                                 source=Path(image_path).name, label="路线")
    if fixed is None:
        print("生成的路线无效")
        return 2
    path = routefix.ROUTES_DIR / ("%s.json" % args.region)
    data = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text("utf-8-sig"))
        except ValueError:
            data = {}
    data["region"] = args.region
    data["default"] = args.key
    data.setdefault("routes", {})[args.key] = {
        "name": fixed.name, "label": fixed.label,
        "points": [[round(x, 2), round(y, 2)] for x, y in fixed.points],
        "total_m": round(fixed.total_m, 1), "loop": False,
        "corridor_m": fixed.corridor_m, "source": fixed.source,
        "stats": {"median_px": round(after["median_px"], 2),
                  "p90_px": round(after["p90_px"], 2),
                  "verts": len(simplified)},
    }
    path.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    print("写入 %s：%.0f m / %d 点（键 %s）" % (path, fixed.length, len(fixed.points), args.key))
    if args.preview:
        out = ROOT / "docs" / "img" / ("route_%s.png" % args.region)
        out.parent.mkdir(parents=True, exist_ok=True)
        base = cv2.cvtColor(cv2.convertScaleAbs(maps.level8(args.region), alpha=1.4, beta=20),
                            cv2.COLOR_GRAY2BGR)
        for x, y in pts[::6]:
            cv2.circle(base, (int(x / 8), int(y / 8)), 1, (0, 200, 255), -1)
        poly = np.array([(x / 8, y / 8) for x, y in simplified], np.int32)
        cv2.polylines(base, [poly], False, (255, 120, 60), 2)
        cv2.circle(base, tuple(poly[0]), 6, (60, 60, 255), -1)
        cv2.imwrite(str(out), base)
        print("写出 %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
