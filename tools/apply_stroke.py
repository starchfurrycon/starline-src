"""把「画一笔」保存的笔画变成一条连接段，并重建闭环。

    python tools/apply_stroke.py                    # 用 assets/strokes 里最新的一份
    python tools/apply_stroke.py --file xxx.json --region fls

处理：多笔按顺序接起来 → 端点吸附到上一段终点/下一段起点 → 平滑（去手抖）
→ 2.5 m 容差简化 → 8 m 重采样 → 作为 3-1 连接段写进闭环。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np                                                    # noqa: E402

from starline import mapdata, routefix                                 # noqa: E402
import build_loop as B                                                 # noqa: E402

STROKE_DIR = ROOT / "assets" / "strokes"


def load_stroke(path: Path) -> np.ndarray:
    data = json.loads(path.read_text("utf-8-sig"))
    pts: list[list[float]] = []
    for stroke in data.get("strokes") or ():
        pts.extend(stroke)
    arr = np.asarray(pts, float).reshape(-1, 2)
    if len(arr) < 2:
        raise SystemExit("这份笔画太短：%s" % path)
    return arr


def to_world(region: str, canvas_pts: np.ndarray) -> np.ndarray:
    proj = mapdata.MapData().projection(region)
    return np.array([proj.to_world(x, y) for x, y in canvas_pts], float)


def clean(region: str, canvas_pts: np.ndarray, start, end) -> list[tuple[float, float]]:
    world = to_world(region, canvas_pts)
    # 手抖：先加密再平滑，然后简化、按 8 m 重采样
    dense = B._resample(world, 4.0)
    soft = B._smooth(dense, 9)
    simp = B._dp(soft, 2.5)
    final = B._resample(simp, B.OUT_STEP_M)
    final[0] = np.asarray(start, float)          # 吸附到上一段终点
    final[-1] = np.asarray(end, float)           # 吸附到下一段起点
    return [tuple(float(v) for v in pt) for pt in final]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="笔画 → 连接段 → 重建闭环")
    ap.add_argument("--file", default=None)
    ap.add_argument("--region", default="fls", choices=("fls", "xysg"))
    ap.add_argument("--pair", default="3-1")
    args = ap.parse_args(argv)
    path = Path(args.file) if args.file else max(
        STROKE_DIR.glob("%s-*.json" % args.region), key=lambda p: p.stat().st_mtime)
    canvas_pts = load_stroke(path)
    a, b = args.pair.split("-")
    tail = routefix.load(args.region, a)
    head = routefix.load(args.region, b)
    if tail is None or head is None:
        raise SystemExit("缺少路线 %s/%s" % (a, b))
    link = clean(args.region, canvas_pts, tail.points[-1], head.points[0])
    length = float(np.sum(np.hypot(*np.diff(np.asarray(link), axis=0).T)))
    field = B._Field(args.region)
    inside = 0
    for x, y in link:
        cx, cy = field.proj.to_canvas(x, y)
        ix, iy = int(cx / field.cell_px), int(cy / field.cell_px)
        ok = 0 <= ix < B.GRID and 0 <= iy < B.GRID and field.passable[iy, ix]
        inside += int(ok)
    print("笔画：%s（%d 点）→ 连接段 %.0f m / %d 点；界内 %.1f%%"
          % (path.name, len(canvas_pts), length, len(link), 100.0 * inside / len(link)))
    return B.build(args.region, {"%s-%s" % (a, b): link})


if __name__ == "__main__":
    raise SystemExit(main())
