"""离线定位回归：用真实录像（research/_live20.npz）量定位器的行为。

为什么要有这个脚本
------------------
定位器的每一个"调参"都必须是可复现的数字，否则改完只能靠肉眼。这里有唯一一份
真实序列语料（398 帧 / 20 s / 19.9 Hz），拿它量五件事：

    锁定率 / 首锁帧 / 冻结帧 / 路径长度 / 二阶差分 RMS（抖动）
    另外：相对"给区域提示的真值"的位置误差，用来抓"锁错区域"

用法
----
    python tools/replay_locator.py                 # 默认语料
    python tools/replay_locator.py --region xysg   # 给区域提示（真值口径）
    python tools/replay_locator.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                # noqa: E402

from starline import mapdata                                      # noqa: E402
from starline.apfix import ApLocator                              # noqa: E402


def _locator(impl: str, maps, region):
    """只有一个实现：APbetterMap 的匹配器/跟踪器移植。"""
    return ApLocator(maps, region)


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        frames = np.asarray(data["frames"])
        stamps = np.asarray(data["stamps"], float) if "stamps" in data else None
    if stamps is None or stamps.shape[0] != frames.shape[0]:
        stamps = np.arange(frames.shape[0]) / 19.9
    return frames, stamps


def run(maps, frames, stamps, region: str | None = None, impl: str = "starline") -> dict:
    loc = _locator(impl, maps, region)
    times = []
    rows = []
    for i in range(frames.shape[0]):
        t0 = time.perf_counter()
        pose = loc.locate(frames[i], float(stamps[i]))
        times.append((time.perf_counter() - t0) * 1000.0)
        rows.append({"i": i, "t": float(stamps[i]), "x": pose.x, "y": pose.y,
                     "region": pose.region, "state": pose.state,
                     "score": float(pose.score or 0.0), "held": bool(loc.held)})
    times = np.asarray(times)
    located = [r for r in rows if r["x"] is not None]
    xs = np.asarray([r["x"] for r in located], float)
    ys = np.asarray([r["y"] for r in located], float)
    cost = len(located)
    path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) if cost > 1 else 0.0
    d2 = 0.0
    if cost > 2:
        dx, dy = xs[2:] - 2 * xs[1:-1] + xs[:-2], ys[2:] - 2 * ys[1:-1] + ys[:-2]
        d2 = float(np.sqrt(np.mean(dx * dx + dy * dy)))
    return {"rows": rows, "times": times, "locked": cost, "total": int(len(rows)),
            "lock_frame": loc.lock_frame, "held": int(sum(r["held"] for r in rows)),
            "path_px": path * 0.0, "path_m": path, "d2_m": d2,
            "region": loc.region}


def run_pose(maps, frames, stamps, region: str | None = None) -> dict:
    """端到端：PoseEngine（定位 + 朝向 + 卡尔曼）。"""
    from starline.pose_engine import PoseEngine
    engine = PoseEngine(maps, region, locator=Locator(maps, region), state_path=None,
                        icon_path=ROOT / "assets" / "heading" / "icon.png")
    xs, ys, srcs, sigmas = [], [], {}, []
    for i in range(frames.shape[0]):
        pose = engine.update(frames[i], float(stamps[i]))
        if pose.x is not None:
            xs.append(pose.x)
            ys.append(pose.y)
            sigmas.append(float(getattr(pose, "score", 0.0) or 0.0))
        srcs[pose.yaw_src] = srcs.get(pose.yaw_src, 0) + 1
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    d2 = 0.0
    if xs.size > 2:
        dx, dy = xs[2:] - 2 * xs[1:-1] + xs[:-2], ys[2:] - 2 * ys[1:-1] + ys[:-2]
        d2 = float(np.sqrt(np.mean(dx * dx + dy * dy)))
    path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) if xs.size > 1 else 0.0
    return {"located": int(xs.size), "total": int(frames.shape[0]), "d2_m": d2,
            "path_m": path, "yaw_src": srcs}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="定位器离线回归")
    ap.add_argument("--npz", default=str(ROOT / "research" / "_live20.npz"))
    ap.add_argument("--region", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--pose", action="store_true", help="跑端到端 PoseEngine（含朝向/融合）")

    args = ap.parse_args(argv)

    path = Path(args.npz)
    if not path.is_file():
        print("没有语料：%s" % path)
        return 2
    frames, stamps = load(path)
    maps = mapdata.MapData()
    print("语料 %s：%d 帧，%s" % (path.name, frames.shape[0], maps.regions))

    if args.pose:
        res = run_pose(maps, frames, stamps, region=args.region)
        print("端到端 PoseEngine：定位 %d/%d 路径=%.1fm 二阶差分RMS=%.3fm 朝向来源=%s"
              % (res["located"], res["total"], res["path_m"], res["d2_m"], res["yaw_src"]))
        return 0

    truth = run(maps, frames, stamps, region=args.region or "xysg")
    test = run(maps, frames, stamps, region=None)

    def line(name: str, res: dict) -> str:
        t = res["times"]
        return ("%-12s 锁=%d/%d 首锁帧=%s 冻结=%d 路径=%.1fm 二阶差分RMS=%.3fm "
                "耗时 p50=%.2fms p95=%.2fms" % (
                    name, res["locked"], res["total"], res["lock_frame"], res["held"],
                    res["path_m"], res["d2_m"],
                    float(np.percentile(t, 50)), float(np.percentile(t, 95))))

    print(line("真值口径", truth))
    print(line("无区域提示", test))

    # 逐帧对比：只比"两边都锁定"的帧
    errs = []
    for a, b in zip(test["rows"], truth["rows"]):
        if a["x"] is None or b["x"] is None:
            continue
        if a["region"] != b["region"]:
            errs.append(float("inf"))
            continue
        errs.append(float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])))
    if errs:
        arr = np.asarray(errs, float)
        bad = int((arr > 50.0).sum())
        print("误差（相对真值）：n=%d 中位=%.1fm p90=%.1fm >50m 的帧=%d（其中跨区=）"
              % (arr.size, float(np.nanmedian(arr)), float(np.nanpercentile(arr, 90)), bad))
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"truth": {k: v for k, v in truth.items() if k not in ("rows", "times")},
             "test": {k: v for k, v in test.items() if k not in ("rows", "times")},
             "errors": errs}, ensure_ascii=False, indent=1), "utf-8")
        print("写入 %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
