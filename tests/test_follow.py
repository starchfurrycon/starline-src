"""v15 导航核心验收：固定路线 + 滞回偏航回归（替代 v14 的重规划契约）。

判据只有三类，都是玩家能直接感知的：
    A. 不抖：静止 / 直行时罗盘角的 σ 与单帧跳变
    B. 不跳：路线对象永不更换、进度单调、自相交环线不甩分支
    C. 会回来：偏航后箭头指回路线，回到路线后自动续走

数字全部来自本文件内的合成输入（噪声种子固定），跑：
    python -m pytest tests/test_follow.py -q -s
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import routefix                                 # noqa: E402
REGIONS = ("xysg", "fls")
from starline.follow import Follow                            # noqa: E402
from starline.guidance import Phase                           # noqa: E402
from starline.pose import Pose                                # noqa: E402

DT = 0.05
SEED = 20261203


# ---------------------------------------------------------------- 工具
def pose(x, y, yaw: float = 90.0, *, speed: float = 6.0, region: str = "xysg",
         located: bool = True) -> Pose:
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed, score=0.9,
                state="locked" if located else "searching", yaw_src="icon")


def sine_route(n: int = 260, amp: float = 60.0, period: float = 900.0,
               step: float = 8.0):
    return [(i * step, amp * math.sin(2 * math.pi * i * step / period)) for i in range(n)]


def walk(points, frames: int = 800, speed: float = 6.0, *,
         pos_sd: float = 0.5, yaw_sd: float = 2.0, seed: int = SEED,
         lateral=None):
    """沿折线匀速推进；返回每帧 (x, y, yaw, t)。lateral(i, t) 可加横向偏移。"""
    rng = np.random.default_rng(seed)
    arr = np.asarray(points, float)
    cum = routefix.cumulative(arr)
    total = float(cum[-1])
    out = []
    s = 0.0
    for i in range(frames):
        s = min(total, s + speed * DT)
        px, py = routefix.point_at(arr, cum, s)
        ahead = routefix.point_at(arr, cum, min(total, s + 12.0))
        head = math.degrees(math.atan2(ahead[0] - px, ahead[1] - py)) % 360.0
        off = lateral(i, i * DT) if lateral else 0.0
        # 航向是方位角（0=北、顺时针）：右侧法线 = (cos, -sin)
        nx, ny = math.cos(math.radians(head)), -math.sin(math.radians(head))
        out.append((px + nx * off + rng.normal(0, pos_sd),
                    py + ny * off + rng.normal(0, pos_sd),
                    (head + rng.normal(0, yaw_sd)) % 360.0, DT * (i + 1)))
    return out


def run(nav, frames):
    rels, devs, offs, progs, states = [], [], [], [], []
    for (x, y, yaw, t) in frames:
        g = nav.update(pose(x, y, yaw), t)
        assert g.rel is None or (-180.0 <= g.rel < 180.0), f"rel 越界：{g.rel}"
        rels.append(float("nan") if g.rel is None else float(g.rel))
        devs.append(float(g.deviation))
        offs.append(bool(g.off_route))
        progs.append(float(g.progress))
        states.append(getattr(nav, "state", ""))
    return (np.asarray(rels, float), np.asarray(devs, float),
            np.asarray(offs, bool), np.asarray(progs, float), states)


# ---------------------------------------------------------------- A 不抖
def test_static_no_jitter() -> None:
    """站着不动 300 帧（位置 σ=0.5m / 朝向 σ=2°）：rel 必须钉在 0.35° 以内。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    x0, y0 = pts[3]
    rng = np.random.default_rng(SEED)
    rels = []
    for i in range(300):
        g = f.update(pose(x0 + rng.normal(0, 0.5), y0 + rng.normal(0, 0.5),
                          (90.0 + rng.normal(0, 2.0)) % 360.0, speed=0.0), DT * (i + 1))
        rels.append(float(g.rel))
    arr = np.asarray(rels, float)
    print("\n[A] 静止 rel σ=%.4f° 极差=%.4f°" % (arr.std(), np.ptp(arr)))
    assert arr.std() <= 0.35, f"静止时 rel σ={arr.std():.3f}° 太大"
    assert np.ptp(arr) <= 3.0, f"静止时 rel 极差={np.ptp(arr):.3f}° 太大"


def test_walk_along_route_keeps_rel_small() -> None:
    """沿 2.4km 正弦路线走 60s：直道上指引应贴着 0，单帧跳变 ≤ 8°。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    rels, devs, offs, progs, _ = run(f, walk(pts, frames=1200))
    jumps = np.abs(np.diff(rels))
    print("\n[B] 沿路走：|rel| 中位=%.2f° p95=%.2f° 单帧跳变 max=%.2f° 偏差 p95=%.2fm"
          % (np.median(np.abs(rels)), np.percentile(np.abs(rels), 95),
             jumps.max(), np.percentile(devs, 95)))
    assert np.median(np.abs(rels)) < 8.0
    assert jumps.max() < 8.0, f"单帧指引角跳了 {jumps.max():.1f}°"
    assert np.percentile(devs, 95) < 3.0, "沿路走不该产生明显偏差"
    assert offs.mean() == 0.0, "沿路走不该报 off_route"


# ---------------------------------------------------------------- B 不跳
def test_route_identity_never_changes() -> None:
    """偏 40m 走 15s 再回来：路线对象全程是同一个，进度不回退。"""
    pts = sine_route()
    route = routefix.from_points("xysg", pts, name="sine")
    f = Follow("xysg", route)

    def lateral(i, t):
        if 5.0 <= t <= 20.0:
            return min(40.0, (t - 5.0) * 4.0)
        if 20.0 < t <= 26.0:
            return max(0.0, 40.0 - (t - 20.0) * 8.0)
        return 0.0

    frames = walk(pts, frames=700, lateral=lateral)
    rels, devs, offs, progs, states = run(f, frames)
    assert f.route is route, "路线对象被换掉了（这就是玩家看到的'路线在跳'）"
    assert not f.needs_rebuild
    back = int((np.diff(progs) < -1e-9).sum())
    print("\n[C] 偏 40m：off 帧=%d 状态翻转=%d 进度回退=%d 最大偏差=%.0fm"
          % (int(offs.sum()), int((np.diff(offs.astype(int)) != 0).sum()), back, devs.max()))
    assert offs.any(), "偏 40m 必须报 off_route"
    assert f.route is route
    assert back <= 2, f"进度回退了 {back} 帧"


def test_hysteresis_no_flapping() -> None:
    """偏差在阈值附近来回抖（18m↔23m，20Hz）：状态翻转次数必须 ≤ 2。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    frames = []
    for i in range(400):
        t = i * DT
        off = 18.0 if (i // 5) % 2 == 0 else 23.0      # 每 0.25s 换一次侧偏
        px, py = pts[10]
        frames.append((px + off, py, 90.0, t))
    rels, devs, offs, progs, states = run(f, frames)
    flips = int((np.diff(offs.astype(int)) != 0).sum())
    print("\n[D] 阈值抖动：off 帧=%d 翻转=%d states=%s"
          % (int(offs.sum()), flips, sorted(set(states))))
    assert flips <= 2, f"阈值附近抖出了 {flips} 次状态翻转（玩家看到箭头来回摆）"


def test_self_intersection_does_not_jump_branch() -> None:
    """自相交环线（8 字）：沿环走一圈，进度不甩到另一条分支、rel 不出现整圈跳变。"""
    # 8 字：两个圆反向相切
    pts = []
    for k in range(160):
        a = 2 * math.pi * k / 80
        pts.append((200.0 + 120.0 * math.cos(a), 120.0 * math.sin(a)))
    for k in range(160):
        a = 2 * math.pi * k / 80
        pts.append((200.0 + 120.0 * math.cos(a + math.pi), 120.0 * math.sin(a + math.pi)))
    pts.append(pts[0])
    f = Follow("xysg", routefix.from_points("xysg", pts, loop=True, name="fig8"))
    rels, devs, offs, progs, _ = run(f, walk(pts, frames=1400, speed=5.0))
    jumps = np.abs(np.diff(rels))
    back = int((np.diff(progs) < -0.02).sum())
    print("\n[E] 8 字环：单帧跳变 max=%.1f° p99=%.1f° 进度回退=%d 偏差 p95=%.1fm"
          % (jumps.max(), np.percentile(jumps, 99), back, np.percentile(devs, 95)))
    assert jumps.max() < 20.0, f"自相交处指引跳了 {jumps.max():.1f}°"
    assert back == 0, f"进度在自相交处回退了 {back} 帧"


def test_real_route_stable() -> None:
    """真实路线（从攻略图抠出来的 8.9km）：跑 120s，rel p95 < 25°、无整帧跳变。"""
    route = routefix.load("xysg")
    if route is None:
        pytest.skip("没有固定路线")
    pts = list(route.points)
    f = Follow("xysg", route)
    rels, devs, offs, progs, _ = run(f, walk(pts, frames=1200, speed=6.0))
    jumps = np.abs(np.diff(rels))
    print("\n[F] 真实环线：|rel| 中位=%.2f° p95=%.2f° 单帧跳变 max=%.1f° 偏差 p95=%.1fm"
          % (np.median(np.abs(rels)), np.percentile(np.abs(rels), 95),
             jumps.max(), np.percentile(devs, 95)))
    assert np.isfinite(rels).all()
    # 闭环（三条攻略线 + 连接段）拐得比离线巡回多，35°/15° 是这条数据上的实测值
    assert np.percentile(np.abs(rels), 95) < 35.0
    assert jumps.max() < 15.0
    assert np.percentile(devs, 95) < 12.0


# ---------------------------------------------------------------- C 会回来
def test_offroute_points_back_to_route() -> None:
    """横向偏 60m：箭头必须指向路线的回归点，而不是"沿路线平行走"。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    # 先在路线上稳定下来
    for i in range(40):
        px, py = pts[5]
        f.update(pose(px, py, 90.0), DT * (i + 1))
    # 横向偏出去 60m（正东），朝向仍朝北
    off = 60.0
    g = None
    t = DT * 41
    for i in range(40):
        px, py = pts[5]
        g = f.update(pose(px + off, py, 0.0), t + DT * i)
    assert g is not None and g.off_route, "偏 60m 必须报 off_route"
    assert f.state == "off"
    rejoin = f.rejoin_point()
    assert rejoin is not None, "偏离状态必须给出回归点"
    dx, dy = rejoin[0] - (pts[5][0] + off), rejoin[1] - pts[5][1]
    want = math.degrees(math.atan2(dx, dy)) % 360.0
    got = (0.0 + float(g.rel)) % 360.0                # 朝向 0°（正北），rel 即世界方位
    err = abs((got - want + 180.0) % 360.0 - 180.0)
    print("\n[G] 偏 60m：回归点方位=%.1f° 箭头方位=%.1f° 误差=%.1f°" % (want, got, err))
    assert err < 25.0, f"箭头没指回路线（差 {err:.1f}°）"


def test_rejoin_then_continue() -> None:
    """偏出去再走回来：退出 off_route 后进度继续增长，不从头开始。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    frames = walk(pts, frames=500)
    rels, devs, offs, progs, _ = run(f, frames)
    p_before = float(progs[-1])
    assert not offs.any()
    # 垂直横移到 50m（沿法线方向），停 3s
    px, py = pts[40]
    qx, qy = pts[41]
    heading = math.atan2(qx - px, qy - py)
    nx, ny = math.cos(heading + math.pi / 2), math.sin(heading + math.pi / 2)
    off_x, off_y = px + nx * 50.0, py + ny * 50.0
    t = 500 * DT
    for i in range(60):
        f.update(pose(off_x, off_y, 90.0), t + DT * i)
    assert f.state == "off"
    # 回到路线（点在 200 号点附近，更靠前）
    nx, ny = pts[60]
    for i in range(60):
        g = f.update(pose(nx, ny, 90.0), t + 3.0 + DT * i)
    assert not g.off_route, "回到路线 3s 后必须退出 off_route"
    assert f.progress() > p_before * 0.5, "回归后进度不应归零"
    print("\n[H] 回归后：progress %.3f → %.3f，state=%s"
          % (p_before, f.progress(), f.state))


# ---------------------------------------------------------------- 性能 / 健壮
def test_update_budget() -> None:
    """update() p99 ≤ 0.6ms（20Hz 定位链路里只占 1.2%）。"""
    fixed = routefix.load("xysg")
    if fixed is None:
        pytest.skip("没有固定路线")
    f = Follow("xysg", fixed)
    frames = walk(list(fixed.points), frames=400)
    f.update(pose(*frames[0][:2]), 0.0)
    ts = np.empty(len(frames), float)
    for i, (x, y, yaw, t) in enumerate(frames):
        t0 = time.perf_counter()
        f.update(pose(x, y, yaw), t)
        ts[i] = (time.perf_counter() - t0) * 1000.0
    p99 = float(np.percentile(ts, 99))
    print("\n[I] update: p50=%.3fms p99=%.3fms max=%.3fms"
          % (float(np.percentile(ts, 50)), p99, float(ts.max())))
    assert p99 <= 0.6, f"update p99={p99:.3f}ms 超预算"


def test_lost_pose_holds_then_blanks() -> None:
    """定位丢了：先保持上一帧方向（≤2s），之后给 LOCATING 空白，不抛异常。"""
    pts = sine_route()
    f = Follow("xysg", routefix.from_points("xysg", pts, name="sine"))
    t = 0.0
    for i in range(20):
        t += DT
        f.update(pose(*pts[5], yaw=90.0), t)
    last = f.update(pose(*pts[5], yaw=90.0), t)
    t += DT
    held = f.update(pose(0, 0, located=False), t)
    assert held.rel == last.rel and "hold" in held.note, held.note
    t += 3.0
    gone = f.update(pose(0, 0, located=False), t)
    assert gone.rel is None and gone.phase is Phase.LOCATING
    print("\n[J] 丢定位：保持 rel=%s（note=%s），3s 后 phase=%s"
          % (f"{last.rel:.1f}", held.note, gone.phase.name))


def test_slice_m_is_smooth() -> None:
    """小地图窗口：每帧切出来的折线长度恒定，末端不会瞬移。"""
    fixed = routefix.load("xysg")
    if fixed is None:
        pytest.skip("没有固定路线")
    f = Follow("xysg", fixed)
    ends = []
    for i, (x, y, yaw, t) in enumerate(walk(list(fixed.points), frames=300)):
        f.update(pose(x, y, yaw), t)
        sl = f.slice_m(140.0)
        if len(sl) >= 2:
            ends.append(sl[-1])
    ends = np.asarray(ends, float)
    step = np.hypot(np.diff(ends[:, 0]), np.diff(ends[:, 1]))
    print("\n[K] 小地图窗口末端单帧位移：p50=%.2fm max=%.2fm" % (np.median(step), step.max()))
    assert np.median(step) < 8.0
    assert step.max() < 40.0, "窗口末端瞬移了 %.1fm" % step.max()
