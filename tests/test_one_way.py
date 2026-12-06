"""单向闭环 + "在哪儿偏航就在哪儿回归"（v1.04 的三条现场反馈）。

现场问题（用户原话）
------------------
1. 录屏里看不到叠层 → 没法做宣传视频；
2. 闭环偏航后，纠正路线可能**反向**（闭环反正两个方向都能走完），于是绕圈；
3. 纠正点会落到**相近的之后/之前那段**路线上，而不是你偏航的地方。

对应判据
--------
* 单向：逆着环线走不产生任何进度，更不可能跑完；
* 回归点 = 偏航点（只跟着玩家往前挪，绝不后退、绝不跳到另一条腿）；
* 偏离期间进度冻结；回归那一帧一次对齐且有上限；倒着绕回来不给里程；
* 罗盘带必须按抓屏后端同步"对截屏隐身"开关（否则录屏里永远看不到它）。

几何上，精度类用例跑在**合成方环**上（每边是直线，垂直偏移不会让最近点沿弧长漂移），
"另一条腿"的用例用真实路线在 idx 819/990 的自交处。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import routefix                                # noqa: E402
from starline.follow import (Follow, REJOIN_SNAP_M,          # noqa: E402
                            REJOIN_AHEAD_M)
from starline.guidance import Phase                          # noqa: E402
from starline.pose import Pose                               # noqa: E402

DT = 0.05
SPEED = 6.0


def pose(x, y, yaw=0.0, region="xysg", speed=SPEED):
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed, score=0.93,
                state="locked", yaw_src="arrow")


def yaw_towards(p, q):
    return math.degrees(math.atan2(q[0] - p[0], q[1] - p[1])) % 360.0


def normal_at(route, s):
    """路线在弧长 s 处的单位法线（垂直于走向，不是沿着走向）。

    方位角 β 的方向向量是 (sin β, cos β)，所以 β+90° 的法线是 (sin(β+90), cos(β+90))。
    （写成 (cos, sin) 会得到"沿路线"的方向，横移就变成了在路线上前后挪。）
    """
    a = route.point(s)
    b = route.point(s + 8.0)
    ang = math.atan2(b[0] - a[0], b[1] - a[1])
    return math.sin(ang + math.pi / 2), math.cos(ang + math.pi / 2)


@pytest.fixture(scope="module")
def square():
    """900×900 的方环（3600 m）：每边直线，垂直偏移不改变最近点的弧长。"""
    pts = [(0.0, 0.0), (0.0, 900.0), (900.0, 900.0), (900.0, 0.0), (0.0, 0.0)]
    route = routefix.from_points("xysg", pts, loop=True, name="square")
    assert route is not None and route.loop
    return route


@pytest.fixture(scope="module")
def loop():
    route = routefix.load("xysg")
    assert route is not None and route.loop
    return route


def settle(f, route, s0, yaw, *, t=10.0, frames=20):
    """把 Follow 在 s0 处稳定下来（on-route、无跳变）。"""
    x, y = route.point(s0)
    for _ in range(frames):
        t += DT
        f.update(pose(x, y, yaw), t)
    return t


def deviate(f, route, s0, yaw, off_m, *, t, frames=None, speed=SPEED):
    """沿法线慢慢横移出去 off_m 米，返回最后一帧的 Guidance。"""
    x0, y0 = route.point(s0)
    nx, ny = normal_at(route, s0)
    g = None
    steps = frames or int(off_m / (speed * DT)) + 5
    for i in range(steps):
        t += DT
        r = min(off_m, (i + 1) * speed * DT)
        g = f.update(pose(x0 + nx * r, y0 + ny * r, yaw), t)
    return g, t


# ---------------------------------------------------------------- 1. 录屏可见
class _FakeWin:
    """假的叠层窗：只记录"对截屏隐身"被设成了什么。"""

    def __init__(self, width, height, cfg=None):
        self.width, self.height = int(width), int(height)
        self._excluded = True          # 建窗默认隐身（overlay.BarWindow 也是这样）
        self.calls = []

    @property
    def excluded(self):
        return self._excluded

    def set_excluded_from_capture(self, on):
        self.calls.append(bool(on))
        self._excluded = bool(on)
        return True

    def resize(self, w, h):
        self.width, self.height = int(w), int(h)

    def reposition(self, client):
        return 0, 0, self.width, self.height

    def show(self):
        pass

    def blit(self, *a, **k):
        pass

    def pump(self):
        return 0

    def hide(self):
        pass


def test_bar_window_follows_capture_backend_every_frame(monkeypatch):
    """抓屏是窗口捕获（wgc）时，罗盘带必须**不再**隐身 —— 否则录屏里拍不到它。

    现场 bug：隐身开关只在建窗那一刻设了一次，而那时抓屏还没起来，
    _must_hide_from_capture() 必然返回 True，于是罗盘带永久隐身。
    """
    from starline import app as app_mod
    from starline.config import Config
    from starline.guidance import Guidance

    made = []

    def fake_bar(width, height, cfg=None):
        win = _FakeWin(width, height, cfg)
        made.append(win)
        return win

    monkeypatch.setattr(app_mod, "BarWindow", fake_bar)
    monkeypatch.setattr(app_mod.hud, "render", lambda *a, **k: None)

    inst = object.__new__(app_mod.App)
    inst.cfg = Config()
    inst._client = (0, 0, 2560, 1600)
    inst._pose = None
    inst._bar = None
    inst._cap = type("Cap", (), {"backend": "wgc"})()

    g = Guidance(phase=Phase.NAVIGATING, rel=10.0)
    inst._draw_bar(g)
    assert made and made[0].excluded is False, "wgc 抓屏时叠层必须能被录进录屏"
    assert made[0].calls == [False]

    # 换成桌面复制（dxcam）：必须隐身，否则下一帧会把自己画的线当地图
    inst._cap = type("Cap", (), {"backend": "dxcam"})()
    inst._draw_bar(g)
    assert made[0].excluded is True
    assert made[0].calls == [False, True]

    # 再切回 wgc：也要跟着回到"可见"（不是只设一次）
    inst._cap = type("Cap", (), {"backend": "wgc"})()
    inst._draw_bar(g)
    assert made[0].calls == [False, True, False]


# ---------------------------------------------------------------- 2. 单向闭环
def test_walking_the_loop_backwards_gains_no_progress(square):
    """逆着环线走 120 m：进度纹丝不动，罗盘指回前方，更不会判完成。"""
    s0 = 1200.0
    f = Follow("xysg", square)
    x, y = square.point(s0)
    yaw_back = yaw_towards(square.point(s0), square.point(s0 - 10.0))
    t = 10.0
    g = f.update(pose(x, y, yaw_back), t)
    s_start, trav_start = f._s, f.travelled()

    for i in range(400):                                  # 20 s ≈ 120 m
        s = (s0 - SPEED * DT * (i + 1)) % square.total_m
        px, py = square.point(s)
        t += DT
        g = f.update(pose(px, py, yaw_back), t)

    # s（导航参考点）可以跟到脚下，但**里程**一分都不许涨
    assert f.travelled() == pytest.approx(trav_start, abs=1e-6), "逆向不产生里程"
    assert f.progress() < 0.01
    assert g.phase is not Phase.COMPLETE
    assert g.rel is not None and abs(g.rel) > 90.0, "前视点在身后，箭头必须指回去"


def test_backwards_walk_never_completes_a_lap(square):
    """从起点反向绕整整一圈：进度仍是 0（否则会莫名其妙地"跑完"）。"""
    f = Follow("xysg", square)
    x, y = square.point(0.0)
    yaw_back = yaw_towards(square.point(0.0), square.point(square.total_m - 10.0))
    t = 5.0
    f.update(pose(x, y, yaw_back), t)
    steps = int(square.total_m / (SPEED * DT))
    for i in range(steps):
        s = (-SPEED * DT * (i + 1)) % square.total_m
        px, py = square.point(s)
        t += DT
        f.update(pose(px, py, yaw_back), t)
    assert f.progress() < 0.02, f"反向绕一圈后进度 {f.progress():.3f}"
    assert f.travelled() < 0.02 * square.total_m


# ---------------------------------------------------------------- 3. 在哪儿偏航就在哪儿回归
def test_rejoin_point_is_where_you_left_the_route(square):
    """偏离瞬间：回归点就钉在偏航处（没有 +16 m 提前量，也不跟到下一段）。"""
    s0 = 1200.0
    f = Follow("xysg", square)
    yaw = yaw_towards(square.point(s0), square.point(s0 + 10.0))
    t = settle(f, square, s0, yaw)
    assert f.state == "on"
    s_on = f._s

    g, t = deviate(f, square, s0, yaw, 40.0, t=t)
    assert f.state == "off" and g.off_route

    assert f._s_rejoin is not None
    assert f._s_rejoin == pytest.approx(s_on, abs=2.0), (
        f"回归点离偏航处 {f._s_rejoin - s_on:+.1f} m（不该有提前量）")
    rj = f.rejoin_point()
    assert rj is not None and math.hypot(rj[0] - square.point(s0)[0],
                                        rj[1] - square.point(s0)[1]) < 40.0


def test_rejoin_only_moves_forward_with_the_player(square):
    """偏离期间沿平行路往前走：回归点跟着往前，但永远不越过玩家自己的位置。"""
    s0 = 1600.0
    f = Follow("xysg", square)
    yaw = yaw_towards(square.point(s0), square.point(s0 + 10.0))
    t = settle(f, square, s0, yaw)
    g, t = deviate(f, square, s0, yaw, 35.0, t=t)
    assert f.state == "off"
    rj0 = f._s_rejoin

    walked = 120.0
    for i in range(int(walked / (SPEED * DT))):
        s = s0 + SPEED * DT * (i + 1)
        qx, qy = square.point(s)
        nx, ny = normal_at(square, s)
        t += DT
        f.update(pose(qx + nx * 35.0, qy + ny * 35.0, yaw), t)

    assert f._s_rejoin > rj0, "往前走时回归点要跟着往前（否则会被要求退回去）"
    assert f._s_rejoin - s0 <= walked + REJOIN_AHEAD_M + 10.0, (
        "回归点不许跑到玩家前面去（那就成了'纠正到之后的路线'）")


def test_rejoin_never_goes_backwards_when_you_retreat(square):
    """偏离期间往回走：回归点不动（单向），不会被拖到"之前的那段"去。"""
    s0 = 2000.0
    f = Follow("xysg", square)
    yaw = yaw_towards(square.point(s0), square.point(s0 + 10.0))
    t = settle(f, square, s0, yaw)
    g, t = deviate(f, square, s0, yaw, 35.0, t=t)
    rj = f._s_rejoin
    assert rj is not None

    for i in range(200):                                  # 倒退 60 m
        s = (s0 - SPEED * DT * (i + 1)) % square.total_m
        px, py = square.point(s)
        nx, ny = normal_at(square, s)
        t += DT
        f.update(pose(px + nx * 35.0, py + ny * 35.0, yaw), t)

    assert f._s_rejoin == pytest.approx(rj, abs=1e-6), "回归点不许跟着后退"


def test_projection_does_not_jump_to_the_other_leg(loop):
    """真实路线在 idx 819/990 处两条腿只隔 2.6 m、弧长差 917 m：偏离时投影不许跳过去。"""
    pts, cum = loop.arrays
    s_a, s_b = float(cum[819]), float(cum[990])
    assert abs(s_b - s_a) > 800.0
    assert math.hypot(*(pts[819] - pts[990])) < 5.0

    f = Follow("xysg", loop)
    x, y = pts[819]
    yaw = yaw_towards(tuple(pts[819]), tuple(pts[824]))
    t = 40.0
    f.update(pose(x, y, yaw), t)
    nx, ny = normal_at(loop, s_a)
    for _ in range(80):                                   # 横移 60 m 偏出
        t += DT
        f.update(pose(x + nx * 60.0, y + ny * 60.0, yaw), t)

    assert f.state == "off"
    drift = abs((f._s - s_a + loop.total_m / 2) % loop.total_m - loop.total_m / 2)
    assert drift < 100.0, f"s 被另一条腿拖走了 {drift:.0f} m"
    assert f._s_rejoin is not None
    assert abs((f._s_rejoin - s_a + loop.total_m / 2) % loop.total_m
               - loop.total_m / 2) < REJOIN_AHEAD_M + 10.0


# ---------------------------------------------------------------- 4. 偏离不刷进度
def test_progress_frozen_while_offroute(square):
    """偏离 35 m 平行走 120 m：里程不动（绕路不刷进度）。"""
    s0 = 2400.0
    f = Follow("xysg", square)
    yaw = yaw_towards(square.point(s0), square.point(s0 + 10.0))
    t = settle(f, square, s0, yaw)
    g, t = deviate(f, square, s0, yaw, 35.0, t=t)
    assert f.state == "off"
    trav_off = f.travelled()

    for i in range(int(120.0 / (SPEED * DT))):
        s = s0 + SPEED * DT * (i + 1)
        qx, qy = square.point(s)
        nx, ny = normal_at(square, s)
        t += DT
        f.update(pose(qx + nx * 35.0, qy + ny * 35.0, yaw), t)

    assert f.travelled() == pytest.approx(trav_off, abs=1e-6), "偏离期间不许涨里程"


def test_rejoin_snap_is_capped(square):
    """传送到 300 m 之外再回到路线：一次对齐最多 REJOIN_SNAP_M，不许白吃一大段。"""
    s0 = 300.0
    f = Follow("xysg", square)
    yaw = yaw_towards(square.point(s0), square.point(s0 + 10.0))
    t = settle(f, square, s0, yaw)
    # 先偏出去（法线方向 80 m）
    x0, y0 = square.point(s0)
    nx, ny = normal_at(square, s0)
    for _ in range(60):
        t += DT
        f.update(pose(x0 + nx * 80.0, y0 + ny * 80.0, yaw), t)
    assert f.state == "off"
    trav_before = f.travelled()

    tx, ty = square.point(s0 + 300.0)                     # 直接出现在 300 m 之后
    for _ in range(60):
        t += DT
        f.update(pose(tx, ty, yaw), t)
    gained = f.travelled() - trav_before
    assert gained <= REJOIN_SNAP_M + 1.0, f"一次对齐吃了 {gained:.0f} m"
