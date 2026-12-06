"""App 级集成：截屏之外的部分必须能独立装配（不需要游戏窗口）。

盯三件事：
    1. 定位器就是 AP 的移植，路线只有一个来源（assets/routes/<region>.json）；
    2. 玩家站在路线中段时，切入点是脚下（不要求先跑去起点）；
    3. 偏航只改 off_route 与回归点，路线对象全程不变。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline.apfix import ApLocator                           # noqa: E402
from starline.config import Config                            # noqa: E402
from starline.follow import Follow                            # noqa: E402
from starline.guidance import Phase                           # noqa: E402
from starline.pose import Pose                                # noqa: E402
from starline import routefix                                 # noqa: E402


def _pose(x, y, yaw=90.0, region="xysg", speed=6.0):
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed, score=0.93,
                state="locked", yaw_src="arrow")


@pytest.fixture(scope="module")
def app():
    from starline.app import App
    cfg = Config()
    cfg.region = "xysg"
    instance = App(cfg)
    yield instance
    try:
        instance._stop.set()
    except Exception:                                       # noqa: BLE001
        pass


def test_app_uses_ap_locator(app) -> None:
    assert isinstance(app.locator, ApLocator), "定位主源必须是 AP 的移植"
    assert isinstance(app.engine.locator, ApLocator)


def test_loop_starts_anywhere_with_zero_progress(app) -> None:
    """闭环：玩家站在闭环任意一段都能直接开始，进度从 0 起（一圈）。"""
    route = routefix.load("xysg")
    assert route is not None and route.loop
    pose = _pose(*route.point(route.length * 0.4))
    app._pose = pose
    follow = app._ensure_follow(pose)
    assert isinstance(follow, Follow)
    g = follow.update(pose, 100.0)
    assert not g.note.startswith("to-start"), g.note
    assert follow.progress() < 0.02
    assert follow.deviation() < 5.0, "玩家就在线上，偏差应该≈0"


def test_walk_publishes_guidance(app) -> None:
    route = routefix.load("xysg")
    follow = Follow("xysg", route)
    g0 = follow.update(_pose(*route.points[0]), 99.0)     # 先站在起点：进入正常导航
    assert not g0.note.startswith("to-start"), g0.note
    for i in range(200):
        s = min(route.length - 1.0, 5.0 * 0.05 * i)
        x, y = route.point(s)
        ax, ay = route.point(min(route.length, s + 10.0))
        yaw = math.degrees(math.atan2(ax - x, ay - y)) % 360.0
        app._pose = _pose(x, y, yaw)
        g = follow.update(app._pose, i * 0.05 + 100.0)
        assert -180.0 <= g.rel < 180.0
        assert follow.route is route, "走的过程中路线不许被换掉"


def test_offroute_flags_and_rejoin(app) -> None:
    # 用合成折线：攻略图路线本身有并行段，横向 40m 可能正好贴着另一段
    synthetic = routefix.from_points("xysg", [(0.0, i * 10.0) for i in range(80)])
    follow = Follow("xysg", synthetic)
    route_obj = follow.route
    follow.update(_pose(*route_obj.points[0]), 0.0)       # 先到起点，解除 to-start
    x, y = route_obj.point(200.0)
    ax, ay = route_obj.point(215.0)
    yaw = math.degrees(math.atan2(ax - x, ay - y)) % 360.0
    # 航向是"方位角"（0=北、顺时针）：右侧法线 = (cos, -sin)
    nx, ny = math.cos(math.radians(yaw)), -math.sin(math.radians(yaw))
    t, g = 0.0, None
    for _ in range(60):
        g = follow.update(_pose(x + nx * 40.0, y + ny * 40.0, yaw), t)
        t += 0.05
    assert g is not None and g.off_route, "偏 40m 必须报 off_route"
    assert follow.route is route_obj, "偏航不许换路线"
    assert follow.rejoin_point() is not None
    sl = follow.slice_m(140.0)
    assert 2 <= len(sl) <= 80
