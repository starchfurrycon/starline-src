"""routefix 验收：固定路线的构造契约（等距、无重复、不可变、可读盘）。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import mapdata, routefix                            # noqa: E402

REGIONS = ("xysg", "fls")


def test_from_points_basic() -> None:
    pts = [(0.0, 0.0), (0.0, 100.0), (100.0, 100.0)]
    r = routefix.from_points("xysg", pts, name="t")
    assert r is not None and len(r.points) >= 2
    assert abs(r.length - 200.0) < 1e-6, r.length
    steps = np.hypot(*np.diff(np.asarray(r.points), axis=0).T)
    assert steps.max() <= routefix.STEP_M + 1e-6, "重采样步长超标"
    assert steps.min() > 1.0


def test_from_points_rejects_garbage() -> None:
    assert routefix.from_points("xysg", []) is None
    assert routefix.from_points("xysg", [(0.0, 0.0)]) is None
    assert routefix.from_points("xysg", [(float("nan"), 0.0), (1.0, 1.0)]) is None
    r = routefix.from_points("xysg", [(0.0, 0.0), (0.0, 0.0), (10.0, 0.0)])
    assert r is not None and len(r.points) >= 2, "重复点必须被去掉但路线要保留"


def test_loop_is_explicitly_closed() -> None:
    """闭环 = 末点就是首点，长度包含那条闭合边。"""
    pts = [(0.0, 0.0), (0.0, 100.0), (100.0, 100.0)]
    r = routefix.from_points("xysg", pts, loop=True)
    assert r is not None and r.loop
    assert math.dist(r.points[0], r.points[-1]) < 1e-6, "闭环首尾必须重合"
    # 三条边：0→100、100→100、闭合边 100→0（斜边）
    assert abs(r.length - (100.0 + 100.0 + math.hypot(100.0, 100.0))) < 1.0, r.length


def test_frozen_immutable() -> None:
    r = routefix.from_points("xysg", [(0.0, 0.0), (0.0, 50.0)])
    with pytest.raises(Exception):
        r.total_m = 1.0                                    # frozen dataclass
    assert r.arrays[0].shape[1] == 2
    assert r.point(25.0)[1] == pytest.approx(25.0, abs=1e-6)


def test_point_at_and_segment_at() -> None:
    pts = [(0.0, 0.0), (0.0, 100.0), (100.0, 100.0)]
    arr = np.asarray(pts, float)
    cum = routefix.cumulative(arr)
    assert routefix.point_at(arr, cum, 0.0) == pytest.approx((0.0, 0.0))
    assert routefix.point_at(arr, cum, 50.0) == pytest.approx((0.0, 50.0))
    assert routefix.point_at(arr, cum, 150.0) == pytest.approx((50.0, 100.0))
    assert routefix.point_at(arr, cum, 999.0) == pytest.approx((100.0, 100.0))
    assert routefix.segment_at(cum, 50.0) == 0
    assert routefix.segment_at(cum, 150.0) == 1


def test_as_fixed_is_identity_for_fixed() -> None:
    r = routefix.from_points("xysg", [(0.0, 0.0), (0.0, 80.0)])
    assert routefix.as_fixed("xysg", r) is r, "FixedRoute 必须原样返回（导航层靠 identity 判断换线）"
    wrapped = routefix.as_fixed("xysg", type("R", (), {"points": r.points})())
    assert wrapped is not None and len(wrapped.points) == len(r.points)


def test_default_key_points_at_imported_route() -> None:
    """默认路线 = JSON 的 "default"（攻略图里第 1 条）。"""
    for region in REGIONS:
        key = routefix.default_key(region)
        assert key, f"{region} 没有默认条目"
        route = routefix.load(region)
        assert route is not None
        assert route.length > 1000.0
        # 默认条目必须是可用的一条：切一段出来也要能用
        sliced = routefix.enter_at(route, route.point(route.length * 0.3)[0],
                                   route.point(route.length * 0.3)[1])
        assert sliced is not None and len(sliced.points) >= 2


def test_enter_at_slices_same_route() -> None:
    """从任意位置切入：首点落在玩家附近，长度是原路线剩下的那一段。"""
    route = routefix.from_points("xysg", [(0.0, i * 10.0) for i in range(100)])
    assert route is not None
    entry = (3.0, 500.0)                          # 离路线 3m
    sliced = routefix.enter_at(route, *entry)
    assert sliced is not None
    assert math.dist(sliced.points[0], (0.0, 500.0)) < 10.0
    assert sliced.length <= route.length - 480.0 + 20.0
    # 切片不许把点列搞乱
    steps = np.hypot(*np.diff(np.asarray(sliced.points), axis=0).T)
    assert steps.max() <= routefix.STEP_M + 1e-6


def test_slice_from_respects_bounds() -> None:
    route = routefix.from_points("xysg", [(0.0, i * 10.0) for i in range(50)])
    assert route is not None
    assert routefix.slice_from(route, -100.0) is not None
    tail = routefix.slice_from(route, route.length - 1.0)
    assert tail is not None and len(tail.points) >= 2


def test_default_is_closed_loop() -> None:
    """默认是**闭环**：三条攻略线 + 三段连接段（在图上绕行，不出图）。"""
    for region in REGIONS:
        keys = routefix.route_keys(region)
        assert "loop" in keys, f"{region} 里没有闭环：{keys}"
        assert routefix.default_key(region) == "loop"
        route = routefix.load(region)
        assert route is not None and route.loop
        assert 7000.0 < route.length < 16000.0, (region, route.length)
        assert math.dist(route.points[0], route.points[-1]) < 1e-6, "闭环首尾必须重合"
        for key in ("1", "2", "3"):
            part = routefix.load(region, key)
            assert part is not None and 1500.0 < part.length < 6000.0, (region, key)


def test_connectors_stay_inside_drawn_map() -> None:
    """连接段不许跑到没有底图的地方（弗利斯 ③→① 曾经直线穿越地图外）。"""
    from starline import mapdata
    maps = mapdata.MapData()
    for region in REGIONS:
        route = routefix.load(region)
        cover = maps.coverage8(region)
        proj = maps.projection(region)
        bad = 0
        for x, y in route.points:
            cx, cy = proj.to_canvas(x, y)
            ix, iy = int(cx / 8), int(cy / 8)
            if not (0 <= ix < cover.shape[1] and 0 <= iy < cover.shape[0]) or cover[iy, ix] == 0:
                bad += 1
        assert bad / len(route.points) < 0.01, (region, bad, len(route.points))


def test_loop_entry_anywhere_starts_a_fresh_lap() -> None:
    """闭环：从任意位置切入，第 1 帧进度≈0、剩余≈全长（不会一进场就判完成）。"""
    from starline.follow import Follow
    from starline.pose import Pose
    for region in REGIONS:
        route = routefix.load(region)
        assert route is not None and route.loop
        for frac in (0.0, 0.15, 0.5, 0.83, 0.999):
            x, y = route.point(route.length * frac)
            follow = Follow(region, route)
            g = follow.update(Pose(ts=0.0, region=region, x=x, y=y, yaw=0.0, speed=6.0,
                                   score=0.9, state="locked", yaw_src="arrow"), 0.05)
            assert g.progress < 0.02, (region, frac, g.progress)
            assert follow.remaining() > route.length * 0.95, (region, frac)


def test_open_route_leads_to_start_first() -> None:
    """单向路线（非闭环）：不在起点时先给"去起点"的指引，到了起点才从 0 开始。

    闭环没有唯一起点，所以这条只对开放路线生效；用合成折线验证。
    """
    from starline.follow import Follow
    from starline.pose import Pose
    route = routefix.from_points("xysg", [(0.0, i * 10.0) for i in range(120)])
    assert route is not None and not route.loop
    sx, sy = route.points[0]
    follow = Follow("xysg", route)
    far = Pose(ts=0.0, region="xysg", x=sx + 260.0, y=sy + 340.0, yaw=0.0, speed=6.0,
               score=0.9, state="locked", yaw_src="arrow")
    g = follow.update(far, 0.05)
    assert g.note.startswith("to-start"), g.note
    assert g.dist is not None and abs(g.dist - math.hypot(260.0, 340.0)) < 60.0
    near = Pose(ts=0.0, region="xysg", x=sx, y=sy, yaw=0.0, speed=6.0,
                score=0.9, state="locked", yaw_src="arrow")
    g = follow.update(near, 0.10)
    assert not g.note.startswith("to-start"), g.note
    assert follow.progress() < 0.02 and follow.remaining() > route.length * 0.9


@pytest.mark.parametrize("region", list(REGIONS))
def test_assets_loadable(region: str) -> None:
    r = routefix.load(region)
    assert r is not None, f"{region} 缺固定路线"
    P = mapdata.MapData().projection(region).to_canvas(*r.points[0])
    assert -1.0 <= P[0] <= 8193.0 and -1.0 <= P[1] <= 8193.0
    assert r.total_m > 1000.0, "三合一路线不该短于 1km"
    # 圈内每条腿都必须在步长范围内（等距契约）
    steps = np.hypot(*np.diff(np.asarray(r.points), axis=0).T)
    assert steps.max() <= routefix.STEP_M + 1e-6
