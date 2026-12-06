r"""回归：弗利斯"始终进不了闭环"（v1.07）。

现场 trace（%LOCALAPPDATA%\Starline\data\nav.log）：

    16:50:25 reason=ready fphase=ready wait=234 pose=314.9,-5.6 ... off=Y rem=12723

reason=ready 说明 Follow 一直停在 _to_start（罗盘画成偏航橙、小地图空白、进度 0）。
根因是 app._ensure_follow 用 routefix.nearest() 挑线：它按距离在三段攻略线和闭环之间
选，站在弗利斯城内某些位置会挑中开放子线（'path' / 主路线 fls，2414.9 m，loop=False），
而开放线没有"任意段切入"，于是整局都在"去起点"。
"""
from __future__ import annotations

import math

from starline import routefix
from starline.app import nav_route
from starline.follow import Follow
from starline.guidance import Phase
from starline.pose import Pose

# 现场首帧：离 'path'（主路线）73 m、离闭环 78 m —— nearest() 在这一帧会挑开放线
X, Y = -140.4, 89.7


def _pose(x: float = X, y: float = Y, yaw: float = 90.0) -> Pose:
    return Pose(ts=0.0, region="fls", x=x, y=y, yaw=yaw, speed=0.0,
                score=0.9, state="locked", yaw_src="arrow")


def test_nearest_picks_open_line_here() -> None:
    """把坑本身钉住：数据没变之前，nearest() 在这一帧确实会挑到开放线。"""
    route = routefix.nearest("fls", X, Y)
    assert route is not None
    assert route.loop is False, "数据变了：这条用例的前提（nearest 会挑开放线）已不成立"


def test_nav_route_always_closed_loop() -> None:
    route = nav_route("fls", X, Y)
    assert route is not None and route.loop is True
    assert math.isclose(route.total_m, 13868.5, rel_tol=1e-3)


def test_first_frame_enters_navigation() -> None:
    """第一帧就该是 NAVIGATING + armed，小地图有内容可画。"""
    follow = Follow("fls", nav_route("fls", X, Y))
    g = follow.update(_pose(), 0.0)
    assert follow.armed is True
    assert g.phase is Phase.NAVIGATING
    # 站在离闭环 78 m 的城内，判成偏航是对的（罗盘指回归点）；关键是别再卡在"去起点"
    assert g.off_route is True
    assert len(follow.slice_m(140.0)) > 10


def test_open_route_cuts_in_when_far_from_start() -> None:
    """兜底：真的喂了开放线，也要从脚下切入，不许永远"前往起点"。"""
    open_route = routefix.load("fls", "path")
    assert open_route is not None and open_route.loop is False
    mx, my = open_route.point(open_route.total_m * 0.5)     # 站在开放线中段
    follow = Follow("fls", open_route)
    g = follow.update(_pose(mx, my), 0.0)
    assert follow.armed is True
    assert g.phase is Phase.NAVIGATING


def test_xysg_still_navigates() -> None:
    follow = Follow("xysg", nav_route("xysg", -363.0, -338.0))
    g = follow.update(Pose(ts=0.0, region="xysg", x=-363.0, y=-338.0, yaw=90.0,
                           speed=0.0, score=0.9, state="locked", yaw_src="arrow"), 0.0)
    assert follow.armed is True
    assert g.phase is Phase.NAVIGATING
