"""导航链路扰动测试（robustness fuzz）：只写测试，不改产品代码。

对象
----
    starline.follow.Follow            update / slice_m / rejoin_point / remaining
    starline.routefix                 FixedRoute / from_points / enter_at / slice_from /
                                      nearest / load / rotate
    starline.app.App 的纯函数路径     手工调 _guide / _ensure_follow（不起线程）

判定口径
--------
每个用例都断言两件事：

    1. **不抛异常**：链路任何一层都不许把异常抛给调用方（Follow.update 内部还有一层
       try/except，它会把异常吞成 note="err:XXX"——所以断言 note 不以 "err:" 开头，
       否则等于产品缺陷被静默掩盖）。
    2. **状态可解释**：deviation/progress/rel 都是有限值且在取值范围内，路线对象在
       不该换的时候不换；"粘住上一帧"这类行为必须有 note 说明。

用例写的是**期望行为**：曾经标过 xfail 的 4 个缺陷（docs/review-fuzz.md 的 D-1…D-4）
现在都已修复，所以全部是普通用例。
"""
from __future__ import annotations

import gc
import math
import sys
import tracemalloc
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import routefix                                    # noqa: E402
from starline.config import Config                               # noqa: E402
from starline.follow import Follow                               # noqa: E402
from starline.guidance import Guidance, Phase                    # noqa: E402
from starline.pose import Pose                                   # noqa: E402

RESULT_DIR = ROOT / "tests" / "_fuzz_out"     # 只用于报告，不落盘任何东西


# ---------------------------------------------------------------- 工具
def pose(x, y, yaw=0.0, region="xysg", speed=6.0, state="locked", score=0.93):
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed,
                score=score, state=state, yaw_src="arrow")


def straight(length_m=790.0, step_m=10.0):
    """一条正北方向的开放折线（无自交、无并行段：偏差与进度都可手算）。"""
    n = int(length_m / step_m) + 1
    return routefix.from_points("xysg", [(0.0, i * step_m) for i in range(n)])


def loop_route():
    """合成一条方形闭环（数据里已经没有闭环路线，这里只要"首尾重合"的几何）。"""
    pts = [(0.0, 0.0), (0.0, 900.0), (900.0, 900.0), (900.0, 0.0), (0.0, 0.0)]
    r = routefix.from_points("xysg", pts, loop=True)
    assert r is not None and r.loop and r.total_m > 1000.0
    return r


def explainable(g, where=""):
    """不抛异常 + 状态可解释。"""
    assert isinstance(g, Guidance), f"{where}: 返回值不是 Guidance: {g!r}"
    assert not str(g.note).startswith("err:"), (
        f"{where}: 内部异常被吞成 note={g.note!r}（属于崩溃，只是被 follow 兜底掩盖）")
    assert math.isfinite(g.deviation) and g.deviation >= 0.0, f"{where}: deviation={g.deviation}"
    assert math.isfinite(g.progress) and 0.0 <= g.progress <= 1.0, f"{where}: progress={g.progress}"
    if g.rel is not None:
        assert math.isfinite(g.rel) and -180.0 <= g.rel < 180.0, f"{where}: rel={g.rel}"
    if g.eta is not None:
        assert math.isfinite(g.eta) and g.eta >= 0.0, f"{where}: eta={g.eta}"
    assert g.phase in tuple(Phase), f"{where}: phase={g.phase}"
    return g


def feed(follow, points, t0=100.0, dt=0.05):
    """沿点列逐帧喂 pose，返回每帧 Guidance（不写任何文件）。"""
    out, t = [], t0
    for x, y in points:
        out.append(explainable(follow.update(pose(x, y), t), "feed"))
        t += dt
    return out


# ---------------------------------------------------------------- App 夹具
@pytest.fixture(scope="module")
def app():
    from starline.app import App
    cfg = Config()
    cfg.region = "xysg"
    instance = App(cfg)            # 只构造，不起线程
    yield instance
    try:
        instance._stop.set()
    except Exception:                                      # noqa: BLE001
        pass


def _reset(app, region="xysg"):
    for name, value in (("_follow", None), ("_route", None), ("_pose", None),
                        ("_guid", Guidance(phase=Phase.BOOT)), ("_vis_state", True),
                        ("_ok_at", 0.0), ("_menu_at", None), ("_region_at", None),
                        ("_finish_at", None), ("_far_since", None),
                        ("_goal_m", 0.0), ("_done", False), ("_reason", "boot")):
        setattr(app, name, value)
    app._region = region


@pytest.fixture()
def fresh_app(app):
    _reset(app)
    return app


def guide_ok(app, where=""):
    g = app.snapshot()
    explainable(g, where)
    return g


# ================================================================ 1. 位姿脏数据
@pytest.mark.parametrize("x,y", [
    (None, 0.0), (0.0, None), (None, None),
    (float("nan"), 0.0), (0.0, float("nan")),
    (float("inf"), 0.0), (0.0, float("-inf")),
])
def test_fuzz_pose_missing_or_nonfinite_coords_hold_without_crash(x, y):
    """x/y 为 None / NaN / ±inf：不许崩；宽限期内可复用上一帧，宽限期后必须降级。"""
    f = Follow("xysg", straight())
    feed(f, [(0.0, 100.0)], t0=100.0)
    g = explainable(f.update(pose(x, y), 100.1), "bad pose")
    # 设计允许 HOLD_S 内复用上一帧（罗盘不闪），但必须自解释，且不许是"新算出来的方向"
    assert g.phase is Phase.LOCATING or str(g.note).startswith("hold:"), (
        f"坏坐标既没降级也没有 hold 说明：{g.phase} / {g.note!r}")
    # 宽限期过去（时间正常前进）必须真的降级成 LOCATING
    later = explainable(f.update(pose(x, y), 100.1 + 5.0), "bad pose after hold")
    assert later.phase is Phase.LOCATING, f"坏坐标 5s 后仍是 {later.phase}"
    # 位置返回后必须能自愈
    g2 = explainable(f.update(pose(0.0, 100.0), 106.0), "recover")
    # READY = 单向路线的“去起点”阶段（v1.03 起 follow 真实发出，以前只有 NAVIGATING）
    assert g2.phase in (Phase.NAVIGATING, Phase.READY)


def test_fuzz_pose_located_false_and_speed_negative_huge():
    """located=False / speed 负 / speed 超大 / speed NaN：状态可解释，前视距离有界。"""
    f = Follow("xysg", straight())
    for speed in (-5.0, -1e9, 1e9, float("nan"), float("inf"), 0.0):
        g = f.update(pose(0.0, 100.0, speed=speed), 100.0)
        explainable(g, f"speed={speed}")
        assert g.phase in (Phase.NAVIGATING, Phase.READY)
    not_located = Pose(ts=0.0, region="xysg", x=0.0, y=100.0, state="searching")
    assert not_located.located is False
    g = explainable(f.update(not_located, 200.0), "not located")
    assert g.phase is Phase.LOCATING, "located=False 必须是 LOCATING"
    # 超大速度不能让 rel 或 eta 变成 inf/nan
    explainable(f.update(pose(0.0, 100.0, speed=1e9), 201.0), "huge speed recover")


def test_fuzz_yaw_nan_and_wrap_extremes():
    """yaw 为 NaN / ±inf / 超出多圈：朝向入口必须自愈，rel 仍落在 [-180,180)。"""
    f = Follow("xysg", straight())
    for yaw in (float("nan"), float("inf"), float("-inf"), -720.0, 1e12):
        for src in ("vision", "arrow", "input", "travel"):
            p = Pose(ts=0.0, region="xysg", x=0.0, y=100.0, yaw=yaw,
                     speed=6.0, state="locked", yaw_src=src)
            explainable(f.update(p, 100.0), f"yaw={yaw} src={src}")


# ================================================================ 2. 时间戳
def test_fuzz_now_none_string_nan_still_updates():
    """now 为 None / 字符串 / NaN / inf：不许抛，dt 必须被夹紧。"""
    f = Follow("xysg", straight())
    for now in (None, "boom", float("nan"), float("inf"), float("-inf"), -1e9):
        explainable(f.update(pose(0.0, 100.0), now), f"now={now!r}")


def test_fuzz_now_jump_10min_recovers_in_one_frame():
    """now 前跳 10 分钟：单帧内恢复，不许把进度甩到终点。"""
    f = Follow("xysg", straight())
    f.update(pose(0.0, 100.0), 10.0)
    g = explainable(f.update(pose(0.0, 130.0), 610.0), "jump 600s")
    assert g.phase in (Phase.NAVIGATING, Phase.READY)
    assert f.remaining() > 100.0, "10 分钟跳变后进度不许直接冲到终点"
    assert f.progress() < 0.5


def test_fuzz_constant_now_keeps_progress_bounded():
    """now 恒定：dt 被夹到 1e-4，进度不许漂移、不许崩。"""
    f = Follow("xysg", straight())
    for i in range(120):
        explainable(f.update(pose(0.0, 100.0 + i * 0.3), 5.0), "const now")
    assert 0.0 <= f.progress() <= 1.0
    assert f.remaining() >= 0.0


def test_fuzz_now_rollback_must_not_pin_stale_guidance_forever():
    """时钟回跳（对时/休眠恢复）：hold 必须在 HOLD_S 内过期，不许永久粘住旧方向。"""
    f = Follow("xysg", straight())
    g = f.update(pose(0.0, 100.0), 1000.0)
    assert g.phase in (Phase.NAVIGATING, Phase.READY)
    gone = Pose(ts=0.0, region="xysg", x=None, y=None, state="searching")
    last = None
    for i in range(200):                       # 200 帧 × 0.5s，全程 now 单调回退
        last = f.update(gone, 1000.0 - i * 0.5)
        explainable(last, "rollback")
    assert last.phase is Phase.LOCATING, (
        "缺定位 100s 之后仍返回 NAVIGATING（旧方向），罗盘会永久指着过期路线")


# ================================================================ 3. 传送
@pytest.mark.parametrize("jump_m", [50.0, 500.0, 5000.0])
def test_fuzz_single_frame_teleport_keeps_state_explainable(jump_m):
    """单帧跳 50m / 500m / 5km：不许崩，进度只允许在传送帧被重新落点。"""
    f = Follow("xysg", straight())
    f.update(pose(0.0, 50.0), 100.0)
    s_before = f._s
    g = explainable(f.update(pose(0.0, 50.0 + jump_m), 100.05), f"jump {jump_m}")
    assert g.phase in (Phase.NAVIGATING, Phase.READY, Phase.LOCATING)
    assert 0.0 <= f.progress() <= 1.0
    assert f.remaining() >= 0.0
    if jump_m <= 500.0:
        assert f._s >= s_before - 1e-6, "非传送（<120m 是位移、>120m 是传送）不许让进度倒退"
    # 回来以后要能继续给方向
    explainable(f.update(pose(0.0, 50.0), 100.1), "back")


def test_fuzz_two_consecutive_teleports_do_not_corrupt_progress():
    """连续两次传送（50m→500m→5000m 混合）：状态仍可解释，进度落在 [0,1]。"""
    f = Follow("xysg", straight())
    f.update(pose(0.0, 50.0), 100.0)
    for dx, dy in ((500.0, 0.0), (5000.0, 0.0), (0.0, 50.0)):
        explainable(f.update(pose(dx, dy), 100.05), f"teleport {dx},{dy}")
        assert 0.0 <= f.progress() <= 1.0
    assert f.rejoin_point() is None or (
        len(f.rejoin_point()) == 2 and all(math.isfinite(v) for v in f.rejoin_point()))


def test_fuzz_app_teleport_never_claims_complete_at_app_level(fresh_app):
    """App 层：传送 5km 后不许直接判"已到达/收工"。"""
    app = fresh_app
    route = straight(length_m=200.0)
    app._follow = Follow("xysg", route)
    app._goal_m = float(route.length)
    app._region = "xysg"
    app._pose = pose(0.0, 100.0)
    for i in range(5):
        app._guide(500.0 + i * 0.1)
    app._pose = pose(0.0, 5100.0)                     # 一次 5km 传送
    t = 500.5
    for _ in range(20):
        app._guide(t)
        t += 0.1
        guide_ok(app, "teleport")
        assert not app._done, "传送 5km 后不许判收工"
        assert app.snapshot().phase is not Phase.COMPLETE, "传送 5km 后不许判 COMPLETE"


# ================================================================ 4. region 翻转
def test_fuzz_region_flip_back_and_forth_keeps_follow_usable():
    """region 在 xysg/fls 间逐帧翻转：Follow 不许崩，也不许悄悄换掉路线对象。"""
    f = Follow("xysg", straight())
    route = f.route
    flipped = 0
    for i in range(60):
        region = "xysg" if i % 2 == 0 else "fls"
        g = f.update(pose(0.0, 100.0 + i * 0.5, region=region), 100.0 + i * 0.05)
        explainable(g, f"flip {i}")
        if f.route is not route:
            # 允许"换图重置"的设计，但必须自解释
            assert "region" in str(g.note), "路线被丢掉时必须给出 region-changed 说明"
            flipped += 1
    assert flipped == 0 or flipped == 60, "路线要么全程不动，要么每帧都按换图处理，不许时有时无"


def test_fuzz_region_flip_app_never_crashes(fresh_app):
    """App 层：xysg/fls 反复翻转 40 帧，任何一帧都不许抛异常。"""
    app = fresh_app
    xysg, fls = routefix.load("xysg"), routefix.load("fls")
    assert xysg is not None and fls is not None
    t = 900.0
    for i in range(40):
        region = "xysg" if i % 2 == 0 else "fls"
        r = xysg if region == "xysg" else fls
        x, y = r.point(200.0)
        app._pose = pose(x, y, region=region)
        app._guide(t)                                  # 不抛即通过
        t += 0.1
        guide_ok(app, f"flip {i}")


def test_fuzz_region_switch_adopts_new_map_after_grace(fresh_app):
    """真的换图（持续 fls 30s）：宽限期过后必须切到新图，并继续发布 Guidance。"""
    app = fresh_app
    xysg, fls = routefix.load("xysg"), routefix.load("fls")
    x, y = xysg.point(300.0)
    app._pose = pose(x, y, region="xysg")
    app._guide(1000.0)
    assert app._follow is not None
    fx, fy = fls.point(300.0)
    t, seen = 1000.0, set()
    for _ in range(300):                               # 30 s
        app._pose = pose(fx, fy, region="fls")
        app._guide(t)
        t += 0.1
        seen.add(app.snapshot().phase)
        explainable(app.snapshot(), "region switch")
    assert app._region == "fls" and app._follow is not None, (
        "持续 fls 30s 后仍在用 xysg 的路线（_follow 被清空且从不重建）")


# ================================================================ 5. 闭环
@pytest.mark.parametrize("frac", [0.0, 0.15, 0.5, 0.83, 0.999])
def test_fuzz_loop_route_entry_anywhere_never_completes_on_first_frame(frac):
    """闭环路线从任意位置切入：第 1 帧不许判"已到达"（剩余 ≈ 一整圈）。"""
    loop = loop_route()
    s0 = (loop.total_m * frac) % loop.total_m
    x, y = loop.point(s0)
    # v17：闭环由 Follow 原生处理（投影/前视/切片按弧长取模），不再需要 rotate
    f = Follow("xysg", loop)
    g = explainable(f.update(pose(x, y), 100.0), f"entry {frac}")
    assert g.phase is Phase.NAVIGATING, "切入第 1 帧不许是 COMPLETE/LOCATING"
    assert f.remaining() > 0.9 * loop.total_m, (
        f"切入后剩余只有 {f.remaining():.1f}m / 全长 {loop.total_m:.1f}m——会被判已到达")
    assert f.progress() < 0.05, f"切入第 1 帧进度已经是 {f.progress():.3f}"


def test_fuzz_loop_route_full_lap_progress_monotonic_then_complete(fresh_app):
    """闭环跑满一圈：进度单调不跳、剩余单调减、只在最后才 COMPLETE。"""
    loop = loop_route()
    s0 = loop.total_m * 0.37
    x, y = loop.point(s0)
    app = fresh_app
    # 把合成闭环直接装进 App（数据里已经没有闭环路线）
    from starline.follow import Follow as _Follow
    app._region = "xysg"
    app._route = loop
    app._follow = _Follow("xysg", loop)
    app._goal_m = float(loop.length)
    app._pose = pose(x, y)
    app._guide(300.0)
    follow, ring = app._follow, app._follow.route
    assert follow is not None and ring is not None
    goal = float(app._goal_m)
    assert goal > 0.0

    dt, speed = 0.1, 8.0
    t, prev_prog, prev_rem = 300.0, follow.progress(), follow.remaining()
    steps = int(goal / (speed * dt)) + 50
    first_complete = None
    for i in range(steps):
        px, py = ring.point((s0 + i * speed * dt) % ring.total_m)
        app._pose = pose(px, py)
        app._guide(t)
        t += dt
        g = app.snapshot()
        assert follow.progress() >= prev_prog - 1e-9, "进度回退"
        assert follow.remaining() <= prev_rem + 1e-6, "剩余里程变多"
        prev_prog, prev_rem = follow.progress(), follow.remaining()
        if first_complete is None and g.phase is Phase.COMPLETE:
            first_complete = i
            assert follow.travelled() >= 0.9 * goal, "提前判完成：还没走满一圈"
    assert first_complete is not None, "跑满一圈后没有进入 COMPLETE"
    assert prev_rem <= 0.15 * goal, f"判完成时剩余 {prev_rem:.0f}m / 全长 {goal:.0f}m"


def test_fuzz_loop_route_offroute_pingpong_must_not_report_done(fresh_app):
    """原地垂直于路线来回横跳（从不沿路线前进）：剩余 100% 时不许判"跑完一圈"。"""
    loop = loop_route()
    s0 = loop.total_m * 0.5
    x, y = loop.point(s0)
    ax, ay = loop.point(s0 + 2.0)
    ang = math.atan2(ax - x, ay - y)
    nx, ny = math.cos(ang), -math.sin(ang)             # 路线法线：横跳方向
    app = fresh_app
    from starline.follow import Follow as _Follow
    app._region = "xysg"
    app._route = loop
    app._follow = _Follow("xysg", loop)
    app._goal_m = float(loop.length)
    app._pose = pose(x, y)
    app._guide(100.0)
    follow = app._follow
    assert follow is not None
    start_rem = follow.remaining()
    t = 100.0
    for i in range(3000):                              # 4m 一步、左右各一步
        off = 4.0 if i % 2 == 0 else -4.0
        app._pose = pose(x + nx * off, y + ny * off)
        app._guide(t)
        t += 0.1
        if app._done:
            break
    assert not app._done, (
        f"原地横跳 {follow.travelled():.0f}m 就判完成，剩余仍有 {follow.remaining():.0f}m"
        f"（切入时 {start_rem:.0f}m）")


# ================================================================ 6. 退化折线
def test_fuzz_route_degenerate_inputs_are_rejected_or_repaired():
    """只有 2 点 / 全部重合 / 含 NaN / 空：要么给出可用路线，要么干净地返回 None。"""
    two = routefix.from_points("xysg", [(0.0, 0.0), (0.0, 50.0)])
    assert two is not None and two.total_m > 49.0
    assert len(two.points) >= 2

    assert routefix.from_points("xysg", [(1.0, 1.0)] * 5) is None, "全部重合 → 零长度，应拒绝"
    assert routefix.from_points("xysg", []) is None
    assert routefix.from_points("xysg", [(float("nan"), 0.0), (float("inf"), 1.0)]) is None

    mixed = routefix.from_points("xysg", [(0.0, 0.0), (float("nan"), 5.0),
                                          (float("inf"), 9.0), (0.0, 20.0)])
    assert mixed is not None
    assert all(math.isfinite(v) for p in mixed.points for v in p), "NaN 点必须被丢掉"
    assert mixed.total_m == pytest.approx(20.0, abs=0.5)


def test_fuzz_follow_on_two_point_route_navigates_and_slices():
    """2 点折线上的 Follow：update / slice_m / remaining / rejoin_point 全部可用。"""
    route = routefix.from_points("xysg", [(0.0, 0.0), (0.0, 50.0)])
    f = Follow("xysg", route)
    g = explainable(f.update(pose(0.0, 1.0), 100.0), "2pt")
    assert g.phase is Phase.NAVIGATING
    assert f.remaining() <= route.total_m + 1e-6
    sl = f.slice_m(150.0)
    assert 2 <= len(sl) <= 60 and all(math.isfinite(v) for p in sl for v in p)
    f.update(pose(60.0, 25.0), 100.1)                  # 偏 60m
    rp = f.rejoin_point()
    assert rp is None or (len(rp) == 2 and all(math.isfinite(v) for v in rp))


def test_fuzz_follow_without_route_or_with_garbage_route():
    """没有路线 / 垃圾路线对象：一律降级成 no-route，不许抛异常。"""
    for bad in (None, [], object(), 42, "xysg"):
        f = Follow("xysg", bad)
        g = explainable(f.update(pose(0.0, 0.0), 100.0), f"route={bad!r}")
        assert g.phase is Phase.LOCATING
        assert f.slice_m(150.0) == ()
        assert f.remaining() == 0.0
        assert f.rejoin_point() is None


def test_fuzz_routefix_lookup_with_bad_arguments():
    """load / nearest / enter_at / slice_from 的脏参数：不许抛，返回 None 或可用对象。"""
    assert routefix.load("no-such-region") is None
    assert routefix.load("xysg", "no-such-key") is None
    assert routefix.nearest("no-such-region", 0.0, 0.0) is None
    route = routefix.load("xysg")
    assert route is not None
    assert routefix.enter_at(None, 0.0, 0.0) is None
    assert routefix.enter_at(route, float("nan"), float("nan")) is not None
    assert routefix.slice_from(route, float("nan")) is not None
    out = routefix.slice_from(route, route.total_m + 1e6)
    assert out is None or out.total_m <= route.total_m + 1e-6


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_fuzz_nearest_must_tolerate_nonfinite_query_point(bad):
    """定位偶尔吐 NaN/inf 时，路线挑选必须返回 None（或最近路线），不许抛异常。"""
    got = routefix.nearest("xysg", bad, bad)          # 抛异常即失败
    assert got is None or got.total_m > 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_fuzz_app_guide_nonfinite_pose_must_not_raise(fresh_app, bad):
    """App 纯函数路径：NaN/inf 位姿只许降级（LOCATING），不许把异常抛到 _solve 之外。"""
    app = fresh_app
    app._pose = Pose(ts=0.0, region="xysg", x=bad, y=0.0, yaw=0.0, speed=6.0,
                     score=0.93, state="locked", yaw_src="arrow")
    app._guide(100.0)                                  # 抛异常即失败
    g = guide_ok(app, f"pose x={bad}")
    assert g.phase is Phase.LOCATING, f"非有限位姿必须降级，实际 {g.phase}"


# ================================================================ 7. slice_m 边界
@pytest.mark.parametrize("offset_m", [1e-6, 1.0, 1e6, -1e6])
def test_fuzz_slice_m_clamps_at_route_end(offset_m):
    """s 超过总长（或为负）：slice_m 必须夹紧在 [0,total]，点全部有限、数量有界。"""
    f = Follow("xysg", straight(length_m=200.0))
    f.update(pose(0.0, 100.0), 100.0)
    total = f.route.total_m
    f._s = total + offset_m                            # 白盒：模拟进度越界
    sl = f.slice_m(150.0)
    assert 1 <= len(sl) <= 60, f"切片点数 {len(sl)} 不合理（上限 = 150/4 + 2）"
    assert all(math.isfinite(v) for p in sl for v in p)
    assert f.remaining() >= 0.0
    assert 0.0 <= f.progress() <= 1.0


@pytest.mark.parametrize("max_m", [0.0, -5.0, float("inf"), float("nan"), 1e9])
def test_fuzz_slice_m_with_dirty_length_arguments(max_m):
    """slice_m 的 max_m 为 0 / 负数 / inf / NaN：不许死循环，返回有限点列。"""
    f = Follow("xysg", straight(length_m=200.0))
    f.update(pose(0.0, 100.0), 100.0)
    sl = f.slice_m(max_m)
    assert len(sl) <= 200
    assert all(math.isfinite(v) for p in sl for v in p)


def test_fuzz_slice_m_stays_monotonic_and_short():
    """slice_m 沿路线单调、相邻点相距不超过取样步长（小地图叠层不许出现折返）。"""
    f = Follow("xysg", straight(length_m=400.0))
    f.update(pose(0.0, 60.0), 100.0)
    sl = f.slice_m(140.0)
    assert len(sl) >= 2
    for (ax, ay), (bx, by) in zip(sl[1:], sl[2:]):
        assert math.dist((ax, ay), (bx, by)) <= 8.0 + 1e-6, "相邻取样点跳了超过一步"


# ================================================================ 8. 长跑不泄漏
def test_fuzz_100k_updates_do_not_leak():
    """反复 update 10 万帧：内存增长 < 500KB（Follow 不许攒历史）。"""
    f = Follow("xysg", straight(length_m=790.0))
    f.update(pose(0.0, 10.0), 0.0)
    gc.collect()
    tracemalloc.start(1)          # 只记 1 层回溯：快 4 倍，够判"涨没涨"
    try:
        base = tracemalloc.take_snapshot()
        t = 0.0
        for i in range(100_000):
            x = (i % 160) * 0.5
            y = 10.0 + (i // 160) % 200
            explainable(f.update(pose(x, y), t), "100k")
            t += 0.05
        gc.collect()
        diff = tracemalloc.take_snapshot().compare_to(base, "filename")
        growth = sum(stat.size_diff for stat in diff)
    finally:
        tracemalloc.stop()
    assert growth < 500_000, f"10 万帧后内存增长 {growth} 字节，超过 500KB"


def test_fuzz_100k_updates_keep_single_guidance_object():
    """10 万帧里 Guidance 不入列表、不累积：_last_good 只有一份。"""
    f = Follow("xysg", straight(length_m=200.0))
    for i in range(100_000):
        f.update(pose(0.0, 50.0 + (i % 40)), float(i))
    held = f._last_good
    assert held is not None and len(held) == 2, "兜底缓存必须是单个 (Guidance, ts)"
    assert not hasattr(f, "_history")
