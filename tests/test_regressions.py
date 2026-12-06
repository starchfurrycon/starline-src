"""v1.03 回归：本轮修掉的真问题 + 两处清理的守门测试。

盯六件事（每一条都对应一个曾经坏掉、或者只有"看代码才知道"的地方）：

    1. capture.client_rect 返回矩形 (left, top, right, bottom)：窗口不在屏幕原点时，
       ROI 与小地图裁剪才会对得上（旧实现返回 (left, top, w, h)，窗口在 (2000,50)
       时会被 app 的合法性判断直接判死 —— 表现为"永远不显示"）。
    2. follow 在"还没到起点"时真的发 Phase.READY：HUD 的金色分支、窗口状态行的
       "前往起点 · N m" 以前都是接在一条没人发的相位上。
    3. routefix 的路线解析带缓存：同一份 JSON 不重复解析，FixedRoute identity 稳定。
    4. mini_hud 的像素/米 是纯查表：不再为了一个常数去 new 一个 MapData。
    5. GUI 只读 nav.log 尾部：跑一天十几万行也不整份读进内存。
    6. app 的游戏窗口句柄按 TTL 缓存：60 Hz 的绘制环不再每次都 EnumWindows。
"""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import mapdata, mini_hud, routefix               # noqa: E402
from starline.follow import Follow                             # noqa: E402
from starline.guidance import Phase                            # noqa: E402
from starline.pose import Pose                                 # noqa: E402


def _pose(x, y, yaw=0.0, region="xysg", speed=6.0):
    return Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=speed, score=0.93,
                state="locked", yaw_src="arrow")


# ---------------------------------------------------------------- 1. 窗口几何
class _WindowShim:
    """只带 _refresh_window 需要的字段，不跑 App.__init__（那会建 MapData）。"""

    def __init__(self):
        self._hwnd = 0
        self._client = None
        self._win_at = 0.0

    _refresh_window = None      # 在用例里绑到 App._refresh_window


def test_refresh_window_accepts_rect_whose_origin_is_large(monkeypatch):
    """窗口在 (2000, 50)、宽 800：矩形合法性要按 right>left 判断，不能拿 width 比 left。"""
    from starline import app as app_mod

    rect = [2000, 50, 2800, 950]
    calls = {"find": 0}

    monkeypatch.setattr(app_mod, "find_window", lambda: (calls.__setitem__("find", calls["find"] + 1) or 7))
    monkeypatch.setattr(app_mod, "client_rect", lambda _hwnd: tuple(rect))

    shim = _WindowShim()
    shim._refresh_window = app_mod.App._refresh_window.__get__(shim)
    assert shim._refresh_window() is True, "贴着右侧的小窗口也必须是有效窗口"
    assert shim._client == (2000, 50, 2800, 950)
    assert shim._hwnd == 7

    # TTL 内不重查句柄，但客户区逐帧跟着走（窗口被拖动要立刻跟上）
    rect[0], rect[2] = 100, 900
    assert shim._refresh_window() is True
    assert calls["find"] == 1, "TTL 内不许再枚举窗口"
    assert shim._client == (100, 50, 900, 950)

    # 句柄失效 -> 立刻重查；查不到 = 没有窗口
    monkeypatch.setattr(app_mod, "client_rect", lambda _hwnd: (0, 0, 0, 0))
    shim._hwnd = 0
    assert shim._refresh_window() is False
    assert shim._client is None


def test_bar_geometry_uses_the_client_rect_it_is_given():
    """罗盘带几何吃的是矩形：窗口不在原点时仍然水平居中。"""
    from starline.overlay import bar_geometry

    left, top, right, bottom = 200, 100, 200 + 2560, 100 + 1600
    x, y, w, h = bar_geometry((left, top, right, bottom))
    assert w == int(round(0.625 * 2560))
    assert x == left + (2560 - w) // 2, "必须相对客户区居中，而不是相对屏幕"
    assert top <= y < top + int(0.2 * 1600)


# ---------------------------------------------------------------- 2. READY 相位
def test_open_route_emits_ready_phase_before_start():
    """单向路线 + 还没到起点：相位必须是 READY（带 dist），到起点后转 NAVIGATING。"""
    route = routefix.from_points("xysg", [(0.0, i * 10.0) for i in range(120)])
    assert route is not None and not route.loop
    sx, sy = route.points[0]
    follow = Follow("xysg", route)

    g = follow.update(_pose(sx + 260.0, sy + 340.0), 0.05)
    assert g.phase is Phase.READY, g.phase
    assert g.note.startswith("to-start"), g.note
    assert g.dist is not None and abs(g.dist - math.hypot(260.0, 340.0)) < 60.0

    g = follow.update(_pose(sx, sy), 0.10)
    assert g.phase is Phase.NAVIGATING, g.phase
    assert not g.note.startswith("to-start"), g.note


def test_loop_route_never_emits_ready():
    """闭环没有唯一起点：第一帧就是 NAVIGATING，进度从 0 起。"""
    route = routefix.load("xysg")
    assert route is not None and route.loop
    follow = Follow("xysg", route)
    g = follow.update(_pose(*route.point(route.length * 0.5)), 0.05)
    assert g.phase is Phase.NAVIGATING
    assert g.progress < 0.02


# ---------------------------------------------------------------- 3. 路线缓存
def test_route_load_is_cached_and_identity_stable(monkeypatch):
    routefix._JSON_CACHE.clear()
    routefix._ROUTE_CACHE.clear()
    parses = []
    real = routefix.json.loads

    def counting(text, *a, **kw):
        parses.append(1)
        return real(text, *a, **kw)

    monkeypatch.setattr(routefix.json, "loads", counting)

    first = routefix.load("fls")
    assert first is not None
    for _ in range(5):
        assert routefix.load("fls") is first, "同一条路线必须复用同一个对象"
    assert routefix.nearest("fls", *first.points[len(first.points) // 2]) is first
    assert len(parses) == 1, "同一份 JSON 只解析一次，实际 %d 次" % len(parses)


# ---------------------------------------------------------------- 4. 小地图比例
def test_mini_hud_scale_is_a_pure_lookup():
    assert mini_hud._scale("xysg") == pytest.approx(
        mapdata.px_per_metre("xysg") / mapdata.DEFAULT_SCALE, abs=1e-9)
    assert mini_hud._scale("fls") == pytest.approx(3.276800 / mapdata.DEFAULT_SCALE, abs=1e-9)
    assert mini_hud._scale(None) == mini_hud.FALLBACK_SCALE
    assert mini_hud._scale("no-such-region") == mini_hud.FALLBACK_SCALE
    source = inspect.getsource(mini_hud)
    assert "MapData(" not in source, "小地图比例不该再为了一个常数去建 MapData"


# ---------------------------------------------------------------- 5. 日志尾部
def test_window_status_reads_only_the_log_tail(monkeypatch, tmp_path):
    from starline.ui import window as window_mod

    log = tmp_path / "data" / "nav.log"
    log.parent.mkdir(parents=True)
    filler = "".join("12:00:00 reason=not-foreground pose=1.0,2.0 yaw=0 rel=n/a rem=0\n"
                     for _ in range(20000))
    log.write_text("# starline 1.03\n" + filler
                   + "12:00:01 reason=ok fphase=ready wait=42 pose=1.0,2.0 rel=+12 rem=800\n"
                   + "12:00:02 reason=ready fphase=ready wait=41 pose=1.0,2.0 rel=+12 rem=799\n",
                   encoding="utf-8")
    monkeypatch.setattr(window_mod, "_user_dir", lambda: tmp_path)

    host = window_mod.NavHost()
    info = host.status()
    assert info["reason"] == "ready"
    assert info["fphase"] == "ready"
    assert info["wait_m"] == pytest.approx(41.0)
    assert info["rem_m"] == pytest.approx(799.0)


def test_bridge_maps_engine_ready_phase(monkeypatch):
    """子进程说 fphase=ready，窗口这一侧的 phase 就必须是 ready（前端只认这个字段）。"""
    from starline.ui.bridge import Bridge

    bridge = Bridge(status=lambda: {"fphase": "ready", "wait_m": 42.0, "alive": True},
                    snapshot=lambda: None)
    bridge.begin_navigation("xysg")
    state = bridge.state()
    assert state["phase"] == "ready", state
    assert state["wait_m"] == pytest.approx(42.0)

    idle = Bridge(status=lambda: {"fphase": "", "alive": True}, snapshot=lambda: None)
    idle.begin_navigation("xysg")
    assert idle.state()["phase"] == "armed"
