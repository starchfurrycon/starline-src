"""Starline 启动器 / 自检（打包后的 StarlineCLI.exe 就是它）。

    python -m tools.entry            → 打开窗口（选图 + 开始/结束）
    python -m tools.entry --nav      → 纯导航进程（由窗口用 --config 拉起）
    python -m tools.entry --selftest → 离线自检：路线 + 定位 + 罗盘渲染
    python -m tools.entry --diag     → 环境体检：底图、路线、抓屏、前台窗口

打包版的所有路径都从 sys.executable 推出（frozen 时资源在 _internal，可写的
config/cache/data 在 exe 旁边），这一步由 _anchor() 统一处理。
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

APP_NAME = "Starline"
MUTEX_NAME = "Starline_SingleInstance_v16"


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def res_dir() -> Path:
    if frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


def app_dir() -> Path:
    if frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("1", "utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _anchor() -> dict:
    """把包内路径指到只读资源，把 config/cache/data 指到可写根。"""
    res, app = res_dir(), app_dir()
    info = {"res": str(res), "app": str(app)}
    try:
        from starline import config as cfg_mod
        # 可写根：%LOCALAPPDATA%Starline —— exe 旁边不留任何文件
        user = cfg_mod.user_root()
        cache = user / "cache"
        if not _writable(cache):
            import tempfile
            cache = Path(tempfile.gettempdir()) / APP_NAME / "cache"
        cfg_mod.ROOT = res
        cfg_mod.USER_ROOT = user
        cfg_mod.CONFIG_PATH = user / "config.json"
        from starline import mapdata as md
        md.ROOT = res
        # 包里带着预生成的 level 缓存就优先读它（省掉每次启动重算 4096²）
        bundled = res / "cache"
        if bundled.is_dir():
            cache = bundled
        md.MapData.__init__.__defaults__ = (res, cache, False)
        info["config"] = str(cfg_mod.CONFIG_PATH)
        info["cache"] = str(cache)
    except Exception as exc:                                   # noqa: BLE001
        info["anchor_error"] = "%s: %s" % (type(exc).__name__, exc)
    return info


def _out(text: str) -> None:
    print(text, flush=True)


# ---------------------------------------------------------------- 自检
def selftest() -> int:
    _out("== Starline 自检 ==")
    from starline import hud, mapdata, routefix
    from starline.follow import Follow
    from starline.guidance import Phase
    from starline.pose import Pose

    maps = mapdata.MapData()
    _out("底图区域：%s" % ",".join(maps.regions))
    ok = True
    for region in ("xysg", "fls"):
        route = routefix.load(region)
        if route is None:
            _out("  %s: 没有路线" % region)
            ok = False
            continue
        _out("  %s: %.0f m / %d 点" % (region, route.length, len(route.points)))
        follow = Follow(region, route)
        x, y = route.point(route.length * 0.2)
        ax, ay = route.point(route.length * 0.2 + 12.0)
        import math
        yaw = math.degrees(math.atan2(ax - x, ay - y)) % 360.0
        g = None
        for i in range(30):
            g = follow.update(Pose(ts=0.0, region=region, x=x, y=y, yaw=yaw, speed=6.0,
                                   score=0.9, state="locked", yaw_src="arrow"), 0.05 * i)
        _out("    罗盘 rel=%.1f° dev=%.1fm off=%s" % (g.rel or 0.0, g.deviation, g.off_route))
        if g.phase is not Phase.NAVIGATING:
            ok = False
    # 渲染一帧，确认 skia 链路是通的
    try:
        from starline.guidance import Guidance
        img = hud.render(Guidance(phase=Phase.NAVIGATING, rel=12.0), 1600, 136, 1.0)
        _out("  罗盘渲染：%s" % ("ok" if img is not None and img.any() else "空帧"))
        if img is None or not img.any():
            ok = False
    except Exception as exc:                                   # noqa: BLE001
        _out("  罗盘渲染失败：%s" % exc)
        ok = False
    _out("== %s ==" % ("通过" if ok else "有问题"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 体检
def diag() -> int:
    _out("== Starline 体检 ==")
    info = _anchor()
    _out("资源目录：%s" % info.get("res"))
    _out("可写目录：%s" % (str(Path(info["config"]).parent) if info.get("config") else "-"))
    _out("底图缓存：%s" % info.get("cache", "-"))
    try:
        from starline import mapdata, routefix
        maps = mapdata.MapData()
        _out("底图：%s" % ",".join(maps.regions))
        for region in ("xysg", "fls"):
            route = routefix.load(region)
            _out("路线 %s：%s" % (region, "缺失" if route is None else
                                 "%.0f m / %d 点" % (route.length, len(route.points))))
    except Exception:
        _out(traceback.format_exc())
    _out("-- 依赖自检 --")
    try:
        import numpy
        _out("numpy %s" % numpy.__version__)
    except Exception as exc:                                   # noqa: BLE001
        _out("numpy 失败：%s" % exc)
    try:
        import cv2
        _out("opencv %s" % cv2.__version__)
    except Exception as exc:                                   # noqa: BLE001
        _out("opencv 失败：%s" % exc)
    try:
        import skia
        _out("skia %s" % getattr(skia, "__version__", "?"))
        surface = skia.Surface(64, 64)
        canvas = surface.getCanvas()
        canvas.clear(skia.Color(1, 2, 3, 255))
        _out("skia 画布 ok")
    except Exception as exc:                                   # noqa: BLE001
        _out("skia 失败：%s: %s" % (type(exc).__name__, exc))
    try:
        from starline import hud
        from starline.guidance import Guidance, Phase
        img = hud.render(Guidance(phase=Phase.NAVIGATING, rel=10.0), 1600, 136, 1.0)
        _out("hud 渲染 %s" % ("ok" if img is not None and img.any() else "空帧"))
    except Exception as exc:                                   # noqa: BLE001
        _out("hud 渲染失败：%s: %s" % (type(exc).__name__, exc))
    try:
        import dxcam
        _out("dxcam ok")
    except Exception as exc:                                   # noqa: BLE001
        _out("dxcam 失败：%s" % exc)
    try:
        from starline.ui.bridge import Bridge
        rows = Bridge().list_regions()
        _out("窗口里的地图可用性：%s" % ", ".join(
            "%s=%s" % (r["key"], "可用" if r["has_tiles"] else "缺失") for r in rows))
    except Exception as exc:                                   # noqa: BLE001
        _out("窗口可用性检查失败：%s" % exc)
    try:
        from starline.capture import client_rect, find_window
        from starline.overlay import foreground_is_game
        from starline.winutil import self_elevated
        hwnd = find_window()
        _out("游戏窗口：%s" % ("未找到" if not hwnd else "hwnd=%d client=%s" % (
            hwnd, client_rect(hwnd))))
        _out("前台是游戏：%s" % foreground_is_game())
        _out("本进程提权：%s" % self_elevated())
    except Exception:
        _out(traceback.format_exc())
    return 0


# ---------------------------------------------------------------- 入口

def _single_instance() -> bool:
    """GUI 只允许一个实例：两个实例会互抢 DXGI 桌面复制，后启动的那个就"永远等待定位"。"""
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW(None, False, MUTEX_NAME)
        return kernel32.GetLastError() != 183        # ERROR_ALREADY_EXISTS
    except Exception:                                  # noqa: BLE001
        return True


def _tee_output() -> None:
    """打包成窗口程序后没有控制台：把 stdout/stderr 落到 data/cli.log。

    这样 Starline.exe --selftest / --diag 仍然有证据可看（data/cli.log）。
    """
    if not frozen():
        return
    try:
        from starline import config as cfg_mod
        log = cfg_mod.user_root() / "data" / "cli.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log, "w", encoding="utf-8", errors="replace")
        sys.stdout = handle
        sys.stderr = handle
    except Exception:                                      # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    try:
        from starline import watchdog
        watchdog.install()
    except Exception:                                        # noqa: BLE001
        pass
    _tee_output()
    ap = argparse.ArgumentParser(prog=APP_NAME, add_help=True)
    ap.add_argument("--nav", action="store_true", help="跑纯导航进程（窗口会这样拉起）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--config", default=None)
    args, unknown = ap.parse_known_args(argv)

    _anchor()
    if args.nav:
        from starline.app import main as nav_main
        nav_main((["--config", args.config] if args.config else []) + list(unknown))
        return 0
    if args.selftest:
        return selftest()
    if args.diag:
        return diag()
    if frozen() and not _single_instance():
        from starline.ui.window import _notify_running  # 已有实例：不重复开
        _notify_running()
        return 0
    try:
        from starline.ui.window import main as gui_main
        return int(gui_main([]) or 0)
    except Exception:
        _out(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
