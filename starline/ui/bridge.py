"""窗口 ↔ 前端的最小桥：选图、开始/结束、一句状态。

v16 只保留这四个接口。没有任务列表、没有起点列表、没有路线预览——因为导航只有
"一条固定的参考路线"，玩家能改的只有"哪张图"。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import os
from pathlib import Path

from starline import config as cfg_mod
from starline import mapdata


def _has_tiles(region: str) -> bool:
    """该区域有没有可用底图：**瓦片或预生成缓存**，任一存在即可。

    单文件包不带 2048 张瓦片，只带 cache/map_<region>_l8.npz / _l2.npz；
    以前这里只看瓦片，于是打包版一选图就报"该区域无底图"。
    """
    tiles = mapdata.ROOT / "assets" / "tiles" / region
    try:
        with os.scandir(tiles) as it:
            for entry in it:
                if entry.name.endswith(".png") and entry.is_file():
                    return True
    except OSError:
        pass
    for base in (Path(mapdata.ROOT) / "cache", Path(cfg_mod.USER_ROOT) / "cache"):
        if (base / ("map_%s_l8.npz" % region)).is_file():
            return True
    return False

REGIONS = ("xysg", "fls")
REGION_NAME = {"xysg": "新芽山谷", "fls": "弗利斯城邦"}


class Bridge:
    def __init__(self, on_begin: Callable[..., Any] | None = None,
                 on_stop: Callable[..., Any] | None = None,
                 snapshot: Callable[..., Any] | None = None,
                 status: Callable[..., Any] | None = None) -> None:
        self._on_begin = on_begin
        self._on_stop = on_stop
        self._snapshot = snapshot
        self._status = status
        self._on_quit: Callable[[], Any] | None = None
        self._lock = threading.Lock()
        self._nav = {"phase": "idle", "region": None, "at": 0.0}
        self.requests = 0

    # ------------------------------------------------------------ 只读
    def list_regions(self) -> list[dict]:
        rows = []
        for key in REGIONS:
            has_tiles = _has_tiles(key)
            rows.append({"key": key, "name": REGION_NAME.get(key, key),
                         "has_tiles": has_tiles, "has_base": has_tiles})
        return rows

    # ------------------------------------------------------------ 动作
    def begin_navigation(self, region: str, tasks: Any = None, start: Any = None) -> dict:
        """开始导航。tasks/start 保留在签名里只为前端不用改；本工程忽略它们。"""
        try:
            if region not in REGIONS:
                return {"ok": False, "phase": "idle", "note": "bad-region"}
            if not _has_tiles(region):
                return {"ok": False, "phase": "idle", "note": "no-base"}
            with self._lock:
                self._nav = {"phase": "armed", "region": region, "at": time.time()}
            if self._on_begin is not None:
                try:
                    self._on_begin(region, [], {})
                except Exception:
                    pass
            return {"ok": True, "phase": "armed"}
        except Exception:
            return {"ok": False, "phase": "idle", "note": "begin-failed"}

    def stop_navigation(self) -> dict:
        try:
            with self._lock:
                was = self._nav.get("phase")
                self._nav = {"phase": "idle", "region": None, "at": time.time()}
            if self._on_stop is not None:
                try:
                    self._on_stop()
                except Exception:
                    pass
            return {"ok": True, "phase": "idle", "was": was}
        except Exception:
            return {"ok": False, "phase": "idle", "was": None}

    def set_quit(self, fn: Callable[[], Any] | None) -> None:
        self._on_quit = fn

    def quit(self) -> dict:
        try:
            self.stop_navigation()
        except Exception:
            pass
        try:
            if self._on_quit is not None:
                self._on_quit()
        except Exception:
            pass
        return {"ok": True}

    # ------------------------------------------------------------ 状态
    def state(self) -> dict:
        """前端 500ms 轮询。永远返回完整字段。"""
        try:
            self.requests += 1
            with self._lock:
                nav = dict(self._nav)
            g = None
            if self._snapshot is not None:
                try:
                    g = self._snapshot()
                except Exception:
                    g = None
            child: dict = {}
            try:
                if self._status is not None:
                    child = self._status() or {}
            except Exception:
                child = {}
            rel = getattr(g, "rel", None)
            phase = getattr(getattr(g, "phase", None), "value", None)
            out = {
                # 子进程用日志报"现在是不是还在去起点"（fphase=ready）。前端只认
                # phase 这一个字段，这里把它翻上来，否则"前往起点 · N m"永远不出现。
                "phase": "ready" if child.get("fphase") == "ready"
                else (nav.get("phase") or "idle"),
                "region": nav.get("region"),
                "rel": rel,
                "off_route": bool(getattr(g, "off_route", False)),
                "deviation": float(getattr(g, "deviation", 0.0) or 0.0),
                "progress": float(getattr(g, "progress", 0.0) or 0.0),
                "guide_phase": phase,
                "reason": child.get("reason") or "",
                "wait_m": child.get("wait_m", -1.0),
                "nav_alive": child.get("alive", None),
                # 引擎为什么没了：启动中 / 重启过几次 / 最后一条错误 / 退出码
                "engine_starting": bool(child.get("starting", False)),
                "engine_restarts": int(child.get("restarts", 0) or 0),
                "engine_error": str(child.get("error", "") or ""),
                "engine_rc": child.get("rc", None),
            }
            return out
        except Exception:
            return {"phase": "idle", "region": None, "rel": None, "off_route": False,
                    "deviation": 0.0, "progress": 0.0, "guide_phase": None,
                    "reason": "", "wait_m": -1.0, "nav_alive": None,
                    "engine_starting": False, "engine_restarts": 0,
                    "engine_error": "", "engine_rc": None}
