"""Starline v16：截屏 → AP 定位 → 罗盘 + 小地图"下一段路"。

只做三件事
----------
1. **定位**：截游戏左上角小地图，交给 APbetterMap 的匹配器（apfix）换出世界坐标；
   朝向取小地图中心金色箭头的 PCA，读不出来时用行进方向兜底。
2. **导航**：沿一条固定的参考路线（assets/routes/<region>.json，来自攻略图），
   偏航就指回路线上的回归点，回来接着走。路线是常量，运行期不重规划。
3. **上屏**：屏幕上方一条罗盘带 + 小地图上一条 140 m 的路线（含回归射线）。

没有的东西：任务勾选、点位库、覆盖率、自绘路线、路径点编辑、现场规划、3D。
"""
from __future__ import annotations

import ctypes
import dataclasses
import math
import os
import threading
import time

import numpy as np

from starline import hud, mapdata, mini_hud, routefix, winutil
from starline.capture import Capture, client_rect, find_window, foreground_window, roi_for_client
from starline.config import USER_ROOT, Config
from starline.guidance import Guidance, Phase
from starline.overlay import BarWindow, bar_geometry, foreground_is_game
from starline.pose import Pose
from starline.pose_engine import PoseEngine

try:
    from starline.apfix import ApLocator
except Exception:                                     # pragma: no cover
    ApLocator = None

TOGGLE = (0x11, 0x12, 0x4D)          # Ctrl + Alt + M
MIN_SCORE = 0.42                     # 低于它就不画（宁可不显示，也不给错方向）
MINIMAP_WINDOW_M = 140.0             # 小地图上只画接下来这么长

# ---- 状态机：宽松判定 ----
# 跑图时开菜单、过场、切地图、掉几帧都是常态，这些宽限期决定"多久才算真的不对"。
POSE_GRACE_S = 3.0                   # 位姿丢失/低分：先按上一帧继续
MENU_GRACE_S = 6.0                   # 小地图被挡（菜单/大地图/过场）
REGION_GRACE_S = 8.0                 # 跑到别的地图：等这么久才换图重切
DONE_RATIO = 0.92                    # 累计沿路走过 92% 算走完
FINISH_REMAIN_M = 25.0               # 或距终点这么近也算走完
FINISH_SHOW_S = 0.8                  # 完成动画保留时长
DONE_HOLD_S = 4.0                    # 完成态整段停留（之后收工、罗盘收起）
WINDOW_TTL_S = 0.35                  # 游戏窗口句柄的重查间隔（EnumWindows 不便宜）
FOREGROUND_TTL_S = 0.1               # 前台判定的缓存时长（OpenProcess 更不便宜）


def _hotkey() -> bool:
    u = ctypes.windll.user32
    return all(u.GetAsyncKeyState(vk) & 0x8000 for vk in TOGGLE)


class App:
    def __init__(self, cfg: "Config | None" = None) -> None:
        winutil.dpi_aware()
        self.cfg = cfg if cfg is not None else Config().load()
        self.maps = mapdata.MapData()
        self.locator = ApLocator(self.maps, self.cfg.region) if ApLocator else None
        self.engine = PoseEngine(self.maps, self.cfg.region, locator=self.locator,
                                 state_path=self._state_path())

        self._follow = None
        self._route = None
        self._region: str | None = self.cfg.region
        self._guid = Guidance(phase=Phase.BOOT)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._user_hidden = False
        self._toggle_at = 0.0

        self._client: tuple[int, int, int, int] | None = None   # (left, top, right, bottom)
        self._hwnd = 0
        self._win_at = 0.0
        self._fg_ok = False
        self._fg_at = 0.0
        self._cap: Capture | None = None
        self._bar: BarWindow | None = None
        self._mini: BarWindow | None = None
        self._mini_buf = None
        self._mini_disabled = False
        self._mini_key = ""

        self._pose: Pose | None = None
        self._vis_state = True
        self._vis_streak = 0
        self._finish_at: float | None = None
        self._reason = "boot"
        self._cap_retry_at = 0.0
        self._cap_error = ""
        self._far_since: float | None = None
        self._ok_at = 0.0
        self._menu_at: float | None = None
        self._region_at: float | None = None
        self._goal_m = 0.0
        self._done = False
        self._hb_at = 0.0
        self._last_reason = ""

    # ------------------------------------------------------------ 路径
    @staticmethod
    def _state_path():
        try:
            return USER_ROOT / "data" / "yaw.json"
        except Exception:
            return None

    @property
    def _log_path(self):
        try:
            return USER_ROOT / "data" / "nav.log"
        except Exception:
            return "nav.log"

    # ------------------------------------------------------------ 主循环
    def run(self) -> None:
        try:
            from starline import __version__
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_path.write_text(
                "# starline %s %s\n" % (__version__, time.strftime("%Y-%m-%d %H:%M:%S")),
                "utf-8")
            # "我起来了"标记：窗口靠它区分"启动中"和"压根没起来"
            (self._log_path.parent / "engine.ready").write_text(
                "%d %s" % (os.getpid(), time.strftime("%H:%M:%S")), "utf-8")
        except Exception:
            pass
        threading.Thread(target=self._solve, daemon=True, name="solve").start()
        threading.Thread(target=self._draw, daemon=True, name="draw").start()
        try:
            while not self._stop.is_set():
                try:
                    pressed = _hotkey()
                except Exception:                      # noqa: BLE001
                    pressed = False
                if pressed and time.perf_counter() - self._toggle_at > 0.4:
                    self._toggle_at = time.perf_counter()
                    self._user_hidden = not self._user_hidden
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        time.sleep(0.15)
        try:
            (self._log_path.parent / "engine.ready").unlink()
        except Exception:
            pass
        for win in (self._bar, self._mini):
            try:
                if win is not None:
                    win.close()
            except Exception:
                pass
        try:
            if self._cap is not None:
                self._cap.close()
        except Exception:
            pass

    # ------------------------------------------------------------ 采集 + 定位 + 导航
    def _solve(self) -> None:
        """采集 → 定位 → 导航。**任何异常都不许让这个线程死掉**。

        以前 _acquire 里 Capture() 抛一次（DXGI 桌面复制被别的进程占着），
        整个线程就没了，界面上表现为永远"等待定位"——必须自愈。
        """
        period = 1.0 / max(1.0, float(self.cfg.capture_hz))
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                fg = self._foreground()
                if fg and not self._user_hidden and self._refresh_window():
                    self._acquire()
                    self._guide(t0)
                else:
                    self._reason = "hidden" if self._user_hidden else "not-foreground"
                    self._publish(Guidance(phase=Phase.PAUSED))
            except Exception as exc:                       # noqa: BLE001
                self._reason = "error:%s" % type(exc).__name__
            rest = period - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)

    def _acquire(self) -> None:
        now0 = time.perf_counter()
        if now0 < self._cap_retry_at:
            return
        if not self._client and not self._refresh_window():
            return
        try:
            size = (self._client[2] - self._client[0], self._client[3] - self._client[1])
            # ROI 统一用**屏幕坐标**：WGC 按窗口内容裁、dxcam 按输出裁，两者都能对上
            left, top, right, bottom = roi_for_client(size, self.cfg)
            roi = (self._client[0] + left, self._client[1] + top,
                   self._client[0] + right, self._client[1] + bottom)
            stale = (self._cap is None
                     or tuple(self._cap.roi) != tuple(roi)
                     or getattr(self._cap, "hwnd", None) != (self._hwnd or None))
            if stale:
                if self._cap is not None:
                    self._cap.close()
                self._cap = Capture(tuple(roi), hwnd=self._hwnd or None)
            got = self._cap.grab() if self._cap else None
        except Exception as exc:                           # noqa: BLE001
            # 抓屏开不起来（DXGI 被占 / WGC 也失败）：两秒后再试，别把线程带走
            self._reason = "no-capture"
            try:
                if self._cap is not None:
                    self._cap.close()
            except Exception:                              # noqa: BLE001
                pass
            self._cap = None
            self._cap_retry_at = now0 + 2.0
            return
        if got is None:
            self._cap_miss = getattr(self, "_cap_miss", 0) + 1
            return
        self._cap_frames = getattr(self, "_cap_frames", 0) + 1
        frame, _stamp = got
        now = time.perf_counter()
        try:
            pose = self.engine.update(frame, now)
        except Exception:
            return
        self._pose = pose

        # 小地图可见性去抖（3 帧）：菜单/大地图挡着时别硬算
        vis = self._minimap_visible(frame)
        self._vis_streak = self._vis_streak + 1 if vis == self._vis_state else 1
        if self._vis_streak >= 3:
            self._vis_state = vis

    def _guide(self, now: float) -> None:
        """导航状态机（唯一出口：_publish）。

        相位只有四种，而且**只有一种方式会结束导航**（跑完一圈或用户点结束）：
            LOCATING   还没有可用位姿（小地图被挡/刚切图/过场）
            OFF_MAP    小地图看不见（菜单、大地图、过场）
            NAVIGATING 正常导航（罗盘 + 小地图叠层都画）
            COMPLETE   路线走完（保留 0.8s 收束动画后收起）

        宽松判定：上面每一种"坏情况"都有宽限期（见 *_GRACE_S）。宽限期内**原样
        复用上一帧的 Guidance**——玩家开个菜单、走个过场、掉两帧，罗盘不闪、进度
        不清零。跑到别的地图也不结束导航，只是换成该地图的路线。
        """
        if self._done:
            self._reason = "done"
            self._publish(Guidance(phase=Phase.PAUSED, progress=1.0, note="loop-finished"))
            return
        pose = self._pose
        follow = self._follow
        ok_recent = (now - self._ok_at) < POSE_GRACE_S if self._ok_at else False

        # ---- 1) 位姿不可用：宽限期内保持上一帧 ----
        if pose is None or not pose.located or pose.x is None:
            self._reason = "no-pose" if pose is None else "not-located"
            if follow is not None and ok_recent:
                return
            self._publish(Guidance(phase=Phase.LOCATING))
            return
        if float(pose.score or 0.0) < MIN_SCORE:
            self._reason = "low-score"
            if follow is not None and ok_recent:
                return
            self._publish(Guidance(phase=Phase.LOCATING))
            return

        # ---- 2) 换地图：不结束导航，换成该地图的路线 ----
        region = pose.region or self._region or ""
        if region and self._region and region != self._region:
            if now - (self._region_at or now) >= REGION_GRACE_S:
                # 宽限期到点：真的换图（不动 _region 的话下一帧仍然"不符"，会永久卡死）
                self._follow = None
                self._route = None
                self._region = region
                self._region_at = None
                self._goal_m = 0.0
                self._done = False
                self._reason = "region-changed"
                self._publish(Guidance(phase=Phase.LOCATING))
                return
            self._region_at = self._region_at or now
            return
        self._region_at = None

        # ---- 3) 导航主体 ----
        follow = self._ensure_follow(pose)
        if follow is None:
            self._reason = "no-route"
            self._publish(Guidance(phase=Phase.PAUSED))
            return
        g = follow.update(pose, now)

        # 离路线太远（>600m 且 3s）：多半是被传送了，重建导航器重新定位。
        # 阈值给得宽：偏离期间投影锁在回归点附近（follow._corridor），绕一大圈
        # 回来是正常玩法，不能当成传送把进度清掉。
        if float(g.deviation) > 600.0:
            if self._far_since is None:
                self._far_since = now
            elif now - self._far_since >= 3.0:
                self._follow = None
                self._far_since = None
                self._reason = "re-enter"
                self._publish(Guidance(phase=Phase.LOCATING))
                return
        else:
            self._far_since = None

        # ---- 4) 走完：按"沿路线累计里程"判定（站着抖一抖不算走过）----
        travelled = follow.travelled()
        remaining = follow.remaining()
        done = ((self._goal_m > 0 and travelled >= DONE_RATIO * self._goal_m)
                or remaining <= FINISH_REMAIN_M)
        if done:
            if self._finish_at is None:
                self._finish_at = now
            held = now - self._finish_at
            if held >= FINISH_SHOW_S + DONE_HOLD_S:
                # 收工：完成态停留够了就退出导航，罗盘与小地图一起收起
                self._done = True
                self._reason = "done"
                self._publish(Guidance(phase=Phase.PAUSED, progress=1.0,
                                       note="loop-finished"))
                return
            if held >= FINISH_SHOW_S:
                self._reason = "done"
                self._publish(Guidance(phase=Phase.COMPLETE, progress=1.0,
                                       note="loop-finished"))
                return
            g = dataclasses.replace(g, phase=Phase.COMPLETE)
        else:
            self._finish_at = None

        # ---- 5) 小地图被挡：宽限期内保持，之后转 OFF_MAP（不结束）----
        if not self._vis_state:
            # 菜单/大地图/过场：宽限期内照常显示上一帧，且**不许**累计
            # "离路线太久"与"到达"两个计时器（遮挡期间玩家根本没在走）
            self._reason = "minimap-hidden"
            self._far_since = None
            self._finish_at = None
            if now - (self._menu_at or now) >= MENU_GRACE_S:
                self._publish(Guidance(phase=Phase.OFF_MAP, progress=g.progress))
                return
            self._menu_at = self._menu_at or now
        else:
            self._menu_at = None

        self._ok_at = now
        # "还没到起点"是相位 READY（罗盘金色指向起点），日志里与正常导航分开写
        self._reason = "ready" if g.phase is Phase.READY else "ok"
        self._publish(g)

    def _ensure_follow(self, pose: Pose):
        region = pose.region or self._region or ""
        if not region or pose.x is None:
            return None
        if self._follow is not None and self._region == region:
            return self._follow
        route = nav_route(region, float(pose.x), float(pose.y))
        if route is None:
            return None
        self._region = region
        self._route = route
        # 单向路线：玩家不在起点时 Follow 先给"去起点"的指引，到起点后从 0 开始。
        self._follow = _Follow(region, route)
        self._goal_m = float(route.length)
        self._finish_at = None
        self._far_since = None
        return self._follow


    # ------------------------------------------------------------ 状态
    def _publish(self, g: Guidance) -> None:
        if isinstance(g, Guidance):
            try:
                dbg = self.engine.debug()
                g = dataclasses.replace(g, sigma_m=float(dbg.sigma_m), yaw_src=dbg.yaw_src)
            except Exception:
                pass
        with self._lock:
            self._guid = g

    def snapshot(self) -> Guidance:
        with self._lock:
            return self._guid

    def _foreground(self) -> bool:
        """前台是不是游戏。0.1 s 缓存：绘制循环 60 Hz + 定位循环 20 Hz 都要问它，
        而每次问都要 OpenProcess + 查映像名，没必要每帧都做一遍完整系统调用。"""
        now = time.perf_counter()
        if now - self._fg_at < FOREGROUND_TTL_S:
            return self._fg_ok
        self._fg_at = now
        self._fg_ok = self._foreground_now()
        return self._fg_ok

    def _foreground_now(self) -> bool:
        try:
            if self._hwnd and foreground_window() == self._hwnd:
                return True
        except Exception:
            pass
        try:
            return foreground_is_game()
        except Exception:
            return False

    def _minimap_visible(self, frame) -> bool:
        try:
            from starline.apfix import minimap_visible
            return bool(minimap_visible(frame))
        except Exception:
            return True

    def _refresh_window(self) -> bool:
        """刷新游戏窗口句柄与客户区矩形（都是 (left, top, right, bottom)）。

        句柄按 WINDOW_TTL_S 缓存：find_window() 要枚举所有顶层窗口、每个都 OpenProcess
        查一次映像名，绘制环 60 Hz + 定位环 20 Hz 各调一次纯属浪费。客户区矩形仍然
        逐帧读——窗口被拖动/改尺寸时必须立刻跟上，这一步只有两个 GDI 调用。
        """
        now = time.perf_counter()
        if self._hwnd and (now - self._win_at) < WINDOW_TTL_S:
            box = client_rect(self._hwnd)
            if box and box[2] > box[0] and box[3] > box[1]:
                self._client = box
                return True
            self._hwnd = 0                       # 句柄失效（窗口关了/进程退了）：重查
        hwnd = find_window()
        box = client_rect(hwnd) if hwnd else None
        self._win_at = now
        if not box or box[2] <= box[0] or box[3] <= box[1]:
            self._hwnd = 0
            self._client = None
            return False
        self._hwnd = hwnd
        self._client = box
        return True

    # ------------------------------------------------------------ 绘制
    def _draw(self) -> None:
        period = 1.0 / max(5.0, float(self.cfg.draw_hz))
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self._draw_once()
            except Exception as exc:                       # noqa: BLE001
                self._note_error("draw", exc)
            self._sleep(period, t0)

    def _note_error(self, where: str, exc: BaseException) -> None:
        """把线程里的异常写进 data/error.log（1 秒最多一条），不许静默死去。"""
        now = time.perf_counter()
        if now - getattr(self, "_err_at", 0.0) < 1.0:
            return
        self._err_at = now
        try:
            path = self._log_path.with_name("error.log")
            with open(path, "a", encoding="utf-8") as handle:
                handle.write("%s %s %s: %s\n" % (time.strftime("%H:%M:%S"), where,
                                                 type(exc).__name__, exc))
        except Exception:                                  # noqa: BLE001
            pass

    def _draw_once(self) -> None:
        now = time.perf_counter()
        if not self._refresh_window():
            self._hide_all()
            self._heartbeat("no-window", now)
            return
        if not self._foreground():
            self._hide_all()
            self._heartbeat("not-foreground", now)
            return
        if self._user_hidden:
            self._hide_all()
            return
        g = self.snapshot()
        self._heartbeat(self._reason, now)
        self._draw_bar(g)
        self._draw_mini(g, now)

    def _must_hide_from_capture(self) -> bool:
        """叠层要不要对截屏隐身？

        只有"用桌面复制抓全屏"时才必须隐身（否则下一帧会把自己画的线当地图）。
        用窗口捕获（WGC）时抓的是游戏窗口自己的画面，叠层不影响定位——这时
        **不隐身**，玩家的录屏和截图里就能看到罗盘和小地图路线。
        用户也可以在 config.json 里强制 exclude_from_capture=true。
        """
        if bool(getattr(self.cfg, "exclude_from_capture", False)):
            return True
        return getattr(self._cap, "backend", "") != "wgc"

    def _draw_bar(self, g: Guidance) -> None:
        x, y, w, h = bar_geometry(self._client, self.cfg)
        exclude = self._must_hide_from_capture()
        if self._bar is None:
            self._bar = BarWindow(w, h, self.cfg)
        elif (w, h) != (self._bar.width, self._bar.height):
            self._bar.resize(w, h)
        # 每帧对齐一次"对截屏隐身"的开关。以前只在建窗那一刻设一次，而那时抓屏
        # （self._cap）还没建起来，_must_hide_from_capture() 必然返回 True ——
        # 罗盘带于是被永久排除出截屏，录屏/截图里怎么都拍不到（小地图叠层每帧都
        # 对齐，所以只有罗盘带会消失）。
        if self._bar.excluded != exclude:
            self._bar.set_excluded_from_capture(exclude)
        self._bar.reposition(self._client)
        self._bar.show()
        pose = self._pose
        yaw = pose.yaw if (pose is not None and pose.located) else None
        try:
            img = (np.zeros((h, w, 4), np.uint8) if g.phase is Phase.PAUSED
                   else hud.render(g, w, h, time.perf_counter(), yaw=yaw))
        except Exception:
            img = None
        if img is not None:
            self._bar.blit(np.ascontiguousarray(img, np.uint8), x, y)
        self._bar.pump()

    def _draw_mini(self, g: Guidance, now: float) -> None:
        pose = self._pose
        follow = self._follow
        # READY 也画：还没接上路线时，小地图至少给一条"往起点走"的直线，
        # 否则界面上是"罗盘在偏航、小地图一片空白"，看不出该往哪走。
        active = g.phase in (Phase.NAVIGATING, Phase.COMPLETE, Phase.READY)
        if (self._mini_disabled or pose is None or follow is None or self._client is None
                or pose.x is None or not active):
            if self._mini is not None:
                self._mini.hide()
            return
        cfg = self.cfg.scaled((self._client[2] - self._client[0],
                               self._client[3] - self._client[1]))
        left, top, right, bottom = cfg.roi
        x, y = self._client[0] + left, self._client[1] + top
        w, h = max(32, right - left), max(32, bottom - top)
        exclude = self._must_hide_from_capture()
        if self._mini is None:
            self._mini = BarWindow(w, h, self.cfg)
            if exclude and not self._mini.set_excluded_from_capture(True):
                # 排不掉就等于"下一帧定位会看见自己画的线"，宁可不画
                self._mini.close()
                self._mini = None
                self._mini_disabled = True
                return
        elif (w, h) != (self._mini.width, self._mini.height):
            self._mini.resize(w, h)
        if self._mini.excluded != exclude:
            self._mini.set_excluded_from_capture(exclude)
        self._mini.reposition_to(x, y, w, h)
        try:
            if self._mini_buf is None or self._mini_buf.shape[:2] != (h, w):
                self._mini_buf = np.zeros((h, w, 4), np.uint8)
            if bool(getattr(follow, "armed", True)):
                path = follow.slice_m(MINIMAP_WINDOW_M + 20.0)
            else:
                start = follow.start_point()
                path = ((float(pose.x), float(pose.y)), start) if start is not None else ()
            buf = mini_hud.render(path, pose,
                                  pose.region or self._region, w, h,
                                  off_route=bool(getattr(g, "off_route", False)),
                                  buf=self._mini_buf)
        except Exception:
            buf = None
        if buf is None or not buf.any():
            self._mini.hide()
            return
        self._mini.show()
        self._mini.blit(np.ascontiguousarray(buf, np.uint8), x, y)

    def _hide_all(self) -> None:
        for win in (self._bar, self._mini):
            try:
                if win is not None:
                    win.hide()
            except Exception:
                pass

    def _heartbeat(self, reason: str, now: float) -> None:
        if now - self._hb_at < 1.0:
            return
        self._hb_at = now
        try:
            pose = self._pose
            guid = self._guid
            xy = "-" if pose is None or pose.x is None else "%.1f,%.1f" % (pose.x, pose.y)
            rel = guid.rel
            follow = self._follow
            # fphase / wait 是给窗口进程看的两列：导航跑在子进程里，GUI 只能靠这行日志
            # 知道"现在是不是还在去起点、还差多少米"。只写不读就没人会发现它断了。
            phase = getattr(guid.phase, "value", None) or str(guid.phase)
            wait = float(guid.dist) if (guid.phase is Phase.READY and guid.dist is not None) else -1.0
            # hidden=Y 表示叠层被排除出截屏（录屏里看不到）：只有桌面复制抓屏时才会开
            hidden = "n"
            for win in (self._bar, self._mini):
                if win is not None and getattr(win, "excluded", False):
                    hidden = "Y"
                    break
            line = ("%s reason=%s fphase=%s wait=%.0f pose=%s yaw=%.0f rel=%s spd=%.1f "
                    "sig=%.2f st=%s vis=%s off=%s rem=%.0f hidden=%s elev=%s cap=%s/%d/%d\n" % (
                        time.strftime("%H:%M:%S"), reason, phase, wait, xy,
                        0.0 if pose is None else float(pose.yaw or 0.0),
                        "n/a" if rel is None else "%+.0f" % float(rel),
                        0.0 if pose is None else float(pose.speed or 0.0),
                        0.0 if pose is None else float(pose.score or 0.0),
                        "-" if pose is None else pose.state,
                        self._vis_state,
                        "Y" if getattr(guid, "off_route", False) else "n",
                        follow.remaining() if follow is not None else -1.0,
                        hidden,
                        self._elev_note(),
                        getattr(self._cap, "backend", "-"),
                        getattr(self, "_cap_frames", 0), getattr(self, "_cap_miss", 0)))
            with open(self._log_path, "a", encoding="utf-8") as handle:
                handle.write(line)
        except Exception:
            pass

    def _elev_note(self) -> str:
        """一句话权限信息（只进日志，不做任何开关）。"""
        try:
            return winutil.overlay_note(self._hwnd).replace(" ", ";")
        except Exception:
            return "-"

    @staticmethod
    def _sleep(period: float, t0: float) -> None:
        rest = period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)


def nav_route(region: str, x: float, y: float):
    """这张图用来导航的那一条线：**永远是闭环**。

    这里以前是 routefix.nearest()：它按"离你多近"在三段攻略线和闭环之间挑，
    于是站在弗利斯城内某些位置时会挑中开放的子线（'path' / 主路线 fls）。
    开放线没有"任意段切入"的语义，Follow 一建好就进 _to_start，表现是：
    罗盘常驻偏航橙、小地图什么都不画、progress 一直是 0，而且 _follow 建好之后
    不再重建 —— 整局都进不了闭环。
    闭环是发版数据里唯一"站在任意一段都能开始"的线（JSON 里 default=loop），
    所以先取它；只有数据里没闭环（开发用的半成品）才退回最近那条。
    """
    route = routefix.load(region)
    if route is not None and bool(getattr(route, "loop", False)):
        return route
    return routefix.nearest(region, x, y) or route


def _Follow(region: str, route):
    from starline.follow import Follow
    return Follow(region, route)


def main(argv: list[str] | None = None) -> None:
    from starline import watchdog
    watchdog.install()          # 父进程死了就跟着退，叠层不许留在桌面上
    import argparse
    import json
    from pathlib import Path as _P

    ap = argparse.ArgumentParser(prog="starline.app", add_help=True)
    ap.add_argument("--config", default=None, help="从 JSON 读取 region 等覆盖项")
    args, _unknown = ap.parse_known_args(argv)
    cfg = Config().load()
    if args.config:
        try:
            data = json.loads(_P(args.config).read_text("utf-8"))
            for key, value in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, tuple(value) if isinstance(value, list) else value)
        except Exception:
            pass
    else:
        # 裸启动也给一条路线（region 空则等首帧定位自己认）
        pass
    App(cfg).run()


if __name__ == "__main__":
    main()
