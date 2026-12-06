"""位置与朝向：AP 的小地图匹配 → 世界坐标；金色箭头 PCA → 世界朝向。

职责边界（v16 收窄之后只剩这些）
------------------------------
    * 位置：@@apfix.ApLocator@@ 给画布像素，这里换成世界米，再过一道
      "三帧中位数（平滑）+ 常速度卡尔曼（平滑）"。**不做判决**：位置对不对由
      AP 的跟踪器决定，这里只负责别让指针跟着半米抖。
    * 朝向：@@heading.ArrowHeading@@ 给金色箭头方向（有效率 99%），读不出来时用
      行进方向兜底（净位移 ≥6 m 才可信）。
    * 速度：从卡尔曼状态里取，供前视距离与 ETA。

没有第二套降级链、不读键鼠、不注入。
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .fuse import Fuser, SIGMA_FIX, SIGMA_FIX_WEAK
from .heading import ArrowHeading
from .pose import Pose

try:
    from .apfix import ApLocator
except Exception:                                   # pragma: no cover
    ApLocator = None

MEDIAN_SPREAD_M = 14.0      # 三帧都在这个圈里才取中位数（平滑，不是判决）
MOVE_MIN_MPS = 1.2          # 滤波速度低于它就不用它定方向
TRAVEL_WINDOW_S = 1.0
TRAVEL_MIN_SPAN_S = 0.5
TRAVEL_MIN_MOVE_M = 6.0     # 窗口内净位移（2.2m 时方向误差 ~19°，6m 才 ~7°）
TRAVEL_MIN_SPEED = 0.8
TURN_SNAP_DEG = 30.0        # 单帧方向变化超过它 → 直接跟
TURN_DEADBAND_DEG = 1.2
HEAD_TAU = 0.22

SCORE_GOOD = 0.62
SCORE_OK = 0.45
ANCHOR_SIGMA = 0.6
REGION_CONFIRM_S = 1.5       # 换地图：持续不符这么久才认（单帧抖动不算）


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class PoseDebug:
    anchored: bool = False
    sigma_m: float = 0.0
    speed_mps: float = 0.0
    note: str = ""
    yaw_deg: float = 0.0
    yaw_locked: bool = False
    yaw_src: str = "none"


class PoseEngine:
    """有状态：每帧 update(frame, now) → Pose。"""

    def __init__(self, maps=None, region: str | None = None, locator=None,
                 fuser: Fuser | None = None, state_path=None) -> None:
        self.maps = maps
        self.locator = locator if locator is not None else (
            ApLocator(maps, region) if ApLocator is not None else None)
        self.fuse = fuser if fuser is not None else Fuser()
        self.region = region
        self.note = ""
        self.yaw = 0.0
        self.yaw_locked = False
        self.yaw_src = "none"
        self.arrow = ArrowHeading(self._arrow_state(state_path))
        self._arrow_seen = False
        self._state_path = state_path
        self._saved_t = 0.0
        self._saved_yaw: float | None = None
        self._fix_buf: deque[tuple[float, float]] = deque(maxlen=3)
        self._trail: deque[tuple[float, float, float]] = deque(maxlen=64)
        self._score = 0.0
        self.frames = 0
        self._t: float | None = None
        self._region_since: float | None = None
        self._load_state()

    @staticmethod
    def _arrow_state(state_path):
        if not state_path:
            return None
        try:
            return Path(state_path).with_name("arrow.json")
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------ 生命周期
    def reset(self, region: str | None = None) -> None:
        if region:
            self.region = region
        self.fuse.reset()
        self._fix_buf.clear()
        self._trail.clear()
        self.yaw_locked = False
        self._arrow_seen = False
        self._t = None
        self._score = 0.0
        try:
            self.locator.reset() if self.locator is not None else None
        except Exception:                                  # noqa: BLE001
            pass

    # ------------------------------------------------------------ 主入口
    def update(self, frame, now: float | None = None, active: bool = True) -> Pose:
        now = time.perf_counter() if now is None else float(now)
        dt = 0.05 if self._t is None else max(1e-3, min(now - self._t, 0.35))
        self._t = now
        self.frames += 1

        self.fuse.predict(now)
        pose = self._locate(frame, now)
        if pose is not None and pose.x is not None and pose.y is not None:
            self._feed(pose, now)
        self._heading(frame, now, dt)
        self._save_state(now)

        state = "searching" if not self.fuse.anchored else (
            "tracking" if self.fuse.held else "locked")
        return Pose(ts=now, region=self.region,
                    x=self.fuse.x if self.fuse.anchored else None,
                    y=self.fuse.y if self.fuse.anchored else None,
                    yaw=self.yaw % 360.0,
                    speed=float(self.fuse.speed),
                    score=float(self._score),
                    state=state,
                    yaw_src=self.yaw_src,
                    yaw_locked=bool(self.yaw_locked))

    # ------------------------------------------------------------ 朝向
    def _heading(self, frame, now: float, dt: float) -> None:
        travel = None
        if self.fuse.anchored:
            travel = self._travel_heading(now)
        arrow_yaw = None
        if frame is not None:
            try:
                arrow_yaw = self.arrow.update(frame, travel)
            except Exception:                              # noqa: BLE001
                arrow_yaw = None
        if arrow_yaw is not None:
            self._apply_arrow(arrow_yaw, dt)
            return
        if travel is not None:
            self._apply_travel(travel, dt)

    def _apply_arrow(self, target: float, dt: float) -> None:
        d = wrap180(target - self.yaw)
        self.yaw_locked = True
        self.yaw_src = "arrow"
        if not self._arrow_seen:
            self._arrow_seen = True
            self.yaw = target % 360.0
            return
        if abs(d) > TURN_SNAP_DEG:
            self.yaw = target % 360.0
        elif abs(d) > TURN_DEADBAND_DEG:
            alpha = 1.0 - math.exp(-dt / HEAD_TAU)
            self.yaw = (self.yaw + d * alpha) % 360.0

    def _travel_heading(self, now: float) -> float | None:
        trail = self._trail
        while len(trail) > 2 and now - trail[0][0] > TRAVEL_WINDOW_S:
            trail.popleft()
        if len(trail) < 2:
            return None
        t0, x0, y0 = trail[0]
        span = now - t0
        dx, dy = self.fuse.x - x0, self.fuse.y - y0
        dist = math.hypot(dx, dy)
        if span < TRAVEL_MIN_SPAN_S or dist < TRAVEL_MIN_MOVE_M:
            return None
        if dist / span < TRAVEL_MIN_SPEED:
            return None
        if self.fuse.speed >= MOVE_MIN_MPS:
            return math.degrees(math.atan2(self.fuse.vx, self.fuse.vy)) % 360.0
        return math.degrees(math.atan2(dx, dy)) % 360.0

    def _apply_travel(self, target: float, dt: float) -> None:
        if not self.yaw_locked:
            self.yaw = target
            self.yaw_locked = True
            self.yaw_src = "travel"
            self.note = "heading-locked"
            return
        if self.yaw_src == "arrow":
            return                       # 箭头在说话时，行进方向不许插嘴
        d = wrap180(target - self.yaw)
        if abs(d) > TURN_SNAP_DEG:
            self.yaw = target
        elif abs(d) > TURN_DEADBAND_DEG:
            alpha = 1.0 - math.exp(-dt / HEAD_TAU)
            self.yaw = (self.yaw + d * alpha) % 360.0

    # ------------------------------------------------------------ 观测
    def _locate(self, frame, now: float) -> Pose | None:
        if frame is None or self.locator is None:
            return None
        try:
            pose = self.locator.locate(frame, now)
        except Exception:                                  # noqa: BLE001
            return None
        # 换地图要"确认"：AP 的 region 逐帧可能抖（两张图铺在同一块 8192 画布上），
        # 单帧不符就切换会把定位打断成"永远等待定位"。持续 REGION_CONFIRM_S 才认；
        # 首次识别（self.region 还是 None）必须立刻采纳，否则永远没有区域。
        if pose.region and pose.region != self.region:
            if self.region is None:
                self.region = pose.region
                self._region_since = None
                return pose
            if self._region_since is None:
                self._region_since = now
                return Pose(ts=now, region=self.region, state="searching")
            if now - self._region_since < REGION_CONFIRM_S:
                return Pose(ts=now, region=self.region, state="searching")
            self.region = pose.region
            self.fuse.reset()
            self._fix_buf.clear()
            self._region_since = None
        else:
            self._region_since = None
        return pose

    def _sigma_for(self, pose: Pose) -> float:
        score = float(getattr(pose, "score", 0.0) or 0.0)
        if score >= SCORE_GOOD:
            return SIGMA_FIX
        if score >= SCORE_OK:
            return SIGMA_FIX * 1.8
        return SIGMA_FIX_WEAK

    def _feed(self, pose: Pose, now: float) -> None:
        x, y = float(pose.x), float(pose.y)
        self._score = max(float(getattr(pose, "score", 0.0) or 0.0), self._score * 0.97)

        # 平滑（不是判决）：同分地块之间会有半米级摆动，取三帧中位数压掉它
        self._fix_buf.append((x, y))
        if len(self._fix_buf) == 3:
            xs = sorted(p[0] for p in self._fix_buf)
            ys = sorted(p[1] for p in self._fix_buf)
            if math.hypot(xs[2] - xs[0], ys[2] - ys[0]) <= MEDIAN_SPREAD_M:
                x, y = xs[1], ys[1]

        if not self.fuse.anchored:
            # 可信定位：第一帧就落锚（不等"连续 8 帧静止"）
            self.fuse.anchor(x, y, ANCHOR_SIGMA)
            self._trail.append((now, x, y))
            self.note = "anchored"
            return
        if self.fuse.observe_pos(x, y, self._sigma_for(pose), now):
            self._trail.append((now, self.fuse.x, self.fuse.y))

    # ------------------------------------------------------------ 持久化
    def _load_state(self) -> None:
        if self._state_path is None:
            return
        try:
            data = json.loads(Path(self._state_path).read_text("utf-8"))
            yaw = float(data.get("yaw"))
            if math.isfinite(yaw):
                self.yaw = yaw % 360.0
                self.note = "restored yaw %.0f" % self.yaw
        except Exception:                                  # noqa: BLE001
            pass

    def _save_state(self, now: float) -> None:
        """落盘"上次朝向"，下次启动第一帧就有方向（不用等标定）。

        只在朝向真的变了（>1°）时写：以前每 5 秒无条件写一次，跑一晚上就是
        上万次小文件写，纯属磨损磁盘。
        """
        if self._state_path is None or not self.yaw_locked:
            return
        if now - self._saved_t < 5.0:
            return
        if self._saved_yaw is not None and abs(wrap180(self.yaw - self._saved_yaw)) < 1.0:
            return
        self._saved_t = now
        self._saved_yaw = self.yaw
        try:
            path = Path(self._state_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"yaw": round(self.yaw, 2), "locked": True}), "utf-8")
        except Exception:                                  # noqa: BLE001
            pass

    # ------------------------------------------------------------ 调试
    def debug(self) -> PoseDebug:
        return PoseDebug(anchored=bool(self.fuse.anchored), sigma_m=self.fuse.sigma,
                         speed_mps=float(self.fuse.speed), note=self.note,
                         yaw_deg=float(self.yaw), yaw_locked=bool(self.yaw_locked),
                         yaw_src=self.yaw_src)


__all__ = ["PoseEngine", "PoseDebug", "wrap180"]
