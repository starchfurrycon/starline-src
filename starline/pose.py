"""Immutable data contracts shared by every module."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    """Player state at one instant, in world metres."""
    ts: float = 0.0
    region: str | None = None          # "xysg" | "fls" | "xll"
    x: float | None = None             # world metres
    y: float | None = None
    yaw: float = 0.0                   # 0 = north, clockwise positive, [0, 360)
    speed: float = 0.0                 # m/s, EMA
    score: float = 0.0                 # NCC confidence 0..1
    state: str = "searching"           # locked | tracking | searching | blind | unexplored
    yaw_src: str = "vision"            # "input" = 鼠标积分 | "travel" = 行进方向 | "vision" = 未定
    yaw_locked: bool = False           # 绝对朝向是否已标定（第一次 W 直行之后）

    @property
    def located(self) -> bool:
        return self.x is not None and self.y is not None and self.state in ("locked", "tracking")
