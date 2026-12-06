"""HUD 与决策层之间唯一的契约（v2）。

任何模块都可以依赖本文件，本文件不依赖任何项目内模块。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Phase(str, Enum):
    READY = "ready"            # 已开始导航，玩家还没走到起点：淡金色指向起点
    BOOT = "boot"              # 刚启动，还没拿到第一帧
    LOCATING = "locating"      # 定位中
    NAVIGATING = "navigating"  # 正常导航
    OFF_MAP = "off_map"        # 小地图被遮挡（菜单 / 大地图 / 过场）
    REGION = "region"          # 刚换区域，重新定位中
    COMPLETE = "complete"      # 本区域目标全部完成
    PAUSED = "paused"          # 用户隐藏 / 游戏不在前台


@dataclass(frozen=True)
class Guidance:
    """HUD 的唯一输入。没有第二个数据通道。"""
    phase: Phase = Phase.BOOT
    rel: float | None = None          # 当前路线方向，相对朝向，[-180,180)，0=正前
    dist: float | None = None         # 到当前航点距离（米）
    kind: str | None = None           # 航点类别
    preview: tuple[tuple[float, float], ...] = ()   # ((rel_deg, dist_m), ...)
    deviation: float = 0.0            # 偏离规划路径的距离（米）
    off_route: bool = False
    progress: float = 0.0             # 本区域完成度 0..1
    eta: float | None = None          # 秒
    coverage: float = 0.0             # 足迹覆盖率 0..1
    note: str = ""                    # 调试用，HUD 不显示
    # 定位质量旁路：HUD 不用，窗口/GUI 用它显示「准不准」
    sigma_m: float | None = None      # 位置 1σ（米）
    yaw_src: str = ""                 # "input" = 键鼠航位 | "vision" = 纯视觉

    @property
    def active(self) -> bool:
        return self.phase is Phase.NAVIGATING and self.rel is not None

    @property
    def to_start(self) -> bool:
        return self.phase is Phase.READY and self.rel is not None
