"""配置：屏幕几何 + 叠层 + 频率。没有任务、没有路线选择。

v16 收窄：项目只做一件事 —— 沿**一条固定的参考路线**给出罗盘 + 小地图下一段路。
所以配置里不再有 tasks / route_key / start / route_file 这些东西。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # 只读资源（打包后是 _MEIPASS）


def user_root() -> Path:
    """可写根：LOCALAPPDATA/Starline（可用 STARLINE_HOME 覆盖）。

    单文件程序不该在 exe 旁边拉屎——config / data / cache 全部扔到用户目录；
    源码运行也用同一个位置，免得把仓库当草稿纸（71MB 缓存写进 src 过）。
    """
    import os
    override = os.environ.get("STARLINE_HOME")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "Starline"
    import tempfile
    return Path(tempfile.gettempdir()) / "Starline"


USER_ROOT = user_root()
CONFIG_PATH = USER_ROOT / "config.json"

# 几何基准：2560×1600 客户区实测值
REFERENCE = (2560, 1600)
MINIMAP_CENTER_REF = (191.4, 163.8)
MINIMAP_RADIUS_REF = 123.0
ROI_REF = (40, 20, 350, 310)           # left, top, right, bottom


@dataclass
class Config:
    # ---- 屏幕几何（按客户区高度等比缩放）
    minimap_center: tuple[float, float] = MINIMAP_CENTER_REF
    minimap_radius: float = MINIMAP_RADIUS_REF
    roi: tuple[int, int, int, int] = ROI_REF

    # ---- 罗盘带
    bar_width_ratio: float = 0.625
    bar_height: int = 136
    bar_center_y_ratio: float = 0.098
    heading_span: float = 55.0
    opacity: float = 1.0

    # ---- 频率
    capture_hz: float = 20.0
    draw_hz: float = 60.0

    # ---- 叠层
    # 叠层不进截图：否则下一帧定位会看见自己画的线（正反馈）。
    exclude_from_capture: bool = False    # False = 录屏/截图能看到叠层（默认，用窗口捕获时）

    # ---- 只跑这一张图（None = 自动识别）
    region: str | None = None

    def scaled(self, client: tuple[int, int]) -> "Config":
        """返回几何匹配给定客户区尺寸的副本。"""
        w, h = client
        k = h / REFERENCE[1]
        return replace(
            self,
            minimap_center=(MINIMAP_CENTER_REF[0] * k, MINIMAP_CENTER_REF[1] * k),
            minimap_radius=MINIMAP_RADIUS_REF * k,
            roi=tuple(round(v * k) for v in ROI_REF),
        )

    def load(self) -> "Config":
        try:
            data = json.loads(CONFIG_PATH.read_text("utf-8"))
        except (OSError, ValueError):
            return self
        known = {f for f in asdict(self)}
        for key, value in data.items():
            if key not in known:
                continue
            if key in ("minimap_center", "roi") and isinstance(value, list):
                value = tuple(value)
            setattr(self, key, value)
        return self

    def save(self) -> None:
        CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), "utf-8")
