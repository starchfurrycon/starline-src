"""星线 v4 罗盘带 HUD —— 只有方向，没有数字。

设计约束（PLAN-v3 §4 + 2026-12 视觉定稿）
- 唯一输入 starline.guidance.Guidance（已定稿契约），无第二个数据通道。
- 带子上永远只有一个主指示器：**一枚路线箭头**；没有任何距离数字、没有预览方框、没有类别圆点。
- 输出 (height, width, 4) uint8 **BGRA 预乘 alpha**，可直接喂 UpdateLayeredWindow。
- 几何全部按 height / BAR_HEIGHT_REF 缩放（带高 136 / 基准 120 → k=1.13），不写死分辨率。
- 单帧只做：静态层 memcpy + 预渲染贴图/引导渐变的 numpy（预乘）合成，不做逐帧路径光栅化。
- 任何异常都返回全透明缓冲，绝不把异常抛给主循环。

信息层（自下而上）
    衬底      线上下各 22px 的 #0A1622 垂直渐变，中心 α0.10 → 边缘 0；两端 160px 横向淡出
    基线底衬  基准线上下各 2px 的暗色带（α0.22，同样两端羽化）——不是边框，只是让白线
              在亮天空 / 雪原上仍然"有线"。删掉它，白线在 1:1 截图上会整段消失
    基准线    3px（两层 1.5px），α0.62，两端 180px 羽化
    刻度      每 15° 一根 2×1px 短刻度（α0.20），给线"尺感"
    方位      八方位、45° 一个，12px/600，α0.85，线上方 16px（yaw 给出时随朝向滚动）
              字带 0.9px 暗色 casing（压暗态不加：否则比字本身还重）
    端帽      两端各一根 3×8px 竖线（青 α0.25），落在基准线羽化结束处——带子的明确起止
    引导      中心 → 箭头的一段**楔形**：尾迹 1px α0.05 线性加粗到头部 5px α0.85；
              中段 60px 流动高光沿"中心 → 箭头"方向以 1.4s 周期扫过（α+0.18）
    中心游标  两个嵌套菱形（外 7px α0.35 / 内 3px α0.9），1.2s 极微呼吸（α±0.08）
              导航态外面再套一个 12px 半径、0.8px、α0.18 的**锚点环**，把中心压住
    主指示器  唯一：22×32 路线箭头（前尖 60°、两侧内凹 6%、尾部开口两段式）
              1.8px 描边 + 2px casing + 上下各 1px 内发光（白 α0.30 / α0.20）
    出视野    rel 超出 ±span → 夹到带端，箭头旋转 90° 外指、转金 #FFD37A、α0.55
    偏离      箭头 + 引导段整段转橙 #FF8E6B，并在基准线下方补一段 30° 弧
    完成      全带收束成一条静止细线（基线 α0.20 / 峰值 α0.45），亮度沿 x 以 2s 周期
              从左到右扫过一遍（"收束"）；中心 8px 双环（外 α0.35 / 内 α0.70），无箭头
    定位/遮挡 基准线与字母 α0.25，无箭头
    暂停      整条全透明（返回零缓冲，不报错）

抖动治理（视觉层，与输入层各管一段）
    1. 方向死区   显示角只在偏离目标 1.2° 以上才跟；目标抖动 ±0.5° 时箭头**一像素都不动**
    2. 位置量化   x = round(rel/span*half*2)/2（0.5px 栅格）
    3. 贴图缓存   整数像素 x 相同就复用上一帧的箭头 surface（位置变化 <1px 不重建）
"""
from __future__ import annotations

import functools
import math

import numpy as np
import skia

from .guidance import Guidance, Phase

# ---------------------------------------------------------------- 几何与配色

BAR_HEIGHT_REF = 120.0      # 参考带高；带高 136 → k=1.133
SPAN_DEG = 55.0             # 带子覆盖半角（Guidance 无 span 字段，固定 55°）
Y_BASE_RATIO = 0.375        # 基准线在带内的纵向位置
EDGE_PAD = 4.0              # 基准线两端距离带边
HALF_PAD = 34.0             # 箭头可达区比基准线内缩（22 宽 / 旋转后 32 长 + casing 留够）
FADE_REF = 180.0            # 基准线两端羽化长度

# --- 端帽：让带子有明确的起止（《地平线》罗盘的做法）
CAP_W = 3.0                 # 竖线宽（参考像素）
CAP_H = 8.0                 # 竖线高：横跨基准线上下各 4px
CAP_ALPHA = 0.25            # 青 α0.25
CAP_CASING = 1.0            # 暗 casing 外扩（px）：否则白天空下这根线等于没画
CAP_CASING_ALPHA = 0.30

UNDERLAY_HALF = 22.0        # 衬底半高
UNDERLAY_ALPHA = 0.10       # 衬底中心不透明度
UNDERLAY_FADE = 160.0       # 衬底两端横向淡出

BASELINE_H = 3.0            # 基准线总高（两层 1.5px）
BASELINE_LAYER_H = 1.5
BASELINE_ALPHA = 0.62
BACKING_PAD = 2.0           # 基准线底衬：向外各 2px 的暗色带（亮天空下白线才立得住）
BACKING_ALPHA = 0.22
LETTER_CASING = 0.9         # 字母暗色 casing 半径（px，参考）
LETTER_CASING_ALPHA = 0.55

LETTER_PX = 12.0
LETTER_WEIGHT = 600
LETTER_ALPHA = 0.85
LETTER_OFFSET = 16.0        # 字母在基准线上方 16px

TICK_STEP_DEG = 15.0
TICK_W = 2.0
TICK_H = 1.0
TICK_ALPHA = 0.20
TICK_LIFT = 5.0             # 刻度在基准线上方 5px

DIM_ALPHA = 0.25            # 定位中 / 遮挡 态的基准线与字母

# --- 路线箭头（22×32，参考像素）
ARROW_W, ARROW_H = 22.0, 32.0
ARROW_TIP_DEG = 60.0        # 前尖总角度
ARROW_WAIST = 0.06          # 两侧内凹：宽度 6%
ARROW_TAIL = 4.5            # 尾部开口深度
ARROW_STROKE = 1.8          # 描边
ARROW_CASING = 2.0          # casing（向外 1px、向内 1px）
ARROW_CASING_ALPHA = 0.90
ARROW_BODY_ALPHA = 0.92     # 形体内填充（压住背后的方位字母，才不会被"N"穿过）
ARROW_TINT_ALPHA = 0.12     # 填充上再罩一层本色，给金属/玻璃感
ARROW_GLOW_W = 1.0          # 内发光向内的宽度（上半）
ARROW_GLOW_ALPHA = 0.30
ARROW_GLOW_LOW_ALPHA = 0.20 # 下半 1px 白内高光（v3 只有上半有，箭头看着"偏亮一头"）
ARROW_GLOW_LOW_W = 1.0
ARROW_TOP_GAP = 6.0         # 尾端距离基准线
OUT_ALPHA = 0.55            # 出视野（夹边外指）时的整体不透明度

# --- 位置量化 / 方向死区（视觉层抖动治理）
X_QUANT = 0.5               # px 栅格
DIR_DEADBAND = 1.2          # 度：小于这个幅度的抖动一律不跟
DIR_SNAP = 30.0             # 度：超过就当换目标，直接跟上（不滑行）

# --- 引导（中心 → 箭头）
GUIDE_W_NEAR = 1.0          # 尾迹宽度
GUIDE_W_FAR = 5.0           # 头部宽度（v4：3 → 5，箭头放大了，楔形也得跟上）
GUIDE_A_NEAR = 0.05
GUIDE_A_FAR = 0.85
GUIDE_FLOW_SPAN = 60.0      # 流动高光长度
GUIDE_FLOW_PERIOD = 1.4     # 周期（秒）
GUIDE_FLOW_ALPHA = 0.18

# --- 中心游标
CURSOR_OUTER = 7.0
CURSOR_OUTER_ALPHA = 0.35
CURSOR_INNER = 3.0
CURSOR_INNER_ALPHA = 0.90
CURSOR_PERIOD = 1.2
CURSOR_BREATH = 0.08
CURSOR_STEPS = 16

# --- 锚点环（导航态才有：中心除了菱形，还需要第二层视觉重量把整条带压住）
ANCHOR_R = 12.0             # 半径
ANCHOR_STROKE = 0.8
ANCHOR_ALPHA = 0.18
ANCHOR_CASING = 1.6         # 暗 casing 加宽（px）
ANCHOR_CASING_ALPHA = 0.16

# --- 完成态（"这条线走完了"，不是"这条线坏了"）
COMPLETE_LINE_A = 0.20          # 细线基线不透明度
COMPLETE_LINE_PEAK = 0.45       # 扫描路过的峰值
COMPLETE_LINE_H = 1.4           # 细线高度（参考像素）
COMPLETE_SWEEP_PERIOD = 2.0     # 从左到右扫一遍的周期（秒）
COMPLETE_SWEEP_SPAN = 0.22      # 扫描窗口占整条带的比例（太宽就看不出一"道"在走）
COMPLETE_RING_OUT = 8.0         # 外环直径
COMPLETE_RING_IN = 4.2          # 内环直径（要和外环拉开 1px 以上，否则糊成一个环）
COMPLETE_RING_OUT_A = 0.35
COMPLETE_RING_IN_A = 0.70

# --- 偏离弧
ARC_RADIUS = 40.0
ARC_SPAN = 30.0
ARC_WIDTH = 2.4
ARC_ALPHA = 0.55
ARC_DROP = 30.0             # 圆心在基准线下方 30px（下限；见 arc_drop）

GAIN = 1.0                  # 整体透明度增益（旋钮）

CYAN = (0x7F, 0xE3, 0xF0)   # v4：略降饱和，高亮天空上更沉稳
ORANGE = (0xFF, 0x8E, 0x6B)
GOLD = (0xFF, 0xD3, 0x7A)
WHITE = (0xFF, 0xFF, 0xFF)
CASING = (0x06, 0x0E, 0x16)
UNDERLAY_RGB = (0x0A, 0x16, 0x22)

COLORS = {"cyan": CYAN, "orange": ORANGE, "gold": GOLD, "white": WHITE}

LETTERS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

_CLEAR = skia.Color(0, 0, 0, 0)

# 箭头贴图（参考像素）与锚点：贴图内 (ANCHOR_X, ANCHOR_Y) 对应 (箭头中心 x, 基准线 y)
TILE_W, TILE_H = 176.0, 88.0
TILE_ANCHOR_X, TILE_ANCHOR_Y = 88.0, 44.0


# ---------------------------------------------------------------- 小工具

def _argb(rgb, alpha, gain=True):
    """线性 alpha（0..1）+ RGB → skia ARGB。"""
    value = alpha * (GAIN if gain else 1.0)
    a = int(max(0.0, min(1.0, value)) * 255 + 0.5)
    return (a << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _scale(width: int, height: int, scale: float | None) -> float:
    """缩放系数：显式 scale 优先，否则 height / BAR_HEIGHT_REF（带高 136 → 1.133）。"""
    if scale is not None:
        try:
            value = float(scale)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0.0 and math.isfinite(value):
            return value
    return max(0.05, float(height) / BAR_HEIGHT_REF)


def _y_base(height: int) -> float:
    return float(round(height * Y_BASE_RATIO))


def _band(width: int, height: int, k: float) -> tuple[float, float, float]:
    """返回 (中心 x, 箭头可达半宽, 基准线 y)。"""
    return width * 0.5, max(8.0, width * 0.5 - HALF_PAD * k), _y_base(height)


def _num(value) -> float | None:
    """宽容取数：非数值 / 非有限 → None。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def arrow_x(rel: float, width: int, height: int, scale: float | None = None) -> float:
    """相对角 → 箭头 x，**量化到 0.5px**：x = round(rel/span*half*2)/2。"""
    k = _scale(width, height, scale)
    cx, half, _ = _band(width, height, k)
    value = _num(rel)
    if value is None:
        return round(cx * 2.0) * 0.5
    ratio = max(-1.0, min(1.0, _wrap180(value) / SPAN_DEG))
    return cx + round(ratio * half * 2.0) * 0.5


def arc_drop(rel: float) -> float:
    """偏离弧圆心的下移量（参考像素）：保证整段弧压在基准线下方，不撞方位字母。"""
    value = _num(rel) or 0.0
    off = max(0.0, abs(_wrap180(value)) - ARC_SPAN * 0.5)
    need = ARC_RADIUS * math.cos(math.radians(off)) + 2.0
    return max(ARC_DROP, need)


def cursor_breath(t: float) -> float:
    """中心游标呼吸：返回 -1..1 的波形（α 偏移 = CURSOR_BREATH × 它），周期 1.2s。"""
    value = _num(t) or 0.0
    phase = math.fmod(max(0.0, value), CURSOR_PERIOD) / CURSOR_PERIOD
    return math.cos(2.0 * math.pi * phase)


def _compass_letter(deg: float) -> str:
    """每 45° 一个方位：0=N, 45=NE, 90=E …"""
    return LETTERS[int(round(deg / 45.0)) % 8]


# ---------------------------------------------------------------- 方向死区（视觉层）

_TRACK: dict[tuple[int, int], dict] = {}


def track_rel(width: int, height: int, rel: float, t: float) -> float:
    """把目标角喂给"显示角"，返回这一帧该画的角度。

    - 与显示角相差 ≤ DIR_DEADBAND → 完全不动（静态 ±0.5° 抖动 -> 0px 位移）。
    - 超过死区 → 跟上，但保留 DIR_DEADBAND 的余量（<=> 恒定 1.2° 的滞后，肉眼不可辨）。
    - 超过 DIR_SNAP（真的换目标 / 转大弯）或时间倒退/断流 >1s → 直接对齐。
    """
    value = _num(rel)
    key = (int(width), int(height))
    if value is None:
        _TRACK.pop(key, None)
        return 0.0
    now = _num(t) or 0.0
    state = _TRACK.get(key)
    if state is None or (now - state["t"]) < 0.0 or (now - state["t"]) > 1.0:
        state = {"rel": _wrap180(value), "t": now}
        if len(_TRACK) > 8:
            _TRACK.clear()
        _TRACK[key] = state
        return state["rel"]
    delta = _wrap180(value - state["rel"])
    if abs(delta) > DIR_SNAP:
        state["rel"] = _wrap180(value)
    elif abs(delta) > DIR_DEADBAND:
        state["rel"] = _wrap180(value - math.copysign(DIR_DEADBAND, delta))
    state["t"] = now
    return state["rel"]


# ---------------------------------------------------------------- 布局（纯函数，可测）

def _phase_of(g: Guidance) -> Phase:
    """宽容地取出阶段：非法/缺失一律当 BOOT（降级成刻度带，不抛异常）。"""
    phase = getattr(g, "phase", None)
    if isinstance(phase, Phase):
        return phase
    if isinstance(phase, str):
        try:
            return Phase(phase)
        except ValueError:
            return Phase.BOOT
    return Phase.BOOT


def layout(g: Guidance, width: int, height: int, *, scale: float | None = None,
           display_rel: float | None = None) -> dict:
    """把 Guidance 解成"要画什么、画在哪"。任何怪输入都退化成"没有箭头"。"""
    width, height = int(width), int(height)
    k = _scale(width, height, scale)
    cx, half, y_base = _band(width, height, k)
    info: dict = {
        "phase": None, "mode": "normal", "scale": k, "x_center": cx, "half": half,
        "y_base": y_base, "span": SPAN_DEG, "indicator": None, "guide": None,
        "arc": None, "cursor": None, "dim": False, "complete": False, "paused": False,
    }
    phase = _phase_of(g)
    info["phase"] = phase
    info["paused"] = phase is Phase.PAUSED
    info["dim"] = phase in (Phase.BOOT, Phase.LOCATING, Phase.OFF_MAP, Phase.REGION)
    info["to_start"] = phase is Phase.READY          # 淡金色指向起点，比导航态轻一档
    info["complete"] = phase is Phase.COMPLETE
    if info["paused"]:
        return info
    if info["complete"]:
        info["mode"] = "complete"
        return info
    if info["dim"]:
        info["mode"] = "dim"
        info["cursor"] = {"x": cx, "y": y_base + BASELINE_H * k * 0.5}
        return info
    if phase is not Phase.NAVIGATING and phase is not Phase.READY:
        return info

    rel = _num(display_rel if display_rel is not None else getattr(g, "rel", None))
    if rel is None:
        info["cursor"] = {"x": cx, "y": y_base + BASELINE_H * k * 0.5}
        return info
    rel = _wrap180(rel)

    ratio = rel / SPAN_DEG
    out_of = abs(ratio) > 1.0
    x = arrow_x(rel, width, height, scale)
    orange = bool(getattr(g, "off_route", False))
    color = "orange" if orange else ("gold" if out_of else "cyan")

    info["indicator"] = {
        "rel": rel,
        "x": x,
        "px": int(round(x)),
        "out": out_of,
        "rot": 0.0 if not out_of else (90.0 if rel > 0 else -90.0),
        "alpha": OUT_ALPHA if out_of else 1.0,
        "color": color,
        "orange": orange,
    }
    info["guide"] = {"x0": cx, "x1": x, "out": out_of, "color": color, "orange": orange}
    if info["to_start"]:
        # READY（前往起点）：箭头同样是满权重，只换成金色。
        # 以前这里乘 0.7 透明，玩家看到的就是"一条黄条"，根本读不出方向。
        info["indicator"]["color"] = "gold" if not orange else "orange"
        info["guide"]["color"] = "gold" if not orange else "orange"
        info["guide"]["out"] = False
    info["cursor"] = {"x": cx, "y": y_base + BASELINE_H * k * 0.5}
    if orange:
        info["arc"] = {"rel": rel, "x": x, "radius": ARC_RADIUS * k,
                       "center_deg": -90.0 + rel, "span": ARC_SPAN}
    return info


# ---------------------------------------------------------------- skia 画布

def _surface(width: int, height: int, buf: np.ndarray) -> skia.Surface:
    info = skia.ImageInfo.Make(width, height, skia.ColorType.kBGRA_8888_ColorType,
                               skia.AlphaType.kPremul_AlphaType)
    return skia.Surface.MakeRasterDirect(info, buf, width * 4)


@functools.lru_cache(maxsize=32)
def _font(size: float, weight: int) -> skia.Font:
    """带缓存的字体；逐像素 alpha 只能用灰度 AA。"""
    style = skia.FontStyle(weight, skia.FontStyle.kNormal_Width, skia.FontStyle.kUpright_Slant)
    face = skia.Typeface.MakeFromName("Segoe UI", style) or skia.Typeface.MakeDefault()
    font = skia.Font(face, round(size, 2))
    font.setEdging(skia.Font.kAntiAlias)
    font.setSubpixel(True)
    font.setLinearMetrics(True)
    return font


def _baseline(font: skia.Font, center_y: float) -> float:
    m = font.getMetrics()
    return center_y - (m.fAscent + m.fDescent) * 0.5


# ---------------------------------------------------------------- 预乘合成（numpy，无 skia）

def tile_ready(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """预先把贴图转成 uint16 并铺好 (255-α)，省掉逐帧两次全块运算。"""
    u16 = tile.astype(np.uint16)
    inv = np.repeat((255 - u16[..., 3])[..., None], 4, axis=2).astype(np.uint16)
    return u16, inv


def blit_premul(dst: np.ndarray, src: np.ndarray, left: float, top: float,
                alpha: float = 1.0, ready: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """把预乘 BGRA 贴图 over 合成到 dst（自动裁剪，alpha 为整体不透明度）。

    传 ready=tile_ready(tile) 且 alpha=1.0 时走快路径（少 3 次全块运算）。
    """
    if src is None or src.size == 0:
        return
    a = max(0.0, min(1.0, float(alpha) * GAIN))
    if a <= 0.0:
        return
    h, w = src.shape[:2]
    x0, y0 = int(round(left)), int(round(top))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x1 = min(dst.shape[1], x0 + w)
    y1 = min(dst.shape[0], y0 + h)
    if x1 <= x0 + sx0 or y1 <= y0 + sy0:
        return
    sub = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    area = dst[y0 + sy0:y1, x0 + sx0:x1]

    if ready is not None and a >= 0.999:
        u16, inv = ready
        clip = (slice(sy0, sy0 + (y1 - y0)), slice(sx0, sx0 + (x1 - x0)))
        out = u16[clip] + ((area.astype(np.uint16) * inv[clip]) >> 8)
        np.minimum(out, 255, out=out)
        area[...] = out.astype(np.uint8)
        return

    src16 = sub.astype(np.uint16)
    if a < 0.999:
        src16 = (src16 * int(a * 256 + 0.5)) >> 8
    inv4 = np.repeat((255 - src16[..., 3])[..., None], 4, axis=2).astype(np.uint16)
    out = src16 + ((area.astype(np.uint16) * inv4) >> 8)
    np.minimum(out, 255, out=out)
    area[...] = out.astype(np.uint8)


def _crop(arr: np.ndarray) -> tuple[np.ndarray, int, int]:
    """裁到非空包围盒：(贴图, dx, dy)。空贴图退化成 1x1 全零。"""
    alpha = arr[..., 3]
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return np.zeros((1, 1, 4), np.uint8), 0, 0
    cols = np.flatnonzero(alpha.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return np.ascontiguousarray(arr[y0:y1, x0:x1]), x0, y0


# ---------------------------------------------------------------- 静态层

_STATIC_CACHE: dict[tuple, np.ndarray] = {}


def _paint_underlay(layer: np.ndarray, width: int, height: int, k: float,
                    y_base: float, factor: float) -> None:
    """沿基准线上下各 22px 的 #0A1622 垂直渐变，中心 α0.10 → 边缘 0；两端 160px 淡出。"""
    half = UNDERLAY_HALF * k
    top = max(0, int(round(y_base - half)))
    bottom = min(height, int(round(y_base + half)) + 1)
    if bottom <= top:
        return
    mid = y_base + BASELINE_H * 0.5 * k
    ys = np.arange(top, bottom, dtype=np.float32) + 0.5
    vert = np.clip(1.0 - np.abs(ys - mid) / half, 0.0, 1.0)
    xs = np.arange(width, dtype=np.float32) + 0.5
    fade = max(1.0, UNDERLAY_FADE * k)
    horiz = np.clip(np.minimum(xs, width - xs) / fade, 0.0, 1.0)
    a = UNDERLAY_ALPHA * factor * vert[:, None] * horiz[None, :]
    seg = layer[top:bottom]
    seg[..., 0] = (UNDERLAY_RGB[2] * a).astype(np.uint8)
    seg[..., 1] = (UNDERLAY_RGB[1] * a).astype(np.uint8)
    seg[..., 2] = (UNDERLAY_RGB[0] * a).astype(np.uint8)
    seg[..., 3] = (255.0 * a).astype(np.uint8)


def _draw_marks(canvas: skia.Canvas, width: int, height: int, k: float, y_base: float,
                dim: bool, yaw: float) -> None:
    """15° 短刻度 + 45° 方位字母，都在基准线上方。yaw 缺省时以"正前 = 0°"为锚。"""
    cx, half, _ = _band(width, height, k)
    left, right = EDGE_PAD * k, width - EDGE_PAD * k
    tick_paint = skia.Paint(AntiAlias=True,
                            Color=_argb(WHITE, DIM_ALPHA if dim else TICK_ALPHA, gain=False))
    font = _font(LETTER_PX * k, LETTER_WEIGHT)
    letter_paint = skia.Paint(AntiAlias=True,
                              Color=_argb(WHITE, DIM_ALPHA if dim else LETTER_ALPHA, gain=False))
    casing_paint = skia.Paint(AntiAlias=True,
                              Color=_argb(CASING, (DIM_ALPHA if dim else LETTER_CASING_ALPHA),
                                          gain=False))
    reach = LETTER_CASING * k
    tick_h = TICK_H * k
    tick_w = TICK_W * k
    tick_y = y_base - TICK_LIFT * k - tick_h
    for deg in range(0, 360, int(TICK_STEP_DEG)):
        rel = _wrap180(deg - yaw)
        if abs(rel) > SPAN_DEG:
            continue
        x = cx + rel / SPAN_DEG * half
        if x < left or x > right:
            continue
        canvas.drawRect(skia.Rect.MakeLTRB(x - tick_w * 0.5, tick_y,
                                           x + tick_w * 0.5, tick_y + tick_h), tick_paint)
    for deg in range(0, 360, 45):
        rel = _wrap180(deg - yaw)
        if abs(rel) > SPAN_DEG:
            continue
        x = cx + rel / SPAN_DEG * half
        if x < left or x > right:
            continue
        label = _compass_letter(deg)
        lw = font.measureText(label)
        base_y = _baseline(font, y_base - LETTER_OFFSET * k)
        # 暗色 casing：亮天空/雪原下 12px 白字才不会糊成一片（压暗态不加：否则比字本身还重）
        if not dim:
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                canvas.drawString(label, x - lw * 0.5 + ox * reach, base_y + oy * reach,
                                  font, casing_paint)
        canvas.drawString(label, x - lw * 0.5, base_y, font, letter_paint)


def _diamond_path(x: float, y: float, half: float) -> skia.Path:
    path = skia.Path()
    path.moveTo(x, y - half)
    path.lineTo(x + half, y)
    path.lineTo(x, y + half)
    path.lineTo(x - half, y)
    path.close()
    return path


def _cap_xs(width: int, k: float) -> tuple[float, float]:
    """端帽的 x：基准线羽化结束处（line 到这里才是"实"的），左右对称。"""
    inset = EDGE_PAD * k + FADE_REF * k
    return inset, width - inset


def _draw_caps(canvas: skia.Canvas, width: int, k: float, y_base: float, alpha: float) -> None:
    """两端各一根 3×8px 竖线（青 α0.25）：带子有明确的起止，所以它不再"飘在空中"。"""
    if alpha <= 0.0:
        return
    cy = y_base + BASELINE_H * k * 0.5
    half_w = CAP_W * k * 0.5
    half_h = CAP_H * k * 0.5
    paint = skia.Paint(AntiAlias=True, Color=_argb(CYAN, alpha, gain=False))
    casing = skia.Paint(AntiAlias=True, Color=_argb(CASING, CAP_CASING_ALPHA, gain=False))
    pad = CAP_CASING * k
    for cx in _cap_xs(width, k):
        if cx < 0.0 or cx > width:
            continue
        # 亮天空/雪原上，α0.25 的青竖线单独放在白线外根本看不见 → 跟字母一样给 1px casing
        canvas.drawRect(skia.Rect.MakeLTRB(cx - half_w - pad, cy - half_h - pad,
                                           cx + half_w + pad, cy + half_h + pad), casing)
        canvas.drawRect(skia.Rect.MakeLTRB(cx - half_w, cy - half_h,
                                           cx + half_w, cy + half_h), paint)


def _draw_anchor_ring(canvas: skia.Canvas, width: int, height: int, k: float,
                      y_base: float) -> None:
    """中心锚点环：12px 半径 / 0.8px / α0.18（+ 一层很淡的暗 casing）。

    画在方位字母**之前**：环从字母背后穿过，而不是在 N 的竖笔上糊一道青色。
    作用不是"看得见"，是给中心加第二层视觉重量，让整条带不飘。
    """
    cx = width * 0.5
    cy = y_base + BASELINE_H * k * 0.5
    radius = ANCHOR_R * k
    if radius <= 0.0:
        return
    canvas.drawCircle(cx, cy, radius,
                      skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                 StrokeWidth=max(0.8, ANCHOR_STROKE * k + ANCHOR_CASING * k),
                                 Color=_argb(CASING, ANCHOR_CASING_ALPHA, gain=False)))
    canvas.drawCircle(cx, cy, radius,
                      skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                 StrokeWidth=max(0.8, ANCHOR_STROKE * k),
                                 Color=_argb(CYAN, ANCHOR_ALPHA, gain=False)))


def _static_layer(width: int, height: int, k: float, mode: str, yaw: float,
                  anchor: bool = False) -> np.ndarray:
    """衬底 + 基准线 + 端帽 + 刻度 + 方位字母（完成态换成双环）。逐帧直接 memcpy。

    anchor=True（导航态）时中心再叠一个锚点环；它属于静态层，逐帧零成本。
    """
    key = (width, height, round(k, 4), mode, bool(anchor), round(yaw % 360.0, 1))
    cached = _STATIC_CACHE.get(key)
    if cached is not None:
        return cached

    layer = np.zeros((height, width, 4), np.uint8)
    y_base = _y_base(height)
    dim = mode == "dim"
    canvas = _surface(width, height, layer).getCanvas()
    left, right = EDGE_PAD * k, width - EDGE_PAD * k
    fade = max(1.0, FADE_REF * k)
    span_px = max(1.0, right - left)

    def fade_paint(peak: float):
        paint = skia.Paint(AntiAlias=True)
        paint.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(left, 0.0), skia.Point(right, 0.0)],
            [_argb(WHITE, 0.0, gain=False), _argb(WHITE, peak, gain=False),
             _argb(WHITE, peak, gain=False), _argb(WHITE, 0.0, gain=False)],
            [0.0, min(0.45, fade / span_px), max(0.55, 1.0 - fade / span_px), 1.0]))
        return paint

    if mode == "complete":
        # 完成态：静态层只有衬底 + 底衬 + 端帽 + 中心 8px 双环；细线逐帧扫（见 _draw_complete）。
        y = y_base + BASELINE_H * 0.5 * k
        _paint_underlay(layer, width, height, k, y_base, 0.55)
        canvas.drawRect(skia.Rect.MakeLTRB(left, y - 2.6 * k, right, y + 2.6 * k),
                        fade_paint(BACKING_ALPHA * 0.85))
        _draw_caps(canvas, width, k, y_base, CAP_ALPHA * 0.8)
        cx = width * 0.5
        rings = ((COMPLETE_RING_OUT * 0.5 * k, max(0.9, 1.0 * k), COMPLETE_RING_OUT_A),
                 (COMPLETE_RING_IN * 0.5 * k, max(0.9, 1.0 * k), COMPLETE_RING_IN_A))
        # 外环给一圈暗 casing：亮天空/雪原上 8px 金环才不糊（**只外扩 1.2px**，别把内环糊上）
        canvas.drawCircle(cx, y, rings[0][0],
                          skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                     StrokeWidth=rings[0][1] + 1.2 * k,
                                     Color=_argb(CASING, 0.45, gain=False)))
        for radius, stroke, alpha in rings:
            canvas.drawCircle(cx, y, radius,
                              skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                         StrokeWidth=stroke,
                                         Color=_argb(GOLD, alpha, gain=False)))
        if len(_STATIC_CACHE) >= 12:
            _STATIC_CACHE.clear()
        _STATIC_CACHE[key] = layer
        return layer

    _paint_underlay(layer, width, height, k, y_base, 0.45 if dim else 1.0)
    # 底衬：基准线上下各 2px 的暗色带（不是边框，只是让白线在亮天空/雪原上仍然"有线"）
    pad = BACKING_PAD * k
    top_y = y_base - pad
    canvas.drawRect(skia.Rect.MakeLTRB(left, top_y, right,
                                       top_y + BASELINE_H * k + pad * 2.0),
                    fade_paint(BACKING_ALPHA * (0.5 if dim else 1.0)))
    line_alpha = DIM_ALPHA if dim else BASELINE_ALPHA
    paint = fade_paint(line_alpha)
    for i in range(2):
        y = y_base + i * BASELINE_LAYER_H * k
        canvas.drawRect(skia.Rect.MakeLTRB(left, y, right, y + BASELINE_LAYER_H * k), paint)

    _draw_caps(canvas, width, k, y_base, CAP_ALPHA * (0.5 if dim else 1.0))
    if anchor and not dim:
        _draw_anchor_ring(canvas, width, height, k, y_base)
    _draw_marks(canvas, width, height, k, y_base, dim, yaw)

    if len(_STATIC_CACHE) >= 12:
        _STATIC_CACHE.clear()
    _STATIC_CACHE[key] = layer
    return layer


# ---------------------------------------------------------------- 完成态细线（逐帧扫描）

def complete_phase(t: float) -> float:
    """完成态扫描的相位 0..1（周期 2s；t 非法/负数一律当 0）。"""
    value = _num(t) or 0.0
    return math.fmod(max(0.0, value), COMPLETE_SWEEP_PERIOD) / COMPLETE_SWEEP_PERIOD


_COMPLETE_GEOM: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _complete_geom(width: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """与 t 无关的部分（沿带的归一化坐标 u、两端羽化）按尺寸缓存，逐帧少十几次 numpy 调用。"""
    key = (int(width), round(float(k), 4))
    cached = _COMPLETE_GEOM.get(key)
    if cached is not None:
        return cached
    left = EDGE_PAD * k
    span = max(1.0, width - 2.0 * left)
    xs = np.arange(width, dtype=np.float32) + 0.5
    u = ((xs - left) / span).astype(np.float32)
    fade = max(1e-3, min(0.45, FADE_REF * k / span))
    ramp = np.clip(np.minimum(u, 1.0 - u) / fade, 0.0, 1.0).astype(np.float32)
    if len(_COMPLETE_GEOM) >= 8:
        _COMPLETE_GEOM.clear()
    _COMPLETE_GEOM[key] = (u, ramp)
    return u, ramp


def complete_profile(width: int, k: float, t: float) -> np.ndarray:
    """完成态细线的逐列 α 剖面（0..1）：基线 0.20，扫描窗口路过时抬到 0.45。

    纯函数（不碰画布），测试直接比对剖面：t=0 时窗口在带外 → 全带 0.20；
    t=period/2 时窗口在正中 → 中间最亮、两端仍是基线。
    """
    width = int(width)
    if width <= 0:
        return np.zeros((0,), np.float32)
    u, ramp = _complete_geom(width, k)
    # 相位 0 → 窗口完全在带外左侧；相位 1 → 完全在带外右侧（真正的"从左到右走一遍"）
    centre = complete_phase(t) * (1.0 + 2.0 * COMPLETE_SWEEP_SPAN) - COMPLETE_SWEEP_SPAN
    bump = np.subtract(u, centre)
    np.abs(bump, out=bump)
    np.divide(bump, COMPLETE_SWEEP_SPAN, out=bump)
    np.subtract(1.0, bump, out=bump)
    np.clip(bump, 0.0, 1.0, out=bump)
    bump *= bump * (3.0 - 2.0 * bump)                             # smoothstep：没有硬边
    bump *= (COMPLETE_LINE_PEAK - COMPLETE_LINE_A)
    bump += COMPLETE_LINE_A
    bump *= ramp
    return bump.astype(np.float32)


def _draw_complete(buf: np.ndarray, info: dict, t: float) -> None:
    """把扫描中的细线 over 合成到基准线那几行（全宽 ~2 行，成本可忽略）。"""
    k = info["scale"]
    height, width = buf.shape[:2]
    y_mid = info["y_base"] + BASELINE_H * k * 0.5
    h = max(1.0, COMPLETE_LINE_H * k)
    top = max(0, int(math.floor(y_mid - h * 0.5)))
    bottom = min(height, int(math.ceil(y_mid + h * 0.5)))
    if bottom <= top or width <= 0:
        return
    ys = np.arange(top, bottom, dtype=np.float32) + 0.5
    cov = h * 0.5 + 0.5 - np.abs(ys - y_mid)
    np.clip(cov, 0.0, 1.0, out=cov)
    prof = complete_profile(width, k, t)
    # 全程 float32：numpy 的 uint16 乘法没有 SIMD（实测 19k 元素要 96µs），float32 只要几 µs
    a = (cov[:, None] * prof[None, :])[..., None]
    seg = buf[top:bottom].astype(np.float32)
    out = seg * (1.0 - a)
    out += a * 255.0                     # 白色预乘：src = α·255
    np.clip(out, 0.0, 255.0, out=out)
    buf[top:bottom] = out.astype(np.uint8)


# ---------------------------------------------------------------- 中心游标（两个嵌套菱形）

_CURSOR_CACHE: dict[tuple, tuple[np.ndarray, int, int]] = {}


def _cursor_tile(level: int, k: float) -> tuple[np.ndarray, int, int]:
    """外 7px 菱形 α0.35 + 内 3px 菱形 α0.9（带暗 casing），level 0..CURSOR_STEPS 为呼吸档。

    返回 (贴图, dx, dy)：贴图左上角相对游标中心的偏移。
    """
    key = (int(level), round(k, 4))
    cached = _CURSOR_CACHE.get(key)
    if cached is not None:
        return cached
    breath = (level / float(CURSOR_STEPS)) * 2.0 - 1.0
    outer_a = max(0.0, min(1.0, CURSOR_OUTER_ALPHA + CURSOR_BREATH * breath))
    inner_a = max(0.0, min(1.0, CURSOR_INNER_ALPHA + CURSOR_BREATH * breath))

    half = CURSOR_OUTER * 0.5 * k
    ext = int(math.ceil(half + 2.0))
    size = ext * 2 + 1
    arr = np.zeros((size, size, 4), np.uint8)
    canvas = _surface(size, size, arr).getCanvas()
    canvas.clear(_CLEAR)
    cx = float(ext)

    canvas.drawPath(_diamond_path(cx, cx, half),
                    skia.Paint(AntiAlias=True, Color=_argb(CYAN, outer_a, gain=False)))
    inner_half = CURSOR_INNER * 0.5 * k
    path = _diamond_path(cx, cx, inner_half)
    canvas.drawPath(path, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                     StrokeWidth=max(1.0, 1.1 * k),
                                     StrokeJoin=skia.Paint.kRound_Join,
                                     Color=_argb(CASING, 0.85, gain=False)))
    canvas.drawPath(path, skia.Paint(AntiAlias=True,
                                     Color=_argb(WHITE, inner_a, gain=False)))

    tile, dx, dy = _crop(arr)
    if len(_CURSOR_CACHE) >= 48:
        _CURSOR_CACHE.clear()
    _CURSOR_CACHE[key] = (tile, dx, dy)
    return _CURSOR_CACHE[key]


def _draw_cursor(buf: np.ndarray, info: dict, t: float) -> None:
    cursor = info["cursor"]
    if cursor is None:
        return
    k = info["scale"]
    level = int(round((cursor_breath(t) * 0.5 + 0.5) * CURSOR_STEPS))
    tile, dx, dy = _cursor_tile(level, k)
    off = int(math.ceil(CURSOR_OUTER * 0.5 * k + 2.0))
    blit_premul(buf, tile, cursor["x"] - off + dx, cursor["y"] - off + dy, 1.0)


# ---------------------------------------------------------------- 引导（中心 → 箭头）

_GUIDE_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_GUIDE_BLOCK: dict[tuple, tuple[np.ndarray, int]] = {}


def _guide_base(length: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """尾迹 1px α0.05 → 头部 3px α0.70 的线性剖面（按长度/缩放缓存）。"""
    key = (length, round(k, 4))
    cached = _GUIDE_CACHE.get(key)
    if cached is not None:
        return cached
    n = length + 1
    t_lin = np.linspace(0.0, 1.0, n, dtype=np.float32)
    alpha = GUIDE_A_NEAR + (GUIDE_A_FAR - GUIDE_A_NEAR) * t_lin
    width = (GUIDE_W_NEAR + (GUIDE_W_FAR - GUIDE_W_NEAR) * t_lin) * k
    if len(_GUIDE_CACHE) >= 96:
        _GUIDE_CACHE.clear()
    _GUIDE_CACHE[key] = (alpha, width)
    return alpha, width


def flow_head(length: int, t: float, k: float) -> float:
    """流动高光的头部位置（列索引，可越界）：从中心（0）流向箭头（length）。"""
    span = max(8.0, GUIDE_FLOW_SPAN * k)
    phase = math.fmod(max(0.0, _num(t) or 0.0), GUIDE_FLOW_PERIOD) / GUIDE_FLOW_PERIOD
    return phase * (length + span) - span * 0.5


def _guide_block(base: np.ndarray, width: int, height: int, mode: str, y0: int, h: int,
                 lo: int, length: int, color: str, k: float, cy: float,
                 reverse: bool) -> np.ndarray:
    """把引导楔形 over 合成到基准线那一小块上，得到可以整块 memcpy 的预乘贴图。

    base 只用于取被覆盖的基准线像素（与 yaw 无关：这几行只有基线 + 衬底）。
    必须按真实列偏移 lo 取——基准线两端有 180px 羽化，取错地方会把羽化带搬进来。
    """
    key = (width, height, mode, y0, h, lo, length, color, round(k, 4), bool(reverse))
    cached = _GUIDE_BLOCK.get(key)
    if cached is not None:
        return cached

    alpha, wid = _guide_base(length, k)
    if reverse:                       # 箭头在左边：剖面要镜像，否则粗细/透明度反了
        alpha = alpha[::-1]
        wid = wid[::-1]
    ys = np.arange(y0, y0 + h, dtype=np.float32) + 0.5
    cov = np.clip(wid[None, :] * 0.5 + 0.5 - np.abs(ys[:, None] - cy), 0.0, 1.0)
    a16 = (np.clip(alpha[None, :] * cov, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint16)
    rgb = COLORS.get(color, CYAN)
    inv = 255 - a16
    src = np.empty((h, length + 1, 4), np.uint16)
    src[..., 0] = (rgb[2] * a16 + 127) // 255
    src[..., 1] = (rgb[1] * a16 + 127) // 255
    src[..., 2] = (rgb[0] * a16 + 127) // 255
    src[..., 3] = a16
    under = base[y0:y0 + h, lo:lo + length + 1].astype(np.uint16)
    out = src + ((under * inv[..., None]) >> 8)
    np.minimum(out, 255, out=out)
    block = out.astype(np.uint8)
    if len(_GUIDE_BLOCK) >= 64:
        _GUIDE_BLOCK.clear()
    _GUIDE_BLOCK[key] = block
    return block


def _draw_flow(buf: np.ndarray, lo: int, y0: int, h: int, length: int, t: float,
               color: str, k: float, cy: float, reverse: bool) -> None:
    """60px 流动高光：沿"中心 → 箭头"方向以 1.4s 周期扫过（α+0.18）。只碰窗口内几十列。"""
    span = max(8.0, GUIDE_FLOW_SPAN * k)
    head = flow_head(length, t, k)          # 剖面空间：0=中心，length=箭头
    if reverse:                             # 缓冲区列号与剖面空间反向
        head = length - head
    idx0 = max(0, int(math.floor(head - span * 0.5)))
    idx1 = min(length, int(math.ceil(head + span * 0.5)))
    if idx1 < idx0:
        return
    idx_i = np.arange(idx0, idx1 + 1)
    idx = idx_i.astype(np.float32)
    bump = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.clip((idx - head) / span + 0.5, 0.0, 1.0))
    _alpha, wid = _guide_base(length, k)
    prof = (length - idx_i) if reverse else idx_i
    ys = np.arange(y0, y0 + h, dtype=np.float32) + 0.5
    cov = np.clip(wid[prof][None, :] * 0.5 + 0.5 - np.abs(ys[:, None] - cy), 0.0, 1.0)
    a = GUIDE_FLOW_ALPHA * bump[None, :] * cov
    x0 = lo + idx0
    rgb = COLORS.get(color, CYAN)
    src = a[..., None] * np.array([rgb[2], rgb[1], rgb[0], 255], np.float32)
    area = buf[y0:y0 + h, x0:x0 + (idx1 - idx0) + 1].astype(np.float32)
    out = src + area * (1.0 - a[..., None])
    buf[y0:y0 + h, x0:x0 + (idx1 - idx0) + 1] = np.clip(out, 0.0, 255.0).astype(np.uint8)


def _draw_guide(buf: np.ndarray, info: dict, t: float) -> None:
    """中心 → 箭头的一段楔形高亮：越靠近箭头越粗越亮，中段有 60px 流动高光。"""
    guide = info["guide"]
    if guide is None:
        return
    k = info["scale"]
    xa, xb = guide["x0"], guide["x1"]
    lo = int(round(min(xa, xb)))
    hi = int(round(max(xa, xb)))
    length = hi - lo
    if length < 1:
        return
    height = buf.shape[0]
    # 楔形窗口以基准线中线为中心、按头部 5px 放宽：否则 5px 的头会被裁成基准线那么薄
    cy = info["y_base"] + BASELINE_H * k * 0.5
    y0 = max(0, int(math.floor(cy - GUIDE_W_FAR * k * 0.5 - 1.0)))
    h = max(1, int(math.ceil(cy + GUIDE_W_FAR * k * 0.5 + 1.0)) - y0)
    h = min(h, height - y0)
    if h < 1:
        return
    x_lo, x_hi = max(0, lo), min(buf.shape[1], lo + length + 1)
    y_lo, y_hi = max(0, y0), min(height, y0 + h)
    if x_hi <= x_lo or y_hi <= y_lo:
        return
    color = guide.get("color", "cyan")
    reverse = xb < xa
    block = _guide_block(buf, buf.shape[1], height, info["mode"], y0, h, lo, length, color,
                         k, cy, reverse)
    buf[y_lo:y_hi, x_lo:x_hi] = block[y_lo - y0:y_hi - y0, x_lo - lo:x_hi - lo]
    _draw_flow(buf, lo, y0, h, length, t, color, k, cy, reverse)


# ---------------------------------------------------------------- 路线箭头贴图

_ARROW_CACHE: dict[tuple, tuple[np.ndarray, int, int, tuple[np.ndarray, np.ndarray]]] = {}
_ARROW_LAST: dict[str, tuple] = {}


def _arrow_path(cx: float, ay: float, k: float) -> skia.Path:
    """18×26 路线箭头：前尖 60°、两侧内凹 6%、尾部开口的两段式（F1 赛道 / 死亡空间 locator）。"""
    w = ARROW_W * k
    h = ARROW_H * k
    half = w * 0.5
    shoulder_y = half / math.tan(math.radians(ARROW_TIP_DEG * 0.5))
    waist = half * (1.0 - ARROW_WAIST)
    top = ay - ARROW_TOP_GAP * k - h
    tail_y = top + h
    notch_y = tail_y - ARROW_TAIL * k
    ctrl_dx = ARROW_WAIST * w          # 侧边的内凹量（1.08px @ k=1）

    path = skia.Path()
    path.moveTo(cx, top)                                            # 前尖
    path.lineTo(cx + half, top + shoulder_y)                        # 右前锥边
    path.quadTo(cx + waist - ctrl_dx, top + (shoulder_y + h) * 0.5,  # 右侧内凹
                cx + waist, tail_y)
    path.lineTo(cx, notch_y)                                        # 尾部开口：右腿 → 缺口顶
    path.lineTo(cx - waist, tail_y)                                 # 缺口顶 → 左腿
    path.quadTo(cx - waist + ctrl_dx, top + (shoulder_y + h) * 0.5,  # 左侧内凹
                cx - half, top + shoulder_y)
    path.close()                                                    # 左前锥边 → 前尖
    return path


def _arrow_tile(px: int, color: str, rot: float, k: float):
    """把箭头（casing + 描边 + 内发光）预渲染成一张预乘贴图。

    缓存 key 的第一项就是量化后的整数像素 x —— 位置变化 <1px 时直接复用上一帧的 surface。
    返回 (贴图, dx, dy, ready)：贴图左上角相对锚点 (TILE_ANCHOR_X, TILE_ANCHOR_Y) 的偏移。
    """
    key = (int(px), color, round(rot, 1), round(k, 4))
    cached = _ARROW_CACHE.get(key)
    if cached is not None:
        return cached
    last = _ARROW_LAST.get("k")
    if last is not None and last[0] == key:
        return last[1]

    w, h = int(round(TILE_W * k)), int(round(TILE_H * k))
    arr = np.zeros((h, w, 4), np.uint8)
    canvas = _surface(w, h, arr).getCanvas()
    canvas.clear(_CLEAR)

    cx = TILE_ANCHOR_X * k
    ay = TILE_ANCHOR_Y * k
    path = _arrow_path(cx, ay, k)
    rgb = COLORS.get(color, CYAN)
    cy = ay - ARROW_TOP_GAP * k - ARROW_H * 0.5 * k

    canvas.save()
    if rot:
        canvas.rotate(rot, cx, cy)

    # 形体内填充：先压一层 casing 色，把背后的方位字母/地形盖掉（箭头始终是实心剪影）
    canvas.drawPath(path, skia.Paint(AntiAlias=True,
                                     Color=_argb(CASING, ARROW_BODY_ALPHA, gain=False)))
    canvas.drawPath(path, skia.Paint(AntiAlias=True,
                                     Color=_argb(rgb, ARROW_TINT_ALPHA, gain=False)))
    # casing：2px（1px 外 + 1px 内）
    canvas.drawPath(path, skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=(ARROW_STROKE + ARROW_CASING) * k, StrokeJoin=skia.Paint.kRound_Join,
        StrokeCap=skia.Paint.kRound_Cap, Color=_argb(CASING, ARROW_CASING_ALPHA, gain=False)))
    # 描边
    canvas.drawPath(path, skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=ARROW_STROKE * k,
        StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap,
        Color=_argb(rgb, 1.0, gain=False)))
    # 内发光：描边**之后**画，才落在描边内侧 1px 的环上（上半）：白 α0.30
    canvas.save()
    canvas.clipPath(path, skia.ClipOp.kIntersect, True)
    canvas.clipRect(skia.Rect.MakeLTRB(0.0, 0.0, float(w), cy), skia.ClipOp.kIntersect, True)
    canvas.drawPath(path, skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=(ARROW_STROKE + ARROW_GLOW_W * 2.0) * k,
        StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap,
        Color=_argb(WHITE, ARROW_GLOW_ALPHA, gain=False)))
    canvas.restore()
    # v4：下半也给 1px 白内高光——v3 只有上半，箭头看起来"亮一头、暗一头"
    canvas.save()
    canvas.clipPath(path, skia.ClipOp.kIntersect, True)
    canvas.clipRect(skia.Rect.MakeLTRB(0.0, cy, float(w), float(h)), skia.ClipOp.kIntersect, True)
    canvas.drawPath(path, skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=(ARROW_STROKE + ARROW_GLOW_LOW_W * 2.0) * k,
        StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap,
        Color=_argb(WHITE, ARROW_GLOW_LOW_ALPHA, gain=False)))
    canvas.restore()
    canvas.restore()

    tile, dx, dy = _crop(arr)
    entry = (tile, dx, dy, tile_ready(tile))
    if len(_ARROW_CACHE) >= 8:
        _ARROW_CACHE.clear()
    _ARROW_CACHE[key] = entry
    _ARROW_LAST["k"] = (key, entry)
    return entry


def _draw_arrow(buf: np.ndarray, info: dict) -> None:
    ind = info["indicator"]
    if ind is None:
        return
    k = info["scale"]
    tile, dx, dy, ready = _arrow_tile(ind["px"], ind["color"], ind["rot"], k)
    blit_premul(buf, tile, ind["x"] - TILE_ANCHOR_X * k + dx,
                info["y_base"] - TILE_ANCHOR_Y * k + dy, ind["alpha"], ready)


# ---------------------------------------------------------------- 偏离弧

_ARC_CACHE: dict[tuple, tuple[np.ndarray, int, int, int]] = {}


def _arc_tile(rel: float, k: float) -> tuple[np.ndarray, int, int, int]:
    """偏离弧：圆心在基准线下方、半径 40px、开口 30°，居中在 rel 方向。

    返回 (贴图, ext, dx, dy)：贴图左上角相对圆心-ext 的偏移。
    """
    key = (round(rel * 2.0) / 2.0, round(k, 4))
    cached = _ARC_CACHE.get(key)
    if cached is not None:
        return cached

    radius = ARC_RADIUS * k
    half_w = ARC_WIDTH * k * 0.5
    ext = int(math.ceil(radius + half_w + 2.0))
    size = ext * 2 + 1
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xs - ext, ys - ext
    r = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx))
    centre = -90.0 + rel
    diff = np.abs((ang - centre + 180.0) % 360.0 - 180.0)
    cover_r = np.clip(half_w + 0.5 - np.abs(r - radius), 0.0, 1.0)
    arc_px = max(0.5, ARC_SPAN * 0.5 * math.radians(1.0) * max(1.0, radius))
    cover_a = np.clip((ARC_SPAN * 0.5 - diff) / (ARC_SPAN * 0.5) * arc_px + 0.5, 0.0, 1.0)
    m = cover_r * cover_a * ARC_ALPHA
    tile = np.zeros((size, size, 4), np.uint8)
    tile[..., 0] = (ORANGE[2] * m).astype(np.uint8)
    tile[..., 1] = (ORANGE[1] * m).astype(np.uint8)
    tile[..., 2] = (ORANGE[0] * m).astype(np.uint8)
    tile[..., 3] = (255.0 * m).astype(np.uint8)
    tile, dx, dy = _crop(tile)
    if len(_ARC_CACHE) >= 128:
        _ARC_CACHE.clear()
    _ARC_CACHE[key] = (tile, ext, dx, dy)
    return _ARC_CACHE[key]


def _draw_arc(buf: np.ndarray, info: dict) -> None:
    arc = info["arc"]
    if arc is None:
        return
    k = info["scale"]
    tile, ext, dx, dy = _arc_tile(arc["rel"], k)
    blit_premul(buf, tile, info["x_center"] - ext + dx,
                info["y_base"] + arc_drop(arc["rel"]) * k - ext + dy, 1.0)


# ---------------------------------------------------------------- 逐帧

def _render(g: Guidance, width: int, height: int, t: float,
            scale: float | None, yaw: float | None) -> np.ndarray:
    phase = _phase_of(g)
    if phase is Phase.PAUSED:
        return np.zeros((height, width, 4), np.uint8)

    k = _scale(width, height, scale)
    rel = None
    if phase is Phase.NAVIGATING:
        raw = _num(getattr(g, "rel", None))
        if raw is not None:
            rel = track_rel(width, height, raw, t)
        else:
            _TRACK.pop((int(width), int(height)), None)
    else:
        _TRACK.pop((int(width), int(height)), None)

    info = layout(g, width, height, scale=scale, display_rel=rel)
    yaw_deg = 0.0 if yaw is None else (_num(yaw) or 0.0) % 360.0
    static = _static_layer(width, height, k, info["mode"], yaw_deg,
                           info["indicator"] is not None)
    buf = np.empty_like(static)
    np.copyto(buf, static)          # 比 ndarray.copy() 少一次大块新页分配（0.33ms -> 0.03ms）

    if info["mode"] == "complete":
        _draw_complete(buf, info, t)
    _draw_guide(buf, info, t)
    _draw_cursor(buf, info, t)
    _draw_arc(buf, info)
    _draw_arrow(buf, info)
    return buf


def render(g: Guidance, width: int, height: int, t: float, *,
           scale: float | None = None, yaw: float | None = None) -> np.ndarray:
    """绘制一帧罗盘带到新的 BGRA(预乘) 缓冲。t 为秒，驱动流动高光与游标呼吸。

    yaw 可选：给出时方位字母/刻度按真实朝向落位；缺省以"正前 = 0°"为锚。
    任何异常都退化为全透明缓冲，保证主循环不受影响。
    """
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        return np.zeros((1, 1, 4), np.uint8)
    if width < 48 or height < 24:
        return np.zeros((max(0, height), max(0, width), 4), np.uint8)
    try:
        return _render(g, width, height, float(t), scale, yaw)
    except Exception:
        return np.zeros((height, width, 4), np.uint8)