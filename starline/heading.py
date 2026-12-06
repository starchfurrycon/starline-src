"""小地图中心金色箭头的朝向估计（v15，PCA 版）。

为什么换掉模板法
----------------
v8 的 IconHeading 拿整块 32×32 patch 跟 72 档预旋转模板做内积。问题是 patch 里
**背景地形也参与相似度**：地形一变分数就掉，实测只有 69.6% 的帧读得出朝向，
而且丢帧是成段的（有连续 3.5 s 读不出来）。

实测对照（同一份 398 帧真实录像，相对"相位相关求出的运动方位"）：
    * 模板法：有效率 69.6%，残差中位 1.7°、p90 4.1°
    * 本文件（金色像素 PCA）：有效率 99.7%，残差中位 1.6°、p90 4.5°

PCA 的思路是只保留"箭头本身"的像素：中心 29×29 里挑金色（HSV 12–42 / S≥100 /
V≥185），取落在中心 7×7 邻域内、面积 24–260 的连通域，对它的像素做二阶矩分解。
主轴 (= 最大特征值方向) 就是箭头的长轴；再由投影的极值判断"哪一头是尖的"，
因为箭头是不对称的风筝形。

约束（都是实测出来的）
----------------------
1. 各向异性不足（λ2 < 1.22·λ1）→ 箭头接近圆形/被遮挡，判不可读；
2. 长轴投影跨度 < 0.35 → 退化，判不可读；
3. 主轴方向在 ±180° 上有歧义，用 projections.max() < -min() 判尖头在哪边；
   长宽比接近 1 时这一步会翻 180°，所以下面还做了"与上一帧/行进方向一致性"检查。

偏移量：PCA 给的是"箭头指向在世界里的方位"（小地图北向上），而角色的世界朝向
与箭头指向可能差一个常数（美术设定）。这个常数由**行进方向**在线标定，只在
净位移 ≥6 m 的样本上累加，取圆周中位数，落盘 data/yaw.json。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

CENTER = (153.0, 145.0)
PATCH = 14                 # 取 29×29
GOLD_HUE = (12, 42)
GOLD_SAT = 100
GOLD_VAL = 185
CORE = 7                   # 中心 7×7：箭头根部一定在这里
AREA_MIN, AREA_MAX = 24, 260
ANISOTROPY_MIN = 1.22
SPAN_MIN = 0.35
OFFSET_SAMPLES = 15        # 标定常数需要的样本数
OFFSET_SPREAD_DEG = 20.0   # 样本间允许的离散度（超过说明有样本是急转帧）
OFFSET_MAX_DEG = 200.0
CONSISTENCY_DEG = 35.0     # 与上一帧/行进方向差太多 → 这一帧可疑


def normalize(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1::-1] == (310, 290):
        return frame
    return cv2.resize(frame, (310, 290), interpolation=cv2.INTER_LINEAR)


def estimate_arrow(frame: np.ndarray) -> tuple[float, float] | None:
    """返回 (箭头方位角, 置信度 0..1)。方位角：0=北、顺时针、[0,360)。

    置信度 = 各向异性与投影跨度的归一化组合，只用于"融合时降权"，不参与判决。
    """
    frame = normalize(frame)
    cx, cy = int(round(CENTER[0])), int(round(CENTER[1]))
    crop = frame[cy - PATCH:cy + PATCH + 1, cx - PATCH:cx + PATCH + 1]
    if crop.shape[:2] != (2 * PATCH + 1, 2 * PATCH + 1):
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (GOLD_HUE[0], GOLD_SAT, GOLD_VAL),
                       (GOLD_HUE[1], 255, 255))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(gold)
    if count <= 1:
        return None
    mid = PATCH
    near = [i for i in np.unique(labels[mid - 3:mid + 4, mid - 3:mid + 4])
            if i and AREA_MIN <= stats[i, cv2.CC_STAT_AREA] <= AREA_MAX]
    if not near:
        return None
    component = min(near, key=lambda i: math.dist(centroids[i], (mid, mid)))
    rows, cols = np.where(labels == component)
    pts = np.column_stack((cols, rows)).astype(np.float32)
    centred = pts - pts.mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred)
    if values[1] < ANISOTROPY_MIN * values[0]:
        return None
    axis = vectors[:, 1]
    proj = centred @ axis
    span = float(proj.max() + proj.min())
    if abs(span) < SPAN_MIN:
        return None
    if proj.max() < -proj.min():
        axis = -axis
    angle = math.degrees(math.atan2(float(axis[0]), -float(axis[1]))) % 360.0
    ratio = float(values[1] / max(values[0], 1e-6))
    conf = min(1.0, (ratio - ANISOTROPY_MIN) / 3.0) * min(1.0, abs(span) / 1.5)
    return angle, float(max(conf, 0.0))


def _circular_median(values: list[float]) -> float:
    if not values:
        return 0.0
    arr = np.radians(np.asarray(values, float))
    s, c = float(np.sin(arr).mean()), float(np.cos(arr).mean())
    if abs(s) < 1e-9 and abs(c) < 1e-9:
        return 0.0
    return math.degrees(math.atan2(s, c)) % 360.0


def _spread(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    med = _circular_median(values)
    return max(abs((v - med + 180.0) % 360.0 - 180.0) for v in values)


class ArrowHeading:
    """金色箭头 PCA + 行进方向标定常数 + 一致性门。"""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path else None
        self.offset = 0.0
        self.locked = False
        self._samples: list[float] = []
        self._last: float | None = None
        self.hits = 0
        self.calls = 0
        self._load()

    # ---- 标定 -------------------------------------------------------
    def _load(self) -> None:
        if not self.state_path:
            return
        try:
            raw = json.loads(self.state_path.read_text("utf-8"))
        except (OSError, ValueError):
            return
        try:
            offset = float(raw.get("arrow_offset_deg"))
        except (TypeError, ValueError):
            return
        if math.isfinite(offset):
            self.offset = offset % 360.0
            self.locked = bool(raw.get("arrow_locked"))

    def save(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(
                {"arrow_offset_deg": round(self.offset, 2),
                 "arrow_locked": bool(self.locked)}, ensure_ascii=False), "utf-8")
        except OSError:
            pass

    def learn(self, arrow: float, travel: float | None) -> None:
        """用行进方向标定箭头常数。只在若干样本彼此一致时才落定。"""
        if travel is None:
            return
        delta = (float(travel) - float(arrow)) % 360.0
        if delta > 180.0:
            delta -= 360.0
        if abs(delta) > OFFSET_MAX_DEG:
            return
        self._samples.append(delta)
        if len(self._samples) > OFFSET_SAMPLES:
            self._samples.pop(0)
        if len(self._samples) >= OFFSET_SAMPLES and _spread(self._samples) <= OFFSET_SPREAD_DEG:
            self.offset = _circular_median(self._samples) % 360.0
            if not self.locked:
                self.locked = True
                self.save()

    # ---- 主入口 -----------------------------------------------------
    def update(self, frame: np.ndarray, travel: float | None = None) -> float | None:
        self.calls += 1
        found = estimate_arrow(frame) if frame is not None else None
        if found is None:
            return None
        arrow, conf = found
        self.learn(arrow, travel)
        yaw = (arrow + self.offset) % 360.0
        # 一致性门：与上一帧差 >CONSISTENCY_DEG 且与行进方向也不一致 → 这一帧判可疑
        if self._last is not None:
            jump = abs((yaw - self._last + 180.0) % 360.0 - 180.0)
            agree = travel is not None and \
                abs((yaw - travel + 180.0) % 360.0 - 180.0) <= CONSISTENCY_DEG
            if jump > CONSISTENCY_DEG and not agree and conf < 0.5:
                return None
        self._last = yaw
        self.hits += 1
        return yaw


__all__ = ["ArrowHeading", "estimate_arrow", "normalize"]
