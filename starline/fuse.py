"""位置滤波：纯观测的常速度卡尔曼。

为什么是这样
------------
位置信息只有一个来源：**小地图匹配**。没有键位、没有速度模型、没有航位推算。
玩家的移动速度区间太大（走 / 跑 / 冲刺 / 坐骑），任何从按键推速度的做法都要额外
标定、还会在换坐骑时突然失效。小地图已经直接给出位置，就没必要绕这一圈。

模型
----
    状态   [x, y, vx, vy]          常速度（CV）
    预测   x += vx·dt, y += vy·dt   ← v 是估出来的，不是按键给的
    观测   [x, y] ← 小地图匹配结果

好处：静止时 v→0，位置纹丝不动；移动时 v 由观测估出来，能补偿帧间延迟；
换速度模型这种事再也不存在了。
"""
from __future__ import annotations

import math

import numpy as np

SIGMA_FIX = 0.75            # 小地图观测的 1σ（米）
SIGMA_FIX_WEAK = 2.2        # 低分匹配
SIGMA_ACC = 2.5             # 加速度噪声（m/s²）：人体/坐骑的加速度上限量级
GATE_MIN_M = 4.0            # 新息门限下限（米）
GATE_SIGMA_K = 4.0          # 新息门限 = K·√(P_pos)，挡住别名跳
TELEPORT_M = 220.0          # 单跳超过它按传送处理
TELEPORT_CONFIRM = 3
REJECT_HOLD_S = 1.5         # 连续被挡这么久才放大协方差（真跟丢）


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class Fuser:
    """四状态 CV 卡尔曼。纯数值、可重放、无 IO。"""

    def __init__(self, *, sigma_fix: float = SIGMA_FIX) -> None:
        self.sigma_fix = float(sigma_fix)
        self.reset()

    # ---------------------------------------------------------------- 生命周期
    def reset(self) -> None:
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0
        self.anchored = False
        self._P = np.eye(4, dtype=float) * 1.0e6
        self._t: float | None = None
        self._reject_since: float | None = None
        self._pending: tuple[float, float] | None = None
        self._pending_n = 0
        self.state = "boot"
        self.held = False

    def anchor(self, x: float, y: float, sigma: float = 0.5, **_legacy) -> None:
        """落锚：位置已知，速度未知但被约束在合理范围。"""
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self.x, self.y = float(x), float(y)
        self.vx = self.vy = 0.0
        var = max(float(sigma), 0.05) ** 2
        self._P = np.diag([var, var, 9.0, 9.0]).astype(float)  # 速度先验 σ=3 m/s
        self.anchored = True
        self.state = "anchored"
        self._pending = None
        self._pending_n = 0
        self._reject_since = None

    # ---------------------------------------------------------------- 预测
    def predict(self, now: float, _heading: float | None = None,
                _speed: float | None = None, dt: float | None = None) -> None:
        """常速度推进。heading/speed 参数只为兼容旧调用，不参与计算。"""
        if self._t is None:
            self._t = float(now)
            return
        step = float(now) - self._t if dt is None else float(dt)
        if step <= 0.0:
            step = float(now) - self._t
        if step <= 0.0:
            self._t = float(now)
            return
        step = min(step, 0.35)
        self._t = float(now)
        if not self.anchored:
            return
        self.x += self.vx * step
        self.y += self.vy * step
        F = np.eye(4, dtype=float)
        F[0, 2] = F[1, 3] = step
        q = SIGMA_ACC ** 2
        Q = np.diag([0.25 * q * step ** 3, 0.25 * q * step ** 3,
                     q * step, q * step]).astype(float)
        self._P = F @ self._P @ F.T + Q

    # ---------------------------------------------------------------- 观测
    def observe_pos(self, x: float | None, y: float | None,
                    sigma: float | None = None, now: float | None = None) -> bool:
        self.held = True
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            return False
        x, y = float(x), float(y)
        if not self.anchored:
            self.anchor(x, y, sigma or self.sigma_fix)
            return True

        dx, dy = x - self.x, y - self.y
        dist = math.hypot(dx, dy)
        if dist > TELEPORT_M:
            if self._pending is not None and math.hypot(
                    x - self._pending[0], y - self._pending[1]) <= TELEPORT_M * 0.5:
                self._pending_n += 1
            else:
                self._pending_n = 1
            self._pending = (x, y)
            if self._pending_n >= TELEPORT_CONFIRM:
                self.anchor(x, y, (sigma or self.sigma_fix) * 2.0)
                self.state = "reloc"
                return True
            return False
        self._pending = None
        self._pending_n = 0

        # 门限 = 4σ（σ 是位置不确定度），挡住小地图在相似地块间的 8m 别名跳
        sigma_pos = math.sqrt(max(self._P[0, 0] + self._P[1, 1], 0.0) * 0.5)
        gate = max(GATE_MIN_M, GATE_SIGMA_K * sigma_pos)
        if dist > gate:
            if self._reject_since is None:
                self._reject_since = float(now) if now is not None else 0.0
            elif float(now or 0.0) - self._reject_since > REJECT_HOLD_S:
                self._P = self._P * 9.0 + np.eye(4) * 9.0
                self._reject_since = float(now or 0.0)
            return False
        self._reject_since = None

        r = max(float(sigma if sigma is not None else self.sigma_fix), 0.05) ** 2
        H = np.zeros((2, 4), dtype=float)
        H[0, 0] = H[1, 1] = 1.0
        R = np.eye(2, dtype=float) * r
        S = H @ self._P @ H.T + R
        K = self._P @ H.T @ np.linalg.inv(S)
        z = np.array([dx, dy], dtype=float)
        delta = K @ z
        self.x += float(delta[0])
        self.y += float(delta[1])
        self.vx += float(delta[2])
        self.vy += float(delta[3])
        self._P = (np.eye(4) - K @ H) @ self._P
        self._P = 0.5 * (self._P + self._P.T)        # 强制对称，防数值漂移
        self.state = "tracking"
        self.held = False
        return True

    # ---------------------------------------------------------------- 输出
    @property
    def sigma(self) -> float:
        return math.sqrt(max((self._P[0, 0] + self._P[1, 1]) * 0.5, 0.0))

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

__all__ = ["Fuser", "wrap180", "SIGMA_FIX", "SIGMA_FIX_WEAK"]