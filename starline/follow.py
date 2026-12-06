"""固定路线跟随：v15 的导航核心（替代 nav.RouteNavigation 的指引部分）。

一句话
------
路线不动，只有「胡萝卜点」动；偏航交给滞回状态机，不走重规划。

为什么 v14 的导航会跳
--------------------
把线上现象拆开看，三个来源叠在一起：

1. 重规划：偏离 >50m 或持续 10s，RouteNavigation.needs_rebuild 触发后台 CETSP，
   然后 set_route 换一条新折线。新旧折线在玩家附近并不重合，于是同一帧里小地图
   叠层、进度百分比、罗盘目标点同时换成另一条线。
2. 公式切换：走廊内「起点 = 投影点」、走廊外「起点 = 玩家位置」。跨过阈值的瞬间，
   方位角从「沿路线」突变到「回路线」，两边还各自带不同的噪声特性。
3. 全局最近点：窗口内找不到就全局扫最近点。环线自相交时两条分支一样近，进度会甩到
   另一条分支上——叠图和罗盘一起跳。

v15 的对应做法
--------------
1. 路线是 FixedRoute（routefix.py），运行期只读；needs_rebuild 永远 False。
2. 只有一个公式：玩家位置 → 胡萝卜点的方位角。胡萝卜点位置随状态变（沿路线前视点
   或回归点），公式不变，所以没有「换算法」造成的阶跃。
3. 投影永远带窗口：[s-18m, s+110m]。窗口里找不到才回退全局，而且全局也只在
   「距离同样近」的候选里挑弧长离当前进度最近的那个（自相交环线不再甩分支）。

状态机（滞回）
--------------
    ON_ROUTE  --(偏差 >20m 连续 0.8s，或偏差 >50m 立刻)-->  OFF_ROUTE
    OFF_ROUTE --(偏差 <11m 连续 0.5s)-->  ON_ROUTE（进度在这里对齐到脚下）

* **闭环单向**：s 只增不减，单帧最多前进 v·dt·2.5 + 4 m；逆着环线走不产生任何进度
  （"倒着绕也能跑完一圈"这种事不存在），前视点永远是 (s + reach) % 全长。
* **回归点 = 你偏航的地方**：进入 OFF_ROUTE 的那一刻把弧长钉在脚下（不再 +16 m 提前量），
  之后只跟着玩家在环线上**往前**的投影走——不提前、不后退。
* **偏离期间投影被锁在回归点附近的走廊里**（−30 m … +60 m）。闭环上"就近的另一条腿"
  因此进不了候选集：纠正不会跑到相邻的之后/之前那段路线上。
* **偏离期间进度冻结**（s 不动），绕路不刷里程；回归那一帧一次对齐（单次上限 120 m）。
* 走不到的位置（单帧弧长跳变 > v·dt·2.5 + 4 m）要连续 3 帧才认作真传送/重定位，
  免得投影偶尔锁到别的腿上时进度被"隔空拖走"。
* 传送（单帧位移 >120m）单独处理：直接全局重投影并接受新进度。
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from .guidance import Guidance, Phase
from .pose import Pose
from . import routefix

# ---------------------------------------------------------------- 参数
TO_START_M = 45.0        # 距路线起点超过它：先导航到起点（单向路线没有"任意段切入"）
LOOKAHEAD_M = 20.0            # 基础前视距离
LOOKAHEAD_GAIN = 1.4          # 每 m/s 追加
LOOKAHEAD_MIN = 14.0
LOOKAHEAD_MAX = 70.0
CARROT_FLOOR_M = 9.0          # 胡萝卜点离玩家至少这么远（否则方位角被位置噪声放大）

BACK_WINDOW_M = 18.0          # 投影窗口往回多少米
AHEAD_WINDOW_M = 110.0        # 投影窗口往前多少米
GLOBAL_TOL_M = 6.0            # 全局回找时「同样近」的容差

# 偏离期间：投影只允许在回归点附近这条走廊里找（闭环自相交/并行段不再吸走投影）
REJOIN_BACK_M = 30.0
REJOIN_AHEAD_M = 60.0
REJOIN_SNAP_M = 120.0         # 回归瞬间最多一次性对齐多少米（防止抄近路白吃进度）
JUMP_CONFIRM = 3              # 连续多少帧"走不到的位置"才认作真传送/重定位

S_TAU = 0.30                  # 进度平滑
OFF_ENTER_M = 20.0            # 进入偏离判定（米）
OFF_ENTER_S = 0.8
OFF_HARD_M = 50.0             # 无条件偏离
OFF_EXIT_M = 11.0             # 回到路线判定（米）
OFF_EXIT_S = 0.5

TELEPORT_M = 120.0            # 单帧位移超过即视为传送
ARRIVE_M = 10.0               # 终点判定半径（只对开放路线）

REL_DEADZONE = 1.0            # 罗盘死区（度）
REL_HYST = 0.6
REL_TAU = 0.55
REL_FAST_DEG = 8.0
REL_FAST_TAU = 0.15
YAW_TAU = 0.30
HOLD_S = 2.0                  # 丢失定位时保持上一帧方向多久

SLICE_STEP_M = 4.0            # 小地图叠层的取样步长


def _wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def _bearing(x: float, y: float, tx: float, ty: float) -> float:
    """从 (x,y) 指到 (tx,ty) 的方位角：0=北、顺时针、[0,360)。"""
    return math.degrees(math.atan2(float(tx) - x, float(ty) - y)) % 360.0


class Follow:
    """沿一条固定路线给出罗盘指引。每帧 update(pose, now) 返回 Guidance。"""

    def __init__(self, region: str = "", route: Any = None, *,
                 lookahead_m: float | None = None) -> None:
        self.region = str(region or "")
        self.lookahead_m = float(lookahead_m) if lookahead_m else 0.0
        self._route: routefix.FixedRoute | None = None
        self._pts: np.ndarray | None = None
        self._cum: np.ndarray | None = None
        self._seg = -1
        self._s = 0.0
        self._dev = math.inf
        self._state = "on"
        self._off_since: float | None = None
        self._off_at: float | None = None
        self._off_base: float | None = None     # 这次偏离的基准弧长（回归时判"是不是真前进"）
        self._on_since: float | None = None
        self._s_rejoin: float | None = None
        self._rel: float | None = None
        self._rel_following = False
        self._yaw_s: float | None = None
        self._ts: float | None = None
        self._t0: float | None = None
        self._pos: tuple[float, float] | None = None
        self._last_good: tuple[Guidance, float] | None = None
        self._travelled = 0.0
        self._jump_n = 0
        self._evid = 0.0                 # 偏离期间"确实往前走了多远"的证据（弧长）
        self._s_prev: float | None = None
        self._note = ""
        self._loop = False
        self._to_start = False
        self._armed = True
        if route is not None:
            self.set_route(route)

    # ------------------------------------------------------------ 公开面
    def set_route(self, route: Any) -> bool:
        """换一条路线。返回是否真的换了（同一条路线重复设置不重置进度）。"""
        fixed = routefix.as_fixed(self.region, route)
        if fixed is None:
            self._route = None
            self._pts = self._cum = None
            self._seg = -1
            return False
        if fixed is self._route:
            return False
        self._route = fixed
        self._loop = bool(fixed.loop)
        self._to_start = False
        # 单向路线：起点唯一。没到起点之前只在"去起点"，到了才真正开始跑。
        self._armed = bool(fixed.loop)
        self._pts, self._cum = fixed.arrays
        self._seg = -1                    # 首次用全局投影落点
        self._s = 0.0
        self._dev = math.inf
        self._state = "on"
        self._off_since = None
        self._on_since = None
        self._off_at = None
        self._off_base = None
        self._s_rejoin = None
        self._jump_n = 0
        self._note = "r%dpt/%.0fm" % (len(fixed.points), fixed.total_m)
        return True

    @property
    def route(self) -> routefix.FixedRoute | None:
        return self._route

    @property
    def needs_rebuild(self) -> bool:
        """兼容 v14 接口：固定路线永不重建。"""
        return False

    @property
    def state(self) -> str:
        return self._state

    @property
    def note(self) -> str:
        return self._note

    def deviation(self) -> float:
        return float(self._dev)

    def progress(self) -> float:
        """闭环按"一圈里走了多少"报进度（和从哪一段切入无关）。"""
        total = self._total()
        if total <= 0:
            return 0.0
        value = self._travelled if self._loop else self._s
        return min(max(value / total, 0.0), 1.0)

    def remaining(self) -> float:
        total = self._total()
        if self._loop:
            return max(total - self._travelled, 0.0)      # 闭环：还差多少米跑完一圈
        return max(total - self._s, 0.0)

    def travelled(self) -> float:
        return float(self._travelled)

    @property
    def armed(self) -> bool:
        """"已经在跑这条线"。闭环恒为 True；开放线要走到起点，或就地切入。"""
        return bool(self._armed)

    def start_point(self) -> tuple[float, float] | None:
        """开放线还没接上时的目标点（闭环用不到；小地图画直线用）。"""
        if self._route is None:
            return None
        try:
            return self._route.point(0.0)
        except Exception:                                  # noqa: BLE001
            return None

    def rejoin_point(self) -> tuple[float, float] | None:
        """偏离时「该回到路线的哪一点」（世界米）；在路线上时 None。"""
        if self._state == "on" or self._route is None or self._s_rejoin is None:
            return None
        return self._route.point(self._s_rejoin)

    def reset(self, region: str | None = None) -> None:
        if region:
            self.region = str(region)
        self._route = None
        self._pts = self._cum = None
        self._seg = -1
        self._s = 0.0
        self._dev = math.inf
        self._state = "on"
        self._off_since = self._on_since = self._off_at = None
        self._off_base = None
        self._s_rejoin = None
        self._rel = None
        self._rel_following = False
        self._yaw_s = None
        self._ts = None
        self._t0 = None
        self._pos = None
        self._last_good = None
        self._travelled = 0.0
        self._jump_n = 0
        self._evid = 0.0
        self._s_prev = None
        self._note = ""

    def slice_m(self, max_m: float = 150.0) -> tuple[tuple[float, float], ...]:
        """从当前进度往前切一段折线（小地图叠层用，单调、不跳）。"""
        route = self._route
        if route is None or self._pts is None or self._cum is None:
            return ()
        total = self._total()
        if total <= 0:
            return ()
        out: list[tuple[float, float]] = []
        if self._pos is not None:
            out.append((float(self._pos[0]), float(self._pos[1])))
        # 偏离时先给出"回归点"这一跳，再从回归点往后画：这样小地图上的金色射线
        # 与罗盘箭头指向同一个点（否则一个是投影点、一个是回归点，差 10-20°）。
        s = max(0.0, min(self._s, total))
        if self._state != "on" and self._s_rejoin is not None:
            s = max(s, min(float(self._s_rejoin), total))
            out.append(route.point(s))
        limit = max(8.0, float(max_m))
        travelled = 0.0
        while travelled <= limit:
            pt = route.point(s)
            if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > 0.5:
                out.append(pt)
            if not self._loop and s >= total:
                break
            if self._loop:
                s = (s + SLICE_STEP_M) % total      # 闭环：过了接缝继续画
                if travelled + SLICE_STEP_M > total:
                    break
            else:
                s = min(total, s + SLICE_STEP_M)
            travelled += SLICE_STEP_M
        return tuple(out)

    def path(self) -> tuple[tuple[float, float], ...]:
        """剩余路线（从投影点开始）。保留 v14 语义，供预览/验收使用。"""
        route = self._route
        if route is None or self._pts is None or self._cum is None:
            return ()
        total = self._total()
        if total <= 0:
            return ()
        out: list[tuple[float, float]] = [route.point(self._s)]
        s = self._s + routefix.STEP_M
        while s < total:
            out.append(route.point(s))
            s += routefix.STEP_M
        out.append(route.point(total))
        return tuple(out)

    # ------------------------------------------------------------ 主入口
    def update(self, pose: Pose, now: float) -> Guidance:
        try:
            return self._update(pose, now)
        except Exception as exc:                      # noqa: BLE001
            return self._blank("err:%s" % type(exc).__name__)

    # ------------------------------------------------------------ 内部
    def _total(self) -> float:
        if self._cum is None or len(self._cum) == 0:
            return 0.0
        return float(self._cum[-1])

    def _update(self, pose: Pose, now: float) -> Guidance:
        try:
            now = float(now)
        except (TypeError, ValueError):
            now = 0.0
        if not math.isfinite(now):
            now = 0.0
        dt = 1.0 / 60.0 if self._ts is None else min(max(now - self._ts, 1e-4), 0.5)
        self._ts = now
        if self._t0 is None:
            self._t0 = now

        if pose is None or not getattr(pose, "located", False):
            return self._hold(now, "no-pose")
        x, y = getattr(pose, "x", None), getattr(pose, "y", None)
        if x is None or y is None:
            return self._hold(now, "bad-pose")
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return self._hold(now, "bad-pose")

        route = self._route
        if route is None or self._pts is None or self._cum is None or len(self._pts) < 2:
            return self._blank("no-route")
        # 换地图不在这里处理：apfix 的 region 会逐帧抖动，单帧不符就重置会把导航
        # 打断。真正的换图由 app._guide 用"持续不符 8 秒"确认后重建 Follow。

        total = self._total()
        if total <= 0.0:
            return self._blank("degenerate-route")

        speed = self._speed(pose)
        prev = self._pos
        if prev is not None:
            step = math.hypot(x - prev[0], y - prev[1])
            if step >= TELEPORT_M:
                self._seg = -1                     # 传送：下一帧用全局投影重新落点
        self._pos = (x, y)

        fresh = self._seg < 0
        seg, t, dev, s_raw = self._project(x, y)
        self._seg = seg

        # 开放线路的兜底：人已经站在这条线上、却离它的"起点"很远，就地从脚下切入。
        # 不这么做的话会永远停在 READY（罗盘常驻偏航橙、小地图空白、进度 0），
        # 因为开放线的起点只能有一个，而玩家可能从任意一段开始跑。
        if (not self._armed and not self._loop and math.isfinite(dev)
                and dev <= OFF_EXIT_M):
            sx0, sy0 = route.point(0.0)
            if math.hypot(x - sx0, y - sy0) > TO_START_M * 4.0:
                self._armed = True
                self._s = s_raw
                self._state = "on"
                self._s_rejoin = None
                self._seg = -1
        if self._armed:
            self._dev = dev
            if fresh:
                self._teleport_to(s_raw)    # 传送/首次落点：位置直接跟随，不涨里程
            else:
                self._note_evidence(s_raw, dt, speed)
                if self._state == "on":
                    self._advance(s_raw, dt, speed)

        # ---- 还没到起点：只导航到起点（单向路线，起点唯一）----
        sx, sy = route.point(0.0)
        gap_start = math.hypot(x - sx, y - sy)
        if not self._armed and gap_start <= TO_START_M:
            self._armed = True                      # 到起点：从 0 开始跑
            self._s = 0.0
            self._seg = -1
            self._state = "on"
            self._s_rejoin = None
        self._to_start = not self._armed

        # ---- 滞回状态机 ----
        if self._armed:
            was = self._state
            self._switch(dev, now, s_raw)
            if self._state == "off":
                self._refresh_rejoin(s_raw)
            elif was == "off":
                self._snap_forward(s_raw)   # 刚回到路线：进度对齐到脚下（单向，不倒退）

        # ---- 胡萝卜点 ----
        carrot_s = 0.0 if self._to_start else self._carrot_s(speed)
        cx, cy = route.point(carrot_s)
        # 起点在「投影点」与「玩家位置」之间按偏差线性过渡：
        #   dev→0   用投影点：贴着路线走时方位角不吃位置噪声（静止时罗盘零抖动）
        #   dev≥20m 用玩家位置：偏出去以后箭头才真的指向路线，而不是「平行走」
        # 关键在"线性过渡"：它是连续的，所以没有 v14 那种跨阈值瞬间换公式的阶跃。
        px0, py0 = route.point(self._s)
        w = 1.0 if self._to_start else (
            0.0 if not math.isfinite(dev) else min(max(float(dev) / OFF_ENTER_M, 0.0), 1.0))
        ox = px0 + (x - px0) * w
        oy = py0 + (y - py0) * w
        dist_carrot = math.hypot(cx - ox, cy - oy)
        if dist_carrot < CARROT_FLOOR_M:
            far = min(total, carrot_s + CARROT_FLOOR_M)
            if far > carrot_s + 0.5:
                cx, cy = route.point(far)
                dist_carrot = math.hypot(cx - ox, cy - oy)
        if dist_carrot < 0.8:
            bearing = self._tangent(self._s)
        else:
            bearing = _bearing(ox, oy, cx, cy)

        rel_raw = _wrap180(bearing - self._yaw_used(pose, dt))
        rel = self._smooth_rel(rel_raw, dt, (now - (self._t0 or now)) < 0.6)

        dev_out = 0.0 if not math.isfinite(dev) else float(dev)
        if self._to_start:
            # 单向路线的"还没到起点"是独立相位 READY（罗盘金色指向起点、dist=到起点
            # 的距离）。guidance/hud/GUI 三处都按 READY 写好了，这里却发 NAVIGATING，
            # 于是那条链一直是死的：HUD 的金色分支、窗口的"前往起点 · N m"都不会出现。
            g = Guidance(
                phase=Phase.READY,
                rel=rel,
                dist=math.hypot(x - sx, y - sy),        # 到起点的直线距离
                deviation=dev_out,
                off_route=True,
                progress=0.0,
                eta=None,
                note="to-start:s%d:%s" % (int(self._s), self._note),
            )
            self._last_good = (g, now)
            return g
        g = Guidance(
            phase=Phase.NAVIGATING,
            rel=rel,
            dist=None,
            deviation=dev_out,
            off_route=self._state != "on",
            progress=self.progress(),
            eta=(self.remaining() / speed) if speed > 0 else None,
            note="%s:s%d:%s" % (self._state, int(self._s), self._note),
        )
        self._last_good = (g, now)
        return g

    # ---- 速度 / 朝向 ----
    @staticmethod
    def _speed(pose: Pose) -> float:
        try:
            v = float(getattr(pose, "speed", 0.0) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        if not math.isfinite(v) or v <= 0.0:
            return 6.0                             # 站着时按步行速度算前视距离
        return min(v, 25.0)

    def _yaw_used(self, pose: Pose, dt: float) -> float:
        """朝向入口。

        input  = 鼠标增量积分：本来就是零噪声的连续量，直接用（不再叠 EMA，避免拖影）
        travel = 行进方向：定位层已做限速平滑，直接用
        icon   = 小地图金色箭头：**逐帧**估计，帧间噪声 1~2°，必须在这里过一道轻 EMA，
                 否则罗盘会把箭头纹理的抖动当成玩家在转头
        """
        src = str(getattr(pose, "yaw_src", "vision"))
        if src in ("input", "travel"):
            try:
                y = float(pose.yaw) % 360.0
            except (TypeError, ValueError):
                y = 0.0
            if math.isfinite(y):
                self._yaw_s = y
                return y
        try:
            y = float(pose.yaw) % 360.0
        except (TypeError, ValueError):
            y = 0.0
        if not math.isfinite(y):
            y = 0.0
        if self._yaw_s is None:
            self._yaw_s = y
            return y
        a = 1.0 - math.exp(-dt / YAW_TAU) if YAW_TAU > 0 else 1.0
        self._yaw_s = (self._yaw_s + _wrap180(y - self._yaw_s) * a) % 360.0
        return self._yaw_s

    def _smooth_rel(self, rel_raw: float, dt: float, cold: bool = False) -> float:
        """三段式：死区冻结 / 常规 EMA / 真转向快速带。"""
        if self._rel is None:
            self._rel = rel_raw
            return rel_raw
        d = _wrap180(rel_raw - self._rel)
        ad = abs(d)
        if cold or ad >= REL_FAST_DEG:
            tau = REL_FAST_TAU
            self._rel_following = True
        elif ad >= (REL_DEADZONE if self._rel_following else REL_DEADZONE + REL_HYST):
            tau = REL_TAU
            self._rel_following = True
        else:
            self._rel_following = False
            return self._rel
        a = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
        self._rel = _wrap180(self._rel + d * a)
        return self._rel

    # ---- 投影 ----
    def _project(self, x: float, y: float) -> tuple[int, float, float, float]:
        """把玩家投影到路线走廊里的最近点，返回 (段号, 段内 t, 偏差, 弧长)。

        走廊（见 _corridor）：正常时 [s-18, s+110]，偏离时锁在回归点附近。
        这样闭环上"就近的另一条腿"永远进不了候选集——纠正不会跳到别的路段上去。
        """
        pts, cum = self._pts, self._cum
        assert pts is not None and cum is not None
        if self._seg < 0:
            # 首次落点 / 换路线 / 传送：全图找（同样近时按 anchor 取舍）
            k, t, dev = self._proj_global(x, y, anchor=None)
            return k, t, dev, self._s_of(k, t)
        s0, s1 = self._corridor()
        k, t, dev = self._proj_span(s0, s1, x, y)
        return k, t, dev, self._s_of(k, t)

    def _corridor(self) -> tuple[float, float]:
        """投影走廊的弧长区间。

        偏离时把走廊钉在回归点上：玩家绕到闭环对面的近路上去时，投影也不会
        被那条腿吸走（以前 >50m 就全图回找，一条 20m 外的另一段能把进度甩出去）。
        """
        if self._state != "on" and self._s_rejoin is not None:
            return self._s_rejoin - REJOIN_BACK_M, self._s_rejoin + REJOIN_AHEAD_M
        return self._s - BACK_WINDOW_M, self._s + AHEAD_WINDOW_M

    def _s_of(self, k: int, t: float) -> float:
        cum = self._cum
        assert cum is not None
        k = min(max(int(k), 0), len(cum) - 2)
        return float(cum[k]) + float(t) * float(cum[k + 1] - cum[k])

    def _seg_index(self, s0: float, s1: float) -> np.ndarray:
        """弧长区间 [s0, s1] 覆盖的段号（闭环环形取段，可跨接缝）。"""
        pts, cum = self._pts, self._cum
        assert pts is not None and cum is not None
        nseg = len(pts) - 1
        if not self._loop:
            lo = max(0, routefix.segment_at(cum, s0))
            hi = min(nseg, routefix.segment_at(cum, s1) + 1)
            return np.arange(lo, max(hi, lo + 1))
        total = float(cum[-1]) or 1.0
        if s1 - s0 >= total:
            return np.arange(nseg)
        a0, a1 = s0 % total, s1 % total
        lo = routefix.segment_at(cum, a0)
        hi = routefix.segment_at(cum, a1) + 1
        if a1 < a0:                                   # 跨接缝：接着数到再接回 0
            hi += nseg
        return (lo + np.arange(max(1, hi - lo))) % nseg

    def _proj_arrays(self, idx: np.ndarray, x: float, y: float):
        """对给定段号数组做投影，返回 (t, d) 两个数组。"""
        pts = self._pts
        assert pts is not None
        nseg = len(pts) - 1
        nxt = (idx + 1) % nseg if self._loop else np.minimum(idx + 1, nseg)
        a = pts[idx]
        ab = pts[nxt] - a
        den = np.einsum("ij,ij->i", ab, ab)
        den = np.where(den < 1e-12, 1e-12, den)
        ap = np.stack([float(x) - a[:, 0], float(y) - a[:, 1]], axis=1)
        t = np.clip(np.einsum("ij,ij->i", ap, ab) / den, 0.0, 1.0)
        d = np.hypot(a[:, 0] + ab[:, 0] * t - x, a[:, 1] + ab[:, 1] * t - y)
        return t, d

    def _proj_span(self, s0: float, s1: float, x: float,
                   y: float) -> tuple[int, float, float]:
        idx = self._seg_index(s0, s1)
        t, d = self._proj_arrays(idx, x, y)
        j = int(np.argmin(d))
        return int(idx[j]), float(t[j]), float(d[j])

    def _proj_global(self, x: float, y: float, *,
                     anchor: float | None) -> tuple[int, float, float]:
        """全图投影（只在首次落点 / 传送时用）。anchor 给出"同样近时挑哪一段"。"""
        pts, cum = self._pts, self._cum
        assert pts is not None and cum is not None
        idx = np.arange(len(pts) - 1)
        t, d = self._proj_arrays(idx, x, y)
        if anchor is None or not math.isfinite(float(anchor)):
            k = int(np.argmin(d))
            return int(idx[k]), float(t[k]), float(d[k])
        dmin = float(d.min())
        cand = np.nonzero(d <= dmin + GLOBAL_TOL_M)[0]
        if cand.size <= 1:
            k = int(np.argmin(d))
            return int(idx[k]), float(t[k]), float(d[k])
        s_cand = cum[cand] + t[cand] * (cum[cand + 1] - cum[cand])
        anchor = float(anchor)
        if self._loop:
            total = float(cum[-1]) or 1.0
            gap = np.abs(s_cand - anchor) % total
            gap = np.minimum(gap, total - gap)          # 闭环：跨接缝的距离也是距离
        else:
            gap = np.abs(s_cand - anchor)
        pick = int(cand[int(np.argmin(gap))])
        return int(idx[pick]), float(t[pick]), float(d[pick])

    def _note_evidence(self, s_raw: float, dt: float, speed: float) -> None:
        """累计"玩家确实顺着环线往前走了多少"（只认单帧走得通的量）。

        回归那一刻能不能吃里程，就看这份账：倒着绕一圈时每帧的弧长增量是负的，
        账上始终是 0 —— 于是位置跟得过去（人确实在那儿），但**里程不涨**，
        闭环反着走永远跑不完。
        """
        max_step = max(float(speed), 0.0) * dt * 2.5 + 4.0
        if self._s_prev is not None:
            step = self._forward_delta(s_raw, self._s_prev)
            # 只认"这一帧走得通"的前进量：走廊重新锚定、投影跳段造成的几十米突变
            # 不是走路，一分证据都不给（否则倒着绕圈也能攒出里程）。
            if 0.0 < step <= max_step:
                self._evid = min(self._evid + step, REJOIN_SNAP_M * 4.0)
        self._s_prev = s_raw

    def _teleport_to(self, s_raw: float) -> None:
        """传送 / 首次落点：位置直接跟随。**不涨里程**——传送不是走路。

        偏离期间被传送时，回归点也跟着挪到脚下（否则会指着传送前的地方）。
        """
        s = self._clamp_s(s_raw)
        self._s = s
        self._jump_n = 0
        self._evid = 0.0
        self._s_prev = s
        if self._state != "on":
            self._rejoin_to(s)
            self._off_base = s

    def _advance(self, s_raw: float, dt: float, speed: float) -> None:
        """沿路线推进：噪声不能把 s 甩出去；闭环按**环形**增量累计里程（单向）。"""
        total = self._total()
        s_raw = min(max(float(s_raw), 0.0), total)
        max_fwd = max(float(speed), 0.0) * dt * 2.5 + 4.0
        if self._loop and total > 0:
            delta = (s_raw - self._s) % total
            if delta > total * 0.5:
                delta -= total
            if delta <= 0.0:
                return                      # 逆着环线走：不产生进度（单向）
            if delta > max_fwd:
                self._jump_n += 1
                if self._jump_n < JUMP_CONFIRM:
                    return                  # 走不到的位置：先当"没动"，等确认
                delta = min(delta, REJOIN_SNAP_M)
            else:
                self._jump_n = 0
            self._travelled += delta
            self._s = (self._s + delta) % total
            return
        # 非闭环：进度只增不减（回退会让"剩余里程"变多，玩家最直接能看到的不稳）
        if s_raw <= self._s:
            return
        if s_raw - self._s > max_fwd:
            self._jump_n += 1
            if self._jump_n < JUMP_CONFIRM:
                return
            s_raw = self._s + min(s_raw - self._s, REJOIN_SNAP_M)
        else:
            self._jump_n = 0
        alpha = 1.0 - math.exp(-dt / S_TAU) if S_TAU > 0 else 1.0
        before = self._s
        self._s = min(max(self._s + (s_raw - self._s) * alpha, 0.0), total)
        if self._s > before:
            self._travelled += self._s - before

    def _switch(self, dev: float, now: float, s_raw: float) -> None:
        if not math.isfinite(dev):
            return
        if self._state == "on":
            self._on_since = None
            if dev > OFF_HARD_M:
                self._enter_off(s_raw)
                return
            if dev > OFF_ENTER_M:
                if self._off_since is None:
                    self._off_since = now
                    # 记下"刚发现偏了"的那一帧：回归点要钉在**偏航处**，
                    # 而不是 0.8s 宽限期结束时已经往前漂了好几米的位置。
                    self._off_at = s_raw
                elif now - self._off_since >= OFF_ENTER_S:
                    self._enter_off(self._off_at if self._off_at is not None else s_raw)
            else:
                self._off_since = None
        else:
            self._off_since = None
            if dev < OFF_EXIT_M:
                if self._on_since is None:
                    self._on_since = now
                elif now - self._on_since >= OFF_EXIT_S:
                    self._state = "on"
                    self._on_since = None
                    self._s_rejoin = None
                    self._jump_n = 0
            else:
                self._on_since = None

    def _enter_off(self, s_raw: float) -> None:
        """进入偏离：回归点钉在**偏航的那一刻**的弧长上（不提前，也不跟到下一段）。"""
        self._state = "off"
        self._off_since = None
        self._on_since = None
        self._off_at = None
        self._jump_n = 0
        self._rejoin_to(s_raw)
        self._off_base = self._s_rejoin

    def _clamp_s(self, s: float) -> float:
        total = self._total()
        s = min(max(float(s), 0.0), total)
        return s % total if (self._loop and total > 0) else s

    def _rejoin_to(self, s_raw: float) -> None:
        self._s_rejoin = self._clamp_s(s_raw)

    def _refresh_rejoin(self, s_raw: float) -> None:
        """偏离期间：回归点只跟着玩家在环线上**往前**的投影走。

        单向：往后退（含被投影拉到回归点后面）一律不动；也不会再加什么"提前量"，
        所以小地图的金色射线永远指回你偏航的那一段，而不是相邻的另一条腿。
        """
        if self._s_rejoin is None:
            self._rejoin_to(s_raw)
            return
        total = self._total()
        s_raw = self._clamp_s(s_raw)
        if self._loop and total > 0:
            step = (s_raw - self._s_rejoin) % total
            if step > total * 0.5:
                return                      # 其实是往后退：单向，不动
            self._s_rejoin = s_raw
            return
        self._s_rejoin = max(self._s_rejoin, s_raw)

    def _snap_forward(self, s_raw: float) -> None:
        """刚回到路线：把进度对齐到脚下。只许往前，单次上限 REJOIN_SNAP_M。

        "往前"是相对**偏航点**说的：倒着绕环线回来时投影会从接缝另一侧冒出来，
        弧长差看着像几百米前进，其实人是在退——这种一律不给里程。
        """
        total = self._total()
        if total <= 0:
            return
        s_raw = self._clamp_s(s_raw)
        delta = self._forward_delta(s_raw, self._s)
        if delta <= 0.0:
            return                          # 人还在身后：不许倒退
        # 里程只认"确实顺着环线往前走过"的那部分（_note_evidence 记的账），且单次有上限。
        # s 自己直接跟到脚下：导航参考点必须准，否则罗盘会指回上一个回归点。
        credit = min(delta, self._evid, REJOIN_SNAP_M)
        self._s = s_raw
        if credit > 0.0:
            self._travelled += credit
            self._evid = max(0.0, self._evid - credit)
        self._off_base = None

    def _forward_delta(self, a: float, b: float) -> float:
        """从弧长 b 到 a 的"前进量"：闭环取环形最短路，绕回去（倒着走）返回负数。"""
        total = self._total()
        if self._loop and total > 0:
            delta = (float(a) - float(b)) % total
            return delta - total if delta > total * 0.5 else delta
        return float(a) - float(b)

    def _carrot_s(self, speed: float) -> float:
        total = self._total()
        if self._state != "on" and self._s_rejoin is not None:
            return min(total, max(self._s_rejoin, 0.0))
        if self._to_start:
            return 0.0                      # 还没到起点：胡萝卜点就是起点本身
        reach = self.lookahead_m or (LOOKAHEAD_M + LOOKAHEAD_GAIN * max(speed, 0.0))
        reach = min(max(reach, LOOKAHEAD_MIN), LOOKAHEAD_MAX)
        if self._loop and total > 0:
            return (self._s + reach) % total        # 闭环：前视点可以越过接缝
        return min(total, self._s + reach)

    def _tangent(self, s: float) -> float:
        route = self._route
        if route is None:
            return 0.0
        total = self._total()
        reach = min(max(LOOKAHEAD_M * 0.5, 8.0), 20.0)
        ax, ay = route.point(s)
        ahead = (s + reach) % total if (self._loop and total > 0) else min(s + reach, total)
        bx, by = route.point(ahead)
        if math.hypot(bx - ax, by - ay) < 0.25:
            bx, by = ax, ay
            ax, ay = route.point(max(0.0, s - reach))
        if math.hypot(bx - ax, by - ay) < 0.25:
            return 0.0
        return _bearing(ax, ay, bx, by)

    # ---- 兜底 ----
    def _hold(self, now: float, note: str) -> Guidance:
        if self._last_good is not None:
            g, ts = self._last_good
            # 只在 [ts, ts+HOLD_S] 内粘滞；时钟回跳（now < ts）必须立刻当成"没有位姿"，
            # 否则差值恒为负 → 永远 hold 住一张过期指引（fuzz D-1）
            if ts <= now <= ts + HOLD_S:
                return dataclasses.replace(g, note="hold:%s" % note)
        return self._blank(note)

    def _blank(self, note: str = "") -> Guidance:
        return Guidance(phase=Phase.LOCATING, deviation=0.0,
                        progress=self.progress(), note=note or self._note)


__all__ = ["Follow", "ARRIVE_M", "OFF_ENTER_M", "OFF_EXIT_M", "OFF_HARD_M",
           "BACK_WINDOW_M", "AHEAD_WINDOW_M", "REJOIN_SNAP_M", "LOOKAHEAD_M"]
