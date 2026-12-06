"""小地图定位：APbetterMap 的匹配器与跟踪器移植（v15.1）。

来源与立场
----------
算法、阈值、状态机全部来自 KaCarl19/APbetterMap 的 @@bsm/locator.py@@（同款底图、
同款 ROI 几何）。它不是"参考实现"，而是本项目**唯一**的定位依据：

    * 多尺度模板匹配：level8（1024²，1px=8 画布 px）全图粗搜 → level2（4096²）
      带尺度重估精修；
    * 雾/字形掩膜：暗而平坦的连通域（未探索）与亮 HUD 字形都不参与 NCC；
    * 覆盖掩膜：模板压在未绘制瓦片上的窗口直接丢弃；
    * 跟踪：运动窗（@@10 + MAX_SPEED·dt@@）内找峰，弱峰要做"局部唯一性"复核；
    * 断链恢复：@@continuity relock@@（半径随丢失时长放大、三个样本一致）；
    * 首次/重定位：强命中直接采信；非强命中要求"两次独立搜索落在同一处"（配对），
      或者三样本、跨 2 秒的时间一致（temporal agreement）。

所以这里**没有**再叠一层"我们的确认逻辑"：上面的每一步都是移植过来的原判据，
外部（pose_engine / app）只负责把它换算成世界坐标、平滑、画图。

与 AP 的两处差异（都是本项目的坐标系决定的，不是算法改动）
----------------------------------------------------------
1. 底图来自 @@starline.mapdata.MapData@@：level8 / level2 各一份灰度 + 覆盖率，
   没有 ox/oy 偏移（瓦片就贴在 8192² 画布上）。
2. 尺度中心用本项目实测的 1.68（AP 是 1.74）：两个工程的分辨率/缩放基准不同，
   这属于标定常数，不是算法；粗搜仍给 ±5% 三档，精修再扫 ±2%。
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .pose import Pose

CENTER = (153.0, 145.0)
RADIUS = 123.0
FRAME_W, FRAME_H = 310, 290

# ---- 掩膜（与 AP 一致） ------------------------------------------------
FOG_VALUE = 60
FOG_MAX_CHANNEL_SPREAD = 24
FOG_TEXTURE_FLOOR = 0.5
FOG_TEXTURE_RELATIVE = 0.025
FOG_TEXTURE_WINDOW = (7, 7)
FOG_MIN_PATCH = 800
FOG_PADDING = (7, 7)
FOG_LIMIT = 0.60
MIN_USABLE_FRACTION = 0.30
FOG_STATE = "未探索区域"
FOG_TTL = 0.25          # 雾区随探索变化，0.25s 重算一次即可（纯性能，不改判据）

# ---- 尺度与门限（粗搜中心 1.68；其余沿用 AP） ---------------------------
SCALES = (1.60, 1.68, 1.76)
WIDE_SCALES = (1.50, 1.56, 1.62, 1.68, 1.74, 1.80, 1.86, 1.92, 1.98, 2.00)
GLOBAL_SCORE = 0.52
GLOBAL_MARGIN = 0.055
STRONG_SCORE = 0.62
STRONG_MARGIN = 0.10
TRACK_SCORE = 0.47
WEAK_TRACK_SCORE = 0.40
RELOCK_SCORE = 0.42
CONTINUITY_MARGIN = 0.08
CONTINUITY_TEMPLATE_RADII = (113, 95)
RELOCK_SCALE_RATIOS = (1, 0.96, 1.04)
RELOCK_INTERVAL = 0.5
RELOCK_MAX_GAP = 1.25
RELOCK_SAMPLES = 3
RELOCK_MAX_AGE = 60
PROVISIONAL_OVERRIDE_SLACK = 60
RELOCK_BASE_RADIUS = 90
RELOCK_MAX_RADIUS = 700
RELOCK_MULTI_SCALE_RADIUS = 300
MAX_SPEED = 70          # 画布像素/秒
SEARCH_INTERVAL = 1.0
TEMPORAL_SCORE = 0.58
TEMPORAL_MARGIN = 0.02
TEMPORAL_SAMPLES = 3
TEMPORAL_SPAN = 2.0
TEMPORAL_MOTION_PAD = 30
TRACK_HOLD = 1.0

STATE_LOCKED = "已定位"
STATE_WEAK = "跟踪中(弱)"
STATE_SEARCH = "搜索中"
STATE_LOST = "未定位"
STATE_HIDDEN = "小地图不可见"


# ---------------------------------------------------------------- 掩膜
def _base_mask(radius: float = 113.0) -> np.ndarray:
    y, x = np.ogrid[:FRAME_H, :FRAME_W]
    r = (x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2
    mask = (r <= radius ** 2) & (r >= 39 ** 2)
    mask &= ~((x < 61) & (y < 112))
    mask &= ~((x < 63) & (y > 216))
    return mask.astype(np.uint8)


_MASK_CACHE: dict[float, np.ndarray] = {}


def base_mask(radius: float = 113.0) -> np.ndarray:
    hit = _MASK_CACHE.get(radius)
    if hit is None:
        hit = _base_mask(radius)
        _MASK_CACHE[radius] = hit
    return hit


def fog_mask(frame: np.ndarray) -> np.ndarray:
    """未探索区域：暗、通道差小、局部平坦的大块连通域（AP 原判据）。"""
    disc = base_mask().astype(bool)
    b, g, r = cv2.split(frame)
    value = cv2.max(cv2.max(b, g), r)
    spread = value - cv2.min(cv2.min(b, g), r)
    dark = (value < FOG_VALUE) & (spread <= FOG_MAX_CHANNEL_SPREAD) & disc
    if np.count_nonzero(dark) < FOG_MIN_PATCH:
        return np.zeros(dark.shape, np.uint8)
    pixels = frame.astype(np.float32)
    mean = cv2.blur(pixels, FOG_TEXTURE_WINDOW)
    variance = cv2.blur(pixels * pixels, FOG_TEXTURE_WINDOW) - mean * mean
    tolerance = FOG_TEXTURE_FLOOR + FOG_TEXTURE_RELATIVE * mean.max(axis=2)
    flat = dark & (variance.max(axis=2) <= tolerance ** 2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8))
    large = stats[:, cv2.CC_STAT_AREA] >= FOG_MIN_PATCH
    large[0] = False
    out = cv2.dilate(large[labels].astype(np.uint8), np.ones(FOG_PADDING, np.uint8)) & disc
    return out.astype(np.uint8)


def clean_mask(frame: np.ndarray, fog: np.ndarray, radius: float = 113.0) -> np.ndarray:
    """剔除亮 HUD 字形与金色任务标记，否则它们会把 NCC 拉到错误位置。"""
    b, g, r = cv2.split(frame)
    glyphs = ((np.minimum(np.minimum(b, g), r) > 210) |
              ((r > 215) & (g > 160) & (b < 140))).astype(np.uint8)
    return base_mask(radius) & (1 - cv2.dilate(glyphs, np.ones((7, 7), np.uint8))) & (1 - fog)


def fog_fraction(roi: np.ndarray) -> float:
    area = np.count_nonzero(base_mask())
    return np.count_nonzero(fog_mask(normalized(roi))) / max(area, 1)


def normalized(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1::-1] == (FRAME_W, FRAME_H):
        return frame
    return cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)


def visibility_quadrants(frame: np.ndarray) -> tuple[float, ...]:
    """圆盘外缘一圈的"台阶"按 4 个象限统计（AP 的可见性判据）。"""
    gray = cv2.cvtColor(normalized(frame), cv2.COLOR_BGR2GRAY).astype(np.float32)
    angle = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    rows = []
    for r in (RADIUS - 4, RADIUS - 1, RADIUS, RADIUS + 3):
        xs = np.float32([CENTER[0] + r * np.cos(angle)])
        ys = np.float32([CENTER[1] + r * np.sin(angle)])
        rows.append(cv2.remap(gray, xs, ys, cv2.INTER_LINEAR)[0])
    outer_left, ridge_left, ridge_right, outer_right = rows
    ridge = np.maximum(ridge_left, ridge_right) - (outer_left + outer_right) * 0.5
    quadrants = (ridge.reshape(4, -1) > 3).mean(axis=1)
    return tuple(float(q) for q in quadrants)


def minimap_visible(frame: np.ndarray) -> bool:
    return sum(q >= 0.35 for q in visibility_quadrants(frame)) >= 3


# ---------------------------------------------------------------- 数据结构
class Fix:
    """一次匹配结果（画布像素）。"""

    __slots__ = ("region", "x", "y", "scale", "score", "margin")

    def __init__(self, region: str, x: float, y: float, scale: float,
                 score: float, margin: float | None = 0.0) -> None:
        self.region = region
        self.x = float(x)
        self.y = float(y)
        self.scale = float(scale)
        self.score = float(score)
        self.margin = 0.0 if margin is None else float(margin)

    def moved(self, other: "Fix") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __repr__(self) -> str:                                  # pragma: no cover
        return "Fix(%s,%.0f,%.0f,%.2f,%.3f,%.3f)" % (
            self.region, self.x, self.y, self.scale, self.score, self.margin)


def _copy(fix: Fix, **kw) -> Fix:
    out = Fix(fix.region, fix.x, fix.y, fix.scale, fix.score, fix.margin)
    for key, value in kw.items():
        setattr(out, key, value)
    return out


# ---------------------------------------------------------------- 匹配器
class Matcher:
    """多尺度带掩码 NCC。levels[region][factor] = (灰度, 覆盖率)。"""

    def __init__(self, maps) -> None:
        self.maps = maps
        self.levels: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        for region in maps.regions:
            self.levels[region] = {
                8: (maps.level8(region), maps.coverage8(region)),
            }

    # -- 内部
    def _level2(self, region: str):
        hit = self.levels[region].get(2)
        if hit is None:
            level = self.maps.level(region, 2)
            hit = (level.gray, np.full(level.gray.shape, 255, np.uint8))
            self.levels[region][2] = hit
        return hit

    def _get(self, region: str, factor: int):
        return self._level2(region) if factor == 2 else self.levels[region][factor]

    @staticmethod
    def template(frame: np.ndarray, scale: float, factor: int, *,
                 radius: float = 113.0, clean: np.ndarray | None = None):
        """把圆盘区按 scale/factor 采样成模板（返回 灰度, 掩膜, 半径）。"""
        ratio = scale / factor
        half = int(round(114 * ratio))
        size = 2 * half + 1
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame), radius)
        if np.count_nonzero(clean) < MIN_USABLE_FRACTION * np.count_nonzero(base_mask(radius)):
            clean = np.zeros_like(clean)
        if ratio < 1:
            frame = cv2.GaussianBlur(frame, (0, 0), max(0.35, 0.45 / ratio))
        matrix = np.float32([[ratio, 0, half - CENTER[0] * ratio],
                             [0, ratio, half - CENTER[1] * ratio]])
        warped = cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_AREA)
        mask = cv2.warpAffine(clean, matrix, (size, size), flags=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
        return np.ascontiguousarray(gray), np.ascontiguousarray(mask), half

    def peaks(self, region: str, factor: int, scale: float, template,
              around: tuple[float, float, float] | None = None,
              count: int = 1, distinct: float = 44.0) -> list[Fix]:
        image, coverage = self._get(region, factor)
        target, mask, half = template
        h, w = image.shape[:2]
        left = top = 0
        if around:
            x, y, radius = around
            x, y = x / factor, y / factor
            pad = math.ceil(radius / factor) + half
            left, top = max(0, int(x) - pad), max(0, int(y) - pad)
            w, h = min(w, int(x) + pad + 1), min(h, int(y) + pad + 1)
        source = image[top:h, left:w]
        if min(source.shape[:2]) < target.shape[0] or not mask.any():
            return []
        score = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED, mask=mask)
        cov = coverage[top:h, left:w]
        if cov.min() < 255:
            valid = cv2.matchTemplate(cov, mask, cv2.TM_CCORR)
            score[valid < 255 * int(mask.sum()) * 0.97] = -np.inf
        if around:
            yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
            cx, cy, radius = around
            score[(xx + left + half - cx / factor) ** 2 +
                  (yy + top + half - cy / factor) ** 2 > (radius / factor) ** 2] = -np.inf
        score[~np.isfinite(score) | (score > 1.001)] = -np.inf
        hits: list[Fix] = []
        for _ in range(count):
            _, value, _, (x, y) = cv2.minMaxLoc(score)
            if not np.isfinite(value):
                break
            hits.append(Fix(region, (x + left + half) * factor,
                            (y + top + half) * factor, scale, value))
            cv2.circle(score, (x, y), max(1, round(distinct / factor)), -np.inf, -1)
        return hits

    @staticmethod
    def distinct(hits: list[Fix], count: int, radius: float = 44.0) -> list[Fix]:
        unique: list[Fix] = []
        for hit in sorted(hits, key=lambda f: f.score, reverse=True):
            if all(hit.region != old.region or hit.moved(old) > radius for old in unique):
                unique.append(hit)
                if len(unique) == count:
                    break
        return unique

    @staticmethod
    def best(hits: list[Fix]) -> Fix | None:
        distinct = Matcher.distinct(hits, 2)
        if not distinct:
            return None
        first = distinct[0]
        return _copy(first, margin=(first.score - distinct[1].score
                                    if len(distinct) > 1 else 0.0))

    def global_search(self, frame: np.ndarray, scales, region: str | None = None,
                      *, clean: np.ndarray | None = None) -> Fix | None:
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        names = [region] if region in self.levels else list(self.levels) if not region else []
        hits: list[Fix] = []
        for scale in scales:
            tpl = self.template(frame, scale, 8, clean=clean)
            for name in names:
                hits.extend(self.peaks(name, 8, scale, tpl, count=3))
        refined: list[Fix] = []
        for hit in self.distinct(hits, 6):
            for ratio in (0.94, 1.0, 1.06):
                scale = hit.scale * ratio
                tpl = self.template(frame, scale, 2, clean=clean)
                refined.extend(self.peaks(hit.region, 2, scale, tpl,
                                          (hit.x, hit.y, 24)))
        return self.best(refined)

    def reacquire(self, frame: np.ndarray, last: Fix, radius: float,
                  *, clean: np.ndarray | None = None) -> Fix | None:
        tpl = self.template(normalized(frame), last.scale, 2, clean=clean)
        hits = self.peaks(last.region, 2, last.scale, tpl, (last.x, last.y, radius),
                          count=2)
        return self.best(hits)

    def continuity(self, frame: np.ndarray, last: Fix, radius: float,
                   ratios=(1.0,), *, clean: np.ndarray | None = None) -> Fix | None:
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        masks = (clean, clean & base_mask(CONTINUITY_TEMPLATE_RADII[1]))
        around = (last.x, last.y, radius)
        hits: list[Fix] = []
        for ratio in ratios:
            scale = last.scale * ratio
            for radius_i, mask in zip(CONTINUITY_TEMPLATE_RADII, masks):
                tpl = self.template(frame, scale, 2, radius=radius_i, clean=mask)
                hits.extend(self.peaks(last.region, 2, scale, tpl, around, count=3))
        return self.best(hits)

    def local(self, frame: np.ndarray, last: Fix, radius: float,
              *, clean: np.ndarray | None = None) -> Fix | None:
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        scale = last.scale
        tpl = self.template(frame, scale, 2, clean=clean)
        hit = next(iter(self.peaks(last.region, 2, scale, tpl, (last.x, last.y, radius))),
                   None)
        if hit is not None and hit.score < TRACK_SCORE:
            interior = self.template(frame, scale, 2, radius=95,
                                     clean=clean & base_mask(95))
            retry = self.peaks(last.region, 2, scale, interior,
                               (last.x, last.y, min(radius, 28)))
            if retry and retry[0].score >= 0.55:
                return retry[0]
        return hit


# ---------------------------------------------------------------- 判据
def eligible(fix: Fix | None) -> bool:
    return bool(fix and fix.score >= GLOBAL_SCORE
                and (fix.margin is None or fix.margin >= GLOBAL_MARGIN))


def strong(fix: Fix | None) -> bool:
    return bool(fix and fix.score >= STRONG_SCORE and fix.margin >= STRONG_MARGIN)


def temporal_peak(fix: Fix | None) -> bool:
    return bool(fix and fix.score >= TEMPORAL_SCORE and fix.margin >= TEMPORAL_MARGIN)


def locally_unique(fix: Fix | None, score: float) -> bool:
    return bool(fix and fix.score >= score and fix.margin >= CONTINUITY_MARGIN)


# ---------------------------------------------------------------- 跟踪器
class Tracker:
    """AP 的跟踪状态机（逐行移植，保留原变量名以便对照）。"""

    def __init__(self, matcher: Matcher, region: str | None = None) -> None:
        self.matcher = matcher
        self.region = region
        self.last_fix: Fix | None = None
        self.last_fix_time: float | None = None
        self.confirmed_fix: Fix | None = None
        self.confirmed_fix_time: float | None = None
        self.matchable = False
        self.prepared_frame = self.prepared_clean = None
        self.provisional = False
        self.visible: bool | None = None
        self.fogged = False
        self.last_search_s = self.candidate_search_s = 0.0
        self._fog_cache: tuple[np.ndarray, float] | None = None
        self.search_outcome: str | None = None
        self.lose()

    # -- 状态
    def lose(self, *, preserve_global: bool = True) -> None:
        if not (preserve_global and self.provisional):
            self.candidate = self.temporal = None
            self.next_global = -math.inf
            self.global_interval = SEARCH_INTERVAL
            self.try_last_region = True
        elif self.candidate or self.temporal:
            self.try_last_region = False
        if self.provisional:
            self.last_fix, self.last_fix_time = self.confirmed_fix, self.confirmed_fix_time
        self.provisional = False
        self.anchor = self.local_candidate = None
        self.relock_scale_index = 0
        self.next_local = self.next_continuity = self.next_weak_check = -math.inf
        self.weak_verified = False
        self.lost_since = None

    @property
    def search_region(self) -> str | None:
        if self.region is None and not self.provisional and self.try_last_region and self.last_fix:
            return self.last_fix.region
        return self.region

    def lock(self, fix: Fix, now: float) -> None:
        self.last_fix = fix
        self.last_fix_time = now
        self.anchor = (fix, now)
        if not self.provisional:
            self.confirmed_fix, self.confirmed_fix_time = fix, now

    @property
    def pair_age(self) -> float:
        return min(8.0, max(2.0, 2 * self.global_interval
                            + 2 * max(self.last_search_s, self.candidate_search_s)))

    @property
    def freshness(self) -> float:
        return min(10.0, max(5.0, 2 * self.global_interval + 2 * self.last_search_s))

    # -- 搜索结果的配对
    def temporal_agreement(self, fix: Fix, captured: float, allowed: bool) -> bool:
        previous, self.temporal = self.temporal, None
        if not allowed or not temporal_peak(fix):
            return False
        first, count = captured, 1
        if previous:
            old, old_time, start, samples = previous
            dt = captured - old_time
            if (old.region == fix.region and 0 < dt <= self.pair_age
                    and fix.moved(old) <= MAX_SPEED * dt + TEMPORAL_MOTION_PAD):
                first, count = start, samples + 1
        self.temporal = fix, captured, first, count
        return count >= TEMPORAL_SAMPLES and captured - first >= TEMPORAL_SPAN

    def offer_global(self, fix: Fix, captured: float, *, temporal_scope: bool = True) -> Fix | None:
        if self.anchor and not self.provisional:
            return None
        previous = self.candidate
        self.candidate = None
        self.search_outcome = "weak"
        temporal = self.temporal_agreement(fix, captured, temporal_scope)
        if not eligible(fix) and not temporal:
            return None
        consistent = False
        if previous:
            old, old_time = previous
            dt = captured - old_time
            consistent = (old.region == fix.region and 0 < dt <= self.pair_age
                          and fix.moved(old) <= MAX_SPEED * dt + 20)
        if self.anchor and not strong(fix):
            held, held_time = self.anchor
            if (held.region != fix.region or
                    fix.moved(held) > 10 + MAX_SPEED * max(0.0, captured - held_time)
                    + PROVISIONAL_OVERRIDE_SLACK):
                self.candidate = (fix, captured)
                self.candidate_search_s = self.last_search_s
                return None
        if strong(fix) or consistent or temporal:
            self.search_outcome = ("accepted" if strong(fix)
                                   else "paired" if consistent else "temporal")
            self.temporal = None
            self.provisional = not (strong(fix) or consistent)
            self.local_candidate = None
            self.lock(fix, captured)
            return fix
        self.candidate = (fix, captured)
        self.candidate_search_s = self.last_search_s
        return None

    def verify_search(self, vote: Fix | None, frame: np.ndarray, now: float,
                      captured: float, region: str | None) -> Fix | None:
        verified = None
        hit = None
        if eligible(vote) or temporal_peak(vote):
            radius = 10 + MAX_SPEED * (now - captured)
            if self.prepared_clean is not None and frame is self.prepared_frame:
                hit = self.matcher.local(frame, vote, radius, clean=self.prepared_clean)
            else:
                hit = self.matcher.local(frame, vote, radius)
            if hit is not None and hit.score >= TRACK_SCORE and hit.moved(vote) <= radius:
                verified = vote
        if self.finish_search(verified, captured, region,
                              completed=now if now > captured else None):
            if hit is not None:
                self.lock(hit, now)
                return hit
        if (eligible(vote) or temporal_peak(vote)) and verified is None:
            self.search_outcome = "verify-failed"
        return None

    def finish_search(self, vote: Fix | None, captured: float, region: str | None,
                      *, completed: float | None = None) -> bool:
        now = captured if completed is None else completed
        verifying = (self.candidate is not None
                     and captured - self.candidate[1] <= self.pair_age)
        fix = self.offer_global(vote, captured, temporal_scope=region == self.region) \
            if vote is not None else None
        if (self.temporal and not self.candidate) or self.search_outcome == "temporal":
            self.global_interval = SEARCH_INTERVAL
            self.next_global = max(now, captured + SEARCH_INTERVAL)
            return fix is not None
        if (not self.anchor or self.provisional) and (not self.candidate or verifying):
            if self.region is None and region is not None:
                self.try_last_region = False
            else:
                self.global_interval = min(4.0, 2 * self.global_interval)
                self.next_global = now + self.global_interval
        elif completed is not None and self.candidate:
            self.next_global = now
        return fix is not None

    def search_due(self, now: float) -> bool:
        if now >= self.next_global:
            self.next_global = now + SEARCH_INTERVAL
            return True
        return False

    def try_continuity_relock(self, frame: np.ndarray, now: float, **prepared) -> Fix | None:
        origin = self.confirmed_fix
        if origin is None or self.candidate:
            self.local_candidate = None
            return None
        age = 0.0 if self.confirmed_fix_time is None else now - self.confirmed_fix_time
        if not 0 < age <= RELOCK_MAX_AGE or now < self.next_continuity:
            return None
        self.next_continuity = now + RELOCK_INTERVAL
        reach = 10 + MAX_SPEED * age
        radius = min(RELOCK_MAX_RADIUS, RELOCK_BASE_RADIUS + MAX_SPEED * age)
        previous = self.local_candidate
        ratios = RELOCK_SCALE_RATIOS
        if radius > RELOCK_MULTI_SCALE_RADIUS:
            if previous:
                ratios = (previous[0].scale / origin.scale,)
            else:
                ratios = (ratios[self.relock_scale_index],)
                self.relock_scale_index = ((self.relock_scale_index + 1)
                                           % len(RELOCK_SCALE_RATIOS))
        hit = self.matcher.continuity(frame, origin, radius, ratios, **prepared)
        self.local_candidate = None
        if not locally_unique(hit, RELOCK_SCORE) or (hit is not None
                                                     and hit.moved(origin) > reach):
            return None
        samples = 1
        if previous:
            old, captured, count = previous
            dt = now - captured
            if 0 < dt <= RELOCK_MAX_GAP and hit.moved(old) <= 10 + MAX_SPEED * dt:
                samples += count
        if samples < RELOCK_SAMPLES:
            self.local_candidate = (hit, now, samples)
            return None
        self.provisional = True
        return hit

    def _fog(self, frame: np.ndarray, now: float) -> np.ndarray:
        """雾掩膜按 FOG_TTL 缓存：逐帧算一次是 4-5ms，占掉预算的一大半。"""
        cached = self._fog_cache
        if cached is not None and now - cached[1] < FOG_TTL:
            return cached[0]
        mask = fog_mask(frame)
        self._fog_cache = (mask, now)
        return mask

    # -- 主入口
    def step(self, frame: np.ndarray | None, now: float) -> tuple[Fix | None, str, str | None]:
        """返回 (fix, 状态文字, 模式)。状态文字就是 UI/日志里那一行。"""
        self.prepared_frame, self.prepared_clean = frame, None
        visible = frame is not None and minimap_visible(frame)
        if visible != self.visible:
            if not visible or self.visible is not None:
                self.lose(preserve_global=False)
            self.visible = visible
        fogged = False
        matchable = visible
        prepared: dict = {}
        if visible and isinstance(frame, np.ndarray):
            frame = normalized(frame)
            fog = self._fog(frame, now)
            area = np.count_nonzero(base_mask())
            fogged = np.count_nonzero(fog) >= FOG_LIMIT * area
            if not fogged:
                clean = clean_mask(frame, fog)
                self.prepared_clean = clean
                prepared = {"clean": clean}
                matchable = np.count_nonzero(clean) >= MIN_USABLE_FRACTION * area
        matchable = matchable and not fogged
        if fogged != self.fogged or (self.matchable and not matchable):
            self.lose(preserve_global=False)
        self.fogged, self.matchable = fogged, matchable
        if not visible:
            return None, STATE_HIDDEN, None
        if fogged:
            return None, FOG_STATE, None
        if not matchable:
            return None, STATE_SEARCH, None
        if self.anchor:
            previous, captured = self.anchor
            dt = now - captured
            if dt <= 0:
                return None, STATE_SEARCH, None
            if dt <= 1.2:
                radius = 10 + MAX_SPEED * dt
                hit = self.matcher.local(frame, previous, radius, **prepared)
                if (hit is not None and hit.score >= TRACK_SCORE
                        and hit.moved(previous) <= radius):
                    self.lock(hit, now)
                    return hit, STATE_LOCKED, "tracking"
                if now >= self.next_weak_check:
                    self.next_weak_check = now + RELOCK_INTERVAL
                    weak = self.matcher.continuity(frame, previous,
                                                   max(radius, RELOCK_BASE_RADIUS), **prepared)
                    self.weak_verified = (locally_unique(weak, WEAK_TRACK_SCORE)
                                          and weak.moved(previous) <= radius)
                else:
                    weak = hit
                if (self.weak_verified and weak is not None
                        and weak.score >= WEAK_TRACK_SCORE
                        and weak.moved(previous) <= radius):
                    self.provisional = True
                    self.lock(weak, now)
                    return weak, STATE_LOCKED, "tracking"
                if dt <= TRACK_HOLD:
                    return previous, STATE_WEAK, "tracking"
            self.lose()
            state, mode = STATE_LOST, "tracking"
        else:
            state, mode = STATE_SEARCH, None
        origin = self.confirmed_fix
        if origin is not None and self.confirmed_fix_time is not None \
                and now - self.confirmed_fix_time <= RELOCK_MAX_AGE:
            if self.lost_since is None:
                self.lost_since = now
            elapsed = now - self.lost_since
            hit = None
            if elapsed <= 3 and now >= self.next_local and not (self.candidate or self.temporal):
                self.next_local = now + (0.18 if elapsed == 0 else RELOCK_INTERVAL)
                hit = self.matcher.reacquire(frame, origin, 90 + 40 * elapsed, **prepared)
            if not strong(hit):
                hit = self.try_continuity_relock(frame, now, **prepared)
            if hit is not None:
                self.lock(hit, now)
                return hit, STATE_LOCKED, "tracking"
        return None, state, mode


# ---------------------------------------------------------------- 对外定位器
class ApLocator:
    """把 AP 的 Tracker 包成 starline 的定位接口（locate → Pose，世界米）。"""

    def __init__(self, maps, region: str | None = None) -> None:
        self.maps = maps
        self.matcher = Matcher(maps)
        self.tracker = Tracker(self.matcher, region)
        self.held = 0
        self.state = STATE_SEARCH
        self.score = 0.0
        self.profile: dict[str, float] = {}
        self.lock_frame: int | None = None
        self._frames = 0
        self._proj: dict[str, object] = {}

    # ---- 兼容 starline 的公开面
    def reset(self) -> None:
        self.tracker = Tracker(self.matcher, self.tracker.region)
        self.held = 0
        self.state = STATE_SEARCH
        self.score = 0.0
        self.lock_frame = None
        self._frames = 0

    @property
    def region(self) -> str | None:
        fix = self.tracker.last_fix
        return fix.region if fix is not None else self.tracker.region

    def locate(self, frame: np.ndarray | None, now: float | None = None) -> Pose:
        now = time.perf_counter() if now is None else float(now)
        self._frames += 1
        self.held = 0
        started = time.perf_counter()
        try:
            fix, state, mode = self.tracker.step(frame, now)
            # AP 的分工：step 只管跟踪与断链恢复；全局搜索由调用方按 search_due 驱动。
            # （这在 AP 的主循环和 --selftest 里是两处各自实现的，这里合并到一处。）
            if ((fix is None or self.tracker.provisional)
                    and self.tracker.matchable and self.tracker.search_due(now)):
                scope = self.tracker.search_region
                mark = time.perf_counter()
                vote = self.matcher.global_search(frame, SCALES, scope,
                                                  clean=self.tracker.prepared_clean)
                self.tracker.last_search_s = time.perf_counter() - mark
                verified = self.tracker.verify_search(vote, frame, now, now, scope)
                if verified is not None:
                    fix, state = verified, STATE_LOCKED
        except Exception:                                    # noqa: BLE001
            self.profile["error"] = 1.0
            return Pose(ts=now, state="searching")
        self.profile["ms"] = (time.perf_counter() - started) * 1000.0
        self.state = state
        if fix is None:
            self.held = 1 if state in (STATE_WEAK, STATE_SEARCH) else 0
            return Pose(ts=now, region=self.tracker.region,
                        state=self._pose_state(state), score=0.0)
        self.score = float(fix.score)
        if self.lock_frame is None:
            self.lock_frame = self._frames
        x, y = self._world(fix)
        return Pose(ts=now, region=fix.region, x=x, y=y, score=float(fix.score),
                    state="locked" if strong(fix) else "tracking", speed=0.0)

    def _world(self, fix: Fix) -> tuple[float, float]:
        proj = self._proj.get(fix.region)
        if proj is None:
            proj = self.maps.projection(fix.region)
            self._proj[fix.region] = proj
        return proj.to_world(fix.x, fix.y)

    @staticmethod
    def _pose_state(state: str) -> str:
        if state == STATE_HIDDEN:
            return "blind"
        if state == FOG_STATE:
            return "unexplored"
        if state in (STATE_SEARCH, STATE_LOST):
            return "searching"
        return "tracking"


__all__ = ["ApLocator", "Fix", "Matcher", "Tracker", "SCALES", "base_mask",
           "clean_mask", "fog_mask", "minimap_visible", "normalized",
           "visibility_quadrants", "STATE_LOCKED", "STATE_WEAK", "STATE_SEARCH",
           "STATE_LOST", "STATE_HIDDEN", "FOG_STATE"]
