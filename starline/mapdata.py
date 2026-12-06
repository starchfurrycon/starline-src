"""底图瓦片、分级金字塔与坐标换算。

坐标约定（与 recon-game-data.md 一致）：
    世界 1 单位 = 1 米；Pose.x 为东向（游戏 X），Pose.y 为北向（游戏 Z）。
    画布 cx = lng（向东增大），cy = base - lat（向下增大 = 向南）。
    yaw 0 = 正北（画布 -cy 方向），顺时针为正，故 90° 指向 +x（东）。
"""
from __future__ import annotations

import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANVAS = 8192                 # z7 画布边长（像素）
TILE = 256                    # 单张瓦片边长
TILE_SPAN = 16                # 瓦片 x, y ∈ [-16, 16)
LEVELS = (2, 8)               # 支持的缩小因子：4096² / 1024²
CACHE_VERSION = 3
DEFAULT_SCALE = 1.68          # 小地图与底图的比例（实测最优）


@dataclass(frozen=True)
class Projection:
    """世界坐标 ↔ 画布像素的仿射关系（每轴一次线性映射）。"""
    lng_scale: float
    lng_offset: float
    lat_scale: float
    lat_offset: float
    base: float = float(CANVAS)
    ox: float = 0.0
    oy: float = 0.0

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return (self.ox + self.lng_scale * x + self.lng_offset,
                self.oy + self.base - (self.lat_scale * y + self.lat_offset))

    def to_world(self, cx: float, cy: float) -> tuple[float, float]:
        return ((cx - self.ox - self.lng_offset) / self.lng_scale,
                ((self.oy + self.base - cy) - self.lat_offset) / self.lat_scale)


REGIONS: dict[str, Projection] = {
    "xysg": Projection(3.900952, 4053.0895, 3.900952, 4267.6419),
    "fls": Projection(3.276800, 2129.9200, 3.276800, 2129.9200),
    "xll": Projection(-5.851429, 1141.0286, -5.851429, 1010.6037, base=2048.0,
                      ox=3072.0, oy=3072.0),
}


def px_per_metre(region: str) -> float:
    """该区域底图的像素/米。纯查表：不需要 MapData 实例，也不需要加载任何瓦片。

    （以前 mini_hud 为了实现这个查表临时 new 了一个 MapData，白读了两份 level8
    缓存、还起了一个线程池；而它要的只是一个常数。）
    """
    return abs(REGIONS[region].lng_scale)


def _tile_dir(root: Path, region: str) -> Path:
    return root / "assets" / "tiles" / region


def _fallback_dir(region: str) -> Path:
    """旧布局（research/tiles/z7）只在开发机上存在，找不到就当作没有瓦片。"""
    return ROOT / "research" / "tiles" / "z7" / region


def _scan_tiles(directory: Path) -> dict[tuple[int, int], str]:
    found: dict[tuple[int, int], str] = {}
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return found
    for entry in entries:
        name = entry.name
        if not name.endswith(".png") or not entry.is_file():
            continue
        try:
            x, y = (int(part) for part in name[:-4].split("_"))
        except ValueError:
            continue
        if -TILE_SPAN <= x < TILE_SPAN and -TILE_SPAN <= y < TILE_SPAN:
            found[(x, y)] = entry.path
    return found


def _signature(directory: Path, tiles: dict[tuple[int, int], str]) -> str:
    """瓦片集合的稳定指纹：目录 mtime 变化（增删/替换）即失效。

    逐个 stat 1024 张要 0.14s，启动代价太大；目录 mtime 足以覆盖资源更新。

    打包成单文件后瓦片每次都解到新的临时目录（_MEIxxxx），目录 mtime 必然变，
    于是包里**自带的 level2 缓存永远用不上**（每次启动重算 4096²）。冻结态改用
    固定签名：瓦片是随包发布的只读资源，本来就不会变。
    """
    if getattr(sys, "frozen", False):
        return f"{CACHE_VERSION}:{len(tiles)}:frozen"
    try:
        stamp = os.stat(directory).st_mtime_ns
    except OSError:
        stamp = 0
    return f"{CACHE_VERSION}:{len(tiles)}:{stamp}"


def _decode_scaled(path: str, size: int, workers: int) -> np.ndarray | None:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (TILE, TILE):
        return None
    if size == TILE:
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _build_level(directory: Path, tiles: dict[tuple[int, int], str], factor: int,
                 workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """按瓦片贴图构建一层的灰度画布与覆盖率。"""
    size = TILE // factor
    side = CANVAS // factor
    gray = np.zeros((side, side), np.uint8)
    cover = np.zeros((side, side), np.uint8)
    keys = sorted(tiles)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (x, y), tile in zip(keys, pool.map(lambda p: _decode_scaled(p, size, workers),
                                               (tiles[k] for k in keys))):
            if tile is None:
                continue
            top, left = (y + TILE_SPAN) * size, (x + TILE_SPAN) * size
            gray[top:top + size, left:left + size] = tile
            cover[top:top + size, left:left + size] = 255
    return gray, cover


class _Level:
    """一层底图：灰度画布 + 覆盖率 + 有效区包围盒。"""

    __slots__ = ("gray", "cover", "box")

    def __init__(self, gray: np.ndarray, cover: np.ndarray):
        self.gray = gray
        self.cover = cover
        x, y, w, h = cv2.boundingRect(cover)
        if w and h:
            self.box = (x, y, x + w, y + h)
        else:
            self.box = (0, 0, gray.shape[1], gray.shape[0])


class MapData:
    """多区域底图。level8 常驻，level2 按需构建并落盘缓存。"""

    def __init__(self, root: Path | None = None, cache_dir: Path | None = None,
                 warn: bool = True):
        self.root = Path(root) if root else ROOT
        self.cache_dir = Path(cache_dir) if cache_dir else self.root / "cache"
        self._warn = warn
        self._dirs: dict[str, Path] = {}
        self._tiles: dict[str, dict[tuple[int, int], str]] = {}
        self._levels: dict[tuple[str, int], _Level] = {}
        self._valid: dict[tuple[str, str], np.ndarray] = {}
        self._warned: set[str] = set()
        self._discover()
        # 预热 level8，保证首次定位不需要再等
        for region in self.regions:
            self.level8(region)

    # ---- 发现与缓存 -------------------------------------------------
    def _discover(self) -> None:
        names = [p.name for p in (self.root / "assets" / "tiles").glob("*") if p.is_dir()]
        for region in sorted(names):
            if region not in REGIONS:
                continue
            tiles = _scan_tiles(_tile_dir(self.root, region))
            if not tiles:
                continue
            self._dirs[region] = _tile_dir(self.root, region)
            self._tiles[region] = tiles
        # 打包版形态：只带预生成的 level 缓存，不带 2048 张瓦片。
        # 按缓存文件登记区域；level() 会直接从缓存读（签名不校验，见 _load_cached）。
        for path in self.cache_dir.glob("map_*_l8.npz"):
            region = path.name[len("map_"):-len("_l8.npz")]
            if region in REGIONS and region not in self._dirs:
                self._dirs[region] = self.cache_dir
        for region in REGIONS:
            if region in self._dirs:
                continue
            tiles = _scan_tiles(_fallback_dir(region))
            if not tiles:
                continue
            self._dirs[region] = _fallback_dir(region)
            self._tiles[region] = tiles
            if self._warn and region not in self._warned:
                self._warned.add(region)
                warnings.warn(f"assets/tiles/{region} 缺失，回退到 research/tiles/z7/{region}",
                              RuntimeWarning, stacklevel=2)

    @property
    def regions(self) -> tuple[str, ...]:
        return tuple(sorted(self._dirs))

    def cached(self) -> tuple[str, ...]:
        return tuple(r for r in self.regions if (self.cache_dir / f"map_{r}_l8.npz").is_file())

    def _cache_path(self, region: str, factor: int) -> Path:
        return self.cache_dir / f"map_{region}_l{factor}.npz"

    def _load_cached(self, region: str, factor: int, sig: str,
                     *, trust: bool = False) -> _Level | None:
        path = self._cache_path(region, factor)
        if not path.is_file():
            return None
        try:
            with np.load(path) as data:
                # trust：没有瓦片可重算时（打包版）直接认缓存，只校验版本号
                if int(data["version"]) != CACHE_VERSION:
                    return None
                if not trust and str(data["sig"]) != sig:
                    return None
                return _Level(np.ascontiguousarray(data["gray"]),
                              np.ascontiguousarray(data["cover"]))
        except (OSError, ValueError, KeyError):
            return None

    def _store_cached(self, region: str, factor: int, sig: str, level: _Level) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        tmp = self._cache_path(region, factor).with_suffix(".tmp.npz")
        try:
            np.savez(tmp, gray=level.gray, cover=level.cover, sig=np.array(sig),
                     version=np.array(CACHE_VERSION))
            os.replace(tmp, self._cache_path(region, factor))
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass

    # ---- 图层 -------------------------------------------------------
    def level(self, region: str, factor: int) -> _Level:
        if factor not in LEVELS:
            raise ValueError(f"不支持的缩放因子：{factor}")
        key = (region, factor)
        cached = self._levels.get(key)
        if cached is not None:
            return cached
        tiles = self._tiles.get(region) or {}
        if not tiles and not (self.cache_dir / f"map_{region}_l{factor}.npz").is_file():
            raise KeyError(f"缺少区域底图：{region}")
        sig = _signature(self._dirs.get(region, self.cache_dir), tiles)
        level = self._load_cached(region, factor, sig, trust=not tiles)
        if level is None:
            if not tiles:
                raise KeyError(f"缺少区域缓存：{region} l{factor}")
            gray, cover = _build_level(self._dirs[region], tiles, factor)
            level = _Level(gray, cover)
            self._store_cached(region, factor, sig, level)
        # level2 体积大，最多常驻一份
        if factor == 2:
            for other in [k for k in self._levels if k[1] == 2 and k != key]:
                del self._levels[other]
        self._levels[key] = level
        return level

    def level8(self, region: str) -> np.ndarray:
        return self.level(region, 8).gray

    def level2(self, region: str) -> np.ndarray:
        return self.level(region, 2).gray

    def coverage8(self, region: str) -> np.ndarray:
        return self.level(region, 8).cover

    def valid8(self, region: str) -> np.ndarray:
        """底图上"有地貌"的像素（纯黑=未绘制），用于取舍匹配窗口。"""
        key = (region, "valid")
        mask = self._valid.get(key)
        if mask is None:
            mask = (self.level8(region) >= 8).astype(np.uint8)
            self._valid[key] = mask
        return mask

    # ---- 坐标 -------------------------------------------------------
    @staticmethod
    def projection(region: str) -> Projection:
        return REGIONS[region]

    def region_at(self, cx: float, cy: float, prefer: str | None = None,
                  window: int = 3) -> str | None:
        """画布点落在哪个区域的地貌上。

        两个区域的底图都铺满整块 8192² 画布，所以这里只能判定"有地貌"；
        真正的区域归属由 locator 的 NCC 得分决定，prefer 让调用方保留上一帧结论。
        """
        order = list(self.regions)
        if prefer in order:
            order.remove(prefer)
            order.insert(0, prefer)
        x, y = int(cx) // 8, int(cy) // 8
        for region in order:
            mask = self.valid8(region)
            h, w = mask.shape
            if not (0 <= x < w and 0 <= y < h):
                continue
            x0, x1 = max(0, x - window), min(w, x + window + 1)
            y0, y1 = max(0, y - window), min(h, y + window + 1)
            if mask[y0:y1, x0:x1].mean() >= 0.5:
                return region
        return None
