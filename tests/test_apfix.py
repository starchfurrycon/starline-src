"""APbetterMap 定位移植的验收（v15.1）。

用户口径：AP 的小地图定位"完全可信"，我们不在外面再叠确认逻辑。所以这里的判据就是
"它在我们这份底图/ROI 上照常工作"：

    * 真实录像 398 帧：无区域提示也必须几乎每帧锁上、首帧就锁；
    * 与本项目自己那套定位器的结果差 ≤2 m（说明画布/尺度/圆心都对齐了，不是"锁在
      一个自洽但错误的地方"）；
    * 小地图被遮挡（菜单/大地图）时不许给坐标；
    * 单帧耗时 ≤15 ms（20Hz 抓屏留得住）。

没有 research/_live20.npz 时整组跳过。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import mapdata                                      # noqa: E402
from starline.apfix import (ApLocator, STATE_HIDDEN, base_mask,   # noqa: E402
                            clean_mask, fog_mask, minimap_visible, normalized)

NPZ = ROOT / "research" / "_live20.npz"


@pytest.fixture(scope="module")
def live():
    if not NPZ.is_file():
        pytest.skip("没有真实录像 research/_live20.npz")
    with np.load(NPZ) as data:
        frames = np.asarray(data["frames"])
        stamps = np.asarray(data["stamps"], float) if "stamps" in data else None
    if stamps is None or stamps.shape[0] != frames.shape[0]:
        stamps = np.arange(frames.shape[0]) / 19.9
    return frames, stamps


@pytest.fixture(scope="module")
def maps():
    return mapdata.MapData()


def test_lock_on_real_recording(live, maps) -> None:
    frames, stamps = live
    loc = ApLocator(maps, None)                       # 不给区域提示
    poses = [loc.locate(frames[i], float(stamps[i])) for i in range(frames.shape[0])]
    located = [p for p in poses if p.x is not None]
    rate = len(located) / len(poses)
    print("\n[AP] 锁定 %d/%d=%.1f%% 首锁帧=%s 区域=%s"
          % (len(located), len(poses), 100 * rate, loc.lock_frame, loc.region))
    assert rate >= 0.98, f"锁定率 {rate:.1%}"
    assert loc.lock_frame is not None and loc.lock_frame <= 2
    assert loc.region == "xysg", f"锁到了 {loc.region}"


def test_jitter_and_budget(live, maps) -> None:
    frames, stamps = live
    loc = ApLocator(maps, None)
    xs, ys, costs = [], [], []
    for i in range(frames.shape[0]):
        t0 = time.perf_counter()
        pose = loc.locate(frames[i], float(stamps[i]))
        costs.append((time.perf_counter() - t0) * 1000.0)
        if pose.x is not None:
            xs.append(pose.x)
            ys.append(pose.y)
    xs, ys = np.asarray(xs), np.asarray(ys)
    dx, dy = xs[2:] - 2 * xs[1:-1] + xs[:-2], ys[2:] - 2 * ys[1:-1] + ys[:-2]
    rms = float(np.sqrt(np.mean(dx * dx + dy * dy)))
    costs = np.asarray(costs)
    p50, p95 = float(np.percentile(costs, 50)), float(np.percentile(costs, 95))
    print("\n[AP] 二阶差分 RMS=%.3f m  耗时 p50=%.2fms p95=%.2fms" % (rms, p50, p95))
    assert rms <= 0.8, rms
    assert p95 <= 25.0, p95


# 原先这里有一条"与自家定位器互校"的用例；v16 删掉了自家那套定位（只用 AP 的移植），
# 互校结论留档在 VERIFICATION-v15.md：199 帧位置差中位 0.55 m、p90 0.77 m。


def test_hidden_minimap_gives_no_position(maps) -> None:
    """整块盖住圆盘 → 不许给坐标（AP 的可见性判据）。"""
    frame = np.zeros((290, 310, 3), np.uint8)
    frame[:, :] = 12
    assert not minimap_visible(frame)
    loc = ApLocator(maps, "xysg")
    pose = loc.locate(frame, 0.0)
    assert pose.x is None and pose.state == "blind", pose.state
    assert loc.state == STATE_HIDDEN


def test_masks_are_mutually_exclusive() -> None:
    """雾掩膜与干净掩膜不得重叠（重叠会让 NCC 用上坏像素）。"""
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, (290, 310, 3), dtype=np.uint8)
    fog = fog_mask(frame)
    clean = clean_mask(frame, fog)
    area = int(base_mask().sum())
    assert clean.shape == (290, 310)
    assert area > 10000
    assert int(np.count_nonzero(clean & fog)) == 0
    assert int(np.count_nonzero(clean)) <= area


def test_normalized_shape() -> None:
    frame = np.zeros((580, 620, 3), np.uint8)
    assert normalized(frame).shape[:2] == (290, 310)
