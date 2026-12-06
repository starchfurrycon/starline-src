"""叠层体检：能不能压在游戏上、会不会抢焦点、能不能对截屏隐身。

三件事都实测，不靠"应该可以"：

    1. 非提权进程建的叠层窗口，是否真的画在（可能提权的）游戏窗口之上
       —— 用 dxcam 抓那块区域，看自己画的纯色在不在；
    2. 显示/刷新叠层时，**前台窗口不许变**（不抢焦点）；
    3. WDA_EXCLUDEFROMCAPTURE 是否生效：开启后同一块区域应抓不到自己的颜色。

用法：
    python tools/overlay_check.py            # 用当前游戏窗口位置
    python tools/overlay_check.py --no-game  # 没有游戏也能跑（用屏幕左上角）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402
import dxcam                                                          # noqa: E402

from starline.capture import client_rect, find_window                 # noqa: E402
from starline.config import Config                                    # noqa: E402
from starline.overlay import BarWindow                                # noqa: E402
from starline.winutil import elevation_of, self_elevated              # noqa: E402

MAGENTA = (255, 0, 255)


def _frame(w: int, h: int) -> np.ndarray:
    img = np.zeros((h, w, 4), np.uint8)
    img[:, :, 0], img[:, :, 1], img[:, :, 2] = MAGENTA[2], MAGENTA[1], MAGENTA[0]
    img[:, :, 3] = 255
    return img


def _hit(frame: np.ndarray | None) -> float:
    if frame is None:
        return 0.0
    b, g, r = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
    return float(((r > 200) & (g < 60) & (b > 200)).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="叠层体检")
    ap.add_argument("--no-game", action="store_true")
    ap.add_argument("--size", default="420x120")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="检查完后让那块颜色再停留几秒，肉眼确认它压在游戏上")
    args = ap.parse_args(argv)
    w, h = (int(v) for v in args.size.lower().split("x"))

    hwnd = 0 if args.no_game else find_window()
    box = client_rect(hwnd) if hwnd else (0, 0, 1920, 1080)
    x, y = box[0] + 220, box[1] + 220
    print("游戏窗口：%s  区域=(%d,%d)"
          % ("未找到（用屏幕左上角）" if not hwnd else "hwnd=%d" % hwnd, x, y))
    print("本进程提权：%s   游戏提权：%s"
          % (self_elevated(), elevation_of(_pid_of(hwnd)) if hwnd else None))

    cam = dxcam.create(output_color="BGR")
    region = (x, y, x + w, y + h)
    before_fg = _foreground()

    win = BarWindow(w, h, Config())
    win.set_excluded_from_capture(False)
    win.blit(_frame(w, h), x, y)
    win.show()
    time.sleep(0.6)
    normal = _hit(cam.grab(region=region))
    after_fg = _foreground()
    print("叠层可见（普通模式）：%.0f%% 的可视面积是我的颜色" % (100 * normal))
    print("前台窗口：%s → %s%s" % (before_fg, after_fg,
                                   "（没变，不抢焦点）" if before_fg == after_fg else "（变了！抢了焦点）"))

    # 对截屏隐身
    ok = win.set_excluded_from_capture(True)
    win.blit(_frame(w, h), x, y)
    time.sleep(0.6)
    hidden = _hit(cam.grab(region=region))
    print("设置 WDA_EXCLUDEFROMCAPTURE：%s；此时抓到的自身颜色 %.0f%%"
          % ("成功" if ok else "失败", 100 * hidden))
    if args.hold > 0:
        win.set_excluded_from_capture(False)
        win.blit(_frame(w, h), x, y)
        print("保持 %.1f 秒（Ctrl+C 可提前结束）……" % args.hold)
        try:
            time.sleep(args.hold)
        except KeyboardInterrupt:
            pass
    win.close()

    accept = normal > 0.5 and before_fg == after_fg
    if ok:
        accept = accept and hidden < 0.02
    print("\n结论：%s" % ("可以叠在游戏上、不抢焦点" if accept else "有问题，看上面三行"))
    return 0 if accept else 1


def _foreground() -> int:
    import ctypes
    return int(ctypes.windll.user32.GetForegroundWindow())


def _pid_of(hwnd: int) -> int:
    import ctypes
    from ctypes import wintypes as w
    pid = w.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(w.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


if __name__ == "__main__":
    raise SystemExit(main())
