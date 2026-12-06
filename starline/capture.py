"""帧捕获层：dxcam（前台全屏 ROI）与 WGC（可抓被遮挡窗口）。

对外只有一个入口：Capture.grab() —— 有新帧返回 (frame, timestamp)，否则 None。
所有坐标都是物理像素；导入时声明 per-monitor DPI aware，避免 Windows 缩放坐标。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time

import numpy as np

try:  # 非 Windows 上仍要能 import（离线回放用）
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32
    _shcore = getattr(ctypes.windll, "shcore", None)
except AttributeError:  # pragma: no cover
    _user32 = _kernel32 = _shcore = None

GAME_PROCESS = "AzurPromilia"
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def set_dpi_aware() -> bool:
    """per-monitor v2；失败不致命。"""
    if _shcore is None:
        return False
    try:
        return _shcore.SetProcessDpiAwareness(2) == 0
    except (AttributeError, OSError):
        return False


set_dpi_aware()


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT),
                ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


class Monitor:
    __slots__ = ("left", "top", "right", "bottom")

    def __init__(self, left: int, top: int, right: int, bottom: int):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom

    @property
    def size(self) -> tuple[int, int]:
        return self.right - self.left, self.bottom - self.top

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def __repr__(self) -> str:
        return f"Monitor({self.left},{self.top},{self.right},{self.bottom})"


def monitors() -> list[Monitor]:
    """枚举所有显示器的物理像素矩形。"""
    if _user32 is None:
        return [Monitor(0, 0, 1920, 1080)]
    found: list[Monitor] = []
    proc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)

    def callback(hmon, _hdc, _rect, _data):
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            found.append(Monitor(r.left, r.top, r.right, r.bottom))
        return True

    _user32.EnumDisplayMonitors(None, None, proc(callback), 0)
    return found or [Monitor(0, 0, 1920, 1080)]


def client_rect(hwnd: int) -> tuple[int, int, int, int]:
    """客户区在屏幕上的矩形：(left, top, right, bottom)。

    返回矩形而不是"位置 + 尺寸"，是因为所有调用方（ROI 换算、罗盘带几何、
    overlay.bar_geometry）都按矩形做加减。曾经这里返回 (left, top, width, height)，
    在窗口贴屏幕左上角时两种写法数值相同，所以一直没暴露——一旦游戏窗口被拖到
    (100, 50)，ROI 就会被缩小成 (w-100, h-50)，小地图裁歪、罗盘偏半个头。
    """
    rect = wt.RECT()
    _user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = wt.POINT(0, 0)
    _user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return (origin.x, origin.y,
            origin.x + (rect.right - rect.left), origin.y + (rect.bottom - rect.top))


def foreground_window() -> int:
    return int(_user32.GetForegroundWindow()) if _user32 is not None else 0


def find_window(process_name: str = GAME_PROCESS) -> int | None:
    """按可执行文件名查找可见的顶层窗口句柄。"""
    if _user32 is None:
        return None
    target = (process_name if process_name.lower().endswith(".exe")
              else process_name + ".exe").lower()
    hits: list[int] = []
    proc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def callback(hwnd, _data):
        if not _user32.IsWindowVisible(hwnd):
            return True
        pid = wt.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return True
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return True
        try:
            size = wt.DWORD(1024)
            buffer = ctypes.create_unicode_buffer(1024)
            if not _kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                return True
            if buffer.value.rsplit("\\", 1)[-1].lower() == target:
                hits.append(int(hwnd))
        finally:
            _kernel32.CloseHandle(handle)
        return True

    _user32.EnumWindows(proc(callback), 0)
    return hits[0] if hits else None


def roi_for_client(client_size: tuple[int, int], cfg) -> tuple[int, int, int, int]:
    """按客户区高度等比缩放 ROI（配置里的数值是 2560×1600 基准）。"""
    return tuple(int(v) for v in cfg.scaled(client_size).roi)


class Capture:
    """统一捕获接口。backend = "dxcam" | "wgc"。"""

    def __init__(self, roi: tuple[int, int, int, int], backend: str = "auto",
                 hwnd: int | None = None, foreground_only: bool = False,
                 output_index: int | None = None):
        self.roi = tuple(int(v) for v in roi)
        self.backend = backend
        self.hwnd = hwnd
        self.foreground_only = foreground_only
        self.output_index = output_index
        self.notes: list[str] = []
        self.monitor = self._validate()
        self._camera = None
        self._wgc = None
        self._offset = (self.monitor.left, self.monitor.top)
        self._origin = (0, 0)
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float] | None = None
        self._delivered = 0.0
        # auto：优先窗口捕获（WGC）。它只抓**游戏窗口自己的画面**：
        #   * 不跟别的程序抢 DXGI 桌面复制器（桌面复制被占——录屏/直播/残留进程——
        #     时 COMError，dxcam 直接开不起来，这是玩家机器上最常见的启动失败）；
        #   * 叠层可以光明正大地出现在玩家的录屏/截图里，而不会被定位当成地图内容。
        # 没有窗口句柄时才退回桌面复制（那时才需要让叠层对截屏隐身）。
        order = ((backend,) if backend in ("dxcam", "wgc")
                 else (("wgc", "dxcam") if hwnd else ("dxcam",)))
        last: Exception | None = None
        for name in order:
            try:
                self.backend = name
                if name == "wgc":
                    self._open_wgc()
                else:
                    self._open_dxcam()
                return
            except Exception as exc:                       # noqa: BLE001
                self.notes.append("%s 失败：%s" % (name, exc))
                last = exc
        raise RuntimeError("抓屏开不起来：%s" % (last or "无可用后端"))

    # ---- 初始化 -----------------------------------------------------
    def _validate(self) -> Monitor:
        left, top, right, bottom = self.roi
        if right <= left or bottom <= top:
            raise ValueError(f"ROI 非法：{self.roi}")
        best: tuple[int, Monitor] | None = None
        for mon in monitors():
            overlap_w = min(right, mon.right) - max(left, mon.left)
            overlap_h = min(bottom, mon.bottom) - max(top, mon.top)
            area = max(0, overlap_w) * max(0, overlap_h)
            if area and (best is None or area > best[0]):
                best = (area, mon)
        if best is None:
            raise ValueError(f"ROI 完全在屏幕外：{self.roi}")
        if best[0] < (right - left) * (bottom - top):
            self.notes.append("ROI 跨越显示器边界，超出部分会被裁掉")
        return best[1]

    def _open_dxcam(self) -> None:
        import dxcam

        index = self.output_index
        if index is None:
            index = 0
            centre = ((self.roi[0] + self.roi[2]) // 2, (self.roi[1] + self.roi[3]) // 2)
            for i, mon in enumerate(monitors()):
                if mon.contains(*centre):
                    index = i
                    break
        self._output_index = index
        self._camera = dxcam.create(output_idx=index, output_color="BGR")

    def _open_wgc(self) -> None:
        from windows_capture import WindowsCapture

        hwnd = self.hwnd
        if not hwnd:
            raise RuntimeError("WGC 需要窗口句柄（拿不到游戏窗口）")
        length = _user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value
        if not title:
            raise RuntimeError("WGC 需要窗口标题")
        self._origin = client_rect(hwnd)[:2]
        capture = WindowsCapture(cursor_capture=False, draw_border=False, window_name=title)

        left, top, right, bottom = self.roi
        ox, oy = self._origin

        @capture.event
        def on_frame_arrived(frame, _control) -> None:  # noqa: N802 - 第三方回调命名
            buffer = np.asarray(frame.frame_buffer)
            if buffer.ndim != 3 or buffer.shape[2] < 3:
                return
            h, w = buffer.shape[:2]
            x0, y0 = max(0, left - ox), max(0, top - oy)
            x1, y1 = min(w, right - ox), min(h, bottom - oy)
            if x1 <= x0 or y1 <= y0:
                return
            crop = np.ascontiguousarray(buffer[y0:y1, x0:x1, :3])
            with self._lock:
                self._latest = (crop, time.perf_counter())

        @capture.event
        def on_closed() -> None:  # noqa: N802
            with self._lock:
                self._latest = None

        self._wgc = capture
        capture.start_free_threaded()

    # ---- 取帧 -------------------------------------------------------
    def grab(self) -> tuple[np.ndarray, float] | None:
        if self.foreground_only and self.hwnd and foreground_window() != self.hwnd:
            return None
        return self._grab_dxcam() if self.backend == "dxcam" else self._grab_wgc()

    def _grab_dxcam(self) -> tuple[np.ndarray, float] | None:
        left, top, right, bottom = self.roi
        ox, oy = self._offset
        try:
            frame = self._camera.grab(region=(left - ox, top - oy, right - ox, bottom - oy))
        except Exception:
            return None
        if frame is None:
            return None
        return frame, time.perf_counter()

    def _grab_wgc(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            latest = self._latest
        if latest is None or latest[1] <= self._delivered:
            return None
        self._delivered = latest[1]
        return latest

    def close(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            for name in ("release", "stop"):
                action = getattr(camera, name, None)
                if callable(action):
                    try:
                        action()
                    except Exception:
                        pass
                    break
        wgc, self._wgc = self._wgc, None
        if wgc is not None:
            try:
                wgc.stop()
            except Exception:
                pass

    def __enter__(self) -> "Capture":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
