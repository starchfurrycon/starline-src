"""分层条带窗（仅 Win32，无框架）：WS_EX_LAYERED + UpdateLayeredWindow 逐像素 alpha。

设计约束（PLAN §3.1 / §4.5）：
- 不是全屏覆盖：只有 width x height 的一条带，位置由前台窗口客户区推出。
- per-pixel alpha 必须走 UpdateLayeredWindow；color-key 会毁掉抗锯齿。
- WS_EX_LAYERED|WS_EX_TRANSPARENT|WS_EX_TOOLWINDOW|WS_EX_NOACTIVATE：穿透、不进 Alt-Tab、不夺焦。
- 对游戏进程只读可执行名（GetWindowThreadProcessId + QueryFullProcessImageNameW），
  不注入、不读内存、不模拟输入、不改游戏窗口。
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import numpy as np

GEOMETRY_REF_HEIGHT = 1600.0     # 几何基准：client 高 1600
# 条带几何（v4，用户拍板）：水平居中，宽 0.625·client_w、高 0.075·client_h，
# 上沿压在顶部快捷栏(y≈80)之下 —— 2560x1600 → (480, 96, 1600, 120)，中心 y=156。
BAR_WIDTH_RATIO = 0.625
BAR_HEIGHT_RATIO = 0.075
BAR_CENTER_Y_RATIO = 0.0975

# --- 样式与常量 ---
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
WS_POPUP = 0x80000000
SW_SHOWNOACTIVATE = 4
SW_HIDE = 0
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
HWND_TOPMOST = -1
GWL_EXSTYLE = -20
ULW_ALPHA = 0x00000002
WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
HTTRANSPARENT = -1
WM_ERASEBKGND = 0x0014
WM_NCHITTEST = 0x0084
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_DWORD = wintypes.DWORD
_UINT = wintypes.UINT
_LRESULT = ctypes.c_ssize_t
_HWND = wintypes.HWND
_HDC = wintypes.HDC
_HBITMAP = wintypes.HBITMAP
_HGDIOBJ = wintypes.HGDIOBJ
_VOIDP = ctypes.c_void_p
_LPCWSTR = wintypes.LPCWSTR

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


class _WNDCLASSEX(ctypes.Structure):
    _fields_ = [("cbSize", _UINT), ("style", _UINT), ("lpfnWndProc", _VOIDP),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", _VOIDP), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", _LPCWSTR), ("lpszClassName", _LPCWSTR),
                ("hIconSm", wintypes.HICON)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", _DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                ("biCompression", _DWORD), ("biSizeImage", _DWORD),
                ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                ("biClrUsed", _DWORD), ("biClrImportant", _DWORD)]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", _DWORD * 3)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MSG(ctypes.Structure):
    _fields_ = [("hwnd", _HWND), ("message", _UINT), ("wParam", ctypes.c_size_t),
                ("lParam", ctypes.c_ssize_t), ("time", _DWORD), ("pt", _POINT)]


_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, _HWND, _UINT, ctypes.c_size_t, ctypes.c_ssize_t)

_user32.DefWindowProcW.argtypes = [_HWND, _UINT, ctypes.c_size_t, ctypes.c_ssize_t]
_user32.DefWindowProcW.restype = _LRESULT
_user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEX)]
_user32.RegisterClassExW.restype = wintypes.WORD
_user32.CreateWindowExW.argtypes = [_DWORD, _LPCWSTR, _LPCWSTR, _DWORD, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, _HWND, wintypes.HMENU,
                                    wintypes.HINSTANCE, _VOIDP]
_user32.CreateWindowExW.restype = _HWND
_user32.DestroyWindow.argtypes = [_HWND]
_user32.IsWindow.argtypes = [_HWND]
_user32.ShowWindow.argtypes = [_HWND, ctypes.c_int]
_user32.SetWindowPos.argtypes = [_HWND, _HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, _UINT]
_user32.GetWindowLongW.argtypes = [_HWND, ctypes.c_int]
_user32.GetWindowLongW.restype = ctypes.c_long
_user32.UpdateLayeredWindow.argtypes = [_HWND, _HDC, ctypes.POINTER(_POINT), ctypes.POINTER(_SIZE),
                                        _HDC, ctypes.POINTER(_POINT), _DWORD,
                                        ctypes.POINTER(_BLENDFUNCTION), _DWORD]
_user32.SetWindowDisplayAffinity.argtypes = [_HWND, _DWORD]
_user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.GetForegroundWindow.restype = _HWND
_user32.IsWindowVisible.argtypes = [_HWND]
_user32.GetWindowRect.argtypes = [_HWND, ctypes.POINTER(_RECT)]
_user32.WindowFromPoint.argtypes = [_POINT]
_user32.WindowFromPoint.restype = _HWND
_user32.GetWindowThreadProcessId.argtypes = [_HWND, ctypes.POINTER(_DWORD)]
_user32.GetWindowThreadProcessId.restype = _DWORD
_user32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
_user32.DispatchMessageW.restype = _LRESULT
_user32.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), _HWND, _UINT, _UINT, _UINT]
_user32.GetClientRect.argtypes = [_HWND, ctypes.POINTER(_RECT)]
_user32.ClientToScreen.argtypes = [_HWND, ctypes.POINTER(_POINT)]
_user32.SetProcessDPIAware.restype = wintypes.BOOL
_gdi32.CreateCompatibleDC.argtypes = [_HDC]
_gdi32.CreateCompatibleDC.restype = _HDC
_gdi32.CreateDIBSection.argtypes = [_HDC, ctypes.POINTER(_BITMAPINFO), _UINT,
                                   ctypes.POINTER(_VOIDP), wintypes.HANDLE, _DWORD]
_gdi32.CreateDIBSection.restype = _HBITMAP
_gdi32.SelectObject.argtypes = [_HDC, _HGDIOBJ]
_gdi32.SelectObject.restype = _HGDIOBJ
_gdi32.DeleteObject.argtypes = [_HGDIOBJ]
_gdi32.DeleteDC.argtypes = [_HDC]
_kernel32.OpenProcess.argtypes = [_DWORD, wintypes.BOOL, _DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, _DWORD, wintypes.LPWSTR,
                                                 ctypes.POINTER(_DWORD)]
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL


WM_MOUSEACTIVATE = 0x0021
MA_NOACTIVATE = 3


@_WNDPROC
def _wndproc(hwnd, msg, wparam, lparam):
    if msg == WM_ERASEBKGND:
        return 1
    if msg == WM_NCHITTEST:
        return HTTRANSPARENT          # 鼠标穿透：点哪都落到游戏上
    if msg == WM_MOUSEACTIVATE:
        return MA_NOACTIVATE          # 就算被点到也不激活（不抢焦点）
    return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_CLASS_NAME = "StarlineBarWindow"
_class_registered = False


def _ensure_class() -> None:
    global _class_registered
    if _class_registered:
        return
    wc = _WNDCLASSEX()
    wc.cbSize = ctypes.sizeof(_WNDCLASSEX)
    wc.style = 0
    wc.lpfnWndProc = ctypes.cast(_wndproc, _VOIDP)
    wc.hInstance = None
    wc.hCursor = None
    wc.hbrBackground = None
    wc.lpszClassName = _CLASS_NAME
    if not _user32.RegisterClassExW(ctypes.byref(wc)):
        err = ctypes.get_last_error()
        if err not in (1410,):                    # ERROR_CLASS_ALREADY_EXISTS
            raise ctypes.WinError(err)
    _class_registered = True


def enable_dpi_awareness() -> None:
    """进程级 per-monitor DPI 感知；重复调用无副作用。"""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        _user32.SetProcessDPIAware()
    except Exception:
        pass


enable_dpi_awareness()      # 必须在建窗前生效；重复调用无副作用


def bar_geometry(client_rect: tuple[int, int, int, int], cfg=None) -> tuple[int, int, int, int]:
    """由游戏客户区矩形推出条带窗 (x, y, w, h)。

    水平居中、贴顶部快捷栏下沿；与右上队伍栏的重叠由 hud 的局部降透明处理。
    所有几何按 client 宽高比例给出（2560x1600 → 480, 96, 1600, 120）。
    """
    left, top, right, bottom = client_rect
    cw, ch = max(1, right - left), max(1, bottom - top)
    width = max(64, int(round(BAR_WIDTH_RATIO * cw)))
    height = max(24, int(round(BAR_HEIGHT_RATIO * ch)))
    x = left + (cw - width) // 2                       # 水平居中（不再贴安全区左侧）
    y = top + int(round(BAR_CENTER_Y_RATIO * ch)) - height // 2
    return x, y, width, height


def foreground_exe_name() -> str | None:
    """前台窗口所属进程名（不含路径、不含 .exe）。只读元数据，不读内存。"""
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return None
    pid = _DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return None
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = _DWORD(1024)
        if not _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return buf.value.rsplit("\\", 1)[-1].rsplit(".", 1)[0]
    finally:
        _kernel32.CloseHandle(handle)


def foreground_is_game(exe: str = "AzurPromilia") -> bool:
    name = foreground_exe_name()
    return bool(name) and name.lower() == exe.lower()


_LIVE: "set[object]" = set()


def close_all() -> None:
    """销毁所有还活着的叠层窗口（退出时调用，保证桌面上不残留）。"""
    for win in list(_LIVE):
        try:
            win.close()
        except Exception:                                    # noqa: BLE001
            pass
        _LIVE.discard(win)


class BarWindow:
    """一条 1180x80 的分层条带窗（尺寸随客户区高度缩放）。"""

    def __init__(self, width: int, height: int, cfg=None) -> None:
        enable_dpi_awareness()
        _ensure_class()
        self.cfg = cfg
        self.width = max(64, int(width))
        self.height = max(24, int(height))
        self._hwnd = None
        _LIVE.add(self)
        self._memdc = None
        self._hbm = None
        self.buf: np.ndarray | None = None
        self._pos = (0, 0)
        self._visible = False
        self._excluded = True
        self.excluded_ok = True
        self.last_blit_ms = 0.0
        self._make_surface()
        self.ensure()

    # ---- 表面 ----
    def _make_surface(self) -> None:
        self._memdc = _gdi32.CreateCompatibleDC(None)
        info = _BITMAPINFO()
        head = info.bmiHeader
        head.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        head.biWidth = self.width
        head.biHeight = -self.height              # top-down
        head.biPlanes = 1
        head.biBitCount = 32
        head.biCompression = 0                    # BI_RGB
        bits = _VOIDP()
        self._hbm = _gdi32.CreateDIBSection(self._memdc, ctypes.byref(info), 0,
                                            ctypes.byref(bits), None, 0)
        if not self._hbm:
            raise ctypes.WinError(ctypes.get_last_error())
        _gdi32.SelectObject(self._memdc, self._hbm)
        raw = (ctypes.c_ubyte * (self.width * self.height * 4)).from_address(bits.value)
        self.buf = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 4)

    def _release_surface(self) -> None:
        if self._hbm:
            _gdi32.DeleteObject(self._hbm)
            self._hbm = None
        if self._memdc:
            _gdi32.DeleteDC(self._memdc)
            self._memdc = None
        self.buf = None

    # ---- 窗口 ----
    def _ex_style(self) -> int:
        return (WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE | WS_EX_TOPMOST)

    def _create(self) -> None:
        ex = self._ex_style()
        self._hwnd = _user32.CreateWindowExW(ex, _CLASS_NAME, "starline", WS_POPUP,
                                             self._pos[0], self._pos[1], self.width,
                                             self.height, None, None, None, None)
        if not self._hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self.set_excluded_from_capture(self._excluded)

    def _destroy(self) -> None:
        if self._hwnd and _user32.IsWindow(self._hwnd):
            _user32.DestroyWindow(self._hwnd)
        self._hwnd = None
        self._visible = False

    def resize(self, width: int, height: int) -> None:
        """尺寸变化（分辨率/DPI 变化）时重建表面与窗口。"""
        width, height = max(64, int(width)), max(24, int(height))
        if (width, height) == (self.width, self.height):
            return
        self.width, self.height = width, height
        self._release_surface()
        self._make_surface()
        if self._hwnd:
            _user32.SetWindowPos(self._hwnd, HWND_TOPMOST, self._pos[0], self._pos[1],
                                 self.width, self.height, SWP_NOACTIVATE | SWP_NOZORDER)

    def ensure(self) -> bool:
        """窗口存活/样式自检：句柄失效或样式被改动就静默重建。"""
        if self._hwnd and _user32.IsWindow(self._hwnd):
            style = _user32.GetWindowLongW(self._hwnd, GWL_EXSTYLE) & 0xFFFFFFFF
            keep = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            if (style & keep) == keep:
                return True
            self._destroy()
        self._create()
        if self.buf is None:
            self._make_surface()
        if self._visible:
            self._apply_topmost()
            _user32.ShowWindow(self._hwnd, SW_SHOWNOACTIVATE)
            self._visible = True
        return bool(self._hwnd)

    def _apply_topmost(self) -> None:
        _user32.SetWindowPos(self._hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    # ---- 对外接口（PLAN §3.3 契约） ----
    def show(self) -> None:
        self.ensure()
        _user32.ShowWindow(self._hwnd, SW_SHOWNOACTIVATE)
        self._apply_topmost()
        self._visible = True

    def hide(self) -> None:
        if self._hwnd and _user32.IsWindow(self._hwnd):
            _user32.ShowWindow(self._hwnd, SW_HIDE)
        self._visible = False

    def blit(self, argb: np.ndarray, x: int | None = None, y: int | None = None) -> None:
        """把 BGRA(premul) 缓冲推到屏幕；同时把窗口移到 (x, y)。"""
        frame = np.ascontiguousarray(argb, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 4:
            raise ValueError("blit 需要 (h, w, 4) 的 BGRA 缓冲")
        self.ensure()
        if frame.shape[:2] != (self.height, self.width):
            self.resize(frame.shape[1], frame.shape[0])
        np.copyto(self.buf, frame)
        if x is not None and y is not None:
            self._pos = (int(x), int(y))
        dst = _POINT(self._pos[0], self._pos[1])
        size = _SIZE(self.width, self.height)
        src = _POINT(0, 0)
        blend = _BLENDFUNCTION(0, 0, 255, 1)       # AC_SRC_OVER + AC_SRC_ALPHA
        start = time.perf_counter()
        ok = _user32.UpdateLayeredWindow(self._hwnd, None, ctypes.byref(dst),
                                         ctypes.byref(size), self._memdc,
                                         ctypes.byref(src), 0, ctypes.byref(blend), ULW_ALPHA)
        self.last_blit_ms = (time.perf_counter() - start) * 1000.0
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def set_excluded_from_capture(self, on: bool) -> bool:
        """WDA_EXCLUDEFROMCAPTURE：自身不被 dxcam/录屏抓到（子窗口不继承，故无子窗口）。

        返回是否成功。失败不等于崩，但**必须让上层知道**：叠加层画在小地图上时，
        如果没能被排除出捕获，下一帧定位就会把我们自己画的线当成地图内容（正反馈）。
        """
        self._excluded = bool(on)
        if not self._hwnd:
            return False
        affinity = WDA_EXCLUDEFROMCAPTURE if on else WDA_NONE
        self.excluded_ok = bool(_user32.SetWindowDisplayAffinity(self._hwnd, affinity))
        return self.excluded_ok

    def reposition(self, client_rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """跟随前台窗口客户区重算位置（必要时连尺寸一起变）。"""
        x, y, w, h = bar_geometry(client_rect, self.cfg)
        if (w, h) != (self.width, self.height):
            self.resize(w, h)
        self._pos = (x, y)
        if self._hwnd and _user32.IsWindow(self._hwnd):
            _user32.SetWindowPos(self._hwnd, HWND_TOPMOST, x, y, self.width, self.height,
                                 SWP_NOACTIVATE | SWP_NOZORDER)
        return x, y, self.width, self.height

    def pump(self) -> int:
        """消息泵：每帧调用一次，非阻塞。"""
        msg = _MSG()
        count = 0
        while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):   # PM_REMOVE
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))
            count += 1
        return count

    # ---- 诊断 ----
    @property
    def excluded(self) -> bool:
        """当前是否设置了"对截屏隐身"（上层的开关比对不许直接摸 _excluded）。"""
        return bool(self._excluded)

    @property
    def hwnd(self) -> int | None:
        return self._hwnd

    @property
    def visible(self) -> bool:
        return bool(self._hwnd and _user32.IsWindowVisible(self._hwnd))

    @property
    def ex_style(self) -> int:
        if not self._hwnd:
            return 0
        return _user32.GetWindowLongW(self._hwnd, GWL_EXSTYLE) & 0xFFFFFFFF

    def rect(self) -> tuple[int, int, int, int]:
        box = _RECT()
        if self._hwnd and _user32.GetWindowRect(self._hwnd, ctypes.byref(box)):
            return (box.left, box.top, box.right, box.bottom)
        return (0, 0, 0, 0)

    def reposition_to(self, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        """按显式几何重定位（小地图叠加窗用它，不跟随罗盘带的几何）。"""
        if (w, h) != (self.width, self.height):
            self.resize(w, h)
        self._pos = (int(x), int(y))
        if self._hwnd and _user32.IsWindow(self._hwnd):
            _user32.SetWindowPos(self._hwnd, HWND_TOPMOST, int(x), int(y), self.width,
                                 self.height, SWP_NOACTIVATE | SWP_NOZORDER)
        return int(x), int(y), self.width, self.height

    def close(self) -> None:
        self._destroy()
        self._release_surface()
        _LIVE.discard(self)

    def __enter__(self) -> "BarWindow":
        return self

    def __exit__(self, *exc) -> None:
        self.close()