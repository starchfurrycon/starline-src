"""Win32 小工具：DPI、本进程/游戏进程的提权级别。

窗口查找与客户区几何在 capture.py（client_rect / find_window），叠层在 overlay.py；
这里只剩"进程级"的几个查询，避免同一件事有两个实现。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as w

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.SetProcessDpiAwarenessContext.restype = w.BOOL


def dpi_aware() -> None:
    """Per-monitor v2；失败再退回 system aware。"""
    try:
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def _pid_of(hwnd: int) -> int:
    pid = w.DWORD()
    user32.GetWindowThreadProcessId(w.HWND(hwnd), ctypes.byref(pid))
    return pid.value


# ---------------------------------------------------------------- 提权诊断
def elevation_of(pid: int) -> bool | None:
    """进程是否是提权（admin）级别。拿不到就返回 None，不猜。"""
    if not pid:
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, int(pid))     # QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            token = w.HANDLE()
            if not advapi32.OpenProcessToken(handle, 0x0008, ctypes.byref(token)):
                return None
            try:
                class _Elev(ctypes.Structure):
                    _fields_ = [("TokenIsElevated", w.DWORD)]
                info = _Elev()
                size = w.DWORD()
                if not advapi32.GetTokenInformation(token, 20, ctypes.byref(info),
                                                    ctypes.sizeof(info), ctypes.byref(size)):
                    return None
                return bool(info.TokenIsElevated)
            finally:
                kernel32.CloseHandle(token)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:                                              # noqa: BLE001
        return None


def self_elevated() -> bool | None:
    return elevation_of(ctypes.windll.kernel32.GetCurrentProcessId())


def game_elevated(hwnd: int) -> bool | None:
    return elevation_of(_pid_of(hwnd)) if hwnd else None


def overlay_note(hwnd: int) -> str:
    """一句权限说明（只用于日志/体检，不再据此做任何开关）。

    实测（tools/overlay_check.py）：非提权进程的 topmost 分层窗口照常画在提权游戏
    之上，且不会抢焦点（前台窗口不变）。UIPI 管的是消息与输入，不是 z 序。
    """
    return "elev self=%s game=%s" % (self_elevated(), game_elevated(hwnd))
