"""退出保障：叠层绝不能留在玩家画面上。

两件事：
1. **父进程看门狗** —— GUI 被强杀（任务管理器、崩溃）时，导航子进程自己也退出，
   否则那个置顶叠层会一直盖在游戏上（"关了窗口叠层还在"就是这么来的）。
2. **信号处理** —— SIGTERM/SIGINT/SIGBREAK 直接硬退，不走半截清理。

被 GUI 拉起时，父进程会通过环境变量 STARLINE_PARENT_PID 传自己的 PID。
"""
from __future__ import annotations

import os
import signal
import threading
import time

WATCHDOG_TICK_S = 0.4


def hard_exit() -> None:
    """立刻退出：叠层窗口随进程消失，不给"卡一半"的机会。"""
    try:
        from starline import overlay
        overlay.close_all()
    except Exception:                                        # noqa: BLE001
        pass
    os._exit(0)


def _parent_pid() -> int:
    """真正的父进程 PID（Toolhelp 版 getppid：Python 的 os.getppid 在 Windows 上不可靠）。

    单文件 exe 是"引导进程 + 真正的应用进程"两层，所以被 --config 拉起的导航进程
    的直接父进程是引导进程；引导进程被 kill 时，应用进程必须跟着走。
    """
    try:
        import ctypes
        from ctypes import wintypes as w
        kernel32 = ctypes.windll.kernel32
        TH32CS_SNAPPROCESS = 0x00000002

        class PROCESSENTRY32(ctypes.Structure):
            _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD),
                        ("th32ProcessID", w.DWORD), ("th32DefaultHeapID", ctypes.c_void_p),
                        ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
                        ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", ctypes.c_long),
                        ("dwFlags", w.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap:
            return 0
        entry = PROCESSENTRY32()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32)
        me = os.getpid()
        parent = 0
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.th32ProcessID == me:
                parent = int(entry.th32ParentProcessID)
                break
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
        kernel32.CloseHandle(snap)
        return parent if parent != me else 0
    except Exception:                                        # noqa: BLE001
        return 0


def _watch_parent() -> None:
    """盯住 GUI（环境变量）与直接父进程（引导进程），任意一个死掉就退出。"""
    pids = []
    raw = os.environ.get("STARLINE_PARENT_PID", "")
    if raw.isdigit():
        pids.append(int(raw))
    parent = _parent_pid()
    if parent and parent not in pids:
        pids.append(parent)
    if not pids:
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handles = [h for h in (kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
                               for pid in pids) if h]
    except Exception:                                        # noqa: BLE001
        return
    if not handles:
        return

    def loop() -> None:
        while True:
            for handle in handles:
                if kernel32.WaitForSingleObject(handle, 0) == 0:   # 父进程已退出
                    hard_exit()
            time.sleep(WATCHDOG_TICK_S)

    threading.Thread(target=loop, daemon=True, name="parent-watch").start()


def _signals() -> None:
    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, lambda *_a: hard_exit())
        except Exception:                                    # noqa: BLE001
            pass


def install() -> None:
    _signals()
    _watch_parent()
