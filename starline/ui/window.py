"""Starline 窗口：pywebview 宿主。

    python -m starline.ui.window        起窗口
    python -m starline.ui.window --help 看参数

窗口只有一个，而且很小（400×272）：选地图（二选一）→ 开始/结束导航，
左下角一行状态。没有地图预览、没有任务勾选、没有起点选择、没有统计栏。
无边框 + 深色，拖拽只在顶栏那一行（pywebview 的 .pywebview-drag-region），
所以拖窗口不会误触按钮。真正的游戏内罗盘属于叠层，不在这一层。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import webview

from . import server
from .bridge import Bridge

TITLE = "Starline"
_LOG_TAIL_BYTES = 4096           # 读 nav.log 只看尾部这么多：一秒一行，读全份没意义
WIDTH, HEIGHT = 400, 272          # 二选一 + 一个动作 + 一行状态，就这么大
MIN_SIZE = (360, 260)
BACKGROUND = "#080D12"           # 与 style.css 的 --bg 一致，避免开窗闪白


def _dpi() -> None:
    """Per-monitor aware：否则 WebView2 的文字会被系统位图拉伸，发虚。"""
    try:
        from .. import winutil
        winutil.dpi_aware()
    except Exception:
        pass


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _user_dir() -> Path:
    """可写目录：与引擎一致（%LOCALAPPDATA%\\Starline），exe 旁边不留任何文件。"""
    from starline import config as cfg_mod
    return Path(cfg_mod.USER_ROOT)


def _child_log() -> Path:
    return _user_dir() / "data" / "nav-child.log"


def _engine_log() -> Path:
    return _user_dir() / "data" / "nav.log"


def _ready_path() -> Path:
    """引擎自己写的"我起来了"标记（只有引擎进程会写，窗口只读）。"""
    return _user_dir() / "data" / "engine.ready"


def _engine_tmp() -> Path:
    """导航子进程专属的 TEMP。

    单文件 exe 拉起自己时，引导器会把归档解到 %TEMP%\\_MEIxxxx。系统盘的临时目录
    会被各种清理工具（管家/CCleaner/存储感知）顺手清掉，一旦清到正在跑的那一份，
    子进程就当场没了——窗口上的表现就是"引擎未运行"，而且一条日志都不留。
    所以子进程用 %LOCALAPPDATA%\\Starline\\engine-tmp，别人不扫这里。
    """
    base = _user_dir() / "engine-tmp"
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        return Path(tempfile.gettempdir())


def _rc_text(rc) -> str:
    """退出码写成两种进制：负数在 Windows 上就是 0xC0000005 这类崩溃码。"""
    if rc is None:
        return "-"
    try:
        value = int(rc)
    except (TypeError, ValueError):
        return str(rc)
    return "%d/0x%08X" % (value, value & 0xFFFFFFFF)


def _clear_ready() -> None:
    try:
        _ready_path().unlink()
    except OSError:
        pass


def _write_nav_config(region: str, tasks: list[str]) -> str:
    """把这次导航的参数写到临时文件，交给子进程读——比命令行 JSON 稳妥。

    只传"哪张图"。叠层要不要对截屏隐身由引擎自己按抓屏后端决定
    （app._must_hide_from_capture：WGC 抓的是游戏窗口，叠层可以光明正大地进录屏；
    dxcam 抓桌面时才必须隐身，否则下一帧会把自己画的线当地图）。
    """
    payload = {"region": str(region)}
    path = Path(tempfile.gettempdir()) / "starline-nav.json"
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    except OSError:
        pass
    return str(path)


class NavHost:
    """用**子进程**跑导航引擎，并且**看着它**。

    为什么不是线程：WebView2 和我们的分层叠加窗在同一个进程里会互相打架——
    点了「开始导航」之后进程直接退出。分进程之后两者各自有自己的消息循环，
    互不可见；GUI 只用返回码和日志判断存活。

    为什么还要一个看护线程：单文件 exe 拉起自己有两段可能失败的地方（引导器解包、
    引擎启停），失败时**不留任何痕迹**——日志空的、事件查看器干净的，窗口上只剩
    一句"引擎未运行"，用户没法查。现在每一跳都记账：谁死、返回码多少、跑了多久、
    重启了几次；并且自动重启（最多 MAX_RESTARTS 次），第二次起换成独立解包目录。
    """

    MAX_RESTARTS = 3
    START_GRACE_S = 15.0        # 单文件冷启动可能十来秒：这段时间不判死，只显示"启动中"
    RESTART_DELAY_S = 1.2
    READY_TTL_S = 30.0          # engine.ready 只有这么久算"刚起来过"

    def __init__(self) -> None:
        self._proc = None
        self._sink = None
        self._lock = threading.Lock()
        self._region: str | None = None
        self._tasks: list[str] = []
        self._armed = False
        self._restarts = 0
        self._error = ""
        self._rc: int | None = None
        self._started_at = 0.0
        self._watch: threading.Thread | None = None

    # ------------------------------------------------------------ 拉起
    def _argv(self, cfg_path: str) -> list[str]:
        argv = [sys.executable]
        if getattr(sys, "frozen", False):
            argv.append("--nav")
        else:
            argv += ["-m", "starline.app"]
        argv += ["--config", cfg_path]
        return argv

    def _env(self, fresh: bool) -> dict:
        env = dict(os.environ)
        # 子进程带上看门狗：GUI 被强杀时它必须自己死，否则叠层会一直挂在桌面上
        env["STARLINE_PARENT_PID"] = str(os.getpid())
        tmp = _engine_tmp()
        env["TEMP"] = str(tmp)
        env["TMP"] = str(tmp)
        if fresh:
            # 不复用父进程的解包目录：从零解一份，绕开"父进程 _MEI 被清理/被锁"
            for key in ("_PYI_ARCHIVE_FILE", "_PYI_APPLICATION_HOME_DIR",
                        "_PYI_PARENT_PROCESS_LEVEL", "_MEIPASS2"):
                env.pop(key, None)
        return env

    def _log_child(self, line: str) -> None:
        """子进程自己不出声的时候，由窗口替它留证据。"""
        try:
            path = _child_log()
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", errors="replace") as handle:
                handle.write(line.rstrip("\n") + "\n")
        except OSError:
            pass

    def _launch_locked(self, fresh: bool = False) -> bool:
        self._stop_locked()
        _clear_ready()
        self._error = ""
        self._rc = None
        self._started_at = time.time()
        sink = None
        try:
            cfg_path = _write_nav_config(self._region or "", list(self._tasks))
            log = _child_log()
            log.parent.mkdir(parents=True, exist_ok=True)
            # append：上一次的死因不能被这次覆盖掉
            sink = open(log, "a", encoding="utf-8", errors="replace")
        except OSError:
            sink = None
            cfg_path = _write_nav_config(self._region or "", list(self._tasks))
        try:
            self._proc = subprocess.Popen(
                self._argv(cfg_path),
                cwd=str(_app_dir()),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env=self._env(fresh),
                stdin=subprocess.DEVNULL,
                stdout=sink if sink is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            self._sink = sink
            self._log_child("[starline] engine spawned pid=%s fresh=%s"
                            % (self._proc.pid, "y" if fresh else "n"))
            return True
        except Exception as exc:                                   # noqa: BLE001
            self._proc = None
            self._sink = None
            self._error = "%s: %s" % (type(exc).__name__, exc)
            self._log_child("[starline] spawn failed: %s" % self._error)
            try:
                if sink is not None:
                    sink.close()
            except Exception:                                      # noqa: BLE001
                pass
            return False

    def begin(self, region: str, tasks: list[str], _info: dict | None = None) -> None:
        with self._lock:
            self._armed = True
            self._region = region
            self._tasks = list(tasks or ())
            self._restarts = 0
            self._launch_locked()
        if self._watch is None or not self._watch.is_alive():
            self._watch = threading.Thread(target=self._watch_loop, daemon=True,
                                           name="engine-watch")
            self._watch.start()

    # ------------------------------------------------------------ 看护
    def _watch_loop(self) -> None:
        """子进程没了就记账 + 重启；重启预算用尽才允许界面报"引擎未运行"。"""
        while True:
            time.sleep(0.5)
            with self._lock:
                if not self._armed:
                    return
                proc = self._proc
                if proc is not None and proc.poll() is None:
                    continue
                if proc is not None:
                    self._rc = proc.poll()
                    self._proc = None
                    self._log_child("[starline] engine exited rc=%s after %.1fs"
                                    % (_rc_text(self._rc), time.time() - self._started_at))
                if self._restarts >= self.MAX_RESTARTS:
                    self._error = self._error or "rc=%s" % (_rc_text(self._rc),)
                    self._armed = False
                    return
                self._restarts += 1
                time.sleep(self.RESTART_DELAY_S)
                # 第二次起换独立解包目录：父进程 _MEI 被清理/被锁时这条路能走通
                self._launch_locked(fresh=self._restarts >= 2)

    def status(self) -> dict:
        """GUI 每 500 ms 读一次：引擎活着吗 + 它现在在干什么。

        导航跑在**子进程**里，对象不共享，所以状态只能靠它自己写的日志传回。
        data/nav.log 每秒一行，字段固定（reason= / fphase= / wait= / rem= / rel= / pose=），
        这里只解析**最后一行**（进程活着与否由 alive() 判断，不看日志新鲜度）。
        """
        info = {"alive": self.alive(), "pid": getattr(self._proc, "pid", 0) or 0,
                "reason": "", "fphase": "", "wait_m": -1.0, "rem_m": -1.0,
                "rel": None, "starting": self._starting(), "restarts": self._restarts,
                "error": self._error, "rc": self._rc}
        try:
            path = _engine_log()
            if not path.is_file():
                return info
            # 只读尾巴：日志一秒一行、跑一整天就是十几万行，整份读进来再 splitlines()
            # 是纯浪费（500 ms 一次）。最后 4 KB 足够覆盖最后一行。
            with open(path, "rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                start = max(0, size - _LOG_TAIL_BYTES)
                handle.seek(start)
                blob = handle.read()
            lines = blob.decode("utf-8", "replace").splitlines()
            if start > 0 and lines:
                lines = lines[1:]                  # 第一行是被切了一半的
            for line in reversed(lines):
                if "reason=" not in line:
                    continue
                for token in line.split():
                    if "=" not in token:
                        continue
                    key, _, value = token.partition("=")
                    if key == "reason":
                        info["reason"] = value
                    elif key == "fphase":
                        info["fphase"] = value
                    elif key == "rem":
                        try:
                            info["rem_m"] = float(value)
                        except ValueError:
                            pass
                    elif key == "wait":
                        try:
                            info["wait_m"] = float(value)
                        except ValueError:
                            pass
                    elif key == "rel" and value not in ("n/a", "-"):
                        try:
                            info["rel"] = float(value)
                        except ValueError:
                            pass
                break
        except Exception:
            pass
        return info

    def _starting(self) -> bool:
        """"刚拉起来还没到 15 秒"——这段时间别急着说引擎挂了。"""
        if not self._armed:
            return False
        if self.alive():
            return False
        if time.time() - self._started_at >= self.START_GRACE_S:
            return False
        return True

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=2.5)
            except Exception:
                # terminate 之后还活着：连进程树一起收，否则叠层会一直挂在桌面上
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    proc.kill()
        except Exception:
            pass

    def stop(self) -> None:
        with self._lock:
            self._armed = False
            self._stop_locked()
            self._restarts = 0
            self._started_at = 0.0
        _clear_ready()

    def alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def snapshot(self):
        return None          # 跨进程不共享对象；GUI 的 state() 只报 armed/idle


HOST = NavHost()


def create_window(bridge: Bridge | None = None,
                  site: server.Site | None = None) -> tuple[webview.Window, Bridge, server.Site]:
    """建窗口但不进事件循环（截图脚本与 run() 共用）。"""
    site = site or server.Site()
    bridge = bridge or Bridge(on_begin=HOST.begin, snapshot=HOST.snapshot,
                              on_stop=HOST.stop, status=HOST.status)
    win = webview.create_window(
        TITLE, site.url,
        js_api=bridge,
        width=WIDTH, height=HEIGHT,
        min_size=MIN_SIZE,
        frameless=True,          # 无边框：整块只有内容和一道 1px 描边
        easy_drag=False,         # 不让整窗可拖，否则点按钮会顺带把窗口拉走
        resizable=False,         # 尺寸是排版算好的，放开会露出空白
        background_color=BACKGROUND,
        text_select=False,
        zoomable=False,
        draggable=False,
        confirm_close=False,
    )
    # 前端右上角的关闭要能销毁窗口，而桥本身拿不到 Window 引用，建好后回填。
    def _on_close() -> None:
        # 关窗即收工：先停子进程（叠层随之消失），再销毁窗口
        try:
            HOST.stop()
        finally:
            win.destroy()

    try:
        bridge.set_quit(_on_close)
    except Exception:
        pass
    # Alt+F4 / 任务栏关闭也要走同一条路
    try:
        win.events.closed += lambda: HOST.stop()
    except Exception:
        pass
    return win, bridge, site


def _notify_running() -> None:
    """第二次双击时给一句提示，而不是静默什么都不发生。"""
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, "Starline 已经在运行了。\n窗口在任务栏里；如果看不见，先把它关掉再重开。",
            "Starline", 0x40)
    except Exception:                                  # noqa: BLE001
        pass


def run() -> int:
    _dpi()
    site = server.Site()
    bridge = Bridge(on_begin=HOST.begin, snapshot=HOST.snapshot, on_stop=HOST.stop,
                    status=HOST.status)
    try:
        create_window(bridge=bridge, site=site)
        webview.start()
    except Exception:
        return 1
    finally:
        HOST.stop()
        site.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="starline.ui.window", add_help=True)
    ap.parse_args(argv)
    return run()


if __name__ == "__main__":
    sys.exit(main())
