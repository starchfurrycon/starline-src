"""Starline 图形界面：pywebview 小窗（400×272）。

入口：```python -m starline.ui.window```
分层：
    window.py  宿主（无边框窗口、启动、拼导航子进程）
    bridge.py  暴露给前端的 JSON 方法（区域/导航开始与结束/状态/退出）
    server.py  127.0.0.1 上的只读资源服务（页面、样式、脚本、assets/ 字体图标）
    web/       前端（原生 HTML/CSS/JS，字体与图标随包落地，无外部资源）

界面只做两件事：二选一地图、开始/结束导航；左下角一行状态。
"""
from __future__ import annotations

__all__ = ["Bridge"]


def __getattr__(name: str):
    # 只有真用到 Bridge 时才拉起 numpy / 引擎依赖
    if name == "Bridge":
        from .bridge import Bridge
        return Bridge
    raise AttributeError(name)
