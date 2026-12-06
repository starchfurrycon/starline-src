"""只读本地资源服务：页面、样式、脚本、随包前端资产。

就这几条路径，其余 404。不再提供底图/瓦片（窗口里没有地图预览了）。
"""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from starline import __version__

WEB = Path(__file__).resolve().parent / "web"

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}


def assets_dir() -> Path:
    return WEB / "assets"


def _safe_child(root: Path, name: str) -> Path | None:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    path = (root / name).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


class _Handler(BaseHTTPRequestHandler):
    server_version = "Starline/" + __version__
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        return

    def do_GET(self) -> None:                      # noqa: N802
        try:
            self._route(self.path.split("?", 1)[0])
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            self._fail(500)

    def _route(self, path: str) -> None:
        if path in ("/", "/index.html"):
            return self._file(WEB / "index.html")
        if path == "/style.css":
            return self._file(WEB / "style.css")
        if path == "/app.js":
            return self._file(WEB / "app.js")
        parts = [p for p in path.split("/") if p]
        if len(parts) == 2 and parts[0] == "assets":
            found = _safe_child(assets_dir(), parts[1])
            return self._file(found, cache=True) if found else self._fail(404)
        return self._fail(404)

    def _file(self, path: Path | None, *, cache: bool = False) -> None:
        if path is None or not path.is_file():
            return self._fail(404)
        try:
            body = path.read_bytes()
        except OSError:
            return self._fail(404)
        if path.suffix.lower() in (".html", ".css", ".js", ".txt"):
            # 文本资源统一按 LF 发：Windows 检出是 CRLF，会让一致性检查飘
            body = body.replace(b"\r\n", b"\n")
        self.send_response(200)
        self.send_header("Content-Type", _MIME.get(path.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, code: int) -> None:
        body = b"not found" if code == 404 else b"error"
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Site:
    """占用 127.0.0.1 的一个随机端口，后台线程跑服务。"""

    def __init__(self) -> None:
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        name="starline-http", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return "http://127.0.0.1:%d/" % self.port

    def close(self) -> None:
        for fn in (self._httpd.shutdown, self._httpd.server_close):
            try:
                fn()
            except Exception:
                pass
