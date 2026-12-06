"""UI 契约测试：主窗只允许「二选一地图 + 一个动作 + 一行状态」。

这个测试不启动窗口（CI/无头也能跑），它盯的是四个东西：
  1. index.html / style.css / app.js 里不许再出现任何地图渲染依赖；
  2. 页面里只能有一个 <button>（开始导航 ⇄ 结束导航），地图是两个 radio；
  3. app.js 真的调了 begin_navigation(region, tasks) 与 stop_navigation()，
     tasks 是三合一，且**不传 start**（起点固定，由后端预生成路线决定）；
  4. 本地资源服务能把这些文件端出来，且不再端出 vendor/ 里的旧前端库。
"""
from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB = ROOT / "starline" / "ui" / "web"
ASSETS = WEB / "assets"

HTML = (WEB / "index.html").read_text("utf-8")
CSS = (WEB / "style.css").read_text("utf-8")
JS = (WEB / "app.js").read_text("utf-8")

FORBIDDEN_LIBS = ("leaflet", "L.map", "L.CRS", "vendor/", "leaflet.css", "leaflet.js")
TASKS = ("daily_chest", "shiny", "egg")


# ---------------------------------------------------------------- 页面结构
def test_no_map_engine_reference():
    for name, text in (("index.html", HTML), ("style.css", CSS), ("app.js", JS)):
        low = text.lower()
        for bad in FORBIDDEN_LIBS:
            assert bad.lower() not in low, f"{name} 仍然引用 {bad}"


def test_only_two_actions():
    # 唯一按钮 = 开始/结束导航；选图用 role=radio，不是按钮。
    assert HTML.count("<button") == 1
    assert 'id="act"' in HTML
    assert "开始导航" in HTML
    assert 'role="radiogroup"' in HTML
    # 任务勾选、起点下拉、统计栏都必须消失
    assert "<input" not in HTML
    assert "<select" not in HTML
    assert "统计" not in HTML
    assert "起点" not in HTML
    assert "checkbox" not in HTML.lower()


def test_exactly_two_map_choices():
    regions = re.findall(r'data-region="([a-z]+)"', HTML)
    assert regions == ["xysg", "fls"]
    assert "新芽山谷" in HTML and "弗利斯城邦" in HTML
    assert HTML.count('role="radio"') == 2


def test_status_line_is_one_liner():
    m = re.search(r'<footer id="foot">(.*?)</footer>', HTML, re.S)
    assert m, "缺少底部状态行"
    foot = m.group(1)
    assert foot.count("<span") == 1 and 'id="status"' in foot
    assert "待机" in foot
    # 状态行里不许再长出别的读数：没有数字统计、没有进度条
    assert "<b" not in foot and "%" not in foot and not re.search(r"\d", foot)


# ---------------------------------------------------------------- 交互契约
def test_js_calls_bridge_actions():
    assert "begin_navigation" in JS
    assert "stop_navigation" in JS
    # 三合一任务，写死在常量里
    for task in TASKS:
        assert f"'{task}'" in JS
    # 不传第三个参数：起点交给后端预生成路线
    assert re.search(r"begin_navigation\(\s*S\.region\s*,\s*TASKS\s*\)", JS), \
        "begin_navigation 必须只传 (region, tasks)，start 固定为 None"
    assert "preview_points" not in JS and ".plan(" not in JS
    assert "list_tasks" not in JS and "list_starts" not in JS


def test_js_has_no_external_network_refs():
    for name, text in (("index.html", HTML), ("style.css", CSS), ("app.js", JS)):
        assert "http://" not in text and "https://" not in text, f"{name} 里有外链"
        assert "//cdn" not in text


# ---------------------------------------------------------------- 资产落地
def test_fonts_and_icons_are_local():
    assert "@font-face" in CSS
    refs = re.findall(r'url\("(assets/[^"]+)"\)', CSS)
    assert len(refs) >= 5, refs
    for ref in set(refs):
        assert (WEB / ref).is_file(), f"缺少资产 {ref}"
    for font in ("inter-latin-400.woff2", "jetbrains-mono-latin-500.woff2"):
        head = (ASSETS / font).read_bytes()[:4]
        assert head == b"wOF2", f"{font} 不是 woff2"
    # 许可必须跟着资产走，别人打包时才知道能不能发
    for lic in ("INTER-LICENSE.txt", "JETBRAINS-MONO-LICENSE.txt", "LUCIDE-LICENSE.txt"):
        assert (ASSETS / lic).is_file(), f"缺少 {lic}"


# ---------------------------------------------------------------- 窗口尺寸
def test_window_is_small_and_frameless():
    from starline.ui import window

    assert 360 <= window.WIDTH <= 420, window.WIDTH
    assert 260 <= window.HEIGHT <= 300, window.HEIGHT
    assert window.MIN_SIZE[0] >= 320 and window.MIN_SIZE[1] >= 240
    src = Path(window.__file__).read_text("utf-8")
    assert "frameless=True" in src
    assert "easy_drag=False" in src          # 否则点按钮会把窗口拖走
    assert ".pywebview-drag-region" in HTML or "pywebview-drag-region" in HTML


# ---------------------------------------------------------------- 服务端
@pytest.fixture(scope="module")
def site():
    from starline.ui import server

    s = server.Site()
    try:
        yield s
    finally:
        s.close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:      # noqa: S310 - 127.0.0.1
        return r.status, r.headers.get("Content-Type", ""), r.read()


def test_site_serves_ui(site):
    status, ctype, body = _get(site.url)
    assert status == 200 and "text/html" in ctype
    assert b"leaflet" not in body.lower()

    status, ctype, body = _get(site.url + "style.css")
    assert status == 200 and body == CSS.encode()

    status, _, body = _get(site.url + "app.js")
    assert status == 200 and body == JS.encode()


def test_site_serves_local_assets(site):
    status, ctype, body = _get(site.url + "assets/inter-latin-400.woff2")
    assert status == 200 and "font/woff2" in ctype and body[:4] == b"wOF2"
    status, ctype, _ = _get(site.url + "assets/icon-play.svg")
    assert status == 200 and "image/svg" in ctype


def test_site_drops_old_vendor_frontend(site):
    for path in ("vendor/leaflet.js", "vendor/leaflet.css", "icons/chest.png"):
        with pytest.raises(urllib.error.HTTPError) as err:
            _get(site.url + path)
        assert err.value.code == 404
    with pytest.raises(urllib.error.HTTPError):
        _get(site.url + "assets/../server.py")


# ---------------------------------------------------------------- 桥签名
def test_bridge_signature_is_stable():
    import inspect

    from starline.ui.bridge import Bridge

    sig = inspect.signature(Bridge.begin_navigation)
    assert list(sig.parameters) == ["self", "region", "tasks", "start"]
    assert sig.parameters["start"].default is None
    assert inspect.signature(Bridge.stop_navigation).parameters.keys() == {"self"}
