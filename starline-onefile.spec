# -*- mode: python ; coding: utf-8 -*-
"""单文件打包：Starline.exe（PyInstaller onefile）。

打进去的东西只有三样：预生成的底图缓存、固定路线、窗口前端。
运行时 onefile 会把它们解到 %TEMP%\_MEIxxxx（启动 2-3 s）；entry._anchor 把
MapData 的 root/cache 指到包内缓存，所以运行期不写盘、也不受只读安装目录影响。
"""
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)

# 只带"预生成的 level 缓存"，不带 2048 张瓦片：
# 定位只需要 level8(1024²) / level2(4096²) 两张 npz，省掉每次启动解 55 MB 小文件，
# 也省掉重算 4096²（实测启动 8s → 2-3s）。mapdata 支持"只有缓存没有瓦片"的形态。
datas = [
    (str(ROOT / "cache"), "cache"),
    (str(ROOT / "assets" / "routes"), "assets/routes"),
    (str(ROOT / "starline" / "ui" / "web"), "starline/ui/web"),
    (str(ROOT / "assets" / "ui" / "app.ico"), "assets/ui"),
]

# 程序图标：游戏里的任务指引星（金色四芒星）。见 assets/ui/ICON-NOTES.md
ICON = str(ROOT / "assets" / "ui" / "app.ico")

# skia-python 的 .pyd 会 AV 崩溃，如果让它加载 Python 目录里那份旧的 msvcp140。
# 显式带上 System32 的 MSVC 运行时（实测：不加 → import skia 直接 0xC0000005）。
_SYS = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"
_MSVC = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
         "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll")
binaries = [(str(_SYS / name), ".") for name in _MSVC if (_SYS / name).is_file()]
hidden = collect_submodules("starline")
for pkg in ("webview", "clr_loader", "pythonnet", "skia", "dxcam", "win32api",
            "windows_capture"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hidden += h
    except Exception:
        pass

EXCLUDES = [
    "torch", "torchvision", "torchaudio", "transformers", "diffusers", "peft", "trl",
    "accelerate", "bitsandbytes", "huggingface_hub", "tokenizers", "datasets",
    "onnxruntime", "rapidocr_onnxruntime", "ctranslate2", "piper", "av",
    "scipy", "sklearn", "skimage", "statsmodels", "numba", "llvmlite", "sympy",
    "pandas", "pyarrow", "matplotlib", "seaborn", "plotly", "bokeh",
    "PIL", "Pillow", "imageio", "reportlab", "fontTools",
    "playwright", "selenium", "scrapy", "django", "flask", "fastapi", "uvicorn",
    "sqlalchemy", "lxml", "bs4", "h5py", "gensim", "nltk", "jieba", "openai",
    "Crypto", "cryptography", "capstone", "scapy", "yt_dlp", "google",
    "IPython", "jedi", "pytest", "_pytest", "notebook", "jupyter",
    "tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx",
    "jittor", "acb", "astc_encoder", "rtree", "shapely",
    "tests", "research",
]

a = Analysis(
    [str(ROOT / "tools" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Starline",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    icon=ICON,
)
