"""生成程序图标：assets/ui/app.ico（+ 母版 app.png）。

图标画的是《蓝色星原：旅谣》任务指引标记的骨架——金色四芒星 + 四个方向的小圆点，
深色圆角底板保证在 16/24 px 的菜单栏里也看得清。形状取自游戏内 UI 贴图
`Tex guide task guide01.png`（社区 wiki 上的任务引导截图），这里按同样的几何重绘，
所以任何尺寸都是清晰的（直接缩贴图在 32 px 会糊成一团）。

    python tools/make_icon.py            # 覆盖 assets/ui/app.ico / app.png

只依赖 Pillow；不读任何游戏文件。
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT_ICO = ROOT / "assets" / "ui" / "app.ico"
OUT_PNG = ROOT / "assets" / "ui" / "app.png"

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
TOP = (24, 34, 47)
BOTTOM = (9, 13, 19)
GOLD = (255, 214, 140, 255)
GOLD_HOT = (255, 246, 222, 255)
ARM = 0.375           # 外半径（相对画布）：四周留白，别顶到圆角边上
WAIST = 0.26          # 内半径：越小越尖
DOT_R = 0.022
SS = 4                # 超采样倍数


def _tile(size: int) -> Image.Image:
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(grad)
    for y in range(size):
        f = y / max(1, size - 1)
        c = tuple(int(TOP[i] * (1 - f) + BOTTOM[i] * f) for i in range(3))
        d.line([(0, y), (size, y)], fill=c + (255,))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1],
                                           radius=int(size * 0.22), fill=255)
    bg.paste(grad, (0, 0), mask)
    return bg


def _star(size: int, *, glow: float = 1.0) -> Image.Image:
    S = size * SS
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = S / 2
    outer, waist = S * ARM, S * ARM * WAIST
    pts = []
    for i in range(8):
        ang = -math.pi / 2 + i * math.pi / 4
        rad = outer if i % 2 == 0 else waist
        pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))

    if glow > 0:
        halo = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        ImageDraw.Draw(halo).polygon(pts, fill=(255, 208, 130, int(90 * glow)))
        halo = halo.filter(ImageFilter.GaussianBlur(S * 0.055))
        layer.alpha_composite(halo)

    d.polygon(pts, fill=GOLD, outline=(255, 236, 190, 255))
    d.polygon([(cx + (x - cx) * 0.52, cy + (y - cy) * 0.52) for x, y in pts],
              fill=GOLD_HOT)
    for ang in (-90, 0, 90, 180):
        a = math.radians(ang)
        px, py = cx + math.cos(a) * S * 0.335, cy + math.sin(a) * S * 0.335
        r = max(1.0, S * DOT_R)
        d.ellipse([px - r, py - r, px + r, py + r], fill=(255, 226, 160, 235))
    return layer.resize((size, size), Image.LANCZOS)


def icon(size: int) -> Image.Image:
    canvas = _tile(size)
    canvas.alpha_composite(_star(size, glow=1.6 if size >= 128 else 1.0), (0, 0))
    return canvas


def main() -> int:
    OUT_ICO.parent.mkdir(parents=True, exist_ok=True)
    frames = {s: icon(s) for s in SIZES}
    frames[256].save(OUT_PNG)
    frames[256].save(OUT_ICO, format="ICO", sizes=[(s, s) for s in SIZES],
                     append_images=[frames[s] for s in SIZES if s != 256])
    print("wrote %s (%d px) and %s (%d sizes)" % (OUT_PNG.name, 256, OUT_ICO.name, len(SIZES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
