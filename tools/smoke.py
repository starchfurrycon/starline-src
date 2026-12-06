"""冒烟：不打开游戏也能确认三件事 —— 底图、路线、罗盘渲染。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from starline import hud, mapdata, routefix                      # noqa: E402
from starline.guidance import Guidance, Phase                    # noqa: E402


def main() -> int:
    maps = mapdata.MapData()
    print("底图区域：", maps.regions)
    for region in maps.regions:
        route = routefix.load(region)
        print("路线 %-5s %s" % (region, "缺失" if route is None else
                               "%.0f m / %d 点" % (route.length, len(route.points))))
    img = hud.render(Guidance(phase=Phase.NAVIGATING, rel=15.0), 1600, 136, 1.0)
    print("罗盘渲染：", "ok" if img is not None and img.any() else "空帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
