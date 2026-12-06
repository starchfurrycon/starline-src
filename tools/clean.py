"""清理构建/缓存/临时产物。默认只报告，加 --apply 才真删。

用法
----
    python tools/clean.py              # 只列，不删
    python tools/clean.py --apply      # 执行
    python tools/clean.py --apply --build   # 连 dist/ 一起删

分类
----
    cache     Python 字节码与 pytest 缓存（随时可再生）
    temp      根目录的 tmp_*.py / *.bak / *.log
    shots     调研截图里明显可再生的中间件（本次导出的预览、缩略图缓存）
    build     dist/ 打包产物（要重新打包才回来，默认不动）
    data      运行期落盘（cache/、data/，删了会重新标定/重新建底图缓存）
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GROUPS = {
    "cache": [
        "**/__pycache__",
        ".pytest_cache",
    ],
    "temp": [
        "tmp_*.py",
        "_msg.txt",
        "*.bak",
        "*.spec.bak",
        "selftest.log",
        "starline-error.log",
        "research/_v7_err.txt",
    ],
    # 只收「明显可再生的中间件」：本次会话导出的预览、未展开的变量名产物、
    # 缩略图缓存。调研用的过程图（rp_*/pw_*/mask_*）保留，它们还是证据。
    "shots": [
        "research/shots/_v9_*.png",
        "research/shots/_thumb_*.png",
        "research/shots/mask_{tag}.png",
    ],
    "build": [
        "dist",
        "build",
    ],
    "data": [
        "cache",
        "data",
    ],
}


def _expand(pattern: str) -> list[Path]:
    if any(ch in pattern for ch in "*?"):
        return sorted(p for p in ROOT.glob(pattern) if p.exists())
    path = ROOT / pattern
    return [path] if path.exists() else []


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def main(argv: list[str]) -> int:
    apply_ = "--apply" in argv
    wanted = [a for a in argv if not a.startswith("-")]
    groups = wanted or ["cache", "temp", "shots"]
    if "--build" in argv:
        groups = list(dict.fromkeys(groups + ["build"]))
    if "--data" in argv:
        groups = list(dict.fromkeys(groups + ["data"]))

    total = 0
    removed = 0
    for group in groups:
        patterns = GROUPS.get(group, [])
        if not patterns:
            print(f"未知分类：{group}")
            continue
        print(f"\n[{group}]")
        for pattern in patterns:
            for path in _expand(pattern):
                size = _size(path)
                total += size
                rel = path.relative_to(ROOT)
                print(f"  {'DEL' if apply_ else '   '} {rel}  ({size / 1024 / 1024:.2f} MB)")
                if apply_:
                    try:
                        shutil.rmtree(path) if path.is_dir() else path.unlink()
                        removed += 1
                    except OSError as exc:
                        print(f"      失败：{exc}")

    verb = "已删除" if apply_ else "可删除"
    print(f"\n{verb} {total / 1024 / 1024:.1f} MB / {removed if apply_ else '—'} 项")
    if not apply_:
        print("加 --apply 执行。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
