# 前端资产（随包落地，离线可用）

主窗不联网，也不引用任何 CDN。下面每个文件都来自可再分发的开源项目，
许可原文就在同目录，打包/再发布时一并带上即可。

| 文件 | 来源 | 版本 | 许可 |
|---|---|---|---|
| inter-latin-400/500/600.woff2 | [Inter](https://rsms.me/inter/) via @fontsource/inter | 5.2.5 | SIL OFL 1.1（`INTER-LICENSE.txt`） |
| jetbrains-mono-latin-500.woff2 | [JetBrains Mono](https://www.jetbrains.com/lp/mono/) via @fontsource/jetbrains-mono | 5.1.1 | SIL OFL 1.1（`JETBRAINS-MONO-LICENSE.txt`） |
| icon-compass / map-pin / play / stop / x.svg | [Lucide](https://lucide.dev)（lucide-static） | 0.468.0 | ISC（`LUCIDE-LICENSE.txt`） |

说明：

- 字体只取了 **latin 子集**（每个 21–24 KB）。中文不作为字体文件随包走，
  直接落到系统字体（Microsoft YaHei UI / 苹方）——省 5 MB，且中文更清晰。
- 图标在 CSS 里以 `mask-image` 使用：形状取 SVG 的 alpha，颜色由 `currentColor`
  决定，所以"开始/结束"两个态共用一个文件、换色不换图，也不需要多份图标。
- 排版口径：Inter 做拉丁与数字，JetBrains Mono 只用于 `xysg` / `fls` 这类键名，
  一眼能看出"这是给机器看的"。

字体落盘命令（需要重新取时用）：

    curl -o inter-latin-400.woff2 https://cdn.jsdelivr.net/npm/@fontsource/inter@5.2.5/files/inter-latin-400-normal.woff2
    curl -o jetbrains-mono-latin-500.woff2 https://cdn.jsdelivr.net/npm/@fontsource/jetbrains-mono@5.1.1/files/jetbrains-mono-latin-500-normal.woff2
    curl -o icon-play.svg https://cdn.jsdelivr.net/npm/lucide-static@0.468.0/icons/play.svg
