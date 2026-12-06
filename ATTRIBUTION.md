# 素材来源与授权

本仓库的**代码**以 MIT 发布（见 LICENSE）。下面这些不是本仓库作者的版权物，
只是为了让"定位/路线"可复现而随仓库提供，或按原许可使用：

| 内容 | 位置 | 来源 | 说明 |
|---|---|---|---|
| 地图底图瓦片 | `assets/tiles/` | 社区地图资料（B站 Wiki 社区地图 / 星原档案室） | 仅用于本机图像匹配；版权归社区作者 |
| 闭环路线数据 | `assets/routes/` | 故障杭州人《普罗米利亚路线图》三条攻略线 + 本仓库离线工具连成的闭环 | 路线版权归原作者；`tools/route_from_map.py` / `build_loop.py` 可复现 |
| AP 地图数据 | `assets/ap/` | [APbetterMap](https://github.com/KaCarl19/APbetterMap)（MIT） | 定位算法与地图数据来自该项目 |
| 任务指引星图标 | `assets/ui/` | 游戏内 UI 贴图 `Tex guide task guide01.png` | 按同样几何重绘，版权归游戏权利人 |
| 字体 | `starline/ui/web/assets/` | Inter / JetBrains Mono（SIL OFL 1.1） | 随包分发，遵守 OFL |
| 图标集 | `starline/ui/web/assets/` | Lucide（ISC） | 见各文件头 |
| 截图 | `docs/img/` | 本仓库作者在游戏内截取 | 无昵称/UID；游戏画面版权归游戏权利人 |

**不随仓库分发**（需要的话请自行准备）：

- `research/_live20.npz`：398 帧真实录像的定位回归语料（约 67 MB）。缺失时 `tests/test_apfix.py` 整组跳过。
- `assets/source-images/`：攻略图原件（版权归原作者，且体积大）。跑 `tools/route_from_map.py` 时用 `--image` 指向自备图片。
- `assets/strokes/`：手绘连接段的笔画文件，由 `tools/stroke_edit.py` 现场生成。

本项目不提取、不分发任何游戏文件本体。