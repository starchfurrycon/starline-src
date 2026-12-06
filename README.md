# Starline（星轨）

《蓝色星原：旅谣》的**外部**跑图导航：截屏读左上角小地图 → 定位 → 在游戏画面上叠罗盘带、
在小地图上画出闭环的下一段路。

**不注入、不读内存、不模拟键鼠、不改游戏文件、不需要管理员。**

## 支持范围（先看这个再用）

这个工具只在**下面这一套环境**上开发和实测过。其它组合没有验证，**不做适配保证**。

| 项目 | 实测环境 |
|---|---|
| 游戏 | 《蓝色星原：旅谣》国服 PC 版，**官方启动器**启动（进程 `AzurPromilia.exe`） |
| 系统 | Windows 11 家庭版 中文版 24H2（10.0.26300） |
| 机型 | 一台 2023 代游戏本（独显 + 集显双显卡） |
| CPU / 内存 | Intel Core i9-14900HX / 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop |
| 显示 | 2560×1600，系统缩放 150%（DPI 144），单屏 |
| 游戏画面 | 窗口或无边框全屏，客户区 **2560×1600**，**界面缩放 100%**，左上角小地图可见 |
| 抓屏 | Windows Graphics Capture（窗口捕获） |
| 权限 | 普通用户，不需要管理员 |

不在这张表里的情况（日服 / 渠道服 / 云游戏 / 其它启动器、其它分辨率或界面缩放、独占全屏、
多屏不同 DPI、系统缩放不是 150%）**不保证能用**：小地图的位置和大小是按 2560×1600 等比算的，
界面缩放不是 100% 时定位会偏、甚至锁不上；独占全屏在部分机器上抓到的是黑帧。

> 为什么不自动适配：1.08/1.09 试过"实测小地图 + 按实测值规整"，结果是叠层位置跟着测量抖动（乱飘），
> 而且并没有解决"卡在等待定位"，所以整体回退到 1.07 的固定几何。要改，先在这套环境之外拿到可复现的证据。

## 仓库内容

这是 **Starline 的源码仓**（可运行、可复现），不是发行仓。发行件（单文件 exe）在
[Releases](https://github.com/starchfurrycon/starline/releases)，本仓不重复放二进制。

```
starline/          产品代码（定位 / 导航 / 罗盘 / 小地图叠层 / 窗口 / 抓屏）
  ui/              400×272 窗口（pywebview + 本地只读服务）
tools/             离线工具（攻略图→路线、闭环、路线图、定位回放、叠层体检、打包入口）
tests/             单元与回归测试（缺录像语料时相关用例自动跳过）
assets/tiles/      地图底图瓦片（定位匹配用，来源见 ATTRIBUTION.md）
assets/routes/     两条闭环路线（新芽山谷 8427 m / 弗利斯 13869 m）
assets/ap/         APbetterMap 的地图数据（MIT）
docs/img/          README 用的实机截图与路线图
starline-onefile.spec  PyInstaller 打包配置（单文件 exe 的复现入口）
```

**不随仓库分发**（体积/版权原因）：`research/`（398 帧录像回归语料）、`assets/source-images/`（攻略图原件）、
`assets/strokes/`（手绘笔画）。缺这些时测试自动跳过、工具用 `--image` 指向自备文件即可，详见 [ATTRIBUTION.md](ATTRIBUTION.md)。

## 构建与测试

    pip install numpy opencv-python dxcam pillow pywin32 skia-python pywebview windows-capture pyinstaller

    # 预生成底图缓存（首次约 8 s，之后从 cache/ 读）
    python -c "from starline import mapdata; m=mapdata.MapData(); [(m.level8(r), m.level(r,2)) for r in m.regions]"

    python -m pytest -q                              # 测试
    python -m tools.entry --selftest                  # 离线自检（路线 + 罗盘渲染）
    python -m tools.entry --diag                      # 环境体检（窗口/分辨率/抓屏/权限）
    python -m tools.entry                             # 起窗口（选图 → 开始导航）
    python -m PyInstaller -y starline-onefile.spec    # 打单文件 exe 到 dist/

> Windows 10/11 64 位，Python 3.13 实测；不需要管理员权限。

---

## 一条闭环，一直跑

每个区域（新芽山谷 / 弗利斯）**只有一条闭环路线**，来自攻略图（故障杭州人《普罗米利亚路线图》）：

    xysg  三条线 2314 / 2509 / 2786 m  + 连接段 321 / 560 / 218 m    → 闭环 8427 m
    fls   三条线 4956 / 3851 / 2522 m  + 连接段 743 / 477 / 1863 m   → 闭环 13869 m

闭环是**首尾重合的点列**（长度含最后那条闭合边）。导航层对闭环按弧长取模：
投影、前视点、小地图切片、里程都跨接缝连续——所以**从哪一段开始都行**，
进度一律从 0 起算、走满一圈（按沿路弧长累计 92%）才算完成。

攻略图上三条线本来是分开的（作者靠传送衔接）。这里按作者的 1→2→3 顺序把**终点接下一段起点**、
最后一段接回第一段起点，连成一条闭环：跑完一圈回到出发点，中途不用传送、不用选路线。
连接段与图上画的线一致（吸附后中位偏差 2.2 px），全部落在已绘制底图内。

数据生成（离线一次性，可复现）：

    python tools/route_from_map.py --region fls --image 路线图.jpg --split   # 抠出三条线
    python tools/build_loop.py                                               # 连成闭环

## 状态机（什么时候出现、什么时候消失）

    LOCATING   ← 没有可信位姿（刚启动 / 过场 / 小地图被挡）
      | 定位成功（AP 匹配器，首帧即锁）
    NAVIGATING ←→ OFF_MAP        罗盘 + 小地图叠层都画
      |            ↑ 小地图看不见（菜单/大地图/过场）：宽限 6 s，之后罗盘变暗、小地图收起，
      |            | 但导航状态与进度**不清零**，一恢复就接着走
      | 累计沿路线走过 ≥92% 全长
    COMPLETE   完成动画 0.8 s → 停留 4 s → PAUSED（罗盘与小地图一起收起，导航结束）

    READY      只发生在**单向路线**（非闭环）上：还没到起点，罗盘金色指向起点、
               窗口状态行显示"前往起点 · N m"；进到起点 45 m 内自动转 NAVIGATING。
               发版的路线都是闭环，所以正常跑图不会看到这个相位。

侵入式判定都是**宽松**的（跑图时开菜单、切地图、掉帧是常态）：

| 情况 | 判定 |
|---|---|
| 单帧丢定位/低分 | 3 s 内原样复用上一帧指引，不闪不重置 |
| 小地图被菜单挡住 | 6 s 宽限，之后才转 OFF_MAP，进度保留 |
| 跑到别的地图 | 8 s 宽限后才换该图的闭环重新切入，**不会结束导航** |
| 离闭环 >600 m 持续 3 s | 从当前位置重新切入同一条闭环（被传送/切入点是旧的） |
| 偏出闭环 | 回归点钉在**偏航处**，只跟着你往前挪；进度冻结，绕路不刷里程 |
| 逆着环线走 | 不产生任何里程（闭环单向），倒着绕一圈也完成不了 |
| 单帧 region 抖动 | 定位层要求持续 1.5 s 才认换图 |
| 闭环完成 | 按**沿路线弧长**累计 92%，站着左右横跳不算里程 |

## 定位

`starline/apfix.py` 是 **APbetterMap**（KaCarl19）匹配器与跟踪器的逐行移植：多尺度粗搜 →
z2 带尺度重估精修、雾/字形/覆盖三重掩膜、运动窗跟踪、continuity relock、temporal agreement。
结论直接采信，外面不叠确认逻辑。实测（398 帧真实录像）：锁定 398/398、首帧即锁、
二阶差分 RMS 0.582 m、p50 6 ms。

## 叠层（能压住游戏、不抢焦点、不需要管理员）

`python tools/overlay_check.py` 当场自证：

    叠层可见（普通模式）：100% 的可视面积是我的颜色
    前台窗口：<游戏> → <游戏>（没变，不抢焦点）
    WDA_EXCLUDEFROMCAPTURE：成功；抓到的自身颜色 0%

分层窗口标准组合：`WS_EX_LAYERED|TRANSPARENT|TOOLWINDOW|NOACTIVATE|TOPMOST` +
`ShowWindow(SW_SHOWNOACTIVATE)` + 每帧 `SetWindowPos(HWND_TOPMOST, NOACTIVATE)` +
`WM_NCHITTEST→HTTRANSPARENT`、`WM_MOUSEACTIVATE→MA_NOACTIVATE` + `UpdateLayeredWindow` +
`SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`（只在用桌面复制抓屏时才开，
窗口捕获时叠层可以正常出现在录屏里）。

## 运行

    pip install numpy opencv-python dxcam pillow pywin32 skia-python pywebview windows-capture
    python -m tools.entry              # 窗口：选图 → 开始导航
    python -m tools.entry --diag       # 环境体检
    python -m tools.entry --selftest   # 离线自检

前置：游戏用窗口或无边框全屏，左上角小地图可见。热键 `Ctrl+Alt+M` 显隐。

### 单文件程序，运行时不产生多余文件

打包版是**一个 Starline.exe**；它不往自己旁边写任何东西——配置、日志、缓存全部在
`%LOCALAPPDATA%\Starline`（`config.json` / `data\nav.log` / `cache\`）。删掉那个目录等于恢复出厂。

## 自检

    python -m pytest -q                     # 114 个用例（含 398 帧真实录像回归 + 扰动 + 单向/回归 + 回归守门）
    python tools/replay_locator.py          # 定位指标
    python tools/preview_v15.py xysg        # 罗盘 + 小地图四种状态对照图
    python tools/overlay_check.py           # 叠层体检
    python tools/build_loop.py --list       # 闭环长度

## 结构

    starline/
      apfix.py       定位（AP 的匹配器/跟踪器移植）
      heading.py     朝向（金色箭头 PCA + 行进方向在线标定）
      pose_engine.py 位置/朝向/速度（卡尔曼 + 三帧中位平滑 + 换图确认）
      routefix.py    路线（闭环/切片/最近一条；路线是只读常量，解析结果带缓存）
      follow.py      导航（窗口投影 / 偏航滞回 / 回归点 / 弧长里程）
      hud.py         罗盘带；mini_hud.py 小地图下一段路
      capture.py     抓屏（WGC 优先，退 dxcam）；overlay.py 分层叠层窗
      app.py         状态机 + 主循环；config.py 配置与可写根
      ui/            400×272 窗口（pywebview + 本地只读服务）
    assets/          tiles（原始瓦片，开发用）、routes（闭环）、ui（前端）
    tools/           entry / route_from_map / build_loop / replay_locator / preview / overlay_check
    tests/           apfix / follow / routefix / app 集成 / UI 契约 / 扰动 / 回归
    research/        _live20.npz（398 帧真实录像，定位回归语料）

## 1.07 变更（弗利斯进不了闭环）

现场：城邦地图里「开始导航」以后，罗盘一直是偏航橙、小地图没有任何指引、进度永远 0，
走多久都进不了闭环。日志里是 `reason=ready fphase=ready ... off=Y rem=12723` 一路到底。

根因在**挑线**这一步：

```python
route = routefix.nearest(region, pose.x, pose.y) or routefix.load(region)
```

`routefix.nearest()` 按"离你多近"在三段攻略线、`path`（主路线）和闭环之间挑。
站在弗利斯城内某些位置时，开放子线比闭环近十几米，于是挑中的是 `主路线 fls`（2414.9 m，
`loop=False`）。开放线没有"任意段切入"的语义，Follow 一建好就进 `_to_start`：
相位固定 READY、罗盘画成偏航橙、小地图不画（它只画 NAVIGATING/COMPLETE）、
而 `_follow` 建好以后不再重建 —— 整局都卡在那儿。

修三处：

1. **导航只认闭环**：`app.nav_route()` 先取 `routefix.load()`（JSON 里 `default=loop`），
   只有数据里没有闭环（开发用半成品）才退回 `nearest()`。
2. **开放线的兜底**：万一真的喂了开放线，人已经站在线上却离它的起点很远（>180 m）时，
   就地从脚下切入，不再永远"前往起点"。
3. **READY 也画小地图**：还没接上路线时，小地图画一条"玩家 → 起点"的直线，
   不再出现"罗盘在偏航、小地图一片空白"。

用现场日志逐帧回放验证（85 帧真实位姿）：

| 版本 | 挑中的线 | 相位 | 小地图 |
|---|---|---|---|
| 1.06 | 主路线 fls（开放，2414.9 m） | 85/85 帧 READY，进度 0 | 空 |
| 1.07 | 闭环 fls（13868.5 m） | NAVIGATING，armed | 37 点切片 |

新增 5 个回归用例（`tests/test_route_pick.py`），114 → 119 全过。

## 1.06 变更（"引擎未运行"不再是一句哑谜）

现场症状：双击 → 选图 → 「开始导航」→ 状态行只剩一句 **引擎未运行**，之后再无任何信息 ——
`data\nav-child.log` 是 0 字节，事件查看器里也干干净净。原因是导航跑在**子进程**里
（WebView2 和分层叠层窗在同一个进程会互相打架），它死了窗口这边只有"进程没了"这一个事实，
既不知道为什么，也不会自己再拉一次。

这一版把这条链路补成"能自愈、出错能查"：

1. **每一跳都记账**（`%LOCALAPPDATA%\Starline\data\nav-child.log`）：
   `engine spawned pid=… fresh=y/n`、`engine exited rc=退出码/0x十六进制 after N s`。
   负数退出码就是 Windows 崩溃码，`0xC0000005` 这种一眼可读，不用再猜。
2. **自动重启**：引擎掉了最多重拉 3 次（间隔 1.2 s）；第 2 次起**换独立解包目录**
   （去掉继承来的 `_PYI_*`，从零解一份），专治"父进程的解包目录被清理/被占用"。
3. **子进程的 TEMP 单独给**：`%LOCALAPPDATA%\Starline\engine-tmp`。单文件 exe 拉起自己时
   引导器默认解到系统盘 `%TEMP%\_MEIxxxx`，那正是电脑管家 / CCleaner / 存储感知会扫的地方；
   扫到正在跑的那一份，引擎当场消失且不留痕迹。现在别人不碰这个目录。
4. **状态行分三态**：`引擎启动中…`（15 s 冷启动宽限，单文件首次解包本来就慢）→
   `引擎重启中（n 次）` → 真的没救才写 `引擎未运行（rc=0x…）· 点「结束导航」再开始`。
5. **拉起失败不再被吞**：`Popen` 抛异常时把类型+消息写进日志，并原样带到状态行。
6. 引擎起来时写 `data\engine.ready`，窗口用它区分"起来了"和"压根没起来"。

行为、路线、定位、叠层与 1.05 完全一致（114 个用例仍全过）。

## 1.05 变更（程序图标）

程序图标换成游戏里的**任务指引标记**：金色四芒星 + 四个方向的小圆点，压在深色圆角底板上。
形状取自社区 wiki（星原档案室）上的任务引导贴图 `Tex guide task guide01.png`，按同样的几何重绘，
所以 16 / 24 / 32 / 48 / 256 每个尺寸都是清晰的（直接缩贴图在 32 px 会糊成一团）。
生成脚本 `tools/make_icon.py`（只依赖 Pillow），产物是 `assets/ui/app.ico` 与母版 `app.png`。

    python tools/make_icon.py          # 重新生成图标

## 1.04 变更（现场三条反馈）

### 1) 录屏里看不到叠层

隐身开关（`SetWindowDisplayAffinity`）以前**只在建窗那一刻**设一次，而那时抓屏还没起来，
`_must_hide_from_capture()` 必然返回 True —— 罗盘带于是被永久排除出截屏，录屏/截图里
怎么都拍不到（小地图叠层每帧都对一次，所以只有罗盘带会消失）。现在两个窗口都按抓屏后端
逐帧对齐：窗口捕获（WGC）时**不隐身**，桌面复制（dxcam）时才隐身（否则下一帧会把自己
画的线当地图）。`nav.log` 也多了一列 `hidden=Y/n`，排障时一眼能看出叠层是不是被排除了。

录屏姿势（重要）：
- OBS 用**「显示器采集」**（或「窗口采集」选整个显示器）→ 拍得到叠层；
- OBS 的**「游戏采集」**抓的是游戏自己的画面，外部置顶窗口天然不在里面，拍不到；
- 游戏用窗口/无边框全屏（独占全屏连叠层本身都看不见）。

### 2) 闭环改成**单向**

- 进度 `s` 只增不减；逆着环线走**不产生任何里程**，倒着绕一整圈也完成不了；
- 前视点永远是 `(s + reach) % 全长`，罗盘不会把你往前带反；
- 里程只认"确实顺着环线往前走"的量（单帧走得通才记账），倒着绕圈攒不出进度。

### 3) 偏航纠正：在哪儿偏航就在哪儿回归

- 回归点在**偏航那一刻**钉住（不再有 +16 m 提前量），之后只跟着玩家在环线上**往前**的
  投影走——不提前、不后退；
- 偏离期间投影被锁在回归点附近的走廊里（−30 m … +60 m），闭环自相交/并行段那条
  "就近的另一条腿"进不了候选集，所以不会再纠正到相近的之后/之前那段路线上；
- 偏离期间进度冻结（绕路不刷里程），回归那一帧一次对齐且有上限（120 m）；
- 传送（单帧 >120 m）仍然直接重投影，但**不涨里程**。

实测（弗利斯 13869 m，偏 60 m → 平行走 100 m → 并回 → 再正向走 300 m）：
回归点 = 偏航点 ±0.1 m、偏离期间里程 0、并回后 s 对齐到脚下、正向 300 m 内罗盘无反向。

## 1.03 变更（代码复查）

修的是"只有把窗口拖离屏幕左上角才会炸"的那一类问题，外加一批死代码：

1. **窗口几何**：`capture.client_rect` 以前返回 `(left, top, width, height)`，但所有调用方
   （ROI 换算、罗盘带几何、合法性判断）都按矩形 `(left, top, right, bottom)` 用。窗口贴在
   (0,0) 时两种写法数值相同，所以问题一直没暴露；一旦窗口被拖到 (100, 50)，ROI 会被缩小成
   `(w-100, h-50)`（小地图裁歪、定位掉线），罗盘带也偏半个头；窗口很窄且靠右时甚至会被判成
   "没有游戏窗口"。现在统一返回矩形。
2. **READY 相位真的会发出了**：`Phase.READY`（"还没到起点"，罗盘金色 + 窗口显示
   "前往起点 · N m"）在 guidance/hud/GUI 三处都实现好了，但 `follow` 一直发 NAVIGATING，
   整条链是死的。现在单向路线未到起点时发 READY，`nav.log` 也多写 `fphase=` / `wait=`
   两列，窗口进程据此显示距离。
3. **叠层不再被强行排除出截屏**：窗口拉起导航进程时硬写了 `exclude_from_capture: True`，
   把"叠层会出现在录屏里"这条说明书行为整条掐掉，还让小地图叠层在排不掉捕获时被禁用。
   现在由引擎按抓屏后端决定（WGC 不隐身、dxcam 隐身）。
4. **性能**：路线 JSON 解析加缓存（`nearest()` 10.0 ms → 1.0 ms，原来一次调用要解析四遍
   87 KB 的 JSON 并重采样几千个点）；游戏窗口句柄按 0.35 s TTL 缓存（`find_window()` 实测
   2.2 ms/次，绘制环 60 Hz + 定位环 20 Hz 各自全量枚举窗口 ≈ 18% 的单核占用）；
   小地图比例改成纯查表（不再为一个常数 new 一个 MapData、白读两份 level8 缓存）。
5. **清理**：删掉没人调用的 `pose.Frame/Target`、`winutil` 的四个窗口查询、
   `mapdata` 的四个坐标包装、`hud.band_x/reset_tracking`、`capture.crop_roi`、
   `routefix.as_dict/start_of`、`overlay.client_rect_of/sync_with_foreground`、
   `window.log_tail`、`pose_engine.start_input/stop`、`bridge` 的死字段 `age`、
   以及 `ui/web/vendor/` 里那 162 KB 没人引用、服务端还会 404 的 leaflet 副本。
   GUI 只读 `nav.log` 尾部 4 KB（原来每 500 ms 整份读）。
6. 新增 8 个回归用例守这些行为（`tests/test_regressions.py`），全套 105 个用例通过。

## 许可与致谢

- **代码/文档**：MIT，见 [LICENSE](LICENSE)。
- **素材**（底图瓦片、路线、AP 地图数据、图标、字体）：各自许可，见 [ATTRIBUTION.md](ATTRIBUTION.md)。
- 定位算法与地图数据来自 [APbetterMap](https://github.com/KaCarl19/APbetterMap)（KaCarl19，MIT）；
  路线来自故障杭州人《普罗米利亚路线图》；底图来自社区地图资料。

本项目不提取、不分发任何游戏文件本体；游戏名称与相关素材版权归其权利人。
