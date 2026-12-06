# Starline 开发笔记

《蓝色星原：旅谣》外部跑图导航的工程记录：每一版为什么这么改、踩过哪些坑、怎么复现。
代码结构、构建与测试见 [README](README.md)。

## 目录

- `starline/` 产品代码
  - `apfix.py` 定位（APbetterMap 匹配器/跟踪器移植）、`heading.py` 朝向、`pose_engine.py` 位姿
  - `routefix.py` 路线数据、`follow.py` 导航（投影走廊/单向里程/回归点/弧长里程）
  - `hud.py` 罗盘带、`mini_hud.py` 小地图叠层、`overlay.py` 分层窗口、`capture.py` 抓屏（WGC/dxcam）
  - `app.py` 状态机与主循环、`watchdog.py` 退出保障、`config.py` 路径与配置
  - `ui/` 400×272 窗口（pywebview + 本地只读服务）
- `tools/` 离线工具
  - `route_from_map.py` 攻略图 → 三条线（SIFT 标定 + 颜色掩膜 + 吸附）
  - `build_loop.py` 三条线 → 闭环（去锯齿 + 连接段在图上最短路）
  - `route_map.py` 出路线图、`replay_locator.py` 定位指标、`overlay_check.py` 叠层体检、`entry.py` 启动器
- `tests/` 当前 119 个用例（398 帧真实录像回归 + 扰动 + 单向/回归 + 回归守门；缺语料时自动跳过）
- `assets/tiles/` 社区底图瓦片（重建 `cache/` 用）；`assets/routes/` 两条闭环

> 398 帧真实录像语料 `research/_live20.npz`（约 67 MB）与本仓库分开保存，见 README「仓库内容」。

## 重建

    pip install numpy opencv-python dxcam pillow pywin32 skia-python pywebview windows-capture pyinstaller
    python -c "from starline import mapdata; m=mapdata.MapData(); [ (m.level8(r), m.level(r,2)) for r in m.regions ]"
    python -m PyInstaller -y starline-onefile.spec      # dist/Starline.exe
    python -m pytest -q
## 1.04 复查记录（现场反馈）

1. **录屏里看不到叠层**：隐身开关只在建窗那一刻设一次，而那时抓屏未建起来，
   `_must_hide_from_capture()` 必然 True → 罗盘带永久隐身（小地图叠层每帧对齐，所以
   只有罗盘带消失）。现改为两个窗口都逐帧按抓屏后端对齐；`nav.log` 加 `hidden=` 列。
   录屏必须用「显示器采集」，「游戏采集」抓不到外部叠层。
2. **闭环单向**：`s` 只增不减；逆向不产生里程；里程只认单帧走得通的前进量
   （`_note_evidence` 记账），倒着绕整圈无法完成。
3. **回归点 = 偏航点**：钉在进入 OFF_ROUTE 的那一刻（`_off_at`），只随玩家往前投影移动
   （`_refresh_rejoin`）；偏离期间投影锁在回归点走廊（−30…+60 m）里，闭环自相交的另一条腿
   进不了候选集；进度冻结，回归一次对齐上限 120 m；传送不涨里程。

## 1.06 复查记录（"引擎未运行"）

现场：1.05 打开发布后，窗口点了「开始导航」只显示"引擎未运行"，`nav-child.log` 为空。
1.05 与 1.04 的差别只有图标，说明问题不在导航算法，而在**子进程启停这条链**：

- `NavHost.begin` 把 `Popen` 的异常整个吞掉（`except: self._proc = None`），
  子进程死了也只剩 `alive()==False` 一个事实，前端只收到 `nav_alive:false`；
- 单文件 exe 再拉起自己时，引导器要么复用父进程的 `_MEI`，要么解到系统 `%TEMP%`。
  前者会被"临时目录清理"和父进程生命周期牵连，后者会被清理工具扫掉正在跑的那一份；
  两条路都在无输出、无 WER 记录的情况下直接消失（与现场痕迹一致）；
- 引擎冷启动本来就要 2–15 s（解包 + 读 4096² 底图缓存），1.05 的界面没有"启动中"这个态，
  子进程稍有闪失就直接判死。

修法（`ui/window.py`）：看护线程 + 退出码记账 + 3 次自动重启（第 2 次起独立解包目录）
+ 子进程专属 TEMP + 启动宽限 + `engine.ready` 标记 + 拉起异常上抛到状态行。
路线/定位/叠层零改动，114 个用例全过。

## 1.07 复查记录（弗利斯进不了闭环）

现场日志：`reason=ready fphase=ready wait=234 ... off=Y rem=12723`（v1.06，fls）。

复现方式（不用开游戏）：把 nav.log 里的 85 帧位姿逐帧喂给 Follow，
用旧逻辑 `nearest()` 挑线 → 85/85 帧 READY、progress 0、armed=False；
换 `nav_route()` → NAVIGATING、armed=True。这就是"始终无法进入闭环"的全貌。

犯错的界面表现其实一直在日志里：READY 相位在 `_update` 里写死 `off_route=True`，
所以罗盘是偏航橙；小地图只在 NAVIGATING/COMPLETE 画，所以是空的；
而 progress 只在 armed 之后才累计，所以永远是 0。三个症状一条根。

顺手补的两点：开放线在"站线上但离起点很远"时就地切入（`TO_START_M * 4` 之外），
以及 READY 相位把小地图画成"玩家→起点"直线。

## 1.07 之后：全部回退（2026-12-05）

1.08（实测小地图 + 按实测值裁切）与 1.09（启动器选窗 / 云游戏视口 / 尺度自检）两个提交已整份回退，
代码与 v1.07 逐字节一致（`git diff 237b087 -- starline tools tests` 为空）。原因：

1. 自动测小地图后，叠层框跟着测量值走，帧间抖动直接体现成"叠层乱飘"；
2. 它并没有解决"卡在等待定位"——现场仍有用户停在定位阶段、罗盘空白；
3. 这两版引入的复杂度（测量、裁切、换档、自检）让排障面变大，收益不抵风险。

现在的原则：**几何固定、行为可预期**。支持范围写在 README 首屏（官方启动器 / 2560×1600 /
界面缩放 100% / Win11 / RTX 4060 Laptop 这套实测环境），不在这套环境里的情况不做保证。

## 公开发行