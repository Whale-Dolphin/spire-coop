# Windows / macOS 安装与使用指南（免装 Python、自动更新、免 .NET 9 SDK）

`SpireCoop` 已经做到**零门槛、零上游依赖**：
- **不需要**自己装 Python 或配 Conda/pip（提供一行命令一键安装器与双击即用便携运行时）；
- **不需要**克隆 `YuuLuo/spirenet` 或安装 `.NET 9 SDK`（Mod 首次进主菜单会自动从正版游戏导出 `vocab.json` / `catalog.json`，启动器自动提取 `fair-localization-eng.json` 并热对齐词表）；
- **自动无感更新**：启动器会检查可用更新并校验文件。

> **说明**：`SpireCoop Launcher` 运行的是多人 AI 推理服务（`127.0.0.1:19042`），支持 **2–4 人联机合作** 与 **1 人 + AI 队友房间**（在多人大厅点「添加 AI 队友」即可一个人带 AI 玩）；纯单人模式（`:9002`）保持兼容原版 Spire Mentor。

---

## 一、联机好友（只看房主同步建议，零配置）

如果你们 2–4 人联机且**房主**已经装了 `SpireCoop` 并启动了推理服务：
1. 在 Steam 创意工坊订阅前置 **BaseLib**（`>= 3.4.7`，Workshop ID `3737335127`）；
2. 在创意工坊订阅 **SpireCoop**（或由启动器/手动解压到 `<游戏目录>\mods\SpireCoop\`）；
3. 进游戏加入房主房间即可直接看到实时同步的出牌建议与全队排行，**无需运行启动器或下载权重**。

---

### 房主或想添加 AI 队友的玩家

先订阅 [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127) 3.4.7 或更高版本。以下两个包只需下载一个。

| 你的情况 | 下载 | 包含内容 |
|---|---|---|
| 还没有 SpireCoop | [SpireCoop-Full.zip](https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/SpireCoop-Full.zip) | Mod、Step 112 权重、启动器和两个平台的运行环境 |
| 已在创意工坊订阅 SpireCoop | [SpireCoop-Workshop.zip](https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/SpireCoop-Workshop.zip) | 内含胜率模型，联网安装运行环境并校验下载的策略权重。Mod 由 Steam 管理 |

1. 完整解压 ZIP。Windows x64 双击 **`Install-SpireCoop.bat`**，Apple Silicon Mac 双击 **`Install-SpireCoop.command`**。不要直接在压缩包内运行。
2. 完整包用户安装后启动游戏，在 Mods 中启用 BaseLib 和 SpireCoop。工坊用户可在主菜单点击「复制下载链接」，粘贴到浏览器地址栏下载工坊助手。安装时可保持游戏开启。
3. 进入主菜单，等待导出词表和 AI 就绪。GitHub 完整版可自动唤醒服务。工坊版需要房主双击桌面的 SpireCoop Launcher 或 Start-SpireCoop.command，游戏会自动连接。Windows 支持 DirectML，设备不可用时可使用 CPU。

Windows 安装窗口会在成功后自动关闭。此时可以删除解压文件夹，AI 会在后台运行。游戏断开且空闲 5 分钟后，服务会自动退出。

旧版启动器用户请手动安装一次对应的新版包。启动器从仓库的 `configs/release.json` 读取更新信息。同一份 Step 112 权重按 SHA-256 缓存，可直接复用。

### AI 胜率预测（默认关闭）

在 Mod 设置的 HUD 区域勾选 **AI 胜率预测（多人）**，局内也能从右上角 SpireCoop → 设置切换。下一次本机多人决策时才加载模型，右上角显示整局团队通关概率。关闭后立即隐藏并停止发起预测。两种 ZIP 都含 Step 112 cal4，工坊订阅本身不含权重。

预测在 CPU 后台运行，最多每两秒更新一次，超过 30 秒没有新结果就隐藏。只接收房主建议的好友无需安装推理环境，也不会收到该数字。模型训练配置为四人，其他人数的结果仅供参考。推荐动作的百分比另计。

### Windows 显卡与出牌速度

| 电脑配置 | 运行方式 |
| --- | --- |
| RTX 2060 级或以上独显 | 建议起点，配合近期桌面 CPU 使用。属于选型估计，未逐卡实测。 |
| GTX 10/16 系列、其他支持 DX12 的 NVIDIA、AMD Radeon、Intel 核显或独显 | 可尝试 DirectML。旧卡、核显或双显卡笔记本可能受驱动、共享内存或默认适配器影响。 |
| 无可用 DX12 显卡、驱动不支持 DirectML，或 GPU 初始化失败 | 默认包使用 CPU。老 CPU 或多名 AI 同时行动时可能明显变慢，体验不佳。Apple Silicon 默认也用 CPU。 |

Windows 默认使用 CPU + [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)，无需额外安装 CUDA。**建议实测 p95 ≤ 150 毫秒**。常规出牌的时间参考约为普通模式 300 毫秒、快速模式 150 毫秒，具体随卡牌效果和倍速变化。150–300 毫秒建议用普通速度，持续超过 300 毫秒可先关掉胜率、减少 AI 队友。F7 另有约 0.6 秒的接管等待。

Windows 双击启动器后，在 `%LOCALAPPDATA%\SpireCoop\launcher.log` 搜索 `Combat latency`。每 30 次未命中缓存的战斗推理记录一次，p95 表示约 95% 的这些请求不超过该耗时。用预热后几组数据判断。实测 Ryzen 7 7800X3D + RTX 5070 Ti，回放 33 个战斗中决策，关闭胜率与结果缓存，DirectML 中位数约 42 毫秒，纯 CPU 约 74–84 毫秒。仅计本地策略推理，联机等待和动画另计。

## 三、进阶：强制 CPU / 升级 GPU 或手动 Python 安装（可选）

- 如果 Windows 已有绿色 CPU 压缩包并想一键升级到隔离的 **CUDA 12.8 GPU 运行时**（RTX 20/30/40/50 系）：
  ```powershell
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1))) -Cuda
  ```
- 如果 Windows 有 NVIDIA 显卡但只想要小体积（~200 MB）CPU 运行时：
  ```powershell
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1))) -Cpu
  ```
- 或手动解压 `SpireCoop-Launcher.zip` 到任意目录，在 Python `>= 3.11` 环境中运行：
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install .
  python spirecoop_launcher.py
  ```
- 若游戏装在非默认路径未自动找到，可追加 `--game-dir "E:\Applications\Steam\steamapps\common\Slay the Spire 2"`。

---

## 四、常见问题排查

- **左侧概率面板挡住界面？**：鼠标左键按住「全局最优 / 建议 / AI 队友」卡片任意位置即可自由拖动摆放，双击左键或右键单击立即恢复默认位置。
- **提示 `vocab.json is not aligned` 或等待词表**：保持启动器窗口打开，启动一次《杀戮尖塔 2》到主菜单（约 2 秒内自动按 `vocab_seed.json` 热重导对齐，无需手动删文件或重启游戏）。
- **提示 Mod 与 Launcher 版本不兼容**：直接重新双击运行启动器（联网状态下会自动热更 150 KB 业务代码），并确认 Steam 创意工坊已更新 `SpireCoop` 到最新版。
- **游戏正在运行时自动更新本地 Mod 提示被占用**：属正常保护（Windows 会锁定正在运行的 `SpireCoop.dll`），退出游戏后重新双击一次启动器即可完成更新。
- **配置文件位置**：
  - Windows：`%LOCALAPPDATA%\SpireCoop\SpireCoop.conf`（词表默认在 `%LOCALAPPDATA%\SpireCoop\vocab`）
  - macOS：`~/Library/Application Support/SpireCoop/SpireCoop.conf`
