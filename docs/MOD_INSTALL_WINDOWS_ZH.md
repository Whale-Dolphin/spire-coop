# Windows / macOS 安装与使用指南（免装 Python、离线安装、免 .NET 9 SDK）

`SpireCoop` 已经做到**零门槛、零上游依赖**：
- **不需要**自己装 Python 或配 Conda/pip（提供一行命令一键安装器与双击即用便携运行时）；
- **不需要**克隆 `YuuLuo/spirenet` 或安装 `.NET 9 SDK`（Mod 首次进主菜单会自动从正版游戏导出 `vocab.json` / `catalog.json`，启动器自动提取 `fair-localization-eng.json` 并热对齐词表）；
- **本地启动** · 默认使用已安装的文件，无需连接 GitHub。

> **说明**：`SpireCoop Launcher` 运行的是多人 AI 推理服务（`127.0.0.1:19042`），支持 **2–4 人联机合作** 与 **1 人 + AI 队友房间**（在多人大厅点「添加 AI 队友」即可一个人带 AI 玩）；纯单人模式（`:9002`）保持兼容原版 Spire Mentor。

---

## 一、联机好友（只看房主同步建议，零配置）

如果你们 2–4 人联机且**房主**已经装了 `SpireCoop` 并启动了推理服务：
1. 在 Steam 创意工坊订阅前置 **BaseLib**（`>= 3.4.7`，Workshop ID `3737335127`）；
2. 在创意工坊订阅 **SpireCoop**（或由启动器/手动解压到 `<游戏目录>\mods\SpireCoop`）；
3. 进游戏加入房主房间即可直接看到实时同步的出牌建议与全队排行，**无需运行启动器或下载权重**。

---

### 房主或想添加 AI 队友的玩家

先订阅 [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127) 3.4.7 或更高版本。按系统和安装方式选一个包即可。

| 安装方式 | Windows x64 | Mac Apple Silicon |
|---|---|---|
| 手动安装，含本机运行环境与两个模型 | [Full 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Windows-x64.zip) | [Full 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Mac-arm64.zip) |
| 已订阅 [SpireCoop 工坊版](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885)，安装本地房主助手 | [Workshop 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Windows-x64.zip) | [Workshop 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Mac-arm64.zip) |

[GitHub 备用下载](https://github.com/Whale-Dolphin/spire-coop/releases/tag/v0.1.7)

两种 ZIP 均包含对应系统的运行环境、WC580 策略和胜率模型。请先在 Steam 下载好 BaseLib 和所订阅的 Mod，退出游戏后安装。安装 AI 时无需再下载依赖或权重。工坊房主包要求已下载工坊本体，手动包也支持未订阅 SpireCoop 的玩家。

1. 完整解压 ZIP。Windows x64 双击 **`Install-SpireCoop.bat`**，Apple Silicon Mac 双击 **`Install-SpireCoop.command`**。不要直接在压缩包内运行。
2. 完整包用户安装后启动游戏，在 Mods 中启用 BaseLib 和 SpireCoop。工坊用户可在主菜单点击「复制 Windows 下载链接」或「复制 Mac 下载链接」，粘贴到浏览器地址栏下载工坊助手。等待 Steam 下好工坊文件，退出游戏再安装。
3. 进入主菜单，等待导出词表和 AI 就绪。已订阅工坊的房主请在安装后重启游戏，启用独立的 **SpireCoop Host** 补丁。房主可在主菜单或右上角点击**启动 AI**，添加 AI 队友时也会自动唤醒。好友只需订阅工坊主体和 BaseLib。Windows 支持 DirectML，设备不可用时可使用 CPU。

**安装或启动失败** · 退出游戏后重新运行安装器可修复中断的安装。可在主菜单点「复制诊断」，或双击解压文件夹里的 Diagnose-SpireCoop.bat（Windows）或 Diagnose-SpireCoop.command（Mac）。报告只保存在本机。

Windows 安装窗口会在成功后自动关闭。此时可以删除解压文件夹，AI 会在后台运行。Windows 自动唤醒的服务首次连接前可等待 5 分钟，游戏断开约 5 秒后自动退出。

旧版启动器用户请手动安装一次对应的新版包。日常启动仅使用本地 AI 文件。要更新时请下载新版离线包并重装，或为启动器添加 `--check-updates` 参数主动联网检查。策略已更新为 WC580，胜率仍由 Step 112 cal4 估算，未针对新策略重新校准。

### 对局数据共享

默认不上传。点击「同意」后，单人带 AI 的新完局会上传版本、阵容、难度、胜负、种子、牌序、战斗状态、操作与模型预测，用于社区统计和 AI 训练。未完成的对局不上传。数据由 spirecoop.yf-cheng.com 保存 90 天，未确认的上传最多重试 7 天。可在 Mod 设置 → 对局数据共享选择「不同意」停止共享并请求删除已上传数据。

### AI 胜率预测（默认关闭）

在联机对局右上角展开 **SpireCoop → AI 胜率 → 开**，或在「面板 → 设置」勾选 **AI 胜率预测（多人）**。下一次本机多人决策时才加载模型，右上角显示整局团队通关概率。关闭后立即隐藏并停止发起预测。所有安装包都含 Step 112 cal4，工坊订阅本身不含权重。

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
- 若游戏装在非默认路径未自动找到，可追加 `--game-dir "E:\Applications\Steam\steamapps\common\Slay the Spire 2"`。

---

## 四、常见问题排查

- **左侧概率面板挡住界面？**：鼠标左键按住「全局最优 / 建议 / AI 队友」卡片任意位置即可自由拖动摆放，双击左键或右键单击立即恢复默认位置。
- **提示 `vocab.json is not aligned` 或等待词表**：保持启动器窗口打开，启动一次《杀戮尖塔 2》到主菜单（约 2 秒内自动按 `vocab_seed.json` 热重导对齐，无需手动删文件或重启游戏）。
- **提示 Mod 与 Launcher 版本不兼容**：下载新版离线包并重新安装，同时确认 Steam 创意工坊已更新 `SpireCoop` 到最新版。
- **游戏正在运行时自动更新本地 Mod 提示被占用**：属正常保护（Windows 会锁定正在运行的 `SpireCoop.dll`），退出游戏后重新运行离线安装器。
- **配置文件位置**：
  - Windows：`%LOCALAPPDATA%\SpireCoop\SpireCoop.conf`（词表默认在 `%LOCALAPPDATA%\SpireCoop\vocab`）
  - macOS：`~/Library/Application Support/SpireCoop/SpireCoop.conf`


## v0.1.7 安装、修复与卸载

- **恐惧模式**：在「多人模式 → 主持游戏 → 恐惧模式」大厅点击「添加 AI 队友」，最多添加 3 名。普通模式保持原有操作。仍使用 WC580，胜率模型未针对恐惧模式校准。
- **已订阅工坊又卡在启动中**：等 Steam 更新完成，退出游戏，解压新版 Workshop 包并双击安装。安装器会备份不匹配的旧词表，重进主菜单后自动重建。无需手动删除文件。诊断会检查词表顺序、文件配对和本机 AI 响应。
- **卸载本机 AI**：退出游戏，等待后台 AI 退出，在安装目录或解压目录双击 `Uninstall-SpireCoop.bat`（Windows）或 `Uninstall-SpireCoop.command`（Mac），输入 Y 确认。移除本版运行环境、配套模型、启动入口和匹配的 Host 补丁。保留游戏 Mod、订阅、存档、设置、词表备份和社区数据。若要撤回已分享的对局，请先在 Mod 设置中撤回。
- 安装位置为 Windows 的 `%LOCALAPPDATA%\SpireCoop` 或 Mac 的 `~/Library/Application Support/SpireCoop`。
