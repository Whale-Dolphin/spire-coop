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
| 已在创意工坊订阅 SpireCoop | [SpireCoop-Workshop.zip](https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/SpireCoop-Workshop.zip) | 双击安装器，联网下载并校验权重、配置运行环境。Mod 由 Steam 管理 |

1. 完整解压 ZIP。Windows x64 双击 **`Install-SpireCoop.bat`**，Apple Silicon Mac 双击 **`Install-SpireCoop.command`**。不要直接在压缩包内运行。
2. 完整包用户安装后启动游戏，在 Mods 中启用 BaseLib 和 SpireCoop。工坊用户可在主菜单点击「复制下载链接」，粘贴到浏览器地址栏下载小包。安装时可保持游戏开启。
3. 进入主菜单，等待导出词表和 AI 就绪。GitHub 完整版可自动唤醒服务。工坊版需要房主双击桌面的 SpireCoop Launcher 或 Start-SpireCoop.command，游戏会自动连接。Windows 支持 DirectML，设备不可用时可使用 CPU。

Windows 安装窗口会在成功后自动关闭。此时可以删除解压文件夹，AI 会在后台运行。游戏断开且空闲 5 分钟后，服务会自动退出。

旧版启动器用户请手动安装一次对应的新版包。启动器从仓库的 `configs/release.json` 读取更新信息。同一份 Step 112 权重按 SHA-256 缓存，可直接复用。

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
