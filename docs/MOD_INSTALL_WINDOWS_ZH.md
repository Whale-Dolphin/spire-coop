# Windows / macOS 安装与使用指南（免装 Python、自动更新、免 .NET 9 SDK）

`SpireCoop` 已经做到**零门槛、零上游依赖**：
- **不需要**自己装 Python 或配 Conda/pip（提供一行命令一键安装器与双击即用便携运行时）；
- **不需要**克隆 `YuuLuo/spirenet` 或安装 `.NET 9 SDK`（Mod 首次进主菜单会自动从正版游戏导出 `vocab.json` / `catalog.json`，启动器自动提取 `fair-localization-eng.json` 并热对齐词表）；
- **自动无感更新**：底座（~200 MB）只装一次，以后每次启动 <1 秒检查并热更 ~150 KB 业务代码与最新权重。

> **说明**：`SpireCoop Launcher` 运行的是多人 AI 推理服务（`127.0.0.1:19042`），支持 **2–4 人联机合作** 与 **1 人 + AI 队友房间**（在多人大厅点「添加 AI 队友」即可一个人带 AI 玩）；纯单人模式（`:9002`）保持兼容原版 Spire Mentor。

---

## 一、联机好友（只看房主同步建议，零配置）

如果你们 2–4 人联机且**房主**已经装了 `SpireCoop` 并启动了推理服务：
1. 在 Steam 创意工坊订阅前置 **BaseLib**（`>= 3.4.7`，Workshop ID `3737335127`）；
2. 在创意工坊订阅 **SpireCoop**（或由启动器/手动解压到 `<游戏目录>\mods\SpireCoop\`）；
3. 进游戏加入房主房间即可直接看到实时同步的出牌建议与全队排行，**无需运行启动器或下载权重**。

---

## 二、房主 / 1 人带 AI 队友（零 PowerShell，鼠标双击安装 + 自动唤醒 GPU 加速）

### 渠道 1：从 Steam 创意工坊订阅 Mod（推荐普通玩家）
1. 订阅前置 **BaseLib** 与 **SpireCoop** 后启动《杀戮尖塔 2》；
2. 首次进入**主菜单**时右下角会直接弹出引导卡片，点击 **「下载一键安装脚本」** 打开浏览器下载 `SpireCoop-Install-Win.zip`（macOS 为 `SpireCoop-Install-Mac.zip`）；
3. 解压后**双击** `Install-SpireCoop.bat`（macOS 双击 `Install-SpireCoop.command`），脚本自动完成：
   - 拉取 ~230 MB 便携 **DirectML GPU 混合运行时**（支持 NVIDIA RTX 20/30/40/50 含 5070 Ti、AMD、Intel 显卡 DX12 GPU 加速，无需下载 2.5 GB CUDA 库，不污染系统环境）；
   - 下载并 SHA-256 校验模型权重（`global-b2-bf16.pt`）；
   - 注册 **`spirecoop://` 自动唤醒协议**（免管理员权限）并立刻启动服务，游戏主菜单卡片 2 秒内自动变绿 **「SpireCoop AI 已就绪 · DirectML GPU」**（无需重启游戏！）；
4. **以后每次游玩不用开任何黑框**：直接进大厅点 **「添加 AI 队友」** 或开 **「AI 代打」**，Mod 会自动静默唤醒并初始化本地 GPU 引擎，退游戏后闲置自动释放显存。

### 渠道 2：从 GitHub 直接下载完整绿色版（自带运行时，无需二次下载）
从 [GitHub Releases](https://github.com/Whale-Dolphin/spire-coop/releases/latest) 下载：
- **Windows**：`SpireCoop-Full-win-x64.zip` → 解压双击 **`Install-SpireCoop.bat`**（自动把 Mod 装进 Steam 游戏目录 + 拷贝内置 GPU 运行时 + 注册 `spirecoop://` 协议）
- **macOS (Apple Silicon)**：`SpireCoop-Full-mac-arm64.zip` → 解压双击 **`Install-SpireCoop.command`**

### 三层自动更新机制
| 层级 | 内容 | 体积 | 更新方式 |
|---|---|---|---|
| **1. Mod 本体** | `SpireCoop.dll` | ~1.3 MB | 创意工坊用户由 Steam 自动更新；非工坊用户由启动器自动核对版本号更新 |
| **2. 便携 GPU 运行时底座** | 嵌入式 Python 3.12 + PyTorch CPU + ONNX DirectML GPU + NumPy | ~230 MB | 只装一次，平时无需重下（RTX 5070 Ti 实测单步 ~52 ms） |
| **3. 业务推理代码** | `spire_coop` + `spire` + 启动器 | ~150 KB | 每次启动 <1 秒拉取 `manifest.json` 校验并原子热更（断网或 `--offline` 自动跳过） |
| **4. 模型权重** | `global-b2-bf16.pt`（按 `<sha256>.pt` 缓存） | ~136 MB | 权重更新时自动下载校验并清理旧缓存 |

---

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
