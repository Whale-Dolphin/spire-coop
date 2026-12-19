# Windows / macOS 安装与使用指南（免上游 SpireNet、免 .NET 9 SDK）

`SpireCoop v0.1.1+` 已经做到**零上游依赖**：
- **不需要**克隆 `YuuLuo/spirenet`（所需纯 Python `spire` 推理运行时已内嵌在 `SpireCoop-Launcher` 中，遵循 MIT 署名）；
- **不需要**安装 `.NET 9 SDK` 或手动编译 `SpireHost.exe`；
- **不需要**手动编辑 `SpireCoop.conf` 填词表路径（Mod 首次启动游戏会自动从你的正版《杀戮尖塔 2》导出 `vocab.json` 和 `catalog.json`，启动器会自动提取 `fair-localization-eng.json` 并下载权重）。

> **说明**：`SpireCoop Launcher` 运行的是多人 AI 推理服务（`127.0.0.1:19042`），支持 **2–4 人联机合作** 与 **1 人 + AI 队友房间**（在多人大厅点「添加 AI 队友」即可一个人带 AI 玩）；纯单人模式（`:9002`）保持兼容原版 Spire Mentor。

---

## 一、联机好友（只看房主同步建议，无需 Python）

如果你们 2–4 人联机且**房主**已经装了 `SpireCoop` 并启动了推理服务：
1. 在 Steam 创意工坊订阅前置 **BaseLib**（`>= 3.4.7`，Workshop ID `3737335127`）；
2. 在创意工坊订阅 **SpireCoop**，或从 [GitHub Releases](https://github.com/Whale-Dolphin/spire-coop/releases) 下载 `SpireCoop-v0.1.1.zip`，解压使目录结构为：
   `<游戏目录>\mods\SpireCoop\SpireCoop.dll`（同目录还有 `SpireCoop.json`、`SpireCoop.conf.template`）；
3. 进游戏加入房主房间即可直接看到实时同步的出牌建议与全队排行，**无需安装 Python 或下载模型权重**。

---

## 二、房主 / 本地运行 AI 推理服务（Windows 3 步）

### 第 1 步：安装 Mod 并先打开一次游戏到主菜单
1. 确保已订阅 **BaseLib**，并不要同时启用原版 `Spire Mentor`（会冲突）；
2. 解压 `SpireCoop-v0.1.1.zip` 到 `<游戏目录>\mods\SpireCoop\`；
3. **启动一次《杀戮尖塔 2》到主菜单**（看到主菜单后即可保持打开或关闭）：
   - `SpireCoop.dll` 会自动在 `%LOCALAPPDATA%\SpireCoop\vocab\` 生成匹配你当前游戏版本（含 `v0.115.0` 及后续补丁）的 `vocab.json` 和 `catalog.json`，并自动初始化 `%LOCALAPPDATA%\SpireCoop\SpireCoop.conf`。

### 第 2 步：安装 Python 与 PyTorch（NVIDIA 显卡强烈建议装 CUDA 版）
从 [GitHub Releases](https://github.com/Whale-Dolphin/spire-coop/releases) 下载并解压 `SpireCoop-Launcher.zip`，在解压后的 `SpireCoop-Launcher` 目录打开 PowerShell（Python `>= 3.11`）：

- **RTX 50 系列（如 RTX 5070 Ti / 5080 / 5090，Blackwell）或 RTX 30/40 系列（推荐 CUDA 12.8）**：
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install .
  ```
- **无 NVIDIA 显卡 / macOS（Apple Silicon 实测 CPU 比 MPS 快 5–9×，自动走 CPU `fp32` ~22ms/步）**：
  ```powershell
  pip install .
  ```

### 第 3 步：一键启动推理服务
```powershell
python spirecoop_launcher.py
```

启动器会自动完成全部步骤：
1. 从 GitHub Release 下载并校验 SHA-256 的 `global-b2-bf16.pt`（约 136 MB，仅首次下载）；
2. 写入 `vocab_seed.json`（与模型嵌入层 ID 严格对齐）；若游戏正开在主菜单，`SpireCoop.dll` 会在约 2 秒内自动热重导对齐后的 `vocab.json` / `catalog.json`，启动器自动继续无需重启游戏；若游戏尚未打开，启动一次游戏到主菜单后再运行启动器即可；
3. 自动定位 Steam 中的《杀戮尖塔 2》目录并从 `SlayTheSpire2.pck` 提取英文 `fair-localization-eng.json`（中文客户端也会自动用英文词条解析卡牌/遗物/能力机制，避免特征退化；若游戏装在非默认盘符未自动找到，可加 `--game-dir "E:\Applications\Steam\steamapps\common\Slay the Spire 2"`）；
4. 自动启用 CUDA（`bf16`/`fp16`）或 CPU（`fp32`）并监听 `127.0.0.1:19042`。

看到 `listening on 127.0.0.1:19042` 后，切回游戏开多人房间（可单人开房点「添加 AI 队友」，或拉好友联机），终端出现 `HELLO ok=True` 即连接成功！

---

## 三、常见问题排查

- **提示检测到 NVIDIA GPU 但 PyTorch 未开启 CUDA**：说明之前 `pip install .` 从默认 PyPI 装了 CPU 版 PyTorch，执行 `pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128` 即可。
- **提示 `vocab.json is not aligned`**：说明启动器写入 `vocab_seed.json` 时游戏未打开；此时只需打开一次游戏到主菜单（会自动按 `vocab_seed.json` 重导，无需手动删文件），再重新运行 `python spirecoop_launcher.py` 即可。
- **配置文件位置**：
  - Windows：`%LOCALAPPDATA%\SpireCoop\SpireCoop.conf`（词表默认在 `%LOCALAPPDATA%\SpireCoop\vocab`）
  - macOS：`~/Library/Application Support/SpireCoop/SpireCoop.conf`
