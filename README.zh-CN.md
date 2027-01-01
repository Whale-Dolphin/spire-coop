# spire-coop

**《杀戮尖塔2》多人合作 AI（含单人基座与单人+多人统一 Mod）**

[English](README.md) · [**Steam 创意工坊订阅**](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885)

`spire-coop` 是面向《杀戮尖塔2》（*Slay the Spire 2*）**1–4 人多人合作 AI**（基于统一 6 角色单人基座）的 PyTorch 训练、评测与推理代码库，并配套单人 + 多人统一版游戏内 Mod **`SpireCoop`**：

- **统一单人基座（`SpireToE2EStudent`，70.6M 参数）**：原生 SpireHost 编码前端 + 6 层 SwiGLU Transformer 主干，单模型覆盖全部 6 个角色（铁甲战士、静默猎手、故障机器人、摄政者、死灵编织者、愚者）。
- **多人合作模型（`Global B2` 与 `M1/M2`）**：同时支持单帧全队联合决策的 **Global B2（`team_global_b2/1`）**（原生战斗等待协同）与自我视角 **M1/M2（`mp_spire_student/1`）**。
- **多人合作游戏内 Mod（`mod/SpireCoop/`，v0.1.7）**：支持 2–4 人联机合作与「1 人 + AI 队友」房间、统一原生左侧概率 HUD（`只看 AI` / `AI + 我` / `全局` 三视图，支持**鼠标左键自由拖动、双击/右键复位**）、未连上本地服务时内建中英引导与一键复制下载链接按钮、首次启动自动导出词表（免 `.NET 9 SDK` / 免外部 `SpireHost`），以及基于 BaseLib 的 **4 人 Steam P2P 实时建议同步**（仅房主运行推理服务，订阅 Mod 的好友零配置、零 Python、零权重即可看到实时概率面板）。
- **本机回环推理服务（`spire-coop-mod-server`）**：自动识别权重格式（`127.0.0.1:19042`），支持 `--device auto`（Windows 默认 DirectML，支持 CUDA 的独立环境优先使用 CUDA，Mac 默认 CPU）与**人类优先协作**（地图/共享事件等真人先投票并跟随、宝箱避免抢队友已选遗物）。

> **免责声明**：《杀戮尖塔2》（*Slay the Spire 2*）版权归 Mega Crit Games 所有。本项目为独立研究与工程实现，**与游戏开发商无任何关联，亦未获得其背书**。本仓库**不包含任何游戏资产、游戏二进制/DLL、`catalog.json` 或任何训练权重**。
>
> **已安装 Spire Mentor？** 可以保留订阅。使用 SpireCoop 时，在游戏的 Mods 列表中启用 BaseLib 和 SpireCoop，关闭 Spire Mentor 后重启游戏。切回原版时，关闭 SpireCoop，再启用 Spire Mentor。
>
> SpireCoop 已包含基于 Spire Mentor 的单人教练、HUD 和自动出牌功能。同时启用两个 Mod 可能导致面板重叠、F7 / F8 同时触发或重复出牌。单人模式的 `:9002` 兼容的是推理通信协议。修改端口无法消除游戏内的冲突。

---

## 下载与安装指南（免装 Python、免上游 SpireNet、免 .NET 9 SDK）

### 联机好友（零配置）
在 Steam 创意工坊订阅前置 [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127)（`>= 3.4.7`）和 [**SpireCoop**](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885) 即可直接加入房主房间查看实时概率面板，**无需安装 Python 或任何启动器**。

### 房主或想添加 AI 队友的玩家

先订阅 [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127) 3.4.7 或更高版本。按系统和安装方式选一个包即可。

| 安装方式 | Windows x64 | Mac Apple Silicon |
|---|---|---|
| 手动安装，含本机运行环境与两个模型 | [Full 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Windows-x64.zip) | [Full 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Mac-arm64.zip) |
| 已订阅 [SpireCoop 工坊版](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885)，安装本地房主助手 | [Workshop 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Windows-x64.zip) | [Workshop 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Mac-arm64.zip) |

[GitHub 备用下载](https://github.com/Whale-Dolphin/spire-coop/releases/tag/v0.1.7)

- **恐惧模式**：在「多人模式 → 主持游戏 → 恐惧模式」大厅点击「添加 AI 队友」，最多添加 3 名。普通模式保持原有操作。仍使用 WC580，胜率模型未针对恐惧模式校准。
- **已订阅工坊又卡在启动中**：等 Steam 更新完成，退出游戏，解压新版 Workshop 包并双击安装。安装器会备份不匹配的旧词表，重进主菜单后自动重建。无需手动删除文件。诊断会检查词表顺序、文件配对和本机 AI 响应。
- **卸载本机 AI**：退出游戏，等待后台 AI 退出，在安装目录或解压目录双击 `Uninstall-SpireCoop.bat`（Windows）或 `Uninstall-SpireCoop.command`（Mac），输入 Y 确认。移除本版运行环境、配套模型、启动入口和匹配的 Host 补丁。保留游戏 Mod、订阅、存档、设置、词表备份和社区数据。若要撤回已分享的对局，请先在 Mod 设置中撤回。
- 安装位置为 Windows 的 `%LOCALAPPDATA%\SpireCoop` 或 Mac 的 `~/Library/Application Support/SpireCoop`。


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

#### 游戏内实用操作
- **自由拖动概率面板**：鼠标左键按住左侧「全局最优 / 建议 / AI 队友」卡片任意位置即可拖动摆放，双击左键或右键单击恢复默认停靠位置。
- **主菜单自动对齐词表**：先开游戏或先开启动器均可；游戏进入主菜单后 `SpireCoop.dll` 会自动导出对齐后的 `vocab.json` / `catalog.json`，无需重启游戏。
- 详细 Windows / macOS 排查与手动 CUDA 12.8 教程见 [`docs/MOD_INSTALL_WINDOWS_ZH.md`](docs/MOD_INSTALL_WINDOWS_ZH.md)，模型卡见 [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)。

## 最新实验结果（进阶 10 / 真实 C# SpireHost）

### 多人合作胜率（1–4 座，6 角色随机阵容，每档 `n=200` 局）

| 模型 | 1 座 (`s1`) | 2 座 (`s2`) | 3 座 (`s3`) | 4 座 (`s4`) |
|---|---:|---:|---:|---:|
| **M1 多人合作模型（`MultiSeatSpireStudent`，`comm_on`）** | **79.0%** | **47.2%** | **51.0%** | **61.5%** |

### 单人基座胜率（`blind1000[200:400]`，6 角色 × 200 局 = 1,200 局）

| 模型 | 均值 | 铁甲 | 静默 | 故障 | 摄政 | 死灵 | 愚者 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **统一单人基座 B2（70.6M）** | **82.25%** | **92.0%** | **84.5%** | **85.0%** | **82.5%** | **79.5%** | **70.0%** |

- 在线交互式抓牌/火堆/对手统计（每角色 1,000 局）：**[杀戮尖塔 AI 抓牌簿](https://yf-cheng.com/sts2-card-book/)**
- 历史探索过程、中间版本对比与消融经验归档于 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。

---

## 目录结构

```text
spire-coop/
├── src/spire_coop/
│   ├── config.py                # 通过环境变量与 CLI 解析路径（零硬编码个人路径）
│   ├── models/                  # Backbone 原语、CleanGeneralMech、单人/多人学生模型、packed varlen 加速路径
│   ├── runtime/                 # 帧处理工具、高速 worker IPC、老师批量推理与共享池 CUDA Graph
│   ├── solo/                    # 单人蒸馏与 PPO
│   ├── multiplayer/             # 1–4 座合作 AEC 环境、多人蒸馏与 PPO
│   ├── evaluation/              # 单人/多人评测器、里程碑门禁与配对 McNemar 检验
│   ├── inference/               # 面向 Mod 的 `CoopPolicy` 推理接口
│   └── mod_bridge/              # 本机回环推理服务（`spire-coop-mod-server`，兼容 M1/M2 与 Global B2）
├── configs/                     # 环境变量模板、推荐配方 JSON、创意工坊 VDF 模板与冻结评测种子面板
├── scripts/                     # CLI 入口脚本、创意工坊打包脚本与 `check_repo_hygiene.py` 卫生检查
├── mod/SpireCoop/               # 单人 + 多人统一版 C# Mod（`SpireCoop` 0.1.0，含原生 HUD、AI 队友与 BaseLib 4 人 P2P 同步）
├── docs/                        # 架构设计、创意工坊上架手册、4 人 P2P 同步设计、配方与探索归档
└── tests/                       # 单元测试、就绪测试、推理 API 测试、仓库卫生守卫与可选真机 E2E 冒烟
```

详细模块映射与依赖边界见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

---

## 环境搭建（需自行合法拥有游戏）

1. **克隆并自行构建 SpireNet / SpireHost**（测试 commit `192d5c6`）：
   - 请使用您自己合法拥有的《杀戮尖塔2》游戏本体，按 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 说明自行构建 `SpireHost.dll`，并生成本地的 `host/vocab/vocab.json` 与 `host/vocab/catalog.json`。
2. **安装 Python 3.11+、PyTorch ≥ 2.7 与依赖**：
   ```bash
   pip install -e /path/to/spirenet/py
   pip install -e ".[dev]"
   ```
3. **配置本地路径环境变量**（可复制 `configs/paths.example.env` 为 `.env`，已被 `.gitignore` 忽略）：
   ```bash
   export SPIRE_ROOT=/path/to/spirenet
   export SPIRE_HOST_CMD=/path/to/run_spirehost.sh
   export SPIRE_VOCAB=/path/to/spirenet/host/vocab/vocab.json
   export SPIRE_CATALOG=/path/to/spirenet/host/vocab/catalog.json
   export SPIRE_TEACHER_DIR=/path/to/local_teacher_checkpoints
   export OMP_NUM_THREADS=1
   export WANDB_MODE=disabled
   ```

---

## 训练与评测

所有训练与评测入口均支持 `python -m spire_coop.<module>` 或 `scripts/` 下的薄封装脚本：

```bash
# 1. 单人在线 MOPD 蒸馏（6 角色统一基座）
python scripts/train_solo_distill.py --help

# 2. 单人 PPO（SpireNet v2.0 配方）
python scripts/train_solo_ppo.py --help

# Global B2 (SPIRE_SOLO_CKPT for Solo initialization)
python scripts/train_global_sft.py --help
python scripts/train_global_ppo.py --help
python scripts/eval_global.py --help
python scripts/export_global_weights.py --help
```

---

## 本机回环推理服务（`spire-coop-mod-server`）

服务会自动识别权重格式（`mp_spire_student/1` 对应 M1/M2，`team_global_b2/1` 对应 Global B2）：

```bash
spire-coop-mod-server \
  --port 19042 \
  --checkpoint /path/to/local_checkpoint.pt \
  --vocab-dir /path/to/local_vocab \
  --device auto \
  --allow-compat-vocab
```

- **Global B2 模型支持（`team_global_b2/1`）**：基于单帧绝对座位输入与 `team_features` 同时评估全队可行动座位的动作，支持原生战斗等待（可用 `--no-global-wait` 关闭）。
- **`--device auto`** 启动时按 CUDA、DirectML、CPU 的顺序探测。Windows 默认包用 DirectML 加速，另装 CUDA 版 PyTorch 后可使用 CUDA。
- **人类优先协作（默认开启）**：在地图选路、共享事件、宝箱选遗物界面，AI 队友默认先等待真人玩家投票（`--human-first-grace-s 20`），并跟随真人地图/共享事件选择（`--no-follow-human` 可关）、避让队友已选宝箱遗物（`--no-avoid-treasure-collision` 可关）。
- **房主与好友分工（4 人 Steam P2P 实时同步）**：仅**房主**需要启动本机 Python 推理服务与自备权重。不装 Mod 的 Steam 好友可直接加入房间与 AI 队友同玩（`affects_gameplay: false`）；订阅了 `SpireCoop` + `BaseLib` 的好友无需 Python、无需 GPU、无需权重，开局后自动向房主订阅并在原生 HUD 中实时查看概率面板（房主可通过 `mp_share_advice_mode` 控制 `"team_all"` / `"own_seat"` / `"off"`）。

完整文档见 [`docs/MOD_INTEGRATION.md`](docs/MOD_INTEGRATION.md)、[`docs/WORKSHOP_RELEASE.md`](docs/WORKSHOP_RELEASE.md) 与 [`docs/MULTIPLAYER_ADVICE_SYNC.md`](docs/MULTIPLAYER_ADVICE_SYNC.md)。

---

## 测试与仓库卫生检查

```bash
# 快速确定性单测、就绪测试、推理 API 测试与仓库卫生守卫
OMP_NUM_THREADS=1 pytest -m "not real_host and not real_weights and not cuda"

# 公开仓库发布前卫生与脱敏检查
python3 scripts/check_repo_hygiene.py
```

详见 [`docs/TESTING.md`](docs/TESTING.md) 与 [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md)。

---

## 许可证

MIT License — Copyright (c) 2026 the spire-coop authors。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。

## 使用的开源项目与致谢说明

本项目基于《杀戮尖塔2》开源生态构建，完整许可原文与逐文件声明见 [`NOTICE`](NOTICE) 与 [`mod/SpireCoop/LICENSE.SpireMentor`](mod/SpireCoop/LICENSE.SpireMentor)。

| 开源项目 | 作者与许可证 | 在本项目中的使用方式 | 是否随包分发 |
|---|---|---|---|
| **[Spire Mentor](https://github.com/tfriedel/spire-mentor)** | Thomas Friedel（MIT） | `mod/SpireCoop/` 统一 Mod 的基础框架（单人 HUD/教练/代打、虚拟队友网络传输、大厅 UI、本地化、BaseLib 设置页），以及 `src/spire_coop/models/backbone.py` 的 Transformer 基础原语。在此基础上重命名为 `SpireCoop`，新增多人统一概率视图、M1/Global B2 推理接入、人类优先协作与 4 人 Steam P2P 建议同步。 | 改编 MIT 源码（保留原许可） |
| **[SpireNet & SpireHost](https://github.com/YuuLuo/spirenet)** | YuuLuo（MIT，commit `192d5c6`） | 无头 C# `SpireHost` 仿真器与 Python `spire.*` 包（协议、词表、tokenizer、奖励、GAE、温度探索、困难局重放）用于训练/评测/推理；`SpireCoop.csproj` 在编译期通过 `-p:SPIREHOST_DIR=...` 只读链接 `SpireHost.Obs` 实现游戏内实时观测编码。 | 外部依赖（不复制源码） |
| **[BaseLib-StS2](https://github.com/Alchyr/BaseLib-StS2)** | Alchyr（Steam 创意工坊 `3737335127`） | Mod 声明的外部运行时前置依赖（`>= 3.4.7`），用于游戏内 Mod 设置页（`ModConfig`）以及局内 4 人 Steam P2P 自定义消息收发（`ICustomMessage` / `CustomMessageWrapper`）。 | 外部前置（绝不打包） |
| **[0Harmony / Lib.Harmony](https://github.com/pardeike/Harmony)** | Andreas Pardeike（MIT） | `SpireCoop.dll` 运行时补丁钩子（HUD 挂载、虚拟队友传输、弹窗/房间状态捕获、多人商店/火堆离场同步）。 | 游戏环境提供（不打包） |
| **[PyTorch](https://pytorch.org/) & [NumPy](https://numpy.org/)** | PyTorch / NumPy 社区（BSD-3） | 房主本机训练、评测与神经网络推理后端（`spire-coop-mod-server`）。 | 外部 Python 环境 |

---
