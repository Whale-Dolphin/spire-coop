# spire-coop

**《杀戮尖塔2》多人合作 AI（含单人基座）**

[English](README.md)

`spire-coop` 是面向《杀戮尖塔2》（*Slay the Spire 2*）**1–4 人多人合作 AI**（基于统一 6 角色单人基座）的 PyTorch 训练、评测与推理代码库，并为后续多人 AI 联机 mod 提供统一的推理接口：

- **统一单人基座（`SpireToE2EStudent`，70.6M 参数）**：原生 SpireHost 编码前端 + 6 层 SwiGLU Transformer 主干，单模型覆盖全部 6 个角色（铁甲战士、静默猎手、故障机器人、摄政者、死灵编织者、愚者），支持在线 MOPD 蒸馏与 SpireNet v2.0 配方版单人 PPO 微调。
- **多人合作模型（`MultiSeatSpireStudent`，72.5M 参数 + `CentralizedTeamCritic` 集中式全队 Critic）**：自我视角相对座位旋转与嵌入、座位数 FiLM 条件调制、多人合作卡牌/药水/投票/`MEND` 专用特征、可开关队友交流通道（`comm_on` / `comm_off`），以及带防死锁机制的战斗 `WAIT` 动作。
- **M1 多座位蒸馏与 M2 CTDE PPO**：多进程批量采样池、`macro_micro` GAE + `seat_trace_decay`、51-bin HL-Gauss 分布价值头、按决策类型探索、无偏逆概率加权高置信抽样、困难局 `seed_replay` 与多样化队友（急躁/噪声/历史检查点）协同训练。
- **单人 + 多人统一游戏内 Mod（`mod/SpireCoop/`，v0.1.0）**：完整支持单人教练/提示/代打与 2–4 人联机 AI 队友、统一原生左侧概率 HUD（`只看 AI` / `AI + 我` / `全局` 三视图）以及基于 BaseLib 的 **4 人 Steam P2P 实时建议同步**（仅房主运行 Python 推理服务，订阅 Mod 的好友零配置、零 Python、零权重即可看到实时概率面板）。
- **面向 Mod 的推理接口与本机联机服务（`spire_coop.inference.CoopPolicy` + `spire_coop.mod_bridge`）**：同一本机回环服务（`127.0.0.1:19042`）自动兼容 **M1/M2（`mp_spire_student/1`）** 与 **Global B2（`team_global_b2/1`）** 全局全队模型，支持 `--device auto`（Windows/Linux NVIDIA 显卡自动 CUDA `bf16`/`fp16`，Mac/无 GPU 自动回退 `fp32` CPU）、Global B2 原生战斗等待，以及**人类优先协作**（地图/共享事件等真人先投票并跟随、宝箱避免抢队友已选遗物）。

> **免责声明**：《杀戮尖塔2》（*Slay the Spire 2*）版权归 Mega Crit Games 所有。本项目为独立研究与工程实现，**与游戏开发商无任何关联，亦未获得其背书**。本仓库**不包含任何游戏资产、游戏二进制/DLL、`catalog.json` 或任何训练权重**（既不包含 SpireNet 老师权重，也不包含本项目学生权重）。
>
> **Mod 兼容提示**：`SpireCoop` 为基于 `Spire Mentor` 改造的单人 + 多人统一版 Mod，请**不要**在游戏内与原版 `Spire Mentor` 同时启用。

---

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

## 目录结构

```text
spire-coop/
├── src/spire_coop/
│   ├── config.py                # 通过环境变量与 CLI 解析路径（零硬编码个人路径）
│   ├── models/                  # Backbone 原语、CleanGeneralMech、单人/多人学生模型、packed varlen 加速路径
│   ├── runtime/                 # 帧处理工具、高速 worker IPC、老师批量推理与共享池 CUDA Graph
│   ├── solo/
│   │   ├── distill/             # MOPD 蒸馏损失与单人在线蒸馏训练器
│   │   └── rl/                  # 单人 PPO（SpireNet v2.0 配方：HL-Gauss、macro_micro GAE、top_k_split、seed_replay）
│   ├── multiplayer/
│   │   ├── env/                 # 1–4 座合作 AEC 环境（`mp_env.py`）与自我视角特征适配器（`env_adapter.py`）
│   │   ├── distill/             # M1 多座位蒸馏损失、rollout、多进程采样池与训练器
│   │   └── rl/                  # M2 CTDE PPO 算法、多进程采样池与训练器（SpireNet v2.0 配方）
│   ├── evaluation/              # 单人评测/门禁、批量与零样本多人评测器、M2 里程碑门禁、配对 McNemar 检验
│   ├── inference/               # 面向后续 mod 的 `CoopPolicy` 推理接口（支持 WAIT 与 comm 开关）
│   └── mod_bridge/              # 给游戏 Mod 用的本机回环推理服务（`spire-coop-mod-server`，协议 v1）
├── configs/                     # 环境变量模板、推荐配方 JSON、创意工坊 VDF 模板与冻结评测种子面板（无游戏资产）
├── scripts/                     # 薄 CLI 入口脚本、创意工坊/Windows 打包脚本与 `check_repo_hygiene.py` 卫生检查
├── mod/SpireCoop/               # 单人 + 多人统一版 C# Mod（`SpireCoop` 0.1.0，含原生 HUD、AI 队友与 BaseLib 4 人 P2P 同步）
├── infra/g4/                    # 远端 Linux GPU / Colab G4 编排脚本（仅供参考，见 infra/g4/README.md）
├── docs/                        # 架构设计、创意工坊上架手册、4 人 P2P 建议同步设计、训练配方、审计与脱敏报告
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

# 3. 多人 M1 多座位蒸馏（从单人基座热启动）
python scripts/train_mp_m1.py --help

# 4. 多人 M2 CTDE PPO（SpireNet v2.0 配方）
python scripts/train_mp_m2.py --help

# 5. 1–4 座批量多人评测与 M2 里程碑配对门禁
python scripts/eval_mp.py --help
python scripts/eval_mp_gate.py --help
```

推荐超参与监控清单见 `configs/*.json`、[`docs/recipes/solo_spirenet_ppo.md`](docs/recipes/solo_spirenet_ppo.md) 与 [`docs/recipes/mp_m2_spirenet_ppo.md`](docs/recipes/mp_m2_spirenet_ppo.md)。

---

## 推理接口、本机联机服务与创意工坊

```python
from spire_coop.inference import CoopPolicy, PolicyConfig

policy = CoopPolicy.from_checkpoint(
    "/path/to/mp_student_ema.pt",
    vocab_dir="/path/to/spirenet/host/vocab",
    config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=True, temperature=0.0),
)

# 方式 A：直接接 MultiplayerEnv 的 SeatObservation
decision = policy.predict_observation(seat_obs, cycle_ban=ban)
# 方式 B：直接接来自未来游戏 Mod / ObsEncoder 的原始 SpireHost Frame
decision = policy.predict_frame(raw_frame, acting_seat=1, n_seats=2, comm_enabled=True, wait_legal=True)
print(decision.action_index, decision.is_wait, decision.top_k[:3])
```

### 本机回环推理服务（`spire-coop-mod-server`）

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
- **`--device auto` 自动设备选择**：启动时先做微型内核探针，Windows / Linux NVIDIA 显卡自动启用 `cuda`（Ampere SM ≥ 8.0 用 `bf16`，更早架构用 `fp16`）；macOS / 无可用 CUDA 环境自动安全回退到 `cpu`（`fp32`，单帧批大小下 Apple Silicon CPU 快于 MPS）。
- **人类优先协作（默认开启）**：在地图选路、共享事件、宝箱选遗物界面，AI 队友默认先等待真人玩家投票（`--human-first-grace-s 20`），并跟随真人地图/共享事件选择（`--no-follow-human` 可关）、避让队友已选宝箱遗物（`--no-avoid-treasure-collision` 可关）。
- **房主与好友分工（4 人 Steam P2P 实时同步）**：仅**房主**需要启动本机 Python 推理服务与自备权重。不装 Mod 的 Steam 好友可直接加入房间与 AI 队友同玩（`affects_gameplay: false`）；订阅了 `SpireCoop` + `BaseLib` 的好友无需 Python、无需 GPU、无需权重，开局后自动向房主订阅并实时在游戏内原生 HUD 中查看概率面板（房主可通过 `mp_share_advice_mode` 控制 `"team_all"` / `"own_seat"` / `"off"`；严格定向单播，混合房间零崩溃）。
- **模型权重外链托管说明**：本仓库与 Steam 创意工坊包均**不包含**任何 `.pt` / `.e2ew` 模型权重及 `vocab.json` / `catalog.json`；用户需自行训练或从外部发布源（如独立 Release / Hugging Face）获取权重并核对 SHA-256。

完整文档见 [`docs/MOD_INTEGRATION.md`](docs/MOD_INTEGRATION.md)、[`docs/WORKSHOP_RELEASE.md`](docs/WORKSHOP_RELEASE.md)（创意工坊打包、合规检查与独立改名改版本清单）以及 [`docs/MULTIPLAYER_ADVICE_SYNC.md`](docs/MULTIPLAYER_ADVICE_SYNC.md)（4 人 Steam P2P 实时建议同步设计）。

---

## 主要实验结果（进阶 10 / 真实 C# SpireHost）

*（以下仅汇总已有评测报告中的数值与结论，不提供任何权重下载链接。）*

### 多人合作胜率（1–4 座，6 角色随机阵容，每档 `n=200` 冻结配对种子）

| 模型 | 1 座 (`s1`) | 2 座 (`s2`) | 3 座 (`s3`) | 4 座 (`s4`) | 说明 |
|---|---:|---:|---:|---:|---|
| SpireNet 老师（各座用对应单人老师，零样本） | 87.0% | 41.0% | — | 51.3% | 零样本，无 comm/WAIT |
| 单人 41M 学生（零样本） | 86.0% | 30.0% | — | 37.4% | 零样本单人基座 |
| 单人 B2 12.3M 学生（零样本） | 83.5% | 39.0% | 35.2% | 32.0% | 零样本单人基座 |
| **M1 多座位蒸馏（`MultiSeatSpireStudent`，4M，`comm_on`）** | **79.0%** | **47.2%** | **51.0%** | **61.5%** | **相对 B2 提升 +8.2 / +15.8 / +29.5 pp；`s2`/`s4` 超越 6 老师零样本 +6.2 / +10.2 pp** |
| M2 CTDE PPO Run 2（`T=0.5`，开 WAIT，断点续训） | 77.0% | **47.5%** | — | — | 验证降采样温度至 `T=0.5` 的有效性 |
| M2 CTDE PPO Run 3（`1M`–`2M`，开 WAIT） | 80.5% | 42.0% | — | 57.8% | 推动移植 SpireNet v2.0 配方（Run 4，学习提速 ~5×） |

### 单人基座胜率（`blind1000[200:400]`，6 角色 × 200 局 = 1,200 局）

| 模型 | 均值 | 铁甲 | 静默 | 故障 | 摄政 | 死灵 | 愚者 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6× SpireNet 老师（各自 19M，纯贪心） | 85.17% | 86.5% | 90.0% | 92.0% | 85.5% | 82.0% | 75.0% |
| 统一单人学生 Stage B（41M MOPD，70.6M） | 81.08% | 88.5% | 87.5% | 87.0% | 80.5% | 78.5% | 64.5% |
| 统一单人学生 B2（`b2f40` 12.3M，70.6M） | **82.25%** | **92.0%** | 84.5% | 85.0% | 82.5% | 79.5% | **70.0%** |

> **未收录代码的失败路线简述**：早期单人 PPO（`T=1.0` 采样 + 混合 MC/老师标量价值头）导致采样胜率暴跌 20–28 pp、贪心胜率回退 −8.5 pp；Stage D 整局二元 `{0,1}` 分叉 GRPO 与多世界重标注在高胜率区间受限于信噪比下界（8 世界配对标准误约 14 pp），软 GRPO 退化为全局锐化。上述教训已沉淀为当前单人/多人 SpireNet v2.0 PPO 配方（详见 [`docs/recipes/solo_spirenet_ppo.md`](docs/recipes/solo_spirenet_ppo.md)）。

---

## 测试与仓库卫生检查

```bash
# 快速确定性单测、就绪测试、推理 API 测试与仓库卫生守卫（无需 SpireHost 或权重）
OMP_NUM_THREADS=1 pytest -m "not real_host and not real_weights and not cuda"

# 可选真机 SpireHost + 真实权重端到端冒烟（单人 + 多人）
OMP_NUM_THREADS=1 SPIRE_HOST_CMD=/path/to/run_spirehost.sh \
  SPIRE_VOCAB=/path/to/vocab.json SPIRE_CATALOG=/path/to/catalog.json \
  SPIRE_SOLO_CKPT=/path/to/solo.pt SPIRE_MP_CKPT=/path/to/mp.pt \
  pytest tests/e2e/test_real_host_smoke.py -v

# 公开仓库发布前卫生与脱敏检查
python3 scripts/check_repo_hygiene.py
```

详见 [`docs/TESTING.md`](docs/TESTING.md) 与 [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md)。

---

## 许可证

MIT License — Copyright (c) 2026 the spire-coop authors。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
