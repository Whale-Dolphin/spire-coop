# spire-coop 开源发布前审计报告

> 审计日期：2026-12-11　　审计范围：`spire-coop/`（主仓库候选）、`spirenet_research/mopd_sh/`（只读对照）、Spire Mentor fork 工作目录（分支 `local/mp-unified`，只读评估）、SpireNet 本地改动（`spirenet/` 与 `spirenet-v0115/`，只读评估）。
> 本次**没有**做任何 `git add` / `commit` / `push`，没有创建仓库或修改 remote，没有删除文件，没有改动 `mopd_sh/`、fork 或 SpireNet 下的任何文件。

---

## 0. 结论速览

| 项 | 结论 |
|---|---|
| 待发布内容 | `spire-coop` 中未被 `.gitignore` 排除的 **176 个文件，共 4.76 MB**（含本报告；单文件最大 217 KB） |
| 模型权重 / 游戏文件 | 待发布集合中 **0 个**；整个目录树（含被忽略部分）中也没有 `.pt/.e2ew/.safetensors/.onnx`、`catalog.json`、`vocab.json`、`*.pck`、`sts2.dll` |
| 个人路径 / 邮箱 / 会话 id / 凭据 | 待发布集合中 **0 处**（本次修掉了 Windows 安装文档里 7 行 `~/workspace/...` 本机目录布局） |
| wandb / 外部上报 | 所有训练、评测入口在 import 时强制 `WANDB_MODE=disabled`；源码里没有 `import wandb`，也没有任何 HTTP 上报 |
| 测试 | `138 passed, 11 skipped`（原 137 个 + 本次新增 1 个卫生检查回归测试） |
| 能否直接发布 | **技术上可以**，但还有第 8 节列出的 **6 项需要你拍板**，其中最重要的是：`mod/` 目录里的旧 Mod 要不要保留，以及部分文档里的“仅个人/内部使用”字样怎么处理 |

---

## 1. 本次在 spire-coop 里改了什么

| 文件 | 改动 | 原因 |
|---|---|---|
| `.gitignore` | 新增 `.nuget/`、`.local/`、`dumps/` | `mod/*/` 下有 7 个文件是本地 dotnet 构建在“重定向 HOME”时写出来的 NuGet 状态（`.nuget/NuGet/NuGet.Config`、`.local/share/NuGet/Migrations/1`），不是源码，原来会被一起发布；`dumps/` 是 Mod 帧转储目录（`mp_m1_frame_dump_dir`）的常用名 |
| `scripts/check_repo_hygiene.py` | ① 扫描范围从 Python/文档/配置扩展到 C# Mod 源码和构建文件（`.cs .csproj .sln .props .targets .config .ps1 .template`）；② 新增 3 条规则：Linux 家目录 `/home/<name>/`、Windows 家目录 `C:\Users\<name>`、邮箱地址 | 原脚本**完全不扫描 `.cs` 文件**，而 `mod/` 里有 30+ 个 C# 文件；也没有邮箱规则。规则是通用正则，**没有**把你的用户名写进公开脚本 |
| `tests/test_repo_hygiene.py` | 新增 `test_hygiene_flags_personal_info_in_csharp_sources` | 用临时目录里的假 `.cs` 文件证明新规则确实能抓到三类个人信息，且不误报干净文件 |
| `README.md`、`README.zh-CN.md` | 目录树补上 `src/spire_coop/mod_bridge/` 和 `mod/`；`infra/g4/` 标注“仅供参考”；“推理接口”一节加上 `spire-coop-mod-server --help` 启动说明 | 原目录树与实际不一致：漏了 `mod_bridge/`（Mod 推理服务）和 `mod/`（C# 源码） |
| `infra/g4/README.md` | 新增 “Known limitation” 段落 | `mp_m1_boot.py` / `mp_m2_boot.py` / `solo_ppo_boot.py` 在远端执行的脚本仍然调用 `$BASE/mopd_sh/...`（以及 `ppo_py`），而这些目录既不在本仓库，也不会被 `pack_g4_bundle.sh` 打包。外部用户照着跑一定失败，所以如实标注为“参考，不可直接运行”，并指向可直接用的 `spire-coop-train-*` 入口 |
| `docs/MOD_INSTALL_WINDOWS_ZH.md` | 把 `~/workspace/spire-mentor.worktrees/mp-unified`、`~/workspace/spirenet_research/spirenet`、`~/workspace/spire-coop` 换成 `$SPIRE_MENTOR_FORK`、`$SPIRENET_ROOT`、`$SPIRE_COOP_ROOT`，并在第一次使用处加了 3 行 `export` 示例 | 原文暴露本机目录布局。**你自己照文档操作时，先把这三个变量 export 成本机路径，命令就和以前完全一样** |
| `docs/OPEN_SOURCE_AUDIT_ZH.md` | 本报告 | — |

> 今天另一个会话新增的改动（`inference/policy.py` 的 `allow_compat_vocab` / `check_vocab_append_only`、`mod_bridge/backend.py` 过滤 `-inf`、`server.py --allow-compat-vocab` 及其测试）本次**没有改动**，只在扫描与测试中覆盖到，结果都正常。

---

## 2. 待发布文件清单（按目录）

统计命令（列出“不被 .gitignore 排除”的文件，也就是将来 `git add` 时会进入仓库的内容）：

```bash
cd spire-coop
git ls-files --others --exclude-standard            # 176 个文件（含本报告）
```

| 目录 | 文件数 | 大小 | 内容 |
|---|---:|---:|---|
| 根目录 | 7 | 32.8 KB | `.gitignore`、`.pre-commit-config.yaml`、`LICENSE`(MIT)、`NOTICE`、`README.md`、`README.zh-CN.md`、`pyproject.toml` |
| `configs/` | 14 | 1053.5 KB | 4 个配方 JSON、`paths.example.env`、9 个评测面板（**只有种子和阵容，无游戏资产**） |
| `src/spire_coop/` | 57 | 2076.5 KB | 训练 / 评测 / 推理 / mod_bridge 全部 Python 源码 |
| `tests/` | 21 | 573.7 KB | 单元、就绪、推理 API、mod_bridge、卫生检查、可选真机 E2E |
| `scripts/` | 13 | 45.9 KB | CLI 薄入口、`package_mod_for_windows.sh`、`check_repo_hygiene.py` |
| `infra/g4/` | 9 | 179.6 KB | 远端 GPU 编排脚本（见第 1 节的已知限制） |
| `docs/`（含 design/recipes/reports） | 19 | 约 550 KB | 架构、Mod 接入/安装、配方、审计与研究报告 |
| `mod/` | 36 | 362.0 KB | 独立 Mod `Sts2AiMp` 的 C# 源码（Core / Mod / Core.Tests / DecisionParity）与 `.sln` |
| **合计** | **176** | **4.76 MB** | 最大单文件 `configs/panels/mp_eval_s4_n1000.json`（217 KB），全部低于 5 MB 上限 |

被 `.gitignore` 排除、**不会**发布的内容：`mod/**/bin/`、`mod/**/obj/`（39 个本地编译出的 dll，其中包括游戏自带的第三方库 `0Harmony.dll` 和 SpireHost 的 dll；`obj/` 里的 `project.assets.json` 等文件含本机绝对路径）、`mod/**/.nuget/`、`mod/**/.local/`、`__pycache__/`。

---

## 3. 敏感信息逐项扫描

扫描对象：上面的待发布文件（扫描时为 175 个，本报告写完后复扫为 176 个），统一用下面方式喂给 grep：

```bash
git ls-files --others --exclude-standard > /tmp/publish.txt
tr '\n' '\0' < /tmp/publish.txt | xargs -0 grep -nIiE '<pattern>'
```

| # | 检查项 | 命令 / 正则 | 命中 | 处理 |
|---|---|---|---|---|
| S1 | 个人绝对路径 | `/Users/`、你的用户名、`/home/`、`C:\\Users`、`~/workspace`、`spirenet_research`、`spire-mentor.worktrees`、`.dotnet9` | `/Users/`、用户名、`/home/`：**0**；`~/workspace/...` 等本机布局：**7 行**（全部在 `docs/MOD_INSTALL_WINDOWS_ZH.md`） | 7 行已改为环境变量（第 1 节）。`docs/recipes/mp_m2_launch_checklist.md:11` 有“相对 `spirenet_research/`”的文件 MD5 表，属于相对路径，不含个人信息，见第 8 节 D4 |
| S2 | 邮箱 | `[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[a-z]{2,}` | **0** | — |
| S3 | 凭据（API key / token / 私钥） | `sk-…`、`gh[pousr]_…`、`AIza…`、`ya29.…`、`wandb_v1_…`、`AKIA…`、`BEGIN … PRIVATE KEY`、`Bearer <长串>`、`X-Colab-Runtime-Proxy-Token: <值>`、`api_key`、`secret`、`password` | **0 个真实凭据** | 关键字命中的位置都是**日志脱敏正则本身**（类型：proxy-token / Authorization 的 redaction 规则），位于 `infra/g4/mp_m1_boot.py:52,59`、`mp_m2_boot.py:61,70`、`mp_run4_eval.py:84,93`、`solo_ppo_boot.py:53,60`。`SECRET_RARE` / `SECRET` 是测试里的假卡牌 id |
| S4 | G4 / Colab 会话 id、会话文件 | `m-s-[a-z0-9]{6,}`、`g4_session.txt` | 会话 id：**0**；`g4_session.txt` 只作为**写出文件名**出现在 boot 脚本（写到 `outputs/`，已被 ignore） | `.gitignore` 和卫生脚本都拦截该文件名 |
| S5 | wandb 实体 / 外部上报 | `wandb`、`import wandb`、`wandb.init`、`requests.`、`urllib`、`http(s)://` | 只有 `WANDB_MODE=disabled` / `WANDB_DISABLED=true` 的强制设置（15 个 `src/` 模块在 import 时设置）；没有 `import wandb`；唯一外网 URL 是 `infra/g4/setup_g4_linux.sh:19` 从官方 `dot.net` 下载 .NET 安装脚本 | 满足“默认不上报” |
| S6 | 内部服务器路径 / 公司字样 | `/home/sls2`、`sls2`、`/mnt/`、`bytedance`、`字节`、`company` | **0** | `/content/...` 是 Colab 默认工作目录（不是个人信息），并且都能用 `SPIRE_COOP_REMOTE_BASE` 覆盖 |
| S7 | 模型权重（全目录树 `find`，含被忽略部分） | `find . -path ./.git -prune -o -type f \( -iname '*.pt' -o -iname '*.pth' -o -iname '*.e2ew' -o -iname '*.safetensors' -o -iname '*.onnx' -o -iname '*.ckpt' \) -print`；目录 `g4_outputs/ ckpts/ checkpoints/ outputs/` | **0** | `.gitignore` 已覆盖这些扩展名和目录 |
| S8 | 游戏资产 / 二进制（全目录树） | 同上，查 `*.pck`、`sts2.dll`、`catalog.json`、`vocab.json`、`fair-localization*`、`*.dll` | `*.pck` / `sts2.dll` / `catalog.json` / `vocab.json` / 本地化文件：**0**；`*.dll` 共 39 个，**全部在被忽略的 `mod/**/bin|obj/`** | csproj 用 `Private=false` 引用 `sts2.dll`/`0Harmony.dll`/`GodotSharp.dll`，编译产物不复制游戏本体；源码里**没有反编译代码**（只有 `using MegaCrit.Sts2...` 这类 API 引用） |
| S9 | 运行日志 / 数据 | `*.jsonl`、`*.log`、`*.pid`、`*.tar*`、`*.zip` | **0** | — |
| S10 | 评测种子规范 | `blind1000`、`dev1000`、`3000000` | 文档只把 `blind1000[200:400]` 当**评测**面板；代码里 `solo/rl/worker_pool.py`、`multiplayer/distill/env_pool.py`、`multiplayer/rl/ppo_pool.py`、`evaluation/panels_n1000.py`、`evaluation/solo_rl_gate.py` 都会**主动排除**这些面板种子和 `3_000_000` 段；`mp_m2_launch_checklist.md:3` 明确写“严禁使用 3000000 段、blind1000/dev1000” | **没有**任何文档建议用 blind1000/dev1000 训练或采集，无需修改 |
| S11 | 自动化守卫 | `python3 scripts/check_repo_hygiene.py` | `OK: 176 files checked; 0 hygiene/security violations.` | 已接入 `.pre-commit-config.yaml` 和 pytest |

---

## 4. mopd_sh → spire-coop 覆盖对照

`mopd_sh/` 一共 121 个 `.py/.sh`。spire-coop 的 Python 源码现在**只依赖** `spire`（SpireNet）和 `spire_coop` 自身，运行时不再 import `mopd_sh` 的任何模块（源码中 `mopd_sh` 只出现在来源说明的 docstring 里）。

### 4.1 已覆盖

| mopd_sh 原文件 | spire-coop 对应 |
|---|---|
| `mopd_loss.py`、`test_mopd_loss.py` | `solo/distill/loss.py`、`tests/solo/test_mopd_loss.py` |
| `feature_redesign/train_spire_e2e_mopd.py`（原生编码单人 MOPD 蒸馏） | `solo/distill/trainer.py` |
| `feature_redesign/spire_e2e_student.py`、`migrate_mopd13m.py` 的格式部分 | `models/solo_student.py`（`STUDENT_FORMAT = spire_e2e_student/1`） |
| `feature_redesign/clean_mech.py`、`frame_utils.py`、`shared_pool_teacher_graph.py` | `models/clean_mech.py`、`runtime/frame_utils.py`、`runtime/shared_teacher_graph.py` |
| `feature_redesign/eval_spire_e2e_mopd.py`、`watch_milestone_eval.py`（种子安全） | `evaluation/solo_eval.py`、`evaluation/solo_rl_gate.py` |
| `g4_opt/fast_teacher_runner.py`、`fast_worker_ipc.py`、`packed_student.py` | `runtime/fast_teacher_runner.py`、`runtime/fast_worker_ipc.py`、`models/packed.py` |
| `rl_finetune/ppo_math.py`、`ppo_rollout_buffer.py`、`ppo_worker_pool.py`、`student_rl_wrapper.py`、`train_stage_c_ppo.py`、`eval_rl_gate.py` 及其测试 | `solo/rl/*`、`evaluation/solo_rl_gate.py`、`tests/solo/*` |
| `multiplayer/mp_env.py`、`mp_coop_catalog.py`、`test_mp_env.py`、`test_treasure_vote.py` | `multiplayer/env/mp_env.py`、`models/mp_coop_catalog.py`、`tests/multiplayer/*` |
| `multiplayer/train/mp_student.py`、`mp_packed_student.py`、`mp_env_adapter.py`、`probe_mp_buckets.py`（分桶） | `models/mp_student.py`、`models/mp_packed.py`、`multiplayer/env/env_adapter.py`、`runtime/shared_teacher_graph.py` |
| `multiplayer/train/train_mp_mopd.py`、`mp_m1_loss.py`、`mp_rollout.py`、`mp_env_pool.py`（M1） | `multiplayer/distill/*` |
| `multiplayer/train/train_mp_ppo.py`、`mp_ppo.py`、`mp_ppo_pool.py`（M2） | `multiplayer/rl/*` |
| `multiplayer/eval_mp_batched.py`、`eval_mp_zeroshot.py`、`eval_mp_m2_gate.py`、`compare_mp_mcnemar.py`、`report_mp_eval.py`、`make_mp_eval_panels_n1000.py` | `evaluation/mp_batched.py`、`mp_zeroshot.py`、`mp_gate.py`、`mcnemar.py`、`report.py`、`panels_n1000.py` |
| `multiplayer/train/test_*.py`（7 个） | `tests/multiplayer/test_*.py` |
| `multiplayer/g4_mp_m1_boot.py`、`g4_mp_m2_boot.py`、`g4_mp_run4_eval.py`、`rl_finetune/g4_stage_c_boot.py`、`g4_keepalive_guard.py`、`run_spirehost_linux.sh`、`setup_*_g4_linux.sh`、`pack_*.sh` | `infra/g4/*`（**部分覆盖**：远端脚本仍依赖 `mopd_sh` 布局，见第 1 节） |

### 4.2 未覆盖（逐项说明是否值得迁移）

| mopd_sh 文件 | 用途 | 建议 |
|---|---|---|
| `infra/g4` 远端流水线对 `mopd_sh/` 的依赖 | 远端训练启动 | **值得修**（优先级最高）：把远端 `PYTHONPATH` 和脚本路径改成 `spire_coop` 包入口，并让 `pack_g4_bundle.sh` 与之一致。改动量大、需要真实 G4 验证，本次只做了标注，没有改 |
| `train_spirehost_mopd.py`、`launch_10m_mopd_g4.py`、`eval_spirehost_mopd.py` | 早期非原生编码（bridge v9.3）的 Step 2 MOPD 与评测 | 不迁移：已被原生编码版取代 |
| `eval_spirehost_picks.py`、`eval_teachers_sh_200_400.py`、`run_rs_eval_mac.py` | 老师 / picks 面板的一次性评测 | 不迁移；需要老师基线时可以用 `evaluation/solo_eval.py` 复现 |
| `rl_finetune/train_stage_d_grpo.py`、`fork_collect.py`、`fork_dataset_io.py`、`relabel_multiworld.py`、`loss_probe_collect.py`、`probe_*_mac.py`、`analyze_planB_holdout.py` 与对应测试 | Stage D 分叉 GRPO / 多世界重标注 | 不迁移：README 已说明这条路线失败（信噪比下限），只保留结论 |
| `feature_redesign/align_stage_a.py`、`diag_5m_vs_13m_strict.py`、`trace_episode_compare.py`、`plan2_full_smoke.py`、`gpu_teacher_graph_stress.py`、`g4_phase*`、`g4_plan2_boot.py` | 对齐实验、诊断、压测、旧 G4 启动 | 不迁移：一次性实验 |
| `feature_redesign/migrate_mopd13m.py` | 旧 13M 权重格式迁移 | 可选：只有要发布或复用旧权重时才需要；权重不发布，所以暂不迁移 |
| `audit_info_loss/*`、`multiplayer/audit/*`（`static_audit`、`run_mp_trace`、`analyze_traces`、`probe_wait_init`、`analyze_init_probs`） | 信息损失审计、多人 trace 分析 | 可选：结论已写进 `docs/reports/mp_mechanics_audit.md` 和 `mp_coop_buffs_analysis.md`；如果希望别人能复现这些报告，可以迁移 `run_mp_trace.py` + `analyze_traces.py`，否则不迁移 |
| `fool_diag*`、`fool_gap_diag.py` | 愚者角色专项诊断 | 不迁移 |
| `test_student_cuda_graph.py`、`test_teacher_cuda_graph.py`、`g4_opt/test_g4_opt.py`、`g4_opt/bench_mac_diagnostics.py` | CUDA Graph / 优化路径测试 | 可选：需要 CUDA 才能跑；如果想在公开 CI 之外保留 GPU 回归，可以迁移到 `tests/` 并标 `@pytest.mark.cuda` |

---

## 5. 游戏 Mod 的开源方式

### 5.1 现状（先看清楚有两份 Mod 代码）

| 位置 | 是什么 | 状态 |
|---|---|---|
| `spire-coop/mod/`（`Sts2AiMp.Core` / `Sts2AiMp.Mod` / `Core.Tests` / `DecisionParity`） | **独立**多人 Mod `Sts2AiMp`，可以单独编译加载 | `docs/MOD_INSTALL_WINDOWS_ZH.md` 第 10 行写明它**已废弃**，功能已并入 fork |
| fork `spire-mentor-mod/MpM1/`、`mp-core/`、`tests/mp-*`，加 9 个被修改的上游文件（`MainFile.cs`、`SimAdvisor.cs`、`SimAiPartner.cs` 等，+280/−7 行） | 合并进 Spire Mentor 的 M1 顾问 + AI 队友，**你现在实际在用的版本** | 全部未提交 |

两份代码已经**分叉**：`mp-core` 比 `mod/Sts2AiMp.Core` 多一个 `Advisor/` 目录，并且 `InferenceClient.cs`、`ProtocolMessages.cs` 有差异；`PartnerBrainController.cs` 差 227 行，`CardSelectPromptCapture.cs` 差 71 行。

### 5.2 上游许可要求（已读 `LICENSE`、`NOTICE`、`PROVENANCE.md`、`spire-mentor-mod/LICENSE`）

- 代码是 MIT：衍生发布只需要**保留版权声明和许可全文**（`Copyright (c) 2025-2026 Thomas Friedel`；`spire-mentor-mod/LICENSE` 是 `Copyright (c) 2026 Thomas Friedel`）。没有额外的署名或“不得 fork”条款。
- **关键限制**：上游 `NOTICE` / `PROVENANCE.md` §0 写明，上游仓库**自带游戏英文本地化文本和提取出的游戏数据**（`sts2-pycli/localization_eng/`、`sts2-wiki/data/v0.107.1/` 等），以及一个用社区玩家录像训练、数据权利“unresolved”的网络（`sts2-rs/data/prior_nets/ironclad.json`，PROVENANCE §2）。MIT 授权**不覆盖**这些属于 Mega Crit 的内容。
- 上游的 `PROVENANCE.md` §2 把 `docs/plans/`、`CLAUDE.md`、`AGENTS.md` 列为不导出内容；fork 新增的 `docs/plans/2026-12-10-mp-unified-design.md` 第 462–478 行含**你的本机绝对路径**（5 处）。

### 5.3 推荐：方案 (b) —— 以“补丁 + 独立目录”的形式放进 spire-coop，不发布完整 fork

| | (a) 独立 fork 仓库 | (b) 放进 spire-coop 的 `mod/` |
|---|---|---|
| 是否违反“不含本地化文本 / 游戏数据”的硬约束 | **会违反**：fork 会原样带上上游的 `localization_eng/`、`sts2-wiki/data/` 和权利不明的 prior net | 不违反：只放你自己写的代码和补丁 |
| 体积 / 维护 | 整个 monorepo（Rust、wiki、pycli 等），要跟随上游同步 | 只有你的约 1.1 万行 C# + 一个 `.patch` |
| 用户使用门槛 | clone 即可编译 | 需要先 clone 上游指定 commit，再 `git apply` 补丁 |
| 推送误操作风险 | fork 的 `origin` 就是上游 `tfriedel/spire-mentor`，误推风险高 | 不涉及上游仓库 |

建议的具体形态（**本次没有执行，等你批准**）：

```text
spire-coop/mod/
├── spire-mentor-mp/                      # 你的新增代码，原样拷贝自 fork
│   ├── MpM1/  mp-core/  tests/mp-core-tests/  tests/mp-decision-parity/
│   ├── spire-mentor-mp-unified.patch     # 对上游 9 个文件的修改（git diff 生成）
│   ├── UPSTREAM_COMMIT                   # 补丁对应的上游 commit（fork 的 main，即 origin/main 所指 commit）
│   └── README.md                         # 获取上游 → git apply → 编译的步骤
└── (旧的 Sts2AiMp.*：建议移出发布范围，见第 8 节 D1)
```

注意：fork 的 `local/mp-unified` 在上游 `origin/main` 之上还有两个本地 commit（`24d2d165 chore: apply workspace training diff baseline`、`f951347b feat: support configurable unified v0.114.0 all-char Instinct weights`）。补丁要相对 `origin/main` 生成并包含这两个 commit 的内容，或在 README 里说明它们；这两个 commit 的内容本次**没有逐行审计**，生成补丁前需要再扫一遍。`package_mp_unified_windows.sh` 也需要一起迁移。

---

## 6. SpireNet 本地改动及提供方式

上游 `YuuLuo/spirenet`（MIT），`spirenet/` 和 `spirenet-v0115/` 两个 checkout 的 HEAD 都等于上游 `192d5c6`，**没有本地 commit，改动全部未提交**。

| 改动 | 所在 | 开源仓库是否必需 | 建议形式 |
|---|---|---|---|
| `host/SpireHost.Core/Boot/NullGodot.cs`：macOS x64 的 mmap/mprotect 支持 | `spirenet/` | **只在 macOS（Rosetta）本地跑 SpireHost 时必需**；Linux / Windows 用户不需要 | 作为可选补丁 `patches/spirenet-macos-nullgodot.patch`，或给上游提 PR（更好） |
| `--serve --resample-inplace`（`Commands.cs`、`SearchCommands.cs`、新文件 `InPlaceResampleExtension.cs`） | 两处都有 | **不需要**：spire-coop 源码里没有任何对 `resample-inplace` / `CmdResampleInplace` 的引用 | 不提供 |
| `py/configs/hosts/mac_rosetta.toml` | 两处都有 | 不需要；而且第 1 行写死了你的 dotnet 绝对路径 | **不能原样提供**；如需要，改成 `{dotnet}` 占位符后写进文档 |
| v0.115 适配：`GameAssemblies.cs` 改成 sha256 白名单（macOS x64 / arm64）、`Bootstraps.cs` / `HeadlessPatches.cs` / `prepare_game_dir.py` / `make-publicized.*` / `Publicizer` 更新版本与哈希、9 个测试文件更新预期哈希 | `spirenet-v0115/` | spire-coop 目前声明的基线是 **v0.114.0 + 上游 `192d5c6`**，按这个基线**不需要**。如果要对外宣称支持 v0.115，则必需 | 作为 `patches/spirenet-v0115.patch`，**排除 `host/vocab/vocab.json`**；文档写清楚“用 `--export-vocab` 从自己的游戏重新导出 vocab/catalog”。白名单里目前**只有 macOS 的两个哈希，没有 Windows 的哈希**，发布前要补齐或说明 |
| `host/vocab/vocab.json` 的差异（新增 `Melody`、`CalculatedBlockGains`、`TunePower` 等条目） | `spirenet-v0115/` | — | **不提供**（游戏导出内容，属于硬约束禁止范围） |
| `host/vocab/removal-ratings-v01140.json`（每张卡一个 0–5 的删牌评分） | 两处都有（未跟踪） | spire-coop 不引用 | **不提供**。这些评分是怎么产生的（是否来自游戏数据或第三方）我无法判断，见第 8 节 D6 |
| `eval/panels/GATE_A*.json`（未跟踪） | `spirenet/` | 不需要 | 不提供 |

建议：README 继续只写“测试基线 `YuuLuo/spirenet@192d5c6`”；另加一个 `patches/` 目录（或 `docs/SPIRENET_PATCHES.md`），列出上面两个可选补丁和它们分别在什么情况下需要。补丁文件在生成时要排除 vocab 和 toml，并用 `check_repo_hygiene.py` 再扫一次。

---

## 7. 已知风险与未验证部分

1. **真机路径没有验证**：11 个被跳过的测试都是 `real_host` / `real_weights` / `cuda` 标记的用例（需要 SpireHost、权重或 GPU）。本次没有跑训练、长评测或真机 E2E，也没有编译 C# Mod（`dotnet build`）。
2. **`infra/g4` 不能直接运行**（见第 1 节），外部用户只能使用 Python 入口。
3. **macOS 上跑 SpireHost 依赖未上游化的 NullGodot 补丁**；README 的“构建 SpireHost”步骤对 Mac 用户来说不完整。
4. **`docs/reports/` 和 `docs/recipes/` 是内部实验记录**，含 G4 算力（CU）成本估算、Mac 本地工作流描述、`g4_outputs/plan2_*/ckpts/*.pt` 这类相对的权重文件名。这些不算隐私或凭据，但读起来像内部笔记，见 D4。
5. **README 的结果表引用了没有发布的权重**，外部无法复现这些数字，见 D5。
6. 端口 `127.0.0.1:19042` 上你的 M1 服务在审计结束时仍在监听（只用 `lsof` 读取过，没有任何操作）。

---

## 8. 发布前需要你决定的事项

| # | 决定事项 | 选项 / 我的建议 |
|---|---|---|
| D1 | `spire-coop/mod/` 里已废弃的独立 Mod `Sts2AiMp.*` | 建议**不发布**（加入 `.gitignore` 或移到仓库外），改成第 5.3 节的 `mod/spire-mentor-mp/`。如果保留，`README` 的 `mod/` 行已标注为 superseded。另外 `Sts2AiMp.json` 写着 “Personal Local Co-op Mod … never upload to Steam Workshop”，csproj 注释写着 “Personal local-use”，需要决定对外怎么措辞 |
| D2 | 多人 Mod 是否公开、以哪种方式公开 | 建议方案 (b)（第 5 节）；需要你确认后，我再生成补丁并做二次扫描 |
| D3 | 仓库名、个人账号还是组织账号 | 由你决定（目前 `pyproject.toml` 名字是 `spire-coop`，作者是 “the spire-coop authors”，`LICENSE` 版权人也是 “the spire-coop authors”，没有出现个人姓名） |
| D4 | 内部性质的文档：`docs/design/native_encoding.md:20` 写着“**明确限定仅内部研究使用、不对外发布**”，和开源直接矛盾；`docs/recipes/mp_m2_launch_checklist.md`（G4 上机清单 + 内部文件 MD5 表）；`docs/reports/*`（CU 成本、G4 会话操作）；`docs/MOD_INSTALL_WINDOWS_ZH.md`（个人游玩安装指南，带权重文件名和“仅限本机个人使用”声明） | 选项：① 原样发布；② 修改措辞后发布；③ 挪出发布范围。我**没有改这些措辞**，因为改动会改变文档原意，需要你决定 |
| D5 | README 如何描述“不提供模型权重” | 当前写法：“contains no trained model weights (neither SpireNet teacher weights nor spire-coop student weights)” + 结果表注明 “model weights are not distributed”。建议再补一句原因：SpireNet 老师权重没有许可证，学生权重由它蒸馏而来，所以都不能发布。是否要补由你决定 |
| D6 | `removal-ratings-v01140.json` 的来源 | 我无法判断它是自己生成的，还是来自第三方或游戏数据；目前也没有放进发布范围。只有当你打算发布 SpireNet 补丁时才需要确认 |

在 D1–D4 决定之前，**建议不要**做第一次 commit。决定之后的推荐顺序：按决定调整 → `python3 scripts/check_repo_hygiene.py` → 跑完整 pytest → 逐个文件 `git add <path>`（不用 `-A`）→ `git diff --cached --stat` 复核 → commit。
