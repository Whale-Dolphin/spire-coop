[h1]SpireCoop — 《杀戮尖塔2》单人 + 多人合作 AI 队友与全队概率教练[/h1]

[b]SpireCoop[/b] 是面向《杀戮尖塔2》（Slay the Spire 2）的[b]单人 + 多人统一版[/b] AI 教练与联机 AI 队友 Mod：既完整保留单人模式下的教练/提示/AI 代打体验，又支持 2–4 人联机添加神经网络 AI 队友、全队联合概率视图（Global B2 / M1）以及[b]全队 4 人 Steam P2P 实时建议同步[/b]。

[quote][b]重要提示[/b]
• 本 Mod 为独立开源项目，与 Mega Crit Games 无任何关联。
• 创意工坊包[b]不包含[/b]任何游戏资产、游戏 DLL、模型权重或词表文件，需配合 GitHub 仓库的本机推理服务与自备权重使用。
• 请[b]不要[/b]同时启用本 Mod（SpireCoop）与原版 Spire Mentor，以免功能与快捷键冲突。[/quote]

[h2]核心功能[/h2]
[list]
[*] [b]单人 + 多人统一体验[/b]：单人模式支持关 / 教练（F5 偷看）/ 提示 / AI 代打（F7）；多人模式无缝接入本地多人合作神经网络服务（127.0.0.1:19042）。
[*] [b]2–4 人联机 AI 队友[/b]：房主可在联机大厅自由添加 1–3 名 AI 队友，支持 6 角色自由搭配，支持 Global B2 原生战斗“等待队友先出牌”协同。
[*] [b]统一原生左侧 HUD 与三视角切换（Shift+F4，支持自由拖动）[/b]：
    — [b]只看 AI[/b]：每个 AI 队友一张独立原生卡片，展示下一步动作/等待目标的实时概率进度条与最近出牌记录；
    — [b]AI + 我[/b]：上方显示“我的建议”（保留教练/提示分档），下方紧接所有 AI 队友卡片，共享全队联合概率尺度；
    — [b]全局[/b]：一个统一大面板，按全队联合概率直接排列所有人的下一步最优动作；
    — [b]自由拖动[/b]：鼠标左键按住卡片任意位置即可拖动摆放，双击或右键单击恢复默认位置。
[*] [b]人类优先协作（默认开启）[/b]：在地图选路、共享事件与宝箱选遗物界面，AI 队友默认先等真人玩家投票，自动跟随真人地图/共享事件选择，并避让队友已选宝箱遗物。
[*] [b]4 人联机 Steam P2P 实时同步（好友零配置）[/b]：
    — [b]不装 Mod 的好友[/b]：可直接加入房主房间与 AI 队友同玩，无任何兼容冲突；
    — [b]订阅了 SpireCoop + BaseLib 的好友[/b]：无需安装 Python、无需显卡、无需模型权重！开局后自动通过 BaseLib Steam P2P 订阅房主推流，直接在自己的原生 HUD 里看到全队实时概率与建议（房主可在配置里通过 mp_share_advice_mode 切换 team_all / own_seat / off）。
[/list]

[h2]前置依赖与安装方式[/h2]
[list]
[*] [b]必须前置 Mod[/b]：[url=https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127]BaseLib[/url]（Alchyr，>= 3.4.7）
[*] [b]联机好友（仅看实时概率）[/b]：只需在创意工坊订阅 BaseLib + SpireCoop 即可，零配置即用。
[*] [b]房主 / 1 人带 AI 队友（免装 Python，一键安装与自动更新）[/b]：游戏内右上角未连接时会显示「安装/启动 AI 服务」一键复制按钮，也可直接在终端运行以下一行命令（自动检测 Steam 游戏目录、自动下载便携运行时与模型并自动热更新）：
    — [b]Windows (PowerShell)[/b]：[code]irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1 | iex[/code]
    — [b]macOS (终端)[/b]：[code]curl -fsSL https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh | bash[/code]
    — 或前往 [url=https://github.com/Whale-Dolphin/spire-coop/releases]GitHub Releases[/url] 下载绿色免安装包（Windows 双击 Start-SpireCoop.bat / macOS 双击 Start-SpireCoop.command）。
[/list]

[h2]使用的开源项目与致谢[/h2]
本项目严格遵守各上游开源协议，特此详细致谢：
[list]
[*] [b][url=https://github.com/tfriedel/spire-mentor]Spire Mentor[/url][/b]（作者：Thomas Friedel，MIT 许可）
    [i]使用方式[/i]：本 Mod 的单人教练/提示/代打 HUD、联机虚拟队友传输层、大厅 AI 队友 UI、本地化框架、BaseLib 设置页以及 Python 侧 Transformer Backbone 基础原语均基于 Spire Mentor 改编与扩展，并完整保留其 MIT 许可与版权声明。
[*] [b][url=https://github.com/YuuLuo/spirenet]SpireNet & SpireHost[/url][/b]（作者：YuuLuo，MIT 许可）
    [i]使用方式[/i]：多人模型训练/评测/推理直接构建在 SpireHost 无头仿真器与 Python spire.* 包之上；游戏内实时 SPOB 观测编码在编译期只读链接 SpireHost.Obs，并完整保留其 MIT 许可与版权声明。
[*] [b][url=https://github.com/Alchyr/BaseLib-StS2]BaseLib-StS2[/url][/b]（作者：Alchyr，创意工坊前置 ID 3737335127）
    [i]使用方式[/i]：作为外部前置依赖用于游戏内 Mod 设置页面（ModConfig）及局内 4 人 Steam P2P 自定义消息传输（ICustomMessage / CustomMessageWrapper），不随包分发。
[*] [b][url=https://github.com/pardeike/Harmony]0Harmony (Lib.Harmony)[/url][/b]（作者：Andreas Pardeike，MIT 许可）
    [i]使用方式[/i]：由游戏 Mod 环境提供，用于运行时补丁钩子（HUD 挂载、联机传输、状态与房间退出同步），不随包分发。
[*] [b]PyTorch & NumPy[/b]（BSD-3 许可）
    [i]使用方式[/i]：房主本机独立运行的神经网络推理与训练运行时依赖。
[/list]

源代码、训练配方与问题反馈：[url=https://github.com/Whale-Dolphin/spire-coop]https://github.com/Whale-Dolphin/spire-coop[/url]
