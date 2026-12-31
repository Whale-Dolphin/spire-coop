[h1]SpireCoop — 《杀戮尖塔2》单人 + 多人合作 AI 队友与全队概率教练[/h1]

[h2]AI 胜率预测（默认关闭）[/h2]
右上角展开 SpireCoop → AI 胜率 → 开。胜率沿用 Step 112 cal4，未针对 WC580 重新校准。下次本机多人决策才加载模型，右上角显示整局团队通关概率。CPU 后台最多每两秒估算一次，关闭后停止。模型训练使用四人局，其他人数仅供参考。只接收房主建议的好友无需安装本机 AI，也不会显示此预测。

[h2]Windows 显卡和出牌速度[/h2]
默认使用 DirectML，无需 CUDA。建议 RTX 2060 级或以上独显搭配较新的 CPU，这是估计的起点。支持 DX12 的 GTX 10/16、RTX、AMD Radeon 和 Intel 显卡都可尝试。没有可用的 DX12 设备、驱动不兼容或 GPU 启动失败时使用 CPU，老电脑可能明显卡顿。Apple Silicon 默认用 CPU。
出牌节奏参考为快速约 150 ms、普通约 300 ms，效果和倍速会影响实际时间。建议在 %LOCALAPPDATA%\SpireCoop\launcher.log 中查找 Combat latency，预热后 p95 ≤ 150 ms 较理想，持续超过 300 ms 可关闭胜率、减少 AI。实测一台 7800X3D + RTX 5070 Ti 回放 33 个战斗中决策，策略推理中位数约 42 ms，纯 CPU 约 74–84 ms，具体因机器和负载而异。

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
[*] [b]房主 / 1 人带 AI 队友（零 PowerShell、免装 Python、支持 GPU 加速与自动初始化）[/b]：
    GitHub 或官网提供的离线包包含对应系统的运行环境、WC580 和胜率模型。请先等 Steam 下载完毕。主菜单会按本机系统显示「复制 Windows 下载链接」或「复制 Mac 下载链接」。将链接粘贴到浏览器下载，或在此选择 [url=https://spirecoop.yf-cheng.com/downloads/v0.1.6/SpireCoop-Workshop-Windows-x64.zip]Windows x64[/url] / [url=https://spirecoop.yf-cheng.com/downloads/v0.1.6/SpireCoop-Workshop-Mac-arm64.zip]Mac Apple Silicon[/url]。
    解压后运行 Install-SpireCoop.bat（Windows）或 Install-SpireCoop.command（Mac）。重启游戏并启用独立的 SpireCoop Host 补丁，即可在游戏内启动 AI。
[/list]

[h2]可选的对局数据共享[/h2]
默认不上传。同意后，单人带 AI 的新完局会上传版本、阵容、难度、胜负、种子、牌序、战斗状态、操作及模型预测，用于社区统计和改进 AI。未完局不上传。数据在 spirecoop.yf-cheng.com 保留 90 天。可在 Mod 设置 → 对局数据共享选择「不同意」停止共享并请求删除。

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
