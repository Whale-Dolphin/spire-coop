[h1]SpireCoop · 和 AI 一起爬塔[/h1]
想一个人体验多人模式？在多人大厅添加 1 至 3 名 AI 队友。和朋友组队时，房主可以把行动建议同步给队友，每个人都能切换视角，查看自己或全队的可选动作和概率。

[h2]v0.1.7[/h2]
在多人恐惧模式大厅，房主也能添加 1 至 3 名 AI 队友。胜率未针对恐惧模式校准。
如果订阅后一直显示启动中，请退出游戏，重新运行新版 Workshop 安装器。旧词表会自动备份，重进主菜单即可重建。要卸载本机 AI，退出游戏并等 AI 关闭后，双击安装包内的 Uninstall-SpireCoop 并输入 Y。保留 Mod、订阅和存档。

[h2]第一次使用[/h2]
[list]
[*]订阅 [url=https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127]BaseLib[/url] 3.4.7 或更高版本和本 Mod，在游戏中启用。请避免同时启用 Spire Mentor 或另一份手动安装的 SpireCoop。
[*]只查看房主建议的朋友，可以在主菜单选择跳过，无需下载权重。
[*]想添加 AI 队友或提供建议的房主，在主菜单点击「复制 Windows 下载链接」或「复制 Mac 下载链接」，粘贴到桌面浏览器地址栏，按回车下载。也可按系统下载官网离线包 [url=https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Windows-x64.zip]Windows x64 · 516 MB[/url] / [url=https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Mac-arm64.zip]Mac Apple Silicon · 469 MB[/url]。完整解压后，Windows x64 双击 Install-SpireCoop.bat，Apple Silicon Mac 双击 Install-SpireCoop.command。
[*]先等 Steam 完成下载并退出游戏。离线包包含本机推理环境、WC580 策略模型和胜率模型，安装和日常启动无需连接 GitHub。服务在本机 127.0.0.1:19042 运行。安装中断可重新运行安装器修复。主菜单可复制诊断，或双击安装包中的 Diagnose-SpireCoop 进行本机检查。
[/list]
工坊房主安装助手后重启游戏，启用独立的 SpireCoop Host 补丁，即可从主菜单预热或从右上角启动本地 AI。拖动标题栏移动建议面板，双击标题栏恢复位置。AI 的建议可能出错，玩家可以随时接管。

[h2]AI 胜率预测（默认关闭）[/h2]
在右上角展开 SpireCoop → AI 胜率 → 开。胜率沿用 Step 112 cal4，未针对 WC580 重新校准。下次本机多人决策才加载模型，右上角显示整局团队通关概率。CPU 后台最多每两秒估算一次，关闭后停止。模型训练使用四人局，其他人数仅供参考。只接收房主建议的好友无需安装本机 AI，也不会显示此预测。

[h2]可选的对局数据共享[/h2]
默认不上传。同意后，单人带 AI 的新完局会上传版本、阵容、难度、胜负、种子、牌序、战斗状态、操作及模型预测，用于社区统计和改进 AI。未完局不上传。数据在 spirecoop.yf-cheng.com 保留 90 天。可在 Mod 设置 → 对局数据共享选择「不同意」停止共享并请求删除。

[h2]Windows 显卡和出牌速度[/h2]
默认使用 DirectML，无需 CUDA。建议 RTX 2060 级或以上独显搭配较新的 CPU，这是估计的起点。支持 DX12 的 GTX 10/16、RTX、AMD Radeon 和 Intel 显卡都可尝试。没有可用的 DX12 设备、驱动不兼容或 GPU 启动失败时使用 CPU，老电脑可能明显卡顿。Apple Silicon 默认用 CPU。
出牌节奏参考为快速约 150 ms、普通约 300 ms，效果和倍速会影响实际时间。建议在 %LOCALAPPDATA%\SpireCoop\launcher.log 中查找 Combat latency，预热后 p95 ≤ 150 ms 较理想，持续超过 300 ms 可关闭胜率、减少 AI。实测一台 7800X3D + RTX 5070 Ti 回放 33 个战斗中决策，策略推理中位数约 42 ms，纯 CPU 约 74–84 ms，具体因机器和负载而异。
