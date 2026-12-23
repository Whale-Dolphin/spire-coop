// ZhText.Partner.cs -- Simplified Chinese for the multiplayer Advice view:
// the AI teammates / team panel (SimPartnerIntentPanel, PartnerIntent.cs),
// the coach's team view notes (SimMpM1Advisor) and their settings (L10n.cs).

namespace SpireMentor;

internal static partial class ZhText
{
    private static readonly (string En, string Zh)[] Partner =
    {
        // Panel & unified HUD cards
        ("AI teammates", "AI 队友"),
        ("View", "视角"),
        ("Me ({0})", "我（{0}）"),
        ("Me", "我"),
        ("Me · {0}", "我 · {0}"),
        ("Global best (team-wide %)", "全局最优（全队联合概率）"),
        ("waiting", "等待中"),
        ("W", "等"),
        ("thinking…", "思考中…"),
        ("waiting for {0} to act first", "等待 {0} 先行动"),
        ("wait for {0}: {1}", "等待 {0} 出牌：{1}"),
        ("wait for {0} to play", "等待 {0} 出牌"),
        ("wait for teammate to play", "等待队友出牌"),
        ("waiting for a teammate to act first", "等待队友先行动"),
        ("waiting for your first play", "等你先出牌"),
        ("waiting for you to end your turn", "等你结束回合"),
        ("waiting for the humans to vote", "等待真人玩家投票"),
        ("just played: {0}", "刚出：{0}"),
        ("not deciding", "当前不在决策中"),
        ("Recent: {0}", "最近：{0}"),
        ("(follows vote)", "(跟投)"),
        ("(avoids relic)", "(避让宝物)"),
        ("(watchdog)", "(看门狗)"),
        ("(stale)", "(已过时)"),
        ("Team best: {0} · {1} {2}", "全队最优：{0} · {1} {2}"),
        ("Teammates (shared team model, % of the team's next move)", "队友建议（共享全队模型，% 为占全队下一步的比例）"),
        ("Teammates' moves and the team's best move need a team model (global actions); this server scores one seat at a time.", "队友建议和全队最优需要全队模型（global actions）；当前服务一次只评估一个座位。"),
        ("Teammates' moves and the team's best move: in combat only.", "队友建议和全队最优：仅在战斗中提供。"),
        ("Team view: waiting for the next model reply…", "全局视图：等待下一次推理结果…"),
        ("Seat {0}", "座位 {0}"),

        // Mapper verbs shown in the panel
        ("End turn", "结束回合"),
        ("Skip", "跳过"),
        ("Confirm", "确认"),
        ("Proceed", "继续"),
        ("Leave shop", "离开商店"),
        ("Open chest", "打开宝箱"),
        ("Wait", "等待"),

        // Coach team view notes
        ("Team view: each % is a share of the whole team's next move.", "全局视图：每个 % 为占全队下一步的比例（全队归一化）。"),
        ("Team view needs a team model; showing your seat only.", "全局视图需要全队模型；当前只显示你的座位。"),
        ("Waiting for host advice sync...", "等待房主同步 AI 建议…"),
        ("waiting for {0} to play first: {1}", "正在等 {0} 先打：{1}"),
        ("waiting for {0} to vote", "正在等 {0} 投票"),
        ("you", "你"),
        ("The host's AI server is offline; waiting for it to come back...", "房主的 AI 服务已离线，等待恢复…"),
        ("No update from the host for a while; asking again...", "房主一段时间没有更新，正在重新请求…"),
        ("Waiting for the host's advice for this screen...", "等待房主同步此界面的建议…"),
        ("This choice is only on your screen; the host cannot compute advice for it.", "此界面是你的私有选择，房主无法计算建议。"),
        ("The host has not installed SpireCoop; to see advice, start the inference server on this computer.", "房主未安装 SpireCoop；如需查看建议，可在本机启动推理服务。"),
        ("The host is not sharing advice; to see advice, start the inference server on this computer.", "房主未共享建议；如需查看建议，可在本机启动推理服务。"),
        ("Host: share AI advice with friends (0 off · 1 their seat · 2 + team)", "房主：向好友共享 AI 建议（0 关 · 1 仅其座位 · 2 含团队）"),
        ("Friend: show the host's AI advice (host needs SpireCoop)", "好友：显示房主的 AI 建议（房主需安装 SpireCoop）"),
        ("{0}: friends only see the host's advice; the AI cannot play for you here.", "{0}：好友端仅显示建议，不支持代打。"),

        // Advice view setting
        ("AI only", "只看 AI"),
        ("AI + me", "AI + 我"),
        ("everyone", "全局"),
        ("my view", "我的视角"),
        ("Advice view: {0}", "建议视图：{0}"),
        ("Advice view: multiplayer runs only.", "建议视图：仅限多人对局。"),
        ("Multiplayer advice view", "多人建议视图"),
        ("Advice view with AI teammates", "建议视图（有 AI 队友）"),
        ("Advice view, all-human co-op", "建议视图（全真人联机）"),
        ("AI teammate actions listed", "AI 队友最近行动显示条数"),
        ("AI only: show each AI teammate's card (moves, wait probability, recent plays); hide my own advice", "只看 AI：每个 AI 队友单独一张牌子（动作、等待概率、最近出牌），不显示我的建议"),
        ("AI + me: show my own advice card plus one card per AI teammate below it", "AI + 我：上方显示我的建议，下方紧接每个 AI 队友的牌子"),
        ("Global: one unified card ranking the whole team's next moves with team-wide probabilities", "全局：一个大牌子统一按全队联合概率排列所有人的下一步动作"),
        ("My view: show my own advice card only", "我的视角：只显示我自己的建议"),
        ("Click to switch: with AI teammates AI only → AI + me → everyone; all-human co-op my view → everyone (Shift+F4 in a run)", "点击切换：有 AI 队友时 只看 AI → AI + 我 → 全局；全真人联机时 我的视角 → 全局（对局中按 Shift+F4）"),
        ("co-op: advice view — with AI teammates: AI only → AI + me → everyone (teammates' moves and the team's best move); all-human: my view → everyone", "合作：建议视图——有 AI 队友时 只看 AI → AI + 我 → 全局（队友建议和全队最优）；全真人时 我的视角 → 全局"),

        // Local AI Launcher guidance & version checks
        ("drag · dbl-click reset", "拖动 · 双击复位"),
        ("Multiplayer AI is disabled (mp_m1_enabled=false).", "多人 AI 已在配置中禁用（mp_m1_enabled=false）。"),
        ("Initializing local SpireCoop AI engine… It will connect automatically in a few seconds.", "正在自动初始化本地 SpireCoop AI 引擎… 数秒后将自动连接。"),
        ("SpireCoop AI engine is installed but currently asleep. Click \"Start AI Engine\" on the top-right bar to wake it automatically.", "本机已安装 SpireCoop AI 引擎（当前待机中）。点击右上角「启动 AI 引擎」即可自动唤醒连接。"),
        ("SpireCoop Launcher version mismatch ({0}). Restart the Launcher to auto-update, or download the latest release: {1}", "SpireCoop 启动器版本不兼容（{0}）。请重启启动器自动更新，或前往下载最新版：{1}"),
        ("Local AI engine not installed yet ({0}). Only the host needs it (co-op friends need nothing).\nClick \"Download AI Installer\" on the top-right bar to download and double-click the install script ({1}).", "本机尚未安装 AI 引擎（{0}）。仅房主需要安装，联机好友零配置即可加入。\n请点击右上角「下载 AI 安装脚本」下载并双击运行安装脚本（{1}）。"),
    };
}
