// SimAdvisor.cs -- phase 6: the observe-and-advise loop.
//
// While SimRuntime.Mode == Advisor, a HUMAN plays the game and this class:
//   1. watches for decision points via PUBLIC game events (no Harmony):
//        - CombatManager.PlayerActionsDisabledChanged -- the exact "the
//          human may act now / no longer" edge (better than TurnStarted
//          alone: also covers mid-turn animation blocks),
//        - CombatManager.TurnStarted,
//        - CombatManager.History.Changed -- what did the human just do
//          (typed CardPlayFinishedEntry), which also means the board
//          changed and standing advice is stale,
//        - ActiveScreenContext.Updated -- screen opened/closed,
//   2. debounces them (events arrive in bursts while effects resolve),
//   3. extracts the SAME combat_action board the autopilot lane sends
//      (SimCombatHandler.BuildCombatState, one builder -- a second shape
//      would drift), wraps it as an `advice_request` (PROTOCOL.md v3),
//   4. sends it through BridgeServer's non-blocking advice lane, and
//   5. renders the correlated `advice` reply in SimHud -- unless the human
//      already moved (state_id mismatch / superseded request), in which
//      case it is dropped.
//
// Human actions are reported outbound as `human_action` (fire-and-forget)
// and recorded in the action log with the advice that was on screen.
//
// v1 scope: advice for COMBAT decisions. Non-combat screens (card reward,
// shop, rest, map) clear standing advice but do not request their own yet
// -- their payload builders live inside AutoSlayer's blocking handlers and
// need extraction first (the "per-screen advice" follow-up).
//
// The game is NOT paused while the human thinks: player choices suspend
// the action queue via TaskCompletionSource (GameAction.cs), SceneTree.
// Paused is never assigned -- so advice computes and renders while the
// screen sits open.
//
// Threading: game events fire on the main thread; advice replies arrive on
// the bridge's socket thread. Anything touching game state or the scene
// tree runs on the main thread (Callable.From(...).CallDeferred). Never
// throws into the game's event dispatch; never blocks it.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

internal sealed class SimAdvisor
{
    public static readonly SimAdvisor Instance = new();

    /// <summary>
    /// Settle delay between a board/screen change and the advice request.
    /// 0.35 s is tuned for a human watching (batches the event bursts a
    /// single play emits).
    /// </summary>
    private const double DebounceSeconds = 0.35;

    /// <summary>
    /// How long to give an enqueued combat action to show up in the combat
    /// history before treating it as refused (see
    /// <see cref="WatchForRefusedAction" />). Long enough to sit out a card's
    /// animation; a false alarm only costs one extra advice request.
    /// </summary>
    private const double RefusedActionWatchdogSeconds = 5.0;

    /// <summary>How many refused recommendations in a row before autoplay ends
    /// the turn instead, once no ranked option is left to fall back to (see
    /// <see cref="OnActionRefused" />).</summary>
    private const int MaxRefusedBeforeEndTurn = 3;

    /// <summary>How many of an advice's other options autoplay tries on one
    /// board after the game refuses its pick (see <see cref="OnActionRefused" />).
    /// Each silently refused one costs the watchdog's 5 s.</summary>
    private const int MaxFallbacksPerBoard = 6;

    /// <summary>
    /// Cap on how long the settle barrier (<see cref="AwaitSettledThen" />)
    /// waits for the action queue to go quiet before snapshotting anyway.
    ///
    /// A backstop, not a timer: the barrier normally completes on the game's
    /// own <c>AfterActionExecuted</c> event. But a queue can be non-empty with
    /// NOTHING left to execute -- <c>ActionQueueSet.PauseActionForPlayerChoice</c>
    /// leaves the paused action at the front of its owner's queue -- and in
    /// that state no further event will ever fire. Waiting forever there would
    /// wedge the advisor, so the barrier gives up and proceeds, which is
    /// exactly the pre-barrier behaviour.
    /// </summary>
    private const double SettleTimeoutSeconds = 2.0;

    /// <summary>
    /// Identifies the barrier arming that is currently live. Monotonic, and
    /// deliberately NOT the advice generation: two <see cref="RequestAdviceNow" />
    /// calls can share a generation, and the second one's arming must retire
    /// the first one's backstop timer, which a generation comparison cannot
    /// see. Everything a barrier schedules -- its event handler, its backstop
    /// -- checks its own token and does nothing once that token is stale.
    /// </summary>
    private long _settleToken;

    /// <summary>The handler <see cref="AwaitSettledThen" /> subscribed, kept so
    /// it is detached exactly once.</summary>
    private Action<GameAction>? _settleHandler;

    private bool _subscribed;
    private long _generation;
    private string? _inflightRequestId;
    private long _inflightStateId = -1;

    // v5 coach correlation (PROTOCOL.md section 5, `human_action` v5): every
    // human action names the advice rendered for EXACTLY the position it was
    // taken in, or null. Three slots, all main-thread:
    //   _inflight*  : the request on the wire, tagged with the position epoch
    //                 (combat) or the screen signature it was built for;
    //   _shown*     : the accepted reply for the CURRENT position -- set in
    //                 OnAdviceReply, moved out by ScheduleAdvice (the position
    //                 changed);
    //   _actedFrom* : the advice for the position the player just LEFT.
    //                 ScheduleAdvice fires on the first event of a play
    //                 (actions disabled, the play's first history entries),
    //                 well before its CardPlayFinishedEntry is reported, so the
    //                 report reads this slot. Consumed by that report; cleared
    //                 whenever a new request goes out, because a position that
    //                 got its own request is not the one the player acted from.
    // A fast player's second card therefore finds both slots empty and
    // reports null -- never the first card's advice.
    private long _positionEpoch;
    private long _inflightEpoch = -1;
    private string _inflightSignature = "";
    private string? _shownRequestId;
    private long _shownStateId = -1;
    private bool _shownIsCombat;
    private bool _shownPeeked;
    private string? _actedFromRequestId;
    private long _actedFromStateId = -1;
    private bool _actedFromIsCombat;
    private bool _actedFromPeeked;

    /// <summary>
    /// The advisor's <c>capabilities.coach</c> from its latest reply; 0 until
    /// one arrives and whenever no advisor is connected. The v5
    /// <c>human_action</c> kinds an older advisor would mis-handle (end turn,
    /// non-combat choices) are sent only while this is &gt;= 1.
    /// </summary>
    private static int _advisorCoachCapability;
    public static int AdvisorCoachCapability => Volatile.Read(ref _advisorCoachCapability);

    /// <summary>
    /// The advisor's <c>capabilities.instinct</c> from its latest reply: the
    /// characters + game builds its Instinct can play (PROTOCOL.md section 5,
    /// v5.2). Empty until a reply arrives, whenever no advisor is connected,
    /// and on an advisor without an Instinct net. Decides whether the
    /// player's request asks for Instinct (<see cref="RequestedBrain"/>); the
    /// advisor itself decides per request who answers.
    /// </summary>
    private static IReadOnlyList<InstinctTarget> _advisorInstinct = Array.Empty<InstinctTarget>();
    public static IReadOnlyList<InstinctTarget> AdvisorInstinctCapability => Volatile.Read(ref _advisorInstinct);

    /// <summary>
    /// The advisor's <c>capabilities.potion_swap</c> from its latest reply
    /// (v5.2); 0 until one arrives and whenever no advisor is connected. At
    /// &gt;= 1 a potion reward that only a full belt blocks is asked as
    /// <c>advice_for: "potion_swap"</c> (PotionSwapAdvice); at 0 the loot
    /// screen is answered mod-side exactly as before.
    /// </summary>
    private static int _advisorPotionSwapCapability;
    public static int AdvisorPotionSwapCapability => Volatile.Read(ref _advisorPotionSwapCapability);

    /// <summary>
    /// The advisor's <c>capabilities.crystal_sphere</c> from its latest reply;
    /// 0 until one arrives and whenever no advisor is connected. At &gt;= 1 F7
    /// asks the advisor's digger which Crystal Sphere cell to divine
    /// (SimScreenAdvice.DescribeCrystalSphere); at 0 it plays
    /// CrystalSpherePick without asking.
    /// </summary>
    private static int _advisorCrystalSphereCapability;
    public static int AdvisorCrystalSphereCapability => Volatile.Read(ref _advisorCrystalSphereCapability);

    /// <summary>The test tooling's brain for this session, null for a player
    /// (SimConfig.AdvisorBrain: <c>--spire-mentor-brain</c>, else
    /// SpireMentor.conf's <c>advisor_brain</c>). Fixed at startup; nothing in
    /// game changes it.</summary>
    private static string? ToolingBrain => SimConfig.Instance.AdvisorBrain;

    /// <summary>The player's brain in wire form: Instinct, unless test tooling
    /// forces one (AdvisorBrainRules.Player). Any thread.</summary>
    public static string PlayerBrain => AdvisorBrainRules.Player(ToolingBrain);

    /// <summary>The brain every AI partner's advice_request asks for:
    /// AdvisorBrainRules.PartnerDefault (Instinct), unless test tooling forces
    /// one. Sent as it is: the partners' advisor falls back to the search for
    /// a seat Instinct does not play. Any thread.</summary>
    public static string PartnerBrain => AdvisorBrainRules.Partner(ToolingBrain);

    /// <summary>The brain the player's advice request asks for:
    /// <see cref="PlayerBrain"/>, but Instinct only in a run it plays
    /// (AdvisorBrainRules.Requested). Every player request and the stale
    /// check use this. Main thread (reads the run).</summary>
    public static string RequestedBrain =>
        AdvisorBrainRules.Requested(PlayerBrain, AdvisorInstinctCapability.Count > 0, InstinctPlaysThisRun());

    /// <summary>The brain the in-flight request was stamped with: a reply to
    /// it is dropped once a request would ask another brain
    /// (AdvisorBrainRules.IsStale).</summary>
    private string _inflightBrain = AdvisorBrainRules.Search;

    /// <summary>The human pressed End turn (PlayerCmd.EndTurn prefix, see
    /// <c>HumanEndTurnPatch</c>); reported once the enemy side actually
    /// starts, so a backed-out end turn never reports.</summary>
    public static bool HumanEndTurnPending;

    /// <summary>Set around the mod's OWN PlayerCmd.EndTurn calls (takeover,
    /// refusal escape hatch, autopilot): those are not the human's.</summary>
    [ThreadStatic]
    public static bool SuppressEndTurnReport;

    /// <summary>In co-op the mod's end turn is an enqueued
    /// EndPlayerTurnAction, which reaches PlayerCmd.EndTurn later and with
    /// canBackOut: true, the human's signature; this marks it as the AI's.
    /// Only the main thread touches it (takeover and the queue both run
    /// there).</summary>
    private static bool _aiEndTurnQueued;

    /// <summary>F5 was pressed for the current position before its advice
    /// arrived: render the peek on the next accepted reply. Cleared whenever
    /// the position changes (ScheduleAdvice).</summary>
    private bool _peekLatched;

    private string? _lastBestLabel;
    private int _historySeen;
    private int _loggedFloor = -1;

    // Phase 7 takeover state. _lastBest is only ever non-null between a
    // fresh advice render and the next board change (every path that
    // schedules a new advice request clears it), so the hotkey can never
    // execute a recommendation against a board it wasn't computed for.
    private SimBestAction? _lastBest;

    /// <summary>
    /// The note that came with the standing recommendation, when the advisor
    /// sent one.
    ///
    /// It exists so the GAME LOG can tell a ranked pick from an arbitrary one.
    /// The advisor answers a surface no head covers by naming the first option
    /// and saying so in the note -- "defaulting to the first option, NOT a
    /// recommendation" (`realgame_advisor._unranked`) -- but that admission
    /// only ever reached the HUD and the advisor's own stdout. In `godot.log`,
    /// the line the climb's post-mortems actually read, a coin flip and a
    /// 4000-sim search printed the identical `Takeover executed on X: Y`. Eight
    /// of eight in-combat card selections were unranked before issue 5 was
    /// found, and nothing in any archived log said so.
    /// </summary>
    private string? _lastBestNote;

    /// <summary>The decision screen the standing recommendation belongs to,
    /// or null when the recommendation is a combat action.</summary>
    private SimScreenDecision? _lastScreen;

    /// <summary>Screen node the in-flight request was built from, so repeated
    /// events on the same screen don't cancel and restart it.</summary>
    private GodotObject? _inflightScreen;

    // Last decision the poll saw, so it only reacts to actual changes.
    private GodotObject? _polledScreen;
    private string _polledSignature = "";

    /// <summary>
    /// An advice request was abandoned because the advisor's socket was not up
    /// yet. The screen poll latches on (screen, signature), so without this the
    /// abandoned request is never re-issued and the screen stalls forever --
    /// see the retry in <see cref="PollScreen" />.
    /// </summary>
    private bool _adviceDeferredNoClient;

    /// <summary>Consecutive recommendations the live game refused; reset by any
    /// accepted action. See <see cref="OnActionRefused" />.</summary>
    private int _refusedInARow;

    /// <summary>The moves the game refused on the current board, and the
    /// next-best option to fall back to (<see cref="RefusalFallback"/>).</summary>
    private readonly RefusalFallback _refusals = new();

    /// <summary>The ranked options of the combat advice <see cref="_lastBest"/>
    /// came from: what a refused pick falls back to.</summary>
    private List<MarkOption> _bestOptions = new();

    /// <summary>The combat move autoplay last enqueued, for the refused-action
    /// watchdog to name.</summary>
    private SimBestAction? _lastExecuted;

    /// <summary>Decision screens the poll has seen come up; the refused-action
    /// watchdog compares it to tell a move that opened a pick from one the
    /// game dropped (<see cref="RefusalWatch" />).</summary>
    private int _decisionScreensSeen;

    /// <summary>Co-op autoplay: combat replies in a row that carried no
    /// move (the advisor failed on the position). See
    /// <see cref="OnNoMoveInCoop"/>.</summary>
    private int _noMoveInARow;

    /// <summary>Co-op autoplay: how long this round has already held moves
    /// for a teammate (<see cref="SimAdvice.WaitForAllyMs"/>), so two bots
    /// waiting on each other cost at most <see cref="AllyWaitBudgetMs"/> a
    /// round instead of deadlocking.</summary>
    private int _allyWaitRound = -1;
    private int _allyWaitUsedMs;
    private const int AllyWaitBudgetMs = 6000;

    /// <summary>Bumped by every <see cref="ScheduleAutoPlay"/>; a timer
    /// fires only if it is still the latest, so a long ally wait cannot be
    /// cut short by an older timer executing the newer advice.</summary>
    private int _autoPlayGen;
    private bool _adviceTimerArmed;
    private bool _autoPlayTimerArmed;
#if SPIRE_MP_M1
    private bool _mpLastReplyHadError;
    private int _mpIdleStallTicks;
#endif

    /// <summary>Backing field — write through <see cref="SetAutoPlay"/> so
    /// SimRuntime.AdvisorAutoplayArmed (the speed patches' gate) stays in
    /// sync.</summary>
    private bool _autoPlay;
    private int _aiActionsPending;

    /// <summary>
    /// The decision autoplay last handed back (`pause_on`, GH #874), and the
    /// one the player resumed F7 on. Resuming on a handed-back screen means
    /// "you do it after all", so that decision -- every page and reveal of it
    /// -- must not pause again. See <see cref="PauseKey"/>.
    /// </summary>
    private string _pausedKey = "";
    private string _resumedKey = "";

    /// <summary>
    /// Autobattle (Shift+F7, Autobattle.cs): autoplay stays armed but only
    /// plays the fights; every run-level decision is held for the player,
    /// and the player's own pick resumes it. Cleared by every disarm
    /// (<see cref="SetAutoPlay"/>).
    /// </summary>
    private bool _autobattle;

    /// <summary>The run at the last autobattle stop (null before the first),
    /// what the next stop's chip is diffed against.</summary>
    private AutobattleSnapshot? _autobattleLastStop;

    /// <summary>The stop on screen now: one decision, however many advice
    /// replies it gets, shows its chip once.</summary>
    private string _autobattleStopKey = "";

    /// <summary>Decisions the AI played since the last stop.</summary>
    private int _autobattleAutoplayed;

    private int _autobattleStops;

    /// <summary>Autobattle raised the speed from 1x as it turned on, so
    /// turning it off may put 1x back (SpeedSteps).</summary>
    private bool _autobattleRaisedSpeed;

    /// <summary>The diff chip on screen, withdrawn once the AI plays on.</summary>
    private string _autobattleChipId = "";

    /// <summary>Autobattle is on (the toolbar's label).</summary>
    public bool AutobattleOn => _autobattle;

    // Runaway guard. A screen choice that does not change the screen is not
    // idempotent in general: on the deck-select screens each repeat SELECTS
    // ANOTHER CARD, and a broken confirm turned that into 59 consecutive
    // "upgrade Stone Armor" clicks in one live run (2026-08-06). Whatever the
    // cause, going round the same decisions forever is never right.
    //
    // A WINDOW, not a consecutive-repeat counter. The first version of this
    // guard only noticed identical back-to-back choices and sailed straight
    // past the very next stall the harness found: claim card reward -> skip it
    // -> the loot screen re-offers it (skipping a card reward deliberately
    // does not retire it) -> claim -> skip, two ALTERNATING choices, neither
    // ever repeating. Counting occurrences inside a sliding window catches
    // cycles of any short period, which is the actual failure shape.
    private const int ChoiceWindow = 8;
    private const int MaxChoicesPerWindow = 3;
    private readonly Queue<string> _recentScreenChoices = new();

    /// <summary>Last screen choice autoplay executed and when, for the
    /// rapid-repeat dedupe in the takeover path (see the comment there).</summary>
    private string _lastChoiceKey = "";
    private ulong _lastChoiceAtMs;
    private const double ScreenPressCooldownSeconds = 2.0;

    /// <summary>Consecutive combat snapshots deferred by the unsettled-board
    /// guard in <see cref="RequestAdviceNow"/>; reset by any snapshot that is
    /// sent. Bounds the guard so a genuine zero-energy turn still gets
    /// advice.</summary>
    private int _unsettledRetries;

    private const int MaxUnsettledRetries = 8;

    /// <summary>Combat-history length when the current turn started, so the
    /// unsettled-board guard can tell "nothing has resolved yet this turn"
    /// (the race window) from a real spent-everything end-of-turn board.</summary>
    private int _turnStartHistoryMark = -1;

    /// <summary>A combat snapshot whose hand exists but has no playable card
    /// and no energy: at speed, that is the turn-start commands still
    /// resolving, not a real decision (see the guard's comment).</summary>
    private static bool LooksMidSettle(Dictionary<string, object> state)
    {
        if (state.TryGetValue("energy", out object? energyObj) &&
            energyObj is int energy && energy > 0)
        {
            return false;
        }
        if (state.TryGetValue("hand", out object? handObj) &&
            handObj is List<Dictionary<string, object?>> hand && hand.Count > 0)
        {
            foreach (Dictionary<string, object?> card in hand)
            {
                if (card.TryGetValue("playable", out object? playableObj) &&
                    playableObj is true)
                {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    /// <summary>Combat-history length when the loop window last recorded a
    /// choice. A different value means the board moved between then and now,
    /// so the window is not watching a loop. <c>-1</c> = not in combat, which
    /// is a stable value on purpose: it leaves the guard untouched out of
    /// combat.</summary>
    private int _choiceWindowHistoryMark = -1;

    private SimAdvisor()
    {
        SimRuntime.Changed += OnRuntimeChanged;
        BridgeServer.Instance.CoachReceived += OnCoachReceived;
    }

    /// <summary>Called from MainFile so the singleton (and its
    /// SimRuntime.Changed subscription) exists before the first mode flip.</summary>
    public void Prime() { }

    /// <summary>Install the game hooks now, whatever the mode (MainFile, once
    /// the game node exists): in Off they only write the action log. Main
    /// thread; idempotent.</summary>
    public void InstallHooks() => EnsureSubscribed();

    /// <summary>
    /// Called after an in-process run restore (SimRestore): the whole run
    /// scene was torn down and rebuilt, so any advice on screen and any
    /// armed best-action refer to a board that no longer exists. Clears
    /// them and (in Advisor mode) schedules fresh advice for the restored
    /// board. Safe from any thread.
    /// </summary>
    public void NotifyRunRestored()
    {
        RunOnMainThread(() =>
        {
            SimHud.Instance.ClearAdvice();
            // The torn-down screens must not read as skips, and no advice
            // from the abandoned branch may be attached to a later action.
            SimChoiceCapture.Reset();
            ForgetShownAdvice();
            HumanEndTurnPending = false;
            // A rewind abandons the branch the chips graded; the advisor's
            // withdrawal also reaches pinned ones.
            SimCoachChip.Instance.ClearUnpinned();
            SimCoachPanel.Instance.Hide();
            if (SimRuntime.Mode != SimMode.Advisor)
            {
                return;
            }
            EnsureSubscribed();
            ScheduleAdvice(); // bumps the generation: stale replies drop
        });
    }

    // ------------------------------------------------------------------
    // Mode + subscription lifecycle
    // ------------------------------------------------------------------

    private void OnRuntimeChanged()
    {
        RunOnMainThread(() =>
        {
            if (SimRuntime.Mode == SimMode.Advisor)
            {
                EnsureSubscribed();
#if SPIRE_MP_M1
                if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
                {
                    SimHud.Instance.SetAdvisorStatus(
                        SimMpM1Runtime.IsReady ? SimAdvisorStatus.Connected : SimAdvisorStatus.None);
                    ScheduleAdvice();
                    return;
                }
#endif
                SimHud.Instance.SetAdvisorStatus(
                    BridgeServer.Instance.IsClientConnected ? SimAdvisorStatus.Connected : SimAdvisorStatus.None);
                ScheduleAdvice();
            }
            else
            {
                SetAutoPlay(false);
                DropInflight();
                // The advisor goes with the mode: so does what it could play.
                Volatile.Write(ref _advisorInstinct, Array.Empty<InstinctTarget>());
                Volatile.Write(ref _advisorPotionSwapCapability, 0);
                Volatile.Write(ref _advisorCrystalSphereCapability, 0);
                SimChoiceCapture.Reset();
                ForgetShownAdvice();
                HumanEndTurnPending = false;
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
                SimHud.Instance.ClearAdvice();
            }
        });
    }

    private void EnsureSubscribed()
    {
        if (_subscribed)
        {
            return;
        }
        // These singletons exist long before a human can flip the mode
        // (main menu is up); subscriptions stay installed for the session
        // and every handler self-gates on Mode == Advisor.
        CombatManager cm = CombatManager.Instance;
        cm.PlayerActionsDisabledChanged += _ => OnDecisionEdge();
        cm.TurnStarted += _ => OnTurnStarted();
        // CombatEnded(CombatRoom) fires with the room's combat state intact
        // (both game builds), so the round and room type are read from it.
        cm.CombatEnded += room => OnCombatEnded(room?.CombatState?.RoundNumber ?? 0, room?.RoomType.ToString() ?? "Combat");
        cm.PlayerUnendedTurn += _ =>
        {
            HumanEndTurnPending = false;
            _aiEndTurnQueued = false;
        };
        cm.History.Changed += OnHistoryChanged;
        ActiveScreenContext.Instance.Updated += OnScreenUpdated;
        StartScreenPoll();
        _subscribed = true;
        Logger.Log("[SimAdvisor] Observation hooks installed.");
    }

    /// <summary>
    /// Backstop for decision screens the event hooks never announce.
    /// `ActiveScreenContext.Updated` does not fire for everything pushed on
    /// NOverlayStack, and rooms like the loot screen, map, shop and events
    /// raise no combat events at all -- so autoplay simply stopped at the
    /// post-combat rewards (reported 2026-08-05) with nothing left to wake
    /// it. Polling the described decision's identity costs a scene-tree
    /// lookup twice a second and covers every present and future screen.
    /// </summary>
    private void StartScreenPoll()
    {
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                return;
            }
            var timer = new Godot.Timer
            {
                Name = "SpireMentorAdvisorPoll",
                // The poll is the only wake-up for screens the event hooks
                // never announce (map, shop, rewards) — on those its period is
                // pure per-decision latency.
                WaitTime = 0.5,
                Autostart = true,
                OneShot = false,
            };
            timer.Connect(Godot.Timer.SignalName.Timeout, Callable.From(PollScreen));
            tree.Root.AddChildSafely(timer);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Screen poll unavailable: {ex.Message}");
        }
    }

    private void PollScreen()
    {
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        try
        {
            SimScreenDecision? current = SimScreenAdvice.Describe();
            GodotObject? screen = current?.Screen;
            // Node identity is NOT enough to tell one decision from the next:
            // the map, the shop and the event room are the run's own
            // long-lived nodes, so every map choice in an act arrives on the
            // same object -- and with the same option count often enough that
            // keying on the pair silently answered the first map of the act
            // and then nothing (2026-08-05). The signature is what actually
            // differs (where we stand, what is on offer, what it costs).
            string signature = current?.SignatureOrDefault ?? "";
            bool unchanged = ReferenceEquals(screen, _polledScreen) && signature == _polledSignature;
            // Every tick, changed or not: a decision that just closed waits a
            // few ticks for its pick to land in the deck / relics / map.
            SimChoiceCapture.OnPoll(current, changed: !unchanged);
            // The recap / autopsy panel lives as long as its screens do.
            SimCoachPanel.Instance.OnScreen(current?.AdviceFor);
            if (unchanged)
            {
                // ... but "unchanged" must not mean "nothing to do". An advice
                // request issued before the advisor process finished
                // connecting is dropped on the floor, and this latch means
                // nothing ever asks again: on 2026-08-06 the Neow screen came
                // up in the ~1 s between autoplay arming and
                // the Python advisor's socket arriving, and the run sat on the
                // first decision of the game indefinitely. The same hole swallows
                // any advisor restart mid-run.
                if (_adviceDeferredNoClient &&
#if SPIRE_MP_M1
                    (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled
                        ? SimMpM1Runtime.IsReady
                        : BridgeServer.Instance.IsClientConnected)
#else
                    BridgeServer.Instance.IsClientConnected
#endif
                   )
                {
                    _adviceDeferredNoClient = false;
                    Logger.Log("[SimAdvisor] Advisor connected; re-requesting advice for the current decision.");
                    ScheduleAdvice();
                }
#if SPIRE_MP_M1
                CheckMpCombatIdleWatchdog(current);
#endif
                return;
            }
            _polledScreen = screen;
            _polledSignature = signature;
            if (current != null)
            {
                _decisionScreensSeen++;
                Logger.Log($"[SimAdvisor] Decision up: {current.ScreenName} [{signature}]");
            }
            ScheduleAdvice();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Screen poll failed: {ex.Message}");
        }
    }

    // ------------------------------------------------------------------
    // Event handlers (main thread)
    // ------------------------------------------------------------------

    private void OnDecisionEdge()
    {
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        ScheduleAdvice();
    }

    /// <summary>Turn boundary: a log marker with the round number and the
    /// player's HP/block, then the usual advice refresh.</summary>
    private void OnTurnStarted()
    {
        if (SimRuntime.Mode == SimMode.Off)
        {
            LogTurnStarted();
            return;
        }
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        bool enemySide = false;
        try
        {
            enemySide = CombatManager.Instance.IsEnemyTurnStarted;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] IsEnemyTurnStarted: {ex.Message}");
        }
        if (enemySide)
        {
            // The enemy side has started: the human's end turn is now final
            // (a canBackOut cancel can no longer happen). Report it here, not
            // in the PlayerCmd.EndTurn prefix.
            if (HumanEndTurnPending)
            {
                HumanEndTurnPending = false;
                SendEndTurn();
            }
        }
        else
        {
            HumanEndTurnPending = false;
            // The player's turn in a fight: the previous fight's recap is over.
            SimCoachPanel.Instance.OnCombatTurn();
        }
        _aiEndTurnQueued = false;
        // A streak is about one position: no-move replies from an earlier
        // turn or fight must not end this turn on its first miss.
        _noMoveInARow = 0;
        _turnStartHistoryMark = CombatHistoryMark();
        _unsettledRetries = 0;
        LogTurnStarted();
        ScheduleAdvice();
    }

    /// <summary>The turn marker in the action log: round, HP, block. The
    /// enemy side's start logs one too, as it always has.</summary>
    private static void LogTurnStarted()
    {
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            var creature = LocalContext.GetMe(runState)?.Creature;
            int round = CombatManager.Instance.DebugOnlyGetState()?.RoundNumber ?? 0;
            string hp = creature != null ? $"  HP {creature.CurrentHp}/{creature.MaxHp}" : "";
            string block = creature != null && creature.Block > 0 ? $"  block {creature.Block}" : "";
            SimActionLog.Record(new SimActionLogEntry
            {
                Actor = "game",
                Act = (runState?.CurrentActIndex ?? -1) + 1,
                Floor = runState?.TotalFloor ?? 0,
                Action = $"— turn {round} —{hp}{block}",
            });
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnTurnStarted log failed: {ex.Message}");
        }
    }

    private void OnCombatEnded(int round, string roomType)
    {
        if (SimRuntime.Mode == SimMode.Off)
        {
            _historySeen = 0;
            LogCombatEnded();
            return;
        }
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        ReportCombatEnded(round, roomType);
        DropInflight();
        SimHud.Instance.ClearAdvice();
        HumanEndTurnPending = false;
        _aiEndTurnQueued = false;
        ForgetShownAdvice();
        SimCoachChip.Instance.ClearUnpinned();
        _historySeen = 0;
        LogCombatEnded();
    }

    /// <summary>The combat-ended marker in the action log, with the HP.</summary>
    private static void LogCombatEnded()
    {
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            var creature = LocalContext.GetMe(runState)?.Creature;
            SimActionLog.Record(new SimActionLogEntry
            {
                Actor = "game",
                Act = (runState?.CurrentActIndex ?? -1) + 1,
                Floor = runState?.TotalFloor ?? 0,
                Action = creature != null
                    ? L10n.F("— combat ended —  HP {0}/{1}", creature.CurrentHp, creature.MaxHp)
                    : L10n.T("— combat ended —"),
            });
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnCombatEnded log failed: {ex.Message}");
        }
    }

    /// <summary>`combat_ended` to a coach-2 advisor (PROTOCOL.md section 3):
    /// the advisor answers a won fight with a recap.</summary>
    private static void ReportCombatEnded(int round, string roomType)
    {
#if SPIRE_MP_M1
        if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            return;
        }
#endif
        if (AdvisorCoachCapability < SimCoachReports.RequiredCoachCapability ||
            !BridgeServer.Instance.IsClientConnected)
        {
            return;
        }
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            var me = LocalContext.GetMe(runState);
            var creature = me?.Creature;
            if (creature == null)
            {
                return;
            }
            var msg = SimCoachReports.CombatEnded(
                victory: creature.CurrentHp > 0, round, creature.CurrentHp, creature.MaxHp, roomType);
            SimStateExtractor.ApplyEnvelope(msg, runState, me);
            BridgeServer.Instance.SendState(JsonSerializer.Serialize(msg));
            Logger.Log($"[SimAdvisor] combat_ended sent (round {round}, HP {creature.CurrentHp}/{creature.MaxHp}).");
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] combat_ended report failed: {ex.Message}");
        }
    }

    /// <summary>Advisor-mode `game_over` to a coach-2 advisor, once per run
    /// (the latch is shared with the autopilot's send): the advisor answers
    /// a death with the autopsy.</summary>
    private static void ReportGameOver()
    {
#if SPIRE_MP_M1
        if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            return;
        }
#endif
        if (AdvisorCoachCapability < SimCoachReports.RequiredCoachCapability ||
            !BridgeServer.Instance.IsClientConnected)
        {
            return;
        }
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            if (!SimCoachReports.TryClaimGameOver(runState))
            {
                return;
            }
            bool victory = runState?.CurrentRoom?.IsVictoryRoom ?? false;
            var msg = SimCoachReports.GameOver(victory);
            SimStateExtractor.ApplyEnvelope(msg, runState, LocalContext.GetMe(runState));
            BridgeServer.Instance.SendState(JsonSerializer.Serialize(msg));
            Logger.Log($"[SimAdvisor] game_over sent ({(victory ? "victory" : "defeat")}).");
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] game_over report failed: {ex.Message}");
        }
    }

    private void OnScreenUpdated()
    {
        if (SimRuntime.Mode == SimMode.Off)
        {
            try
            {
                LogFloorChange();
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimAdvisor] OnScreenUpdated: {ex.Message}");
            }
            return;
        }
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        try
        {
            LogFloorChange();
            // A screen decision (card reward, card select, loot) or a combat
            // board -- ScheduleAdvice picks whichever applies. Screens that
            // are not decisions just produce no request and clear the HUD.
            ScheduleAdvice();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnScreenUpdated: {ex.Message}");
        }
    }

    /// <summary>One log line per floor entered, with the room type, HP and
    /// gold -- the spine the rest of the log hangs off.</summary>
    private void LogFloorChange()
    {
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null)
        {
            return;
        }
        int floor = runState.TotalFloor;
        if (floor == _loggedFloor)
        {
            return;
        }
        _loggedFloor = floor;

        Player? me = LocalContext.GetMe(runState);
        var creature = me?.Creature;
        string room = "";
        try
        {
            room = runState.CurrentRoom?.RoomType.ToString() ?? "";
        }
        catch
        {
            // Between rooms; the floor marker alone is still useful.
        }
        string hp = creature != null ? $"  HP {creature.CurrentHp}/{creature.MaxHp}" : "";
        string gold = me != null ? $"  gold {me.Gold}" : "";
        SimActionLog.Record(new SimActionLogEntry
        {
            Actor = "game",
            Act = runState.CurrentActIndex + 1,
            Floor = floor,
            Action = $"════ floor {floor}{(room.Length > 0 ? $" · {room}" : "")}{hp}{gold}",
        });
    }

    private void OnHistoryChanged()
    {
        // Off: the action log still records the fight (bug report
        // wb-c99acd6bfabfef7d: "when we say Off we still want to see the
        // log"); nothing goes to the advisor.
        if (SimRuntime.Mode == SimMode.Off)
        {
            try
            {
                ReportNewHumanActions(advisorOn: false);
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimAdvisor] OnHistoryChanged: {ex.Message}");
            }
            return;
        }
        if (SimRuntime.Mode != SimMode.Advisor)
        {
            return;
        }
        try
        {
            ReportNewHumanActions(advisorOn: true);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnHistoryChanged: {ex.Message}");
        }
        ScheduleAdvice();
    }

    // ------------------------------------------------------------------
    // Advisor brain: Instinct, Search as its fallback (AdvisorBrainRules)
    // ------------------------------------------------------------------

    /// <summary>
    /// The advisor's Instinct can play the run on screen: its
    /// <c>capabilities.instinct</c> names this character and game build. What
    /// lets a request ask for Instinct (<see cref="RequestedBrain"/>). Main
    /// thread
    /// (reads the run).
    /// </summary>
    public static bool InstinctPlaysThisRun()
    {
        try
        {
            IReadOnlyList<InstinctTarget> targets = AdvisorInstinctCapability;
            if (targets.Count == 0)
            {
                return false;
            }
            RunState? runState = RunManager.Instance?.DebugOnlyGetState();
            Player? me = runState == null ? null : LocalContext.GetMe(runState);
            return AdvisorBrainRules.Eligible(targets, me?.Character?.Id.Entry, SimGameVersion.Wire);
        }
        catch (Exception)
        {
            return false;
        }
    }

    // ------------------------------------------------------------------
    // Debounce + request
    // ------------------------------------------------------------------

    private void ScheduleAdvice()
    {
        _lastBest = null; // board is (about to be) different; stale recommendation must not execute
        _lastScreen = null;
        _autoPlayGen++;
        _autoPlayTimerArmed = false;
#if SPIRE_MP_M1
        _mpLastReplyHadError = false;
        _mpIdleStallTicks = 0;
#endif
        // A peek is for one decision only: it hides once that is made.
        _peekLatched = false;
        SimHud.Instance.ClearPeek();
        // The position changed: the advice on screen now belongs to the
        // position the player LEFT (see the correlation slots above).
        _positionEpoch++;
        if (_shownRequestId != null)
        {
            _actedFromRequestId = _shownRequestId;
            _actedFromStateId = _shownStateId;
            _actedFromIsCombat = _shownIsCombat;
            _actedFromPeeked = _shownPeeked;
            _shownRequestId = null;
            _shownStateId = -1;
            _shownPeeked = false;
        }
        long gen = ++_generation;
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                _adviceTimerArmed = false;
                return;
            }
            _adviceTimerArmed = true;
            SceneTreeTimer timer = tree.CreateTimer(DebounceSeconds);
            timer.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
            {
                if (gen == _generation)
                {
                    _adviceTimerArmed = false;
                    RequestAdviceNow();
                }
            }));
        }
        catch (Exception ex)
        {
            _adviceTimerArmed = false;
            Logger.Log($"[SimAdvisor] ScheduleAdvice: {ex.Message}");
        }
    }

    /// <summary>
    /// Is the action queue quiet enough to snapshot? Call ONLY from inside
    /// <c>AfterActionExecuted</c>.
    ///
    /// <c>GetReadyAction</c> answers "will anything run on its own?", and its
    /// selection rules are exactly the ones we want: a queue awaiting a player
    /// choice is SKIPPED rather than waited on, so a parked card-select reads
    /// as quiet instead of blocking us forever. <c>null</c> therefore means
    /// the board has stopped moving by itself -- either nothing is queued, or
    /// everything left is waiting on the player, which IS the decision point.
    ///
    /// The second clause mirrors <c>CombatManager</c>'s own settle helper
    /// (<c>CombatManager.cs:1132</c>): a ready action that is not player-driven
    /// (a hook action, ReadyToBeginEnemyTurn) does not invalidate the snapshot.
    ///
    /// Its doc warns "should not be called when an action is already being
    /// executed" and it THROWS on an unexpected front-of-queue state, which is
    /// why this is event-scoped rather than polled. Wrapped anyway: a throw
    /// here must degrade to "not settled yet", never take down the advisor.
    /// </summary>
    private static bool QueueIsQuiet()
    {
        try
        {
            GameAction? ready = RunManager.Instance.ActionQueueSet.GetReadyAction();
            return ready == null || !ActionQueueSet.IsGameActionPlayerDriven(ready);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] GetReadyAction while settling: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Run <paramref name="then" /> once the game has stopped moving the board
    /// on its own, or after <see cref="SettleTimeoutSeconds" />.
    ///
    /// This is the fix for a race the 0.10 s debounce only papered over. The
    /// mod enqueues its plays through <c>ActionQueueSynchronizer</c>, so its
    /// LAST play can still be mid-resolution when the next advice request is
    /// built. <c>PlayerActionsDisabled</c> can be false while that is true, and
    /// the generation counter does not help either: it only bumps on
    /// <c>History.Changed</c>, and an action finishing its own resolution is
    /// not a new history event. The snapshot then shows energy the game has
    /// already spent, the search picks a card for it, and the pre-flight
    /// <c>CanPlay</c> check refuses it -- the <c>energy=0</c> signature that is
    /// the largest refusal class in every graded batch (17 in check18, 18 in
    /// check19).
    ///
    /// Waiting on the game's own event instead of a duration is what the game
    /// does internally, and it is the same lesson as the 2026-08-10 speed
    /// patches: the delays that were removed had been doing hidden
    /// synchronisation, and four latent defects surfaced at once when they
    /// went. This replaces the last of that incidental timing with a fact.
    ///
    /// NOT applied to the screen lane. A screen is asked BEFORE this in
    /// <see cref="RequestAdviceNow" />, and a screen is open precisely because
    /// an action parked for player choice -- so the queue is legitimately
    /// non-empty and there is nothing to wait for.
    /// </summary>
    private void AwaitSettledThen(long gen, Action<bool> then)
    {
        // Already quiet: the common case, and it must not cost a frame.
        // `IsEmpty` is a plain property read with no precondition, unlike
        // `GetReadyAction`, so it is the only probe safe to make from here.
        try
        {
            // No run (the main menu): there is no queue yet. Checked, not
            // left to the catch below: on the Linux game a null dereference
            // is a SIGSEGV that kills the process, never an exception.
            ActionQueueSet? queue = RunManager.Instance.ActionQueueSet;
            ActionExecutor? exec = RunManager.Instance.ActionExecutor;
            bool execIdle = exec == null || (!exec.IsRunning && exec.CurrentlyRunningAction == null);
            if ((queue == null || queue.IsEmpty) && execIdle)
            {
                then(false);
                return;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] settle probe: {ex.Message}");
            then(false);
            return;
        }

        DetachSettleHandler();
        long token = ++_settleToken;
        int waited = 0;

        void OnExecuted(GameAction _)
        {
            // A later arming replaced us. Unsubscribe THIS delegate by name
            // rather than going through DetachSettleHandler, which would tear
            // down the barrier that superseded us.
            if (token != _settleToken)
            {
                Unsubscribe(OnExecuted);
                return;
            }
            // A newer ScheduleAdvice superseded us; that generation owns the
            // next request and this one must simply stop.
            if (gen != _generation)
            {
                DetachSettleHandler();
                return;
            }
            waited++;
            if (!QueueIsQuiet())
            {
                return;
            }
            DetachSettleHandler();
            Logger.Log(
                $"[SimAdvisor] settle barrier: queue quiet after {waited} action(s).");
            CompleteSettle(gen, () => then(true));
        }

        _settleHandler = OnExecuted;
        try
        {
            RunManager.Instance.ActionExecutor.AfterActionExecuted += OnExecuted;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] could not arm the settle barrier: {ex.Message}");
            _settleHandler = null;
            then(false);
            return;
        }

        // Backstop for the queue that is non-empty but has nothing left to
        // run (every action parked for player choice): no event is coming.
        //
        // `ignoreTimeScale` because this measures "how long am I prepared to
        // be stuck", which is a real-world quantity. The mod drives the game
        // at a raised Engine.TimeScale and NHitStop stomps that outright, so a
        // scaled timer would be a different backstop on every board: far too
        // short under the speed patches -- firing mid-resolution, which is the
        // bug the barrier exists to fix -- and unbounded at a time scale of 0.
        if (Engine.GetMainLoop() is SceneTree tree)
        {
            SceneTreeTimer bail = tree.CreateTimer(
                SettleTimeoutSeconds,
                processAlways: true,
                processInPhysics: false,
                ignoreTimeScale: true);
            bail.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
            {
                if (token != _settleToken || _settleHandler == null)
                {
                    return;
                }
                if (gen != _generation)
                {
                    DetachSettleHandler();
                    return;
                }
                Logger.Log(
                    "[SimAdvisor] settle barrier timed out; snapshotting anyway.");
                DetachSettleHandler();
                CompleteSettle(gen, () => then(true));
            }));
        }
    }

    /// <summary>
    /// Hand <paramref name="then" /> back to the engine OUTSIDE the callstack
    /// that completed the barrier.
    ///
    /// <c>AfterActionExecuted</c> fires from inside <c>ActionExecutor</c>'s own
    /// frame, with the action it just ran still on the stack. <paramref
    /// name="then" /> is not a small callback: it walks the whole combat
    /// state, serialises it, writes it to a socket, and on the far side can
    /// schedule a play back into the very queue we are standing in. Running
    /// that re-entrantly is the shape of the defects the 2026-08-10 speed
    /// patches exposed, where removing incidental delays let the mod re-enter
    /// the game mid-resolution. The pre-barrier build always reached here from
    /// a SceneTreeTimer -- idle context -- and CallDeferred restores that
    /// property without putting a duration back into the design.
    ///
    /// Deferring means the board can move again before we run, so the
    /// generation is re-checked on the far side of the frame boundary.
    /// </summary>
    private void CompleteSettle(long gen, Action then)
    {
        try
        {
            Callable.From(() =>
            {
                if (gen != _generation)
                {
                    return;
                }
                Guarded(then);
            }).CallDeferred();
        }
        catch (Exception ex)
        {
            // Could not defer. Better a re-entrant snapshot than none at all:
            // no advice at all stalls autoplay for the rest of the turn.
            Logger.Log($"[SimAdvisor] could not defer the settled snapshot: {ex.Message}");
            Guarded(then);
        }
    }

    /// <summary>Detach one specific settle handler, without assuming it is the
    /// one this advisor currently owns.</summary>
    private static void Unsubscribe(Action<GameAction> handler)
    {
        try
        {
            RunManager.Instance.ActionExecutor.AfterActionExecuted -= handler;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] detaching the settle barrier: {ex.Message}");
        }
    }

    /// <summary>Unsubscribe the settle handler if one is armed. Idempotent:
    /// both the event path and the timeout path call it.</summary>
    private void DetachSettleHandler()
    {
        if (_settleHandler == null)
        {
            return;
        }
        Unsubscribe(_settleHandler);
        _settleHandler = null;
    }

    private void RequestAdviceNow()
    {
        try
        {
            if (SimRuntime.Mode != SimMode.Advisor)
            {
                return;
            }
#if SPIRE_MP_M1
            if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
            {
                SimScreenDecision? mpScreen = SimScreenAdvice.Describe();
                if (mpScreen != null)
                {
                    _lastScreen = mpScreen;
                    DropInflight();
                    _adviceDeferredNoClient = !SimMpM1Runtime.IsReady;
                    SimMpM1Advisor.Instance.RequestAdvice(mpScreen, _generation, OnMpM1AdviceReady);
                    return;
                }
                if (!CombatManager.Instance.IsInProgress)
                {
                    _lastScreen = null;
                    DropInflight();
                    return;
                }
                AwaitSettledThen(_generation, RequestMpCombatAdviceNow);
                return;
            }
#endif
            // A screen decision outranks the combat board: while a card
            // reward / card select / loot screen is up, THAT is what the
            // player is being asked, even mid-combat (Armaments).
            SimScreenDecision? screen = SimScreenAdvice.Describe();
            if (screen != null)
            {
                RequestScreenAdvice(screen);
                return;
            }

            if (!BridgeServer.Instance.IsClientConnected)
            {
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
                _adviceDeferredNoClient = true;
                Volatile.Write(ref _advisorCoachCapability, 0);
                Volatile.Write(ref _advisorInstinct, Array.Empty<InstinctTarget>());
                Volatile.Write(ref _advisorPotionSwapCapability, 0);
                Volatile.Write(ref _advisorCrystalSphereCapability, 0);
                return;
            }

            // Everything below reads the BOARD, so it waits until the game
            // has stopped changing it. See `AwaitSettledThen`; the guards are
            // deliberately re-checked on the far side, because the whole
            // premise is that the board moved while we waited.
            AwaitSettledThen(_generation, RequestCombatAdviceNow);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] RequestAdviceNow: {ex.Message}");
        }
    }

    /// <summary>
    /// The combat half of <see cref="RequestAdviceNow" />, re-entered once the
    /// action queue has gone quiet. Split out so every board-dependent guard
    /// below is evaluated against the SETTLED board rather than the one that
    /// happened to be up when the debounce fired.
    /// </summary>
    private void RequestCombatAdviceNow(bool boardMayHaveMoved)
    {
        try
        {
            if (SimRuntime.Mode != SimMode.Advisor)
            {
                return;
            }
            // Re-asked, not assumed: settling can take us past the end of the
            // fight, or onto a screen that outranks the board.
            //
            // Only when we actually waited, though. When the queue was
            // already quiet, the answer RequestAdviceNow got moments ago is
            // still the answer.
            if (boardMayHaveMoved)
            {
                SimScreenDecision? nowScreen = SimScreenAdvice.Describe();
                if (nowScreen != null)
                {
                    RequestScreenAdvice(nowScreen);
                    return;
                }
            }

            CombatManager cm = CombatManager.Instance;
            if (!cm.IsInProgress || cm.PlayerActionsDisabled)
            {
                // Not a decision point; keep whatever advice is showing
                // (mid-animation) -- staleness is handled by the events
                // that fire when the board actually changes.
                return;
            }

            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            Player? player = LocalContext.GetMe(runState);
            if (player == null)
            {
                return;
            }
            // Not the play phase yet: no snapshot. `StartTurn` drops
            // PlayerActionsDisabled at the very START of turn setup, before
            // the energy reset and the hand draw (CombatManager.cs:465 vs
            // SetupPlayerTurn), so the decision edge above fires on a board
            // with an empty hand. The search can only answer "End turn" to
            // that, and autoplay executed it: whole turns ended card-less
            // with a full hand about to be drawn (2026-10-16, Fuzzy Wurm
            // rounds 3-5). TurnStarted fires on the switch to Play and
            // re-requests, so nothing is lost by waiting for it. Same gate
            // as the autopilot lane (SimCombatHandler.IsPlayerInPlayPhase).
            if (player.PlayerCombatState?.Phase != PlayerTurnPhase.Play)
            {
                return;
            }

            Dictionary<string, object>? state = SimCombatHandler.BuildCombatState(player);
            if (state == null)
            {
                return;
            }
            // Advisor-lane only (NOT BuildCombatState, which the autopilot
            // wire shares): the turn number lets the workbench tree map each
            // combat decision to an undo_turn target.
            int turnNumber = player.PlayerCombatState?.TurnNumber ?? 0;
            if (turnNumber > 0)
            {
                state["turn"] = turnNumber;
            }

            // Unsettled-board guard. The "actions enabled" edge can fire
            // while the turn-start draw/energy commands are still resolving;
            // a snapshot taken inside that window shows a non-empty hand
            // with zero energy and nothing playable, the client's
            // wire-legality veto then strips every card, and the resulting
            // advice degenerates to "End turn" — which autoplay executes,
            // silently skipping the whole turn. At human pacing the 0.35 s
            // debounce mostly outlived the window; at the unattended pacing
            // it does not: smoke run 3 (2026-08-10) lost a 999-HP run to
            // Bowlbugs by ending EVERY turn card-less, one race at a time.
            // Such a board is not a decision point yet — re-ask shortly.
            // Bounded: a turn that GENUINELY starts at zero energy (a
            // debuff, not a race) must still get an answer, so after
            // MaxUnsettledRetries the snapshot is sent as-is.
            // Second clause: a hand full of unplayable cards at zero energy
            // is also the NORMAL end-of-turn shape (spent everything, junk
            // left over). What separates the race from that is history: at a
            // real end-of-turn decision this turn's plays have already
            // appended entries, while in the race window nothing has
            // resolved since TurnStarted. Only defer the latter.
            if (LooksMidSettle(state) &&
                CombatHistoryMark() == _turnStartHistoryMark &&
                _unsettledRetries < MaxUnsettledRetries)
            {
                _unsettledRetries++;
                if (Engine.GetMainLoop() is SceneTree settleTree)
                {
                    SceneTreeTimer settle = settleTree.CreateTimer(0.15);
                    settle.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
                    {
                        if (SimRuntime.Mode == SimMode.Advisor)
                        {
                            ScheduleAdvice();
                        }
                    }));
                }
                return;
            }
            _unsettledRetries = 0;

            long stateId = state.TryGetValue("state_id", out object? sidObj) && sidObj is long sid ? sid : -1;
            state["type"] = "advice_request";
            state["advice_for"] = "combat_action";
            // The game's own combat log since the last decision -- the rows the
            // workbench's log panel renders for a live game, in the same shape
            // the Rust engine emits for a simulated one. Display only; the
            // advisor ignores it.
            WatchPlayerChoices();
            // Rows not yet handed to the bridge: given back on every way out
            // but a sent request, so the next one carries them (GH #989).
            List<Dictionary<string, object?>>? combatLog = SimCombatLog.Drain();
            try
            {
                state["combat_log"] = combatLog;
                state["capabilities"] = ModCapabilities();
                AddLanguage(state);
                string brain = RequestedBrain;
                state["brain"] = brain;

                DropInflight();

                string json;
                try
                {
                    json = JsonSerializer.Serialize(state);
                }
                catch (Exception ex)
                {
                    Logger.Log($"[SimAdvisor] Could not serialize advice_request: {ex.Message}");
                    return;
                }

                string? requestId = BridgeServer.Instance.SendAdviceRequest(json, OnAdviceReply);
                if (requestId == null)
                {
                    SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
                    _adviceDeferredNoClient = true;
                    return;
                }
                combatLog = null; // sent
                _adviceDeferredNoClient = false;
                _inflightRequestId = requestId;
                _inflightStateId = stateId;
                _inflightEpoch = _positionEpoch;
                _inflightSignature = "";
                _inflightBrain = brain;
                ClearActedFrom();
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Thinking);
            }
            finally
            {
                SimCombatLog.Requeue(combatLog);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] RequestAdviceNow: {ex.Message}");
        }
    }

    /// <summary>
    /// Ask about (or locally answer) a decision screen the human is looking
    /// at. Screens are addressed by option index, so the recommendation is a
    /// `choose` action the mod executes by clicking the screen.
    /// </summary>
    private void RequestScreenAdvice(SimScreenDecision screen)
    {
        _lastScreen = screen;

        // A screen decision does not change while its screen is open, but
        // combat animations keep firing History.Changed underneath it -- and
        // each of those used to cancel the in-flight request and start over.
        // With a cold PPO net (45 s to load torch + the checkpoint on the
        // first card reward, measured 2026-08-05) the reply ALWAYS arrived
        // after a cancellation, so a card reward screen showed nothing at
        // all. Let a request for the same screen node run to completion.
        if (!screen.Local && _inflightRequestId != null &&
            _inflightScreen != null && ReferenceEquals(_inflightScreen, screen.Screen))
        {
            return;
        }

        if (screen.AdviceFor == "game_over")
        {
            ReportGameOver();
        }

        if (screen.AdviceFor == "game_over" && _autoPlay)
        {
            // The run is over: there is nothing left to play, and clicking on
            // through the summary is the player's call, not ours.
            SetAutoPlay(false);
            Logger.Log("[SimAdvisor] Auto-play off: the run has ended.");
            SimActionLog.Note(L10n.T("Auto-play off — run over"));
        }

        if (screen.Local)
        {
            DropInflight();
            _lastBest = screen.LocalAdvice?.Best;
            _lastBestLabel = _lastBest?.Label;
            _lastBestNote = screen.LocalAdvice?.Note;
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            if (screen.LocalAdvice != null)
            {
                SimHud.Instance.ShowAdvice(screen.LocalAdvice, null, screen);
                RenderLatchedPeek();
            }
            if (_autoPlay && !HoldForAutobattle(screen, isCombat: false) &&
                !PauseForPlayer(screen, screen.HandBack) && _lastBest != null)
            {
                ScheduleAutoPlay();
            }
            return;
        }

        if (!BridgeServer.Instance.IsClientConnected)
        {
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
            _adviceDeferredNoClient = true;
            Volatile.Write(ref _advisorCoachCapability, 0);
            Volatile.Write(ref _advisorInstinct, Array.Empty<InstinctTarget>());
            Volatile.Write(ref _advisorPotionSwapCapability, 0);
            Volatile.Write(ref _advisorCrystalSphereCapability, 0);
            return;
        }

        long stateId = screen.State.TryGetValue("state_id", out object? sidObj) && sidObj is long sid ? sid : -1;
        // Given back on every way out but a sent request, as in
        // RequestAdviceNow (GH #989).
        List<Dictionary<string, object?>>? screenLog = SimCombatLog.Drain();
        string brain = RequestedBrain;
        try
        {
            var payload = new Dictionary<string, object>(screen.State)
            {
                ["type"] = "advice_request",
                ["advice_for"] = screen.AdviceFor,
                // Drain here too: a fight's LAST rows (the killing blow, the
                // end-of-combat powers) land after its final combat decision, so
                // without this they would sit unsent until the next fight.
                ["combat_log"] = screenLog,
                ["capabilities"] = ModCapabilities(),
                ["brain"] = brain,
            };
            AddLanguage(payload);

            DropInflight();

            string json;
            try
            {
                json = JsonSerializer.Serialize(payload);
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimAdvisor] Could not serialize {screen.AdviceFor} advice_request: {ex.Message}");
                return;
            }

            string? requestId = BridgeServer.Instance.SendAdviceRequest(json, OnAdviceReply);
            if (requestId == null)
            {
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
                _adviceDeferredNoClient = true;
                return;
            }
            screenLog = null; // sent
            _adviceDeferredNoClient = false;
            _inflightRequestId = requestId;
            _inflightStateId = stateId;
            _inflightScreen = screen.Screen;
            _inflightEpoch = _positionEpoch;
            _inflightSignature = screen.SignatureOrDefault;
            _inflightBrain = brain;
            ClearActedFrom();
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Thinking);
        }
        finally
        {
            SimCombatLog.Requeue(screenLog);
        }
    }

    /// <summary>Bumped on every SetAutoPlay (arm, disarm, autobattle):
    /// a delayed mod-side click compares it to drop itself once the player
    /// has taken over (CrystalSphereWire.MayStillClick). Main thread.</summary>
    private int _autoPlayGeneration;

    /// <summary>Advisor mode, autoplay and its generation, now. Main thread.</summary>
    internal CrystalSphereWire.Takeover TakeoverNow() =>
        new(SimRuntime.Mode == SimMode.Advisor, _autoPlay, _autoPlayGeneration);

    /// <summary>
    /// An advice_request outside the screen lane's in-flight bookkeeping:
    /// the same payload RequestScreenAdvice sends (minus the combat log), for
    /// a mod-side decision that consults the advisor before acting (the
    /// Crystal Sphere's reveal). <paramref name="onReply"/> runs on the
    /// socket thread with the whole reply. Of the reply's capabilities only
    /// <c>crystal_sphere</c> is recorded (the screen lane records the rest
    /// from its own replies). Returns the request id (for
    /// BridgeServer.CancelAdviceRequest), or null when nothing was sent.
    /// </summary>
    internal static string? SendSideAdviceRequest(
        Dictionary<string, object> state, string adviceFor, Action<JsonElement> onReply)
    {
#if SPIRE_MP_M1
        if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            return null;
        }
#endif
        if (!BridgeServer.Instance.IsClientConnected)
        {
            return null;
        }
        try
        {
            var payload = new Dictionary<string, object>(state)
            {
                ["type"] = "advice_request",
                ["advice_for"] = adviceFor,
                ["capabilities"] = ModCapabilities(),
                ["brain"] = RequestedBrain,
            };
            AddLanguage(payload);
            return BridgeServer.Instance.SendAdviceRequest(JsonSerializer.Serialize(payload), root =>
            {
                Volatile.Write(ref _advisorCrystalSphereCapability, CrystalSphereWire.Capability(root));
                onReply(root);
            });
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not send the {adviceFor} advice_request: {ex.Message}");
            return null;
        }
    }

    private void DropInflight()
    {
#if SPIRE_MP_M1
        SimMpM1Advisor.Instance.CancelInflight();
#endif
        string? previous = _inflightRequestId;
        _inflightRequestId = null;
        _inflightStateId = -1;
        _inflightScreen = null;
        _inflightEpoch = -1;
        _inflightSignature = "";
        if (previous != null)
        {
            BridgeServer.Instance.CancelAdviceRequest(previous);
        }
    }

#if SPIRE_MP_M1
    private void RequestMpCombatAdviceNow(bool boardMayHaveMoved)
    {
        try
        {
            if (SimRuntime.Mode != SimMode.Advisor || !SimMp.IsMultiplayer || !SimMpM1Runtime.Enabled)
            {
                return;
            }
            SimScreenDecision? mpScreen = SimScreenAdvice.Describe();
            if (mpScreen != null)
            {
                _lastScreen = mpScreen;
                DropInflight();
                _adviceDeferredNoClient = !SimMpM1Runtime.IsReady;
                SimMpM1Advisor.Instance.RequestAdvice(mpScreen, _generation, OnMpM1AdviceReady);
                return;
            }
            if (!CombatManager.Instance.IsInProgress)
            {
                return;
            }
            _lastScreen = null;
            DropInflight();
            _adviceDeferredNoClient = !SimMpM1Runtime.IsReady;
            SimMpM1Advisor.Instance.RequestAdvice(null, _generation, OnMpM1AdviceReady);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] RequestMpCombatAdviceNow: {ex.Message}");
        }
    }

    /// <summary>Called when SimMpM1Advisor gets a transient CombatReadiness miss (e.g.
    /// teammate animation still running) so combat advice & F7 autoplay retry cleanly.</summary>
    internal void ScheduleMpCombatRetry(long expectedGeneration)
    {
        if (SimRuntime.Mode != SimMode.Advisor || expectedGeneration != _generation)
        {
            return;
        }
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                return;
            }
            _adviceTimerArmed = true;
            SceneTreeTimer timer = tree.CreateTimer(
                0.25,
                processAlways: true,
                processInPhysics: false,
                ignoreTimeScale: true);
            timer.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
            {
                if (expectedGeneration == _generation)
                {
                    _adviceTimerArmed = false;
                    RequestAdviceNow();
                }
            }));
        }
        catch (Exception ex)
        {
            _adviceTimerArmed = false;
            Logger.Log($"[SimAdvisor] ScheduleMpCombatRetry: {ex.Message}");
        }
    }

    /// <summary>Called when another seat plays/uses/discards or ends their turn in
    /// multiplayer combat (EndPlayerTurnAction does not emit History.Changed), keeping
    /// the Global HUD fresh and waking F7 autoplay once teammates finish.</summary>
    internal void OnMpTeammateBoardChanged(int actingSeat)
    {
        if (SimRuntime.Mode != SimMode.Advisor || !SimMp.IsMultiplayer || !SimMpM1Runtime.Enabled)
        {
            return;
        }
        try
        {
            CombatManager cm = CombatManager.Instance;
            if (!cm.IsInProgress)
            {
                return;
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || run.Players.Count <= 1)
            {
                return;
            }
            int localSeat = Sts2AiMp.Mod.Encoding.ClientDecisionBuilder.ResolveLocalSeat(run);
            if (actingSeat == localSeat || localSeat < 0 || localSeat >= run.Players.Count)
            {
                return;
            }
            Player me = run.Players[localSeat];
            if (!me.Creature.IsAlive || cm.IsPlayerReadyToEndTurn(me))
            {
                return;
            }
            if (SimScreenAdvice.Describe() != null)
            {
                return;
            }
            ScheduleAdvice();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnMpTeammateBoardChanged: {ex.Message}");
        }
    }

    private void CheckMpCombatIdleWatchdog(SimScreenDecision? current)
    {
        if (current != null
            || !SimMp.IsMultiplayer
            || !SimMpM1Runtime.Enabled
            || _mpLastReplyHadError
            || _aiEndTurnQueued
            || _adviceTimerArmed
            || _settleHandler != null
            || SimMpM1Advisor.Instance.IsInflight
            || !SimMpM1Advisor.Instance.IsLocalCombatReady())
        {
            _mpIdleStallTicks = 0;
            return;
        }
        if (_lastBest == null)
        {
            _mpIdleStallTicks++;
            if (_mpIdleStallTicks >= 2)
            {
                _mpIdleStallTicks = 0;
                Logger.Log("[SimAdvisor] MP combat watchdog: board idle with no standing advice; re-requesting.");
                ScheduleAdvice();
            }
            return;
        }
        if (_autoPlay && !SimActions.HostSyncOnly && !_autoPlayTimerArmed)
        {
            _mpIdleStallTicks++;
            if (_mpIdleStallTicks >= 2)
            {
                _mpIdleStallTicks = 0;
                Logger.Log("[SimAdvisor] MP combat watchdog: standing advice idle under autoplay; re-arming.");
                ScheduleAutoPlay(0);
            }
            return;
        }
        _mpIdleStallTicks = 0;
    }

    private void OnMpM1AdviceReady(long generation, SimScreenDecision? screen, SimAdvice advice)
    {
        if (SimRuntime.Mode != SimMode.Advisor || generation != _generation)
        {
            return;
        }
        bool isCombat = screen == null;
        _mpLastReplyHadError = advice.HandBack != null;
        _mpIdleStallTicks = 0;
        _lastBestLabel = advice.Options.FirstOrDefault(o => o.IsBest)?.Label
                         ?? advice.Options.FirstOrDefault()?.Label;
        _lastBest = advice.Best;
        _bestOptions = isCombat ? advice.Options.Select(o => o.ToMark()).ToList() : new();
        _lastBestNote = advice.Note;

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        SimScreenDecision? shownOn = !isCombat && _lastScreen != null && ReferenceEquals(_lastScreen.Screen, screen?.Screen)
            ? _lastScreen
            : screen;
        SimHud.Instance.ShowAdvice(advice, LocalContext.GetMe(runState), shownOn);
        RenderLatchedPeek();

        if (_autoPlay && !SimActions.HostSyncOnly && !HoldForAutobattle(shownOn, isCombat) &&
            !PauseForPlayer(shownOn, advice.HandBack ?? shownOn?.HandBack) &&
            _lastBest != null)
        {
            ScheduleAutoPlay(0);
        }
    }

    /// <summary>Co-op friend: the host's snapshot changed; render it through the
    /// normal multiplayer path (mode, style, view and generation checks apply).
    /// Main thread. Unlike <see cref="ScheduleAdvice"/> it does not mark the
    /// position as changed.</summary>
    internal void RefreshMpAdvice()
    {
        if (SimRuntime.Mode == SimMode.Advisor)
        {
            RequestAdviceNow();
        }
    }
#endif

    // ------------------------------------------------------------------
    // Advice reply (socket thread -> main thread)
    // ------------------------------------------------------------------

    private void OnAdviceReply(JsonElement root)
    {
        // Socket thread: only immutable parsing here, render deferred.
        try
        {
            string? requestId = root.TryGetProperty("request_id", out JsonElement idEl) ? idEl.GetString() : null;
            long stateId = root.TryGetProperty("state_id", out JsonElement sEl) &&
                           sEl.ValueKind == JsonValueKind.Number && sEl.TryGetInt64(out long s)
                ? s
                : -1;

            SimAdvice advice = root.TryGetProperty("advice", out JsonElement adviceEl)
                ? SimAdvice.Parse(adviceEl)
                : new SimAdvice();
            // Every reply speaks for the advisor build that sent it, accepted
            // or not: absent = an advisor without coach support.
            Volatile.Write(ref _advisorCoachCapability, CoachCapabilityOf(root));
            Volatile.Write(ref _advisorInstinct, AdvisorBrainRules.ParseCapability(root));
            Volatile.Write(ref _advisorPotionSwapCapability, PotionSwapAdvice.CapabilityOf(root));
            Volatile.Write(ref _advisorCrystalSphereCapability, CrystalSphereWire.Capability(root));

            RunOnMainThread(() =>
            {
                if (SimRuntime.Mode != SimMode.Advisor)
                {
                    return;
                }
                if (requestId != _inflightRequestId || (stateId >= 0 && stateId != _inflightStateId))
                {
                    Logger.Log($"[SimAdvisor] Dropping stale advice (request {requestId}, state {stateId}).");
                    return;
                }
                // Asked of the other brain: the advisor's capability arrived
                // with this reply (or another one) and says Instinct does not
                // play this run; ask again, stamped with the brain a request
                // asks for now.
                if (AdvisorBrainRules.IsStale(_inflightBrain, RequestedBrain))
                {
                    Logger.Log($"[SimAdvisor] Dropping {_inflightBrain} advice (request {requestId}): the brain is {RequestedBrain} now.");
                    DropInflight();
                    ScheduleAdvice();
                    return;
                }
                // The correlation fix: the state id is retired WITH the request
                // id (it used to linger and mislabel later human actions).
                bool isCombat = _inflightScreen == null;
                GodotObject? forScreen = _inflightScreen;
                string forSignature = _inflightSignature;
                // The request's own state id: a reply that omits `state_id`
                // still names the position it was asked for.
                long forStateId = stateId >= 0 ? stateId : _inflightStateId;
                bool samePosition = isCombat
                    ? _inflightEpoch == _positionEpoch
                    : ReferenceEquals(forScreen, _polledScreen) && forSignature == _polledSignature;
                _inflightRequestId = null;
                _inflightStateId = -1;
                _inflightScreen = null;
                _inflightEpoch = -1;
                _inflightSignature = "";

                // Only advice for the position still on screen may grade the
                // next action; a reply that raced a board change renders as
                // before but is never attached to a human action.
                if (samePosition && requestId != null)
                {
                    _shownRequestId = requestId;
                    _shownStateId = forStateId;
                    _shownIsCombat = isCombat;
                    _shownPeeked = false;
                    if (!isCombat)
                    {
                        SimChoiceCapture.OnAdviceShown(forScreen, forSignature, requestId, forStateId);
                    }
                }

                _lastBestLabel = advice.Options.FirstOrDefault(o => o.IsBest)?.Label
                                 ?? advice.Options.FirstOrDefault()?.Label;
                // A fight reply that raced a board change (our own play, a
                // teammate's, the enemy's) renders, but never executes: its
                // card and target indices name a hand that is gone, and
                // the board change already scheduled a fresh request. In
                // co-op that race is routine -- the teammate keeps moving
                // -- and a stale index played Dazed (refused) right after
                // the Anger it had already played (live, 2026-11-08); a
                // legal card at the stale index would have been played
                // silently instead.
                bool racedBoard = isCombat && !samePosition;
                if (racedBoard)
                {
                    Logger.Log($"[SimAdvisor] Advice {requestId} raced a board change: shown, not played; the fresh one is coming.");
                }
                _lastBest = racedBoard ? null : advice.Best;
                _bestOptions = isCombat ? advice.Options.Select(o => o.ToMark()).ToList() : new();
                _lastBestNote = advice.Note;

                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
                RunState? runState = RunManager.Instance.DebugOnlyGetState();
                // The screen this reply answers gets its pick ringed (combat: none).
                SimScreenDecision? shownOn = !isCombat && _lastScreen != null &&
                                             ReferenceEquals(_lastScreen.Screen, forScreen)
                    ? _lastScreen
                    : null;
                SimHud.Instance.ShowAdvice(advice, LocalContext.GetMe(runState), shownOn);
                RenderLatchedPeek();

                // The screen this reply answers, for `pause_on`'s ids and the
                // mod's own verdict; combat has neither.
                SimScreenDecision? forDecision = !isCombat && _lastScreen != null &&
                                                 ReferenceEquals(_lastScreen.Screen, forScreen)
                    ? _lastScreen
                    : null;
                if (_autoPlay && !HoldForAutobattle(forDecision, isCombat) &&
                    !PauseForPlayer(forDecision, advice.HandBack ?? forDecision?.HandBack) &&
                    _lastBest != null)
                {
                    // Small grace so the human can see the recommendation
                    // (and press F7 to stop) before it fires.
                    ScheduleAutoPlay(isCombat ? AllyWaitMs(advice) : 0);
                }
                if (isCombat && !racedBoard)
                {
                    _noMoveInARow = _lastBest != null ? 0 : _noMoveInARow + 1;
                    if (_autoPlay && _lastBest == null)
                    {
                        OnNoMoveInCoop(advice.Note);
                    }
                }
            });
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Bad advice reply: {ex.Message}");
        }
    }

    // ------------------------------------------------------------------
    // Phase 7: takeover ("AI takes this decision" / "AI plays until I stop")
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // F5 peek (Coach style)
    // ------------------------------------------------------------------

    /// <summary>
    /// F5 in the Coach style (SimActions.Peek gates the style): show the AI's
    /// pick for the current decision only. With advice for this position in
    /// hand it renders now; otherwise "thinking…" until the reply lands. The
    /// decision is then reported with <c>peeked: true</c>. Main thread.
    /// </summary>
    public void Peek()
    {
        if (!SimRuntime.CoachStyleActive)
        {
            return;
        }
        // _lastBest is non-null exactly while a fresh recommendation stands
        // for the current board (every path that schedules a new request
        // clears it), so it is the "advice is ready" test.
        if (_lastBest != null && TryRenderPeek())
        {
            return;
        }
        _peekLatched = true;
        SimHud.Instance.ShowPeekThinking();
        Logger.Log("[SimAdvisor] Peek: waiting for the advice for this position.");
    }

    private void RenderLatchedPeek()
    {
        if (!_peekLatched)
        {
            return;
        }
        _peekLatched = false;
        if (SimRuntime.CoachStyleActive)
        {
            TryRenderPeek();
        }
    }

    private bool TryRenderPeek()
    {
        if (!SimHud.Instance.ShowPeekNow())
        {
            return false;
        }
        // The grade of this decision carries "(peeked)".
        if (_shownRequestId != null)
        {
            _shownPeeked = true;
            if (!_shownIsCombat)
            {
                SimChoiceCapture.OnPeekShown();
            }
        }
        Logger.Log($"[SimAdvisor] Peek shown: {_lastBestLabel ?? "?"}");
        return true;
    }

    /// <summary>F6: execute the current recommendation once. Main thread
    /// (hotkeys arrive via NHotkeyManager's CallDeferred).</summary>
    public void ExecuteBestOnce()
    {
        try
        {
            if (SimRuntime.Mode != SimMode.Advisor)
            {
                return;
            }
            SimBestAction? best = _lastBest;
            if (best == null)
            {
                Logger.Log("[SimAdvisor] No fresh recommendation to execute (wait for advice).");
                return;
            }

            // Screen decisions (card reward, Armaments-style card select,
            // loot) are executed by clicking the live screen, not by queuing
            // a combat action -- and they can be open mid-combat, so they
            // have to be handled before the combat guards below.
            if (best.Action is "choose" or "skip")
            {
                ExecuteScreenChoice(best);
                return;
            }

            CombatManager cm = CombatManager.Instance;
            if (!cm.IsInProgress)
            {
                return;
            }
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            Player? player = LocalContext.GetMe(runState);
            if (player == null)
            {
                return;
            }
            if (cm.IsPlayerReadyToEndTurn(player))
            {
                _lastBest = null;
                return;
            }
            if (cm.PlayerActionsDisabled || player.PlayerCombatState?.Phase != PlayerTurnPhase.Play)
            {
                if (player.PlayerCombatState?.Phase != PlayerTurnPhase.Play)
                {
                    Logger.Log($"[SimAdvisor] Takeover: not in the play phase ({player.PlayerCombatState?.Phase}); holding.");
                }
                if (_autoPlay && !cm.IsOverOrEnding && !cm.IsEnemyTurnStarted)
                {
                    ScheduleAutoPlayRetry(250);
                }
                return;
            }

            _lastBest = null; // consume: never double-fire the same advice
            string label = MoveLabel(best);
            // Asked again after a refusal, the advisor answers the same move
            // for the same board: fall back instead of replaying it.
            if (_refusals.IsRefused(CombatHistoryMark(), RefusalKey(best)))
            {
                Logger.Log($"[SimAdvisor] Takeover: '{label}' was already refused on this board.");
                OnActionRefused(player, best, "already refused on this board");
                return;
            }

            switch (best.Action)
            {
                case "play":
                {
                    CardPile hand = PileType.Hand.GetPile(player);
                    if (best.CardIndex < 0 || best.CardIndex >= hand.Cards.Count)
                    {
                        Logger.Log($"[SimAdvisor] Takeover: card_index {best.CardIndex} out of range.");
                        return;
                    }
                    var card = hand.Cards[best.CardIndex];
                    // Ask the game FIRST, exactly as the autopilot lane does
                    // (SimCombatHandler.cs:213). Enqueuing a play the game will
                    // refuse produces no error and no board change -- just a
                    // `Takeover executed:` line for something that never
                    // happened. Naming the reason and the preventer here is the
                    // whole diagnosis when the search and the live game
                    // disagree about what is legal (per-turn gates that a
                    // rebuilt state reads as zero are the usual cause: see
                    // `cards_played_this_turn` in SimCombatHandler).
                    if (!card.CanPlay(out UnplayableReason reason, out AbstractModel preventer))
                    {
                        Logger.Log(
                            $"[SimAdvisor] Takeover: the game refuses {card.Id.Entry} " +
                            $"(reason={reason}, preventer={preventer?.Id.Entry ?? "none"}, " +
                            $"energy={player.PlayerCombatState?.Energy ?? -1}).");
                        OnActionRefused(player, best, $"the game refuses it: {reason}");
                        return;
                    }
                    var target = SimCombatHandler.ResolveTarget(card, best.TargetIndex, best.AllyIndex);
                    if ((card.TargetType == TargetType.AnyEnemy || card.TargetType == TargetType.AnyAlly) &&
                        target == null)
                    {
                        Logger.Log("[SimAdvisor] Takeover: recommended target no longer hittable.");
                        OnActionRefused(player, best, "its target is not on the board");
                        return;
                    }
                    // NOT reset here. Enqueuing is not acceptance: a silently
                    // refused play passes CanPlay, enqueues, and changes
                    // nothing -- so resetting on enqueue makes the counter
                    // oscillate 0 -> 1 -> 0 forever and MaxRefusedBeforeEndTurn
                    // can never be reached. Run 048 logged "(1 in a row)" 305
                    // times on one Shiv while the escape hatch sat unused.
                    // The reset lives where the board actually moved: the
                    // history check in WatchForRefusedAction.
                    _aiActionsPending++;
                    _lastExecuted = best;
                    RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                        new PlayCardAction(card, target));
                    break;
                }
                case "end_turn":
                    EndTurnAsAi(player);
                    break;
                case "potion":
                {
                    var potion = SimCombatHandler.SafeGetPotionAtSlot(player, best.Slot);
                    if (potion == null)
                    {
                        Logger.Log($"[SimAdvisor] Takeover: no potion in slot {best.Slot}.");
                        return;
                    }
                    var target = SimCombatHandler.ResolvePotionTarget(
                        player, potion, best.TargetIndex, best.AllyIndex);
                    // Same guard as a card: the game drops a targeted potion
                    // with no target in silence (an AnyAlly one has none when
                    // no teammate is alive, a throw when its teammate died).
                    if ((potion.TargetType == TargetType.AnyEnemy || potion.TargetType == TargetType.AnyAlly ||
                         best.AllyIndex >= 0) &&
                        target == null)
                    {
                        Logger.Log("[SimAdvisor] Takeover: no valid target for the recommended potion.");
                        OnActionRefused(player, best, "it has no valid target");
                        return;
                    }
                    _lastExecuted = best;
                    RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                        new UsePotionAction(potion, target, cm.IsInProgress));
                    break;
                }
                default:
                    Logger.Log($"[SimAdvisor] Takeover: unknown best.action '{best.Action}'.");
                    return;
            }

            SimActionLog.Record(new SimActionLogEntry
            {
                Actor = "AI",
                Act = (runState?.CurrentActIndex ?? -1) + 1,
                Floor = runState?.TotalFloor ?? 0,
                DecisionType = "takeover",
                Action = label,
            });
            Logger.Log($"[SimAdvisor] Takeover executed: {label}{NoteSuffix()}");
            WatchForRefusedAction(cm, label);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] ExecuteBestOnce: {ex.Message}");
        }
    }

    /// <summary>
    /// The advisor recommended something the live game will not accept. It is
    /// deterministic given the same state, so a genuine disagreement about
    /// legality returns the SAME illegal move forever (14 identical refused
    /// `Defend`s in a row, floor 47, 2026-08-06). The advice already ranks the
    /// other moves, so autoplay plays the best one the game has not refused on
    /// this board, with a WARNING in the log: the disagreement is a bug worth
    /// reporting. Ending the turn used to come first, and a targeting bug made
    /// that a lost turn on every turn of a fight (autobattle, 2026-11-23).
    /// It stays the escape hatch once no ranked option is left: worse play
    /// than the AI intended, but the run continues.
    /// </summary>
    private void OnActionRefused(Player player, SimBestAction refused, string why)
    {
        _refusedInARow++;
        int mark = CombatHistoryMark();
        _refusals.Refuse(mark, RefusalKey(refused));
        MarkOption? next = _refusals.RefusedOn(mark) <= MaxFallbacksPerBoard
            ? _refusals.Next(mark, _bestOptions)
            : null;
        if (next != null)
        {
            string from = MoveLabel(refused);
            string to = string.IsNullOrEmpty(next.Label) ? next.Action : next.Label;
            Logger.Log(
                $"[SimAdvisor] WARNING: the AI's move '{from}' was refused ({why}); falling back to " +
                $"its next-best option '{to}'. The advisor and the live game disagree here -- worth a bug report.");
            SimActionLog.Note(L10n.F("AI move '{0}' refused — playing '{1}' instead", from, to));
            _lastBest = new SimBestAction
            {
                Action = next.Action,
                CardIndex = next.CardIndex ?? -1,
                TargetIndex = next.TargetIndex ?? -1,
                AllyIndex = next.AllyIndex ?? -1,
                Slot = next.Slot ?? -1,
                Label = to,
            };
            _lastBestLabel = to;
            // Each refusal adds a move to the refused set, so this recursion
            // ends within MaxFallbacksPerBoard steps.
            ExecuteBestOnce();
            return;
        }
        Logger.Log(
            $"[SimAdvisor] WARNING: the AI's move '{MoveLabel(refused)}' was refused ({why}) and no " +
            "untried option is left on this board.");
        if (_refusedInARow < MaxRefusedBeforeEndTurn)
        {
            ScheduleAdvice();
            return;
        }
        Logger.Log(
            $"[SimAdvisor] {_refusedInARow} refused recommendations in a row; ending the turn to break the loop. " +
            "This is a legality disagreement between the search and the live game -- see the reasons above.");
        SimActionLog.Note(L10n.F("AI move refused {0}x — ending turn", _refusedInARow));
        _refusedInARow = 0;
        try
        {
            EndTurnAsAi(player);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not end the turn after refusals: {ex.Message}");
        }
    }

    /// <summary>
    /// The advisor answers this combat position with no move (an engine
    /// error: content it cannot model, 2026-10-23's Dowsing). Solo, autoplay
    /// just waits and the player takes over. In co-op nobody can: the enemy
    /// turn starts only once every player has ended theirs, so a silent
    /// player freezes the whole run. After a few such replies, end the turn
    /// -- the same escape hatch as <see cref="OnActionRefused"/>.
    /// </summary>
    private void OnNoMoveInCoop(string? note)
    {
        if (!SimMp.IsMultiplayer || _noMoveInARow < MaxRefusedBeforeEndTurn)
        {
            return;
        }
        Player? player = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
        if (player == null)
        {
            return;
        }
        Logger.Log(
            $"[SimAdvisor] {_noMoveInARow} combat replies without a move ({note ?? "no note"}); " +
            "ending the turn so the co-op partners are not blocked.");
        SimActionLog.Note(L10n.F("AI has no move {0}x — ending turn (co-op)", _noMoveInARow));
        _noMoveInARow = 0;
        try
        {
            EndTurnAsAi(player);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not end the turn after no-move replies: {ex.Message}");
        }
    }

    /// <summary>
    /// "Executed" above means ENQUEUED, not accepted. A card the game refuses
    /// -- unplayable, or an index that addressed a different card because the
    /// board moved under a slow reply -- is dropped by the action queue in
    /// silence: no history entry, so no `History.Changed`, so nothing ever
    /// asks for advice again. Combat then wedges forever with the log's last
    /// word being a `Takeover executed:` that never happened, which is exactly
    /// how floor 47 died on 2026-08-06 (a `Defend` with no matching
    /// `Player 1 playing card` line).
    ///
    /// The screen lane already has this safety net -- its 0.5 s poll re-asks.
    /// This is the combat lane's: if the action changed nothing and nothing is
    /// in flight, ask again against the CURRENT board. An action waiting on a
    /// pick it opened (Skill Potion's card choice) is not that: the watchdog
    /// looks again once the pick has had time to land.
    /// </summary>
    private void WatchForRefusedAction(CombatManager cm, string label, int? markAtAction = null, int? screensAtAction = null)
    {
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                return;
            }
            int mark = markAtAction ?? CombatHistoryMark();
            int screens = screensAtAction ?? _decisionScreensSeen;
            SceneTreeTimer timer = tree.CreateTimer(RefusedActionWatchdogSeconds);
            timer.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
            {
                try
                {
                    if (!_autoPlay || SimRuntime.Mode != SimMode.Advisor)
                    {
                        return;
                    }
                    CombatManager now = CombatManager.Instance;
                    // Mid-animation or the enemy's turn: the events that fire
                    // when the board settles will drive the next request.
                    if (!now.IsInProgress || now.PlayerActionsDisabled)
                    {
                        return;
                    }
                    // Something is already on its way, or waiting to fire.
                    if (_inflightRequestId != null || _lastBest != null)
                    {
                        return;
                    }
                    // Our end turn is queued or done. It leaves no history
                    // entry of ours, and in co-op it waits on the synced
                    // queue, so an unchanged mark here is not a refusal; a
                    // re-ask would queue plays behind the end turn.
                    Player? ending = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
                    if (_aiEndTurnQueued || (ending != null && now.IsPlayerReadyToEndTurn(ending)))
                    {
                        return;
                    }
                    switch (RefusalWatch.Judge(
                        mark, CombatHistoryMark(), SimScreenAdvice.Describe() != null,
                        screens, _decisionScreensSeen))
                    {
                        case RefusalVerdict.Accepted:
                            // The board moved: this action was accepted. THIS is
                            // acceptance, and the only place the streak may reset.
                            _refusedInARow = 0;
                            return;
                        case RefusalVerdict.WaitForPick:
                            // Same mark, screens counted from now: a pick that
                            // closes without moving the board still ends as a
                            // refusal on the next look. While the pick stays
                            // open the screen lane owns it (and its pause).
                            WatchForRefusedAction(cm, label, mark, _decisionScreensSeen);
                            return;
                    }
                    // Counted, not just retried. An unbounded re-request is
                    // only a fix when the board is expected to move on its
                    // own; when it never will -- the action queue is blocked
                    // on a pending selection, say -- it is an infinite loop
                    // that LOOKS like progress, because every pass logs
                    // another `Takeover executed`. 2,795 of them in 2h40m
                    // (2026-08-06) went unnoticed by every watchdog for
                    // exactly that reason. Route through the same escape the
                    // pre-flight refusal path uses, so N in a row ends the
                    // turn instead of trying forever.
                    Logger.Log(
                        $"[SimAdvisor] Takeover '{label}' changed nothing on the board " +
                        $"({_refusedInARow + 1} in a row); re-requesting advice.");
                    RunState? rs = RunManager.Instance.DebugOnlyGetState();
                    Player? me = LocalContext.GetMe(rs);
                    if (me == null)
                    {
                        ScheduleAdvice();
                        return;
                    }
                    OnActionRefused(me, _lastExecuted ?? new SimBestAction { Label = label }, "it changed nothing on the board");
                }
                catch (Exception ex)
                {
                    Logger.Log($"[SimAdvisor] Refused-action watchdog: {ex.Message}");
                }
            }));
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not arm the refused-action watchdog: {ex.Message}");
        }
    }

    /// <summary>
    /// The standing advice's note, formatted for a takeover log line.
    ///
    /// Attached to every `Takeover executed` because that line is the whole
    /// record a post-mortem gets, and without the note it cannot distinguish
    /// the head that answered: a 4000-sim search, the run-policy net, the
    /// hand-select heuristic, and `_unranked`'s explicit non-recommendation all
    /// printed identically. It is short (the advisor's own notes run to a few
    /// dozen characters) and capped, because a log this driver reads at 20 Hz
    /// has been a liability before.
    ///
    /// Both assignment sites write it unconditionally, including to null, so a
    /// note can never outlive the advice it came with.
    /// </summary>
    private string NoteSuffix()
    {
        string? note = _lastBestNote;
        if (string.IsNullOrWhiteSpace(note))
        {
            return "";
        }
        note = note.Replace('\n', ' ').Replace('\r', ' ');
        if (note.Length > 120)
        {
            note = note.Substring(0, 117) + "...";
        }
        return $"  [{note}]";
    }

    /// <summary>
    /// Execute a screen recommendation by clicking the screen it was computed
    /// for. Re-describing first guards against the screen having closed (or
    /// changed) since the advice arrived.
    /// </summary>
    private void ExecuteScreenChoice(SimBestAction best)
    {
        SimScreenDecision? screen = _lastScreen;
        _lastBest = null; // consume: never double-fire the same advice

        SimScreenDecision? current = SimScreenAdvice.Describe();
        if (current == null)
        {
            Logger.Log("[SimAdvisor] Takeover: no screen decision is open.");
            _lastScreen = null;
            return;
        }
        // `screen` is null only in the brief window between a debounce reset
        // and the next describe; the live screen is the authority either way.
        if (screen != null && !ReferenceEquals(current.Screen, screen.Screen))
        {
            Logger.Log("[SimAdvisor] Takeover: the screen changed since the advice; ignoring.");
            _lastScreen = null;
            return;
        }

        // Multiple event pages share one room node, even when index 0 has
        // changed from a vote to Proceed (or to a new set of choices).
        if ((current.AdviceFor == NonCombatBridgeProtocol.EventState ||
             current.AdviceFor == NonCombatBridgeProtocol.RestSiteState) &&
            screen?.SignatureOrDefault != current.SignatureOrDefault)
        {
            _lastScreen = null;
            ScheduleAdvice();
            return;
        }
        int index = best.Action == "skip" ? current.OptionCount : best.Index;
        if (index < 0)
        {
            Logger.Log($"[SimAdvisor] Takeover: recommendation has no option index ({best.Action}).");
            return;
        }
        // A Mend label includes the chosen player's name, while the button
        // only says "Mend". Check the typed button and ally, not that text.
        bool mend = current.AdviceFor == NonCombatBridgeProtocol.RestSiteState &&
                    best.Action == "choose" && best.AllyIndex >= 0;
        if (mend && (index != current.MendIndex || current.ChooseMend == null))
        {
            _lastScreen = null;
            ScheduleAdvice();
            return;
        }
        if (!mend && best.Action != "skip")
        {
            index = ReconcileIndex(current, best, index);
            if (index < 0)
            {
                _lastScreen = null;
                ScheduleAdvice(); // re-ask for the offer that is actually up
                return;
            }
        }

        // The window measures "the same choice, going nowhere". Combat history
        // is the board's own answer to "did anything happen": a card that
        // resolves appends an entry, and a REFUSED action -- the livelock this
        // guard exists for -- appends nothing. So a window that has seen the
        // board move is not a loop, whatever the keys look like.
        //
        // Without this, in-combat hand selection trips the guard on a healthy
        // fight. The hand node's instance id is stable for the whole combat and
        // the confirm leg's signature is constant, so every `handselect:confirm`
        // produces a byte-identical key; four legitimate select-then-confirm
        // cycles look exactly like four repeats of one choice. Silent finds this
        // in a single fight (Survivor/Adrenaline/Poisoned Stab all prompt),
        // which is why runs 001-046 on Ironclad and Defect never saw it, and
        // run 047 wedged at floor 46 four times running -- at 4.0x AND at 1.0x,
        // so it is not the speed.
        //
        // Outside combat there is no history to advance, the mark stays put, and
        // the guard keeps its full strength on exactly the screens it was
        // written for (a repeated map/reward click that silently ADDS a card).
        int historyMark = CombatHistoryMark();
        if (historyMark != _choiceWindowHistoryMark)
        {
            _recentScreenChoices.Clear();
            _choiceWindowHistoryMark = historyMark;
        }

        string key = $"{current.Screen?.GetInstanceId()}|{current.SignatureOrDefault}|{index}";

        // Rapid-repeat dedupe (autoplay only). A screen needs real time to
        // retire after a press (animation + save write), and while it lingers
        // the game's own events keep re-requesting advice for it; each reply
        // re-arms ScheduleAutoPlay. At the unattended pacing (0.10 s debounce
        // + 0.15 s grace) that machine-gunned FOUR identical presses into the
        // Neow bundle screen inside ~0.6 s, and the runaway window guard
        // below -- written for ~1 s/choice cadence -- read them as a loop and
        // disarmed autoplay, wedging the run (2026-08-10 smoke run 2). One
        // press per (screen, signature, index) per cooldown restores the
        // cadence the guard was tuned for; the delayed re-ask below is the
        // retry path for a press the game genuinely dropped (same screen
        // still standing after the cooldown -> fresh advice -> re-press).
        if (_autoPlay && key == _lastChoiceKey &&
            Time.GetTicksMsec() - _lastChoiceAtMs < (ulong)(ScreenPressCooldownSeconds * 1000))
        {
            ScheduleReaskAfterCooldown("Press-dedupe");
            return;
        }
        _lastChoiceKey = key;
        _lastChoiceAtMs = Time.GetTicksMsec();

        _recentScreenChoices.Enqueue(key);
        while (_recentScreenChoices.Count > ChoiceWindow)
        {
            _recentScreenChoices.Dequeue();
        }
        int seen = 0;
        foreach (string past in _recentScreenChoices)
        {
            if (past == key)
            {
                seen++;
            }
        }
        if (seen > MaxChoicesPerWindow)
        {
            // Deliberately-looping EVENTS are the one place a repeated
            // identical choice is legitimate play: SlipperyBridge's
            // HOLD_ON_LOOP page re-offers the same (signature, index) every
            // time and the policy may keep choosing it (2026-08-10 smoke
            // run 4 wedged at floor 1 exactly there — the guard disarmed
            // autoplay with nobody at the keyboard to resume it). GH #316
            // resolved the same shape in the headless driver by FORCE-
            // FINISHING the event; do the equivalent here: press an option
            // OTHER than the looping one (every event option advances or
            // finishes the event by construction) and keep autoplay armed.
            // Non-event screens keep the stop-dead behaviour — on a deck
            // screen an arbitrary alternative click would mutate the deck.
            if (_autoPlay && current.AdviceFor == NonCombatBridgeProtocol.EventState &&
                current.OptionCount > 1)
            {
                int alternative = index == 0 ? 1 : 0;
                Logger.Log(
                    $"[SimAdvisor] Takeover: event option {index} on {current.ScreenName} chosen " +
                    $"{seen}x in the last {ChoiceWindow}; forcing option {alternative} to finish " +
                    "the loop (GH #316 semantics).");
                SimActionLog.Note(
                    L10n.F("looping event — forced option {0} instead of option {1}", alternative, index));
                _recentScreenChoices.Clear();
                _lastChoiceKey = "";
                SimChoiceCapture.MarkAiChoice(current.Screen, current.SignatureOrDefault);
                if (current.Choose(alternative))
                {
                    _lastScreen = null;
                    ScheduleAdvice();
                    return;
                }
                // The alternative was refused: fall through to the stop.
            }
            Logger.Log($"[SimAdvisor] Takeover: {current.ScreenName} came round {seen} times in the " +
                       $"last {ChoiceWindow} choices; stopping instead of looping.");
            SimActionLog.Note(L10n.F(
                "stuck in a loop on {0} — the same choice came round {1} times; finish this screen by hand (F7 again to resume)",
                current.ScreenName, seen));
            SetAutoPlay(false);
            _recentScreenChoices.Clear();
            return;
        }

        // Whatever this decision resolves to is the AI's pick, not the human's.
        SimChoiceCapture.MarkAiChoice(current.Screen, current.SignatureOrDefault);
        if (!(mend ? current.ChooseMend!(best.AllyIndex) : current.Choose(index)))
        {
            // The screen is still up and unchanged, so no game event will ask
            // again: without a re-ask, a press the game dropped wedges the run
            // for good (GH #1413: a Burning Pact exhaust pick that did not
            // land sat for 5 hours). Re-ask after the press cooldown: a
            // transient refusal is pressed again, and one that keeps failing
            // repeats this key until the runaway guard above stops autoplay
            // with a note.
            Logger.Log($"[SimAdvisor] Takeover: could not pick option {index} on {current.ScreenName}; " +
                       "asking again.");
            ScheduleReaskAfterCooldown("Refused pick");
            return;
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        SimActionLog.Record(new SimActionLogEntry
        {
            Actor = "AI",
            Act = (runState?.CurrentActIndex ?? -1) + 1,
            Floor = runState?.TotalFloor ?? 0,
            DecisionType = current.AdviceFor,
            Action = string.IsNullOrEmpty(best.Label) ? $"option {index}" : best.Label,
        });
        Logger.Log($"[SimAdvisor] Takeover executed on {current.ScreenName}: " +
                   $"{(string.IsNullOrEmpty(best.Label) ? index.ToString() : best.Label)}" +
                   NoteSuffix());

        // The click either closes the screen or advances it (loot claims one
        // reward at a time); either way re-describe so autoplay keeps going.
        _lastScreen = null;
        ScheduleAdvice();
    }

    /// <summary>
    /// Ask for fresh advice once the press cooldown has run out, so the same
    /// choice can be pressed again (autoplay only; a human presses their own).
    /// The retry path for a press the game did not take: one the dedupe held
    /// back, or one the screen refused.
    /// </summary>
    private void ScheduleReaskAfterCooldown(string why)
    {
        try
        {
            if (Engine.GetMainLoop() is SceneTree retryTree)
            {
                SceneTreeTimer retry = retryTree.CreateTimer(ScreenPressCooldownSeconds + 0.5);
                retry.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
                {
                    if (_autoPlay && SimRuntime.Mode == SimMode.Advisor)
                    {
                        ScheduleAdvice();
                    }
                }));
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] {why} retry timer: {ex.Message}");
        }
    }

    /// <summary>
    /// Click the option the advice NAMED, not merely the slot it sat in.
    ///
    /// The recommendation travels as an index into the option list we sent,
    /// which is only correct while that list keeps its order. On the card
    /// screens it can legitimately change under us -- the reward screen frees
    /// the previous offer's holders and adds the new ones in one call, and a
    /// read landing mid-swap sees both -- and the failure is silent: F6 picks
    /// a real card, just not the recommended one (reported twice on
    /// 2026-08-05). The label is the redundancy that catches it: both sides
    /// spell it from the same `CardModel.Title`, so a mismatch means the list
    /// moved, and the matching slot is where the recommended card went.
    /// </summary>
    private static int ReconcileIndex(SimScreenDecision current, SimBestAction best, int index)
    {
        List<string> labels = current.OptionLabels;
        if (labels.Count == 0 || string.IsNullOrEmpty(best.Label))
        {
            return index;
        }
        // Compared in display form on both sides: the advisor names an option
        // in words ("discard Fire Potion") where the screen may still spell
        // the game id ("discard FIRE_POTION", PotionSwapAdvice.Labels).
        string want = AdviceMarks.Humanize(best.Label).Trim();
        if (index >= 0 && index < labels.Count &&
            string.Equals(AdviceMarks.Humanize(labels[index]).Trim(), want, StringComparison.OrdinalIgnoreCase))
        {
            return index;
        }
        for (int i = 0; i < labels.Count; i++)
        {
            if (string.Equals(AdviceMarks.Humanize(labels[i]).Trim(), want, StringComparison.OrdinalIgnoreCase))
            {
                Logger.Log($"[SimAdvisor] Takeover: '{want}' moved {index} -> {i} since the advice; " +
                           "clicking the named option.");
                SimActionLog.Note(L10n.F("advice re-anchored: '{0}' is now option {1} (was {2})", want, i, index));
                return i;
            }
        }
        // Nothing on screen carries that name any more: the offer itself
        // changed, so an index into it means nothing. Say so instead of
        // clicking a card nobody recommended.
        Logger.Log($"[SimAdvisor] Takeover: '{want}' is no longer on {current.ScreenName} " +
                   $"(options: {string.Join(", ", labels)}); ignoring the stale advice.");
        return -1;
    }

    /// <summary>F7: toggle continuous takeover -- each fresh advice is
    /// executed automatically until toggled off / mode leaves Advisor.</summary>
    public void ToggleAutoPlay()
    {
        SetAutoPlay(!_autoPlay);
        Logger.Log($"[SimAdvisor] Auto-play {(_autoPlay ? "ON (F7 to stop)" : "off")}");
        SimActionLog.Note(_autoPlay ? L10n.T("Auto-play ON (F7 to stop)") : L10n.T("Auto-play off"));
        if (!_autoPlay)
        {
            return;
        }
        // Turning it back on is the player saying "try again" -- most often
        // right after clearing by hand whatever the runaway guard stopped on.
        _recentScreenChoices.Clear();
        // ...or "play it after all" on a decision `pause_on` handed back.
        _resumedKey = _pausedKey;
        if (_lastBest != null)
        {
            ScheduleAutoPlay();
        }
        else
        {
            // Turned on while sitting on a static screen: nothing else will
            // fire an event here, so ask for the advice that starts the loop.
            ScheduleAdvice();
        }
    }

    /// <summary>The one place `_autoPlay` is written: mirrors the value into
    /// <see cref="SimRuntime.AdvisorAutoplayArmed"/>, which gates the
    /// Wait/Anim speed patches for the unattended advisor-autoplay lane.
    /// Disarming immediately restores human-speed animation.</summary>
    private void SetAutoPlay(bool value)
    {
        _autoPlay = value;
        _autoPlayGeneration++;
        SimRuntime.AdvisorAutoplayArmed = value;
        if (!value)
        {
            _autoPlayGen++;
            _autoPlayTimerArmed = false;
            // Every reason autoplay stops (F7, the runaway guard, game over,
            // leaving Advisor mode) stops the autobattle with it.
            _autobattle = false;
            if (_autobattleChipId.Length > 0)
            {
                SimCoachChip.Instance.Withdraw(new[] { _autobattleChipId });
                _autobattleChipId = "";
            }
            // Put back the 1x autobattle raised, unless the player has
            // changed the speed since (SpeedSteps).
            if (_autobattleRaisedSpeed)
            {
                _autobattleRaisedSpeed = false;
                if (SpeedSteps.RestoreOnOff(SimSpeed.Desired))
                {
                    SimSpeed.Apply(1.0);
                }
            }
        }
    }

    /// <summary>
    /// Shift+F7 / the toolbar's Autobattle button (Autobattle.cs): the AI
    /// plays the fights, you make every run-level decision. Toggled; from
    /// plain autoplay (F7) it switches to autobattle.
    /// </summary>
    public void ToggleAutobattle()
    {
        if (_autobattle)
        {
            SetAutoPlay(false);
            Logger.Log("[SimAdvisor] Autobattle off");
            SimActionLog.Note(L10n.T("Autobattle off"));
            return;
        }
        SetAutoPlay(true);
        _autobattle = true;
        _autobattleLastStop = null;
        _autobattleStopKey = "";
        _autobattleAutoplayed = 0;
        _recentScreenChoices.Clear();
        _resumedKey = "";
        string on = "Autobattle ON: the AI fights, you make every run-level decision (Shift+F7 to stop)";
        string onNote = L10n.T(on);
        // 1x is watching every fight at normal speed: raise it to 2x. Any
        // other speed is the player's choice and stays (SpeedSteps).
        if (SpeedSteps.AutobattleOn(SimSpeed.Desired) is { } fast)
        {
            SimSpeed.Apply(fast);
            _autobattleRaisedSpeed = true;
            on += $"; speed {SpeedSteps.Label(fast)}";
            onNote = L10n.F("{0}; speed {1}", onNote, SpeedSteps.Label(fast));
        }
        Logger.Log($"[SimAdvisor] {on}");
        SimActionLog.Note(onNote);
        // Never execute the standing recommendation here: it may be the very
        // card reward the player is meant to pick. Fresh advice goes through
        // the hold below like every other decision.
        ScheduleAdvice();
    }

    /// <summary>
    /// Autobattle: hold a run-level decision for the player instead of
    /// playing it (autoplay stays armed; the next decision after the
    /// player's pick plays on). The first time a stop comes up it shows the
    /// "since your last stop" chip. Returns true when it holds. Main thread.
    /// <paramref name="screen"/> is null for combat, and for a screen reply
    /// whose screen has gone -- held, since it cannot be classified.
    /// </summary>
    private bool HoldForAutobattle(SimScreenDecision? screen, bool isCombat)
    {
        if (!_autobattle)
        {
            return false;
        }
        if (screen == null)
        {
            return !isCombat;
        }
        if (!Autobattle.IsStop(screen.AdviceFor, screen.Local, CombatManager.Instance.IsInProgress))
        {
            return false;
        }
        ulong node = screen.Screen is { } s && GodotObject.IsInstanceValid(s) ? s.GetInstanceId() : 0UL;
        string key = $"{screen.AdviceFor}|{node}|{screen.SignatureOrDefault}";
        if (key == _autobattleStopKey)
        {
            return true;
        }
        _autobattleStopKey = key;

        AutobattleSnapshot? now = ReadAutobattleSnapshot();
        // A new stop where nothing moved -- the next page of an event, a
        // card ticked on a deck screen -- keeps the chip that is up: it still
        // says what changed since the AI last played.
        if (now != null && (_autobattleLastStop == null || _autobattleAutoplayed > 0 ||
                            Autobattle.Moved(_autobattleLastStop, now)))
        {
            string id = $"{Autobattle.ChipKind}:{++_autobattleStops}";
            ChipText chip = Autobattle.Chip(id, _autobattleLastStop, now, _autobattleAutoplayed);
            Logger.Log($"[SimAdvisor] Autobattle stop on {screen.ScreenName}: {string.Join(" | ", chip.Lines)}");
            SimCoachChip.Instance.Show(chip, inCombat: false);
            _autobattleChipId = id;
            _autobattleLastStop = now;
            _autobattleAutoplayed = 0;
        }
        string note = L10n.F("Autobattle: {0} — your call", AutoplayPause.Pretty(screen.AdviceFor));
        SimActionLog.Note(note);
        SimToolbar.Instance.SetNote(note);
        return true;
    }

    /// <summary>The run as an autobattle stop sees it, or null without a
    /// run. Never throws.</summary>
    private static AutobattleSnapshot? ReadAutobattleSnapshot()
    {
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            Player? me = LocalContext.GetMe(runState);
            if (runState == null || me == null)
            {
                return null;
            }
            return new AutobattleSnapshot(
                runState.TotalFloor,
                me.Creature?.CurrentHp,
                me.Creature?.MaxHp,
                me.Gold,
                // The bare title: Title appends "+", and the diff folds an
                // upgrade from the flag instead.
                me.Deck.Cards.Select(c => (c.TitleLocString.GetFormattedText(), c.IsUpgraded)).ToList(),
                me.Relics.Select(r => r.Title.GetFormattedText()).ToList(),
                me.PotionSlots.Where(p => p != null).Select(p => p!.Title.GetFormattedText()).ToList());
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Autobattle snapshot: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// `pause_on` (GH #874): stop autoplay on a decision the AI cannot really
    /// make, or one the player listed, and hand it back exactly as F7-off
    /// does. Returns true when it paused. Main thread.
    /// <paramref name="screen"/> is null for combat; <paramref name="handBack"/>
    /// is the advisor's or the mod's "not really a decision" reason.
    /// </summary>
    private bool PauseForPlayer(SimScreenDecision? screen, string? handBack)
    {
        if (!_autoPlay)
        {
            return false;
        }
        IReadOnlyList<string> pauseOn = SimConfig.Instance.PauseOn;
        if (pauseOn.Count == 0)
        {
            return false;
        }
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        string? eventId = CurrentEventId(runState);
        string adviceFor = screen?.AdviceFor ?? "combat_action";
        string? reason = AutoplayPause.Reason(pauseOn, handBack, new[] { adviceFor, screen?.ScreenName, eventId });
        if (reason == null)
        {
            return false;
        }
        string key = PauseKey(screen, adviceFor, eventId, runState);
        if (key == _resumedKey)
        {
            return false;
        }
        _pausedKey = key;
        if (_autobattle)
        {
            // Autobattle holds instead of disarming: the player's move is
            // what resumes it, as at every run-level stop.
            if (key != _autobattleStopKey)
            {
                _autobattleStopKey = key;
                string held = L10n.F("{0}: {1} — your call; the AI carries on after your move.",
                    AutoplayPause.Pretty(eventId ?? adviceFor), reason);
                Logger.Log($"[SimAdvisor] Autobattle held {screen?.ScreenName ?? "combat"}: {reason}");
                SimActionLog.Note(held);
                SimToolbar.Instance.SetNote(held);
            }
            return true;
        }
        SetAutoPlay(false);
        string toast = AutoplayPause.Toast(AutoplayPause.Pretty(eventId ?? adviceFor), reason);
        Logger.Log($"[SimAdvisor] Paused for the player on {screen?.ScreenName ?? "combat"}: {reason}");
        SimActionLog.Note(toast);
        // After ShowAdvice, which set the toolbar note to the advice's own.
        SimToolbar.Instance.SetNote(toast);
        return true;
    }

    /// <summary>
    /// One handed-back decision, however many requests it takes: an event's
    /// pages share the room node and the floor, the crystal sphere's reveals
    /// share their screen. The floor tells apart the long-lived nodes (the
    /// event room, the map) from one room to the next.
    /// </summary>
    private static string PauseKey(SimScreenDecision? screen, string adviceFor, string? eventId, RunState? runState) =>
        $"{adviceFor}|{eventId}|{runState?.TotalFloor}|" +
        (screen?.Screen is { } node && GodotObject.IsInstanceValid(node) ? node.GetInstanceId() : 0UL);

    /// <summary>The current event's id ("NEOW", "CRYSTAL_SPHERE"), or null
    /// outside an event room. Never throws.</summary>
    private static string? CurrentEventId(RunState? runState)
    {
        try
        {
            return runState?.CurrentRoom is EventRoom room ? room.LocalMutableEvent?.Id.Entry : null;
        }
        catch (Exception)
        {
            // Between pages the event synchronizer has no local event yet.
            return null;
        }
    }

    /// <summary>
    /// The co-op hold for this reply, within the round's budget (0 = none).
    /// Single-player and older advisors never set it.
    /// </summary>
    private int AllyWaitMs(SimAdvice advice)
    {
        if (advice.WaitForAllyMs <= 0 || !SimMp.IsMultiplayer)
        {
            return 0;
        }
        int round = CombatManager.Instance.DebugOnlyGetState()?.RoundNumber ?? 0;
        if (round != _allyWaitRound)
        {
            _allyWaitRound = round;
            _allyWaitUsedMs = 0;
        }
        int ms = Math.Min(advice.WaitForAllyMs, AllyWaitBudgetMs - _allyWaitUsedMs);
        if (ms <= 0)
        {
            return 0;
        }
        _allyWaitUsedMs += ms;
        Logger.Log($"[SimAdvisor] Co-op: holding {_lastBestLabel} up to {ms} ms for the teammate ({advice.Note}).");
        return ms;
    }

    private void ScheduleAutoPlay(int extraMs = 0) => ScheduleAutoPlayDelay(0.6 + extraMs / 1000.0);

    private void ScheduleAutoPlayRetry(int delayMs) => ScheduleAutoPlayDelay(delayMs / 1000.0);

    private void ScheduleAutoPlayDelay(double delaySeconds)
    {
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                _autoPlayTimerArmed = false;
                return;
            }
            int gen = ++_autoPlayGen;
            _autoPlayTimerArmed = true;
            // 0.6 s is the "human can read it and press F7 to veto" grace.
            SceneTreeTimer timer = tree.CreateTimer(delaySeconds);
            timer.Connect(SceneTreeTimer.SignalName.Timeout, Callable.From(() =>
            {
                if (gen == _autoPlayGen)
                {
                    _autoPlayTimerArmed = false;
                }
                if (gen == _autoPlayGen && _autoPlay && SimRuntime.Mode == SimMode.Advisor)
                {
                    if (_autobattle)
                    {
                        // The AI plays on: the stop is over, and its chip
                        // with it.
                        _autobattleAutoplayed++;
                        _autobattleStopKey = "";
                        if (_autobattleChipId.Length > 0)
                        {
                            SimCoachChip.Instance.Withdraw(new[] { _autobattleChipId });
                            _autobattleChipId = "";
                        }
                    }
                    ExecuteBestOnce();
                }
            }));
        }
        catch (Exception ex)
        {
            _autoPlayTimerArmed = false;
            Logger.Log($"[SimAdvisor] ScheduleAutoPlay: {ex.Message}");
        }
    }

    // ------------------------------------------------------------------
    // Human actions (main thread, from History.Changed)
    // ------------------------------------------------------------------

    /// <summary>
    /// Combat history length, or -1 when there is no combat to ask. Never
    /// throws: this only feeds the loop guard, and a guard that can crash the
    /// takeover path is worse than one that occasionally reads -1.
    /// </summary>
    private static string MoveLabel(SimBestAction move) =>
        string.IsNullOrEmpty(move.Label) ? move.Action : move.Label;

    private static string RefusalKey(SimBestAction move) =>
        RefusalFallback.Key(move.Action, move.CardIndex, move.TargetIndex, move.AllyIndex, move.Slot);

    private static int CombatHistoryMark()
    {
        try
        {
            // Count() not .Count: Entries is an IEnumerable, so `?.Count` binds
            // the LINQ method group and does not compile.
            IEnumerable<CombatHistoryEntry>? entries = CombatManager.Instance?.History?.Entries;
            if (entries == null)
            {
                return -1;
            }
            if (!SimMp.IsMultiplayer)
            {
                return entries.Count();
            }
            // Co-op: teammates' plays append entries too, which would read as
            // "our action resolved" to every guard keyed on this mark.
            var me = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState())?.Creature;
            return entries.Count(e => e.Actor == me);
        }
        catch (Exception)
        {
            return -1;
        }
    }

    /// <param name="advisorOn">False in Off: write the action log only (no
    /// wire reports, no verdicts, no advice labels).</param>
    private void ReportNewHumanActions(bool advisorOn)
    {
        CombatManager cm = CombatManager.Instance;
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? player = LocalContext.GetMe(runState);
        var playerCreature = player?.Creature;

        List<CombatHistoryEntry> entries = cm.History.Entries.ToList();
        if (SimCombatUndo.Replaying)
        {
            // The undo replay re-plays recorded moves through the normal
            // queue; swallowing them here keeps them out of the wire and
            // the workbench event log (they already happened once).
            _historySeen = entries.Count;
            return;
        }
        if (entries.Count < _historySeen)
        {
            _historySeen = 0; // history was cleared (new combat)
        }

        for (int i = _historySeen; i < entries.Count; i++)
        {
            CombatHistoryEntry entry = entries[i];
            if (!ShouldLog(entry))
            {
                continue;
            }

            string detail = SafeDescription(entry);
            // The log line is for reading (display names, "you"); the advisor
            // keeps getting the raw Description below (human_action).
            CombatEvent ev = CombatEventText.Describe(entry, playerCreature);
            bool byPlayer = playerCreature != null && entry.Actor == playerCreature;
            int act = (runState?.CurrentActIndex ?? -1) + 1;
            int floor = runState?.TotalFloor ?? 0;

            // A card play is LOGGED when it starts and REPORTED (wire) when it
            // finishes. Everything the card does -- the damage, the card
            // Brand exhausts, the Shiv it adds -- lands in the history between
            // the two, so a play row written at the finish came AFTER its own
            // effects, and the frame filed those under the previous step (GH
            // #1015). The wire still keys on the finish: the advisor's mirror
            // replays a play once it has resolved.
            if (entry is CardPlayStartedEntry started)
            {
                CardPlay play = started.CardPlay;
                if (byPlayer && !play.IsAutoPlay && play.PlayIndex == 0)
                {
                    // _aiActionsPending is consumed at the finish, below.
                    bool ai = advisorOn && _aiActionsPending > 0;
                    SimActionLog.Record(new SimActionLogEntry
                    {
                        Actor = ai ? "AI" : "You",
                        Act = act,
                        Floor = floor,
                        DecisionType = "combat",
                        Action = ev.Text,
                        Event = ev,
                        Advice = advisorOn && !ai && _lastBestLabel != null ? $"AI: {_lastBestLabel}" : null,
                    });
                    continue;
                }
                // An auto-play, a replay (Burst / Echo Form) or a teammate's
                // play: commentary under whatever step caused it.
                RecordWorld(ev, act, floor);
                continue;
            }

            if (entry is CardPlayFinishedEntry && !byPlayer)
            {
                continue; // a teammate's play: logged when it started
            }

            bool isOwnAction = byPlayer && entry is CardPlayFinishedEntry or PotionUsedEntry;

            // Everything that is not a decision by us (damage, enemy moves,
            // block, powers, the cards a play exhausts / discards / adds) is
            // world commentary -- the "what happened" half the workbench log
            // shows and this one was missing.
            if (!isOwnAction)
            {
                RecordWorld(ev, act, floor);
                continue;
            }

            // A card play was logged at its start; a potion has no start
            // entry, so it is logged here.
            bool logIt = entry is PotionUsedEntry;

            // Actions enqueued by the takeover path show up in the same
            // history feed; attribute them to the AI. Still reported on the
            // wire (the workbench event log was full of unlabeled combat
            // steps because AI plays sent nothing), just marked as the AI's.
            if (advisorOn && _aiActionsPending > 0)
            {
                _aiActionsPending--;
                if (logIt)
                {
                    SimActionLog.Record(new SimActionLogEntry
                    {
                        Actor = "AI",
                        Act = act,
                        Floor = floor,
                        DecisionType = "combat",
                        Action = ev.Text,
                        Event = ev,
                    });
                }
                SendHumanAction("ai_play", $"AI: {detail}", PlayOf(entry), DrinkOf(entry));
                continue;
            }

            if (logIt)
            {
                SimActionLog.Record(new SimActionLogEntry
                {
                    Actor = "You",
                    Act = act,
                    Floor = floor,
                    DecisionType = "combat",
                    Action = ev.Text,
                    Event = ev,
                    Advice = advisorOn && _lastBestLabel != null ? $"AI: {_lastBestLabel}" : null,
                });
            }
            if (!advisorOn)
            {
                continue;
            }

            // The verdict word over the hand and the fight score (SimMoveFeedback).
            CardPlay? humanPlay = PlayOf(entry);
            Callable.From(() => SimMoveFeedback.Instance.OnHumanPlay(humanPlay?.Card, TargetIndexOf(humanPlay))).CallDeferred();
            SendHumanAction("card_play", detail, PlayOf(entry), DrinkOf(entry));
        }
        _historySeen = entries.Count;
    }

    /// <summary>One line of combat commentary (not a decision) in the action
    /// log.</summary>
    private static void RecordWorld(CombatEvent ev, int act, int floor)
    {
        SimActionLog.Record(new SimActionLogEntry
        {
            Actor = "game",
            Act = act,
            Floor = floor,
            DecisionType = "",
            Action = ev.Text,
            Event = ev,
        });
    }

    /// <summary>One in-combat action report on the wire (fire-and-forget) --
    /// human plays as ``card_play``, takeover plays as ``ai_play``.
    ///
    /// <para>When the action was a card play, it also carries the MACHINE
    /// form: <c>card</c> (<c>id</c> + <c>upgraded</c>) and <c>target_index</c>
    /// in <see cref="SimCombatHandler.ResolveTarget"/>'s frame (the full
    /// <c>Enemies</c> list, same order the combat payload uses). <c>detail</c>
    /// alone is a display string ("Bash -> Cultist"), which is not enough for
    /// a client to REPLAY the action -- and replaying is what lets the
    /// advisor keep an engine mirror in step with the fight. Without it the
    /// advisor could only re-seed from each new board, so it predicted
    /// nothing and every ordinary change read as a divergence: 2232 desyncs
    /// over 540 decisions on live run 001-ironclad-a8-0824-1939, 42x the
    /// autopilot's rate. Additive: a client that ignores the new fields sees
    /// exactly the old message.</para></summary>
    private void SendHumanAction(
        string action, string detail, CardPlay? play = null, PotionUsedEntry? drink = null)
    {
        (string? adviceId, long positionId, bool peeked) = TakeCombatCorrelation();
        var msg = new Dictionary<string, object?>
        {
            ["type"] = "human_action",
            ["state_id"] = _inflightStateId >= 0 ? _inflightStateId : null,
            ["decision_type"] = "combat_action",
            ["action"] = action,
            ["detail"] = detail,
            // v5: the advice rendered for exactly this position, or null.
            ["advice_request_id"] = adviceId,
            ["position_id"] = positionId,
            ["peeked"] = peeked,
            ["card"] = play?.Card == null
                ? null
                : new Dictionary<string, object?>
                {
                    ["id"] = play.Card.Id.Entry,
                    ["upgraded"] = play.Card.CurrentUpgradeLevel > 0,
                },
            // No `upgraded` twin: a potion has no upgrade state, so the id
            // alone identifies it. Two belt slots holding the same potion are
            // interchangeable, which is why no slot is sent either -- the
            // client locates it by identity in its OWN belt, the same way it
            // locates a card in its own hand, so the two sides never have to
            // agree on belt order.
            ["potion"] = drink?.Potion == null
                ? null
                : new Dictionary<string, object?> { ["id"] = drink.Potion.Id.Entry },
            ["target_index"] = drink != null ? PotionTargetIndexOf(drink) : TargetIndexOf(play),
        };
        // An AnyAlly card played, or a potion thrown, at a teammate: which one
        // (GH #1017), as the advisor's own actions name it. Absent otherwise,
        // so older advisors and every other action see the old message.
        int? ally = drink == null ? AllyIndexOf(play) : PotionAllyIndexOf(drink);
        if (ally != null)
            msg["ally_index"] = ally;
        SendHumanActionMessage(msg);
    }

    private static void SendHumanActionMessage(Dictionary<string, object?> msg)
    {
#if SPIRE_MP_M1
        if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            return;
        }
#endif
        try
        {
            BridgeServer.Instance.SendState(JsonSerializer.Serialize(msg));
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not send human_action: {ex.Message}");
        }
    }

    // ------------------------------------------------------------------
    // v5 coach capture: correlation, end turn, non-combat choices
    // ------------------------------------------------------------------

    /// <summary>`capabilities` this mod build advertises on every
    /// advice_request (PROTOCOL.md section 5): coach 2 = chips plus the v5.1
    /// recap / autopsy records.</summary>
    private static Dictionary<string, object> ModCapabilities() => new() { ["coach"] = 2 };

    /// <summary>`language` on the player's advice_request (PROTOCOL.md
    /// v5.4): "zh" while the mod shows Chinese (<see cref="L10n.IsZh"/>), so
    /// the advisor's notes, labels and coach records come back in Chinese;
    /// absent (English) otherwise, so an English game sends exactly what it
    /// did before.</summary>
    private static void AddLanguage(Dictionary<string, object> payload)
    {
        if (L10n.IsZh)
        {
            payload["language"] = "zh";
        }
    }

    /// <summary>The run's choice synchronizer <see cref="WatchPlayerChoices"/>
    /// listens to; a new run brings a new one.</summary>
    private static PlayerChoiceSynchronizer? _choiceSync;

    /// <summary>
    /// Log every player's mid-combat choice onto the combat log
    /// (<see cref="SimCombatLog.RecordChoice"/>): the synchronizer raises
    /// `PlayerChoiceReceived` for our picks and for each teammate's as they
    /// arrive, so a recorded co-op fight can replay them. Subscribes once per
    /// run (the old run's synchronizer goes with it). Called before every
    /// drain; never throws.
    /// </summary>
    private static void WatchPlayerChoices()
    {
        try
        {
            PlayerChoiceSynchronizer? sync = RunManager.Instance?.PlayerChoiceSynchronizer;
            if (sync == null || ReferenceEquals(sync, _choiceSync))
            {
                return;
            }
            _choiceSync = sync;
            sync.PlayerChoiceReceived += (player, choiceId, result) =>
            {
                var cards = new List<Dictionary<string, object?>>();
                try
                {
                    foreach (CardModel c in result.canonicalCards ?? new())
                    {
                        cards.Add(SimCombatLog.ChoiceCard(c.Id.Entry, c.IsUpgraded));
                    }
                    foreach (var c in result.combatCards ?? new())
                    {
                        CardModel? card = c.ToCardModelOrNull();
                        cards.Add(SimCombatLog.ChoiceCard(card?.Id.Entry, card?.IsUpgraded ?? false));
                    }
                    foreach (var c in result.deckCards ?? new())
                    {
                        CardModel card = c.ToCardModel(player);
                        cards.Add(SimCombatLog.ChoiceCard(card.Id.Entry, card.IsUpgraded));
                    }
                    foreach (var c in result.mutableCards ?? new())
                    {
                        cards.Add(SimCombatLog.ChoiceCard(c.Id?.Entry, c.CurrentUpgradeLevel > 0));
                    }
                }
                catch (Exception ex)
                {
                    Logger.Log($"[SimAdvisor] Could not read a player choice's cards: {ex.Message}");
                }
                var invariant = System.Globalization.CultureInfo.InvariantCulture;
                SimCombatLog.RecordChoice(
                    player.NetId.ToString(invariant),
                    choiceId,
                    result.type.ToString(),
                    cards,
                    result.indexes?.ToList(),
                    result.playerId?.ToString(invariant));
            };
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not watch player choices: {ex.Message}");
        }
    }

    /// <summary>
    /// An inbound `coach` record (BridgeServer.CoachReceived, socket thread):
    /// parse here, render on the main thread. A withdrawal hides the chips it
    /// names; anything else goes through CoachChipText, which returns nothing
    /// for good turns unless the player asked for a check mark. A turn chip
    /// that arrives once the NEXT player turn is already under way is late
    /// and is dropped -- never show a late chip.
    /// </summary>
    private void OnCoachReceived(JsonElement record)
    {
        System.Text.Json.Nodes.JsonObject? rec;
        try
        {
            rec = System.Text.Json.Nodes.JsonNode.Parse(record.GetRawText()) as System.Text.Json.Nodes.JsonObject;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Bad coach record: {ex.Message}");
            return;
        }
        if (rec == null)
        {
            return;
        }
        RunOnMainThread(() =>
        {
            if (SimRuntime.Mode != SimMode.Advisor)
            {
                return;
            }
            string kind = rec["kind"]?.GetValueKind() == JsonValueKind.String ? rec["kind"]!.GetValue<string>() : "";
            if (kind == "withdraw")
            {
                List<string> ids = rec["ids"] is System.Text.Json.Nodes.JsonArray arr
                    ? arr.Where(n => n?.GetValueKind() == JsonValueKind.String).Select(n => n!.GetValue<string>()).ToList()
                    : new List<string>();
                SimCoachChip.Instance.Withdraw(ids);
                SimCoachPanel.Instance.Withdraw(ids);
                return;
            }
            if (kind == "recap" && _autobattle)
            {
                // The AI fought it; the next stop's chip carries the HP.
                Logger.Log("[SimAdvisor] Coach recap not shown: autobattle played the fight.");
                return;
            }
            if (kind is "recap" or "autopsy")
            {
                PanelText? panel = CoachPanelText.Format(rec);
                if (panel != null)
                {
                    Logger.Log($"[SimAdvisor] Coach {kind}: {panel.Title} | {panel.Summary} | {panel.Sections.Count} section(s)");
                    SimCoachPanel.Instance.Show(panel);
                }
                return;
            }
            bool inCombat = CombatManager.Instance.IsInProgress;
            if (kind == "turn" && inCombat && IsLateTurnRecord(rec))
            {
                Logger.Log("[SimAdvisor] Coach: turn record arrived after the next turn started; not shown.");
                return;
            }
            // Autobattle is a drill on exactly these choices, so its verdict
            // shows a match too, as the workbench's does.
            bool showGood = SpireMentorModConfig.CoachShowGoodTurns || (_autobattle && kind == "choice");
            ChipText? text = CoachChipText.Format(rec, showGood);
            if (text == null)
            {
                return;
            }
            Logger.Log($"[SimAdvisor] Coach chip: {text.Title} | {string.Join(" | ", text.Lines)}");
            SimCoachChip.Instance.Show(text, inCombat);
        });
    }

    /// <summary>The record grades turn N while the player is already in the
    /// play phase of a later turn.</summary>
    private static bool IsLateTurnRecord(System.Text.Json.Nodes.JsonObject rec)
    {
        try
        {
            if (rec["turn"] is not System.Text.Json.Nodes.JsonValue tv || !tv.TryGetValue(out int turn))
            {
                return false;
            }
            if (CombatManager.Instance.IsEnemyTurnStarted)
            {
                return false;
            }
            Player? me = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
            int now = me?.PlayerCombatState?.TurnNumber ?? 0;
            return now > turn;
        }
        catch (Exception)
        {
            return false;
        }
    }

    /// <summary>`capabilities.coach` of a reply (top level, next to `advice`,
    /// as the advisor sends it; `advice.capabilities` is accepted too), 0 when
    /// absent or not an integer.</summary>
    private static int CoachCapabilityOf(JsonElement root)
    {
        JsonElement caps = default;
        bool found = root.TryGetProperty("capabilities", out caps) ||
                     (root.TryGetProperty("advice", out JsonElement advice) &&
                      advice.ValueKind == JsonValueKind.Object &&
                      advice.TryGetProperty("capabilities", out caps));
        if (found &&
            caps.ValueKind == JsonValueKind.Object &&
            caps.TryGetProperty("coach", out JsonElement coach) &&
            coach.ValueKind == JsonValueKind.Number &&
            coach.TryGetInt32(out int level))
        {
            return Math.Max(0, level);
        }
        return 0;
    }

    private void ClearActedFrom()
    {
        _actedFromRequestId = null;
        _actedFromStateId = -1;
        _actedFromPeeked = false;
    }

    private void ForgetShownAdvice()
    {
        _shownRequestId = null;
        _shownStateId = -1;
        _shownPeeked = false;
        ClearActedFrom();
    }

    /// <summary>
    /// The advice a combat action is graded against: the slot of the position
    /// the player just left, else the one still on screen (an action reported
    /// before anything rescheduled), else none. Consumes the left slot, so one
    /// advice grades one action. <c>position_id</c> is that advice's state id;
    /// without advice it is a fresh id that matches no advice by construction.
    /// </summary>
    private (string? adviceId, long positionId, bool peeked) TakeCombatCorrelation()
    {
        string? id = null;
        long stateId = -1;
        bool peeked = false;
        if (_actedFromRequestId != null && _actedFromIsCombat)
        {
            id = _actedFromRequestId;
            stateId = _actedFromStateId;
            peeked = _actedFromPeeked;
        }
        else if (_shownRequestId != null && _shownIsCombat)
        {
            id = _shownRequestId;
            stateId = _shownStateId;
            peeked = _shownPeeked;
        }
        ClearActedFrom();
        if (id == null || stateId < 0)
        {
            return (null, SimProtocolHelpers.NextStateId(), false);
        }
        return (id, stateId, peeked);
    }

    /// <summary>
    /// PlayerCmd.EndTurn prefix (HumanEndTurnPatch). Only the human's end
    /// turn counts: the end-turn button's EndPlayerTurnAction is the one
    /// caller passing canBackOut: true (EndPlayerTurnAction.cs:40, both
    /// v0.107.1 and v0.111.0); card effects (Void Form), a dead player and
    /// every mod path pass false, and the mod's own calls also run under
    /// <see cref="SuppressEndTurnReport"/>. The undo replay re-enqueues
    /// recorded end turns, so it is excluded too.
    /// </summary>
    public static void OnEndTurnRequested(Player player, bool canBackOut)
    {
        try
        {
            if (SuppressEndTurnReport || !canBackOut || SimCombatUndo.Replaying ||
                SimRuntime.Mode != SimMode.Advisor || !LocalContext.IsMe(player))
            {
                return;
            }
            if (_aiEndTurnQueued)
            {
                _aiEndTurnQueued = false;
                return;
            }
            HumanEndTurnPending = true;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] OnEndTurnRequested: {ex.Message}");
        }
    }

    /// <summary>Every PlayerCmd.EndTurn the mod itself issues goes through
    /// here, so the end-turn capture never reports it as the human's.</summary>
    internal static void EndTurnAsAi(Player player)
    {
        if (SimMp.IsMultiplayer)
        {
            // PlayerCmd.EndTurn only marks this machine ready; the other
            // players never hear of it and the turn never ends. The end-turn
            // button's path (NEndTurnButton) goes through the synced queue.
            // Once: a re-ask before the action runs would queue a second one,
            // which reaches the prefix after the marker is spent.
            if (_aiEndTurnQueued || player.PlayerCombatState is not { } combatState ||
                CombatManager.Instance.IsPlayerReadyToEndTurn(player))
            {
                return;
            }
            _aiEndTurnQueued = true;
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                new EndPlayerTurnAction(player, combatState.TurnNumber));
            return;
        }
        bool was = SuppressEndTurnReport;
        SuppressEndTurnReport = true;
        try
        {
            PlayerCmd.EndTurn(player, canBackOut: false);
        }
        finally
        {
            SuppressEndTurnReport = was;
        }
    }

    /// <summary>The human's end turn, once the enemy side has started. Sent
    /// only to an advisor that advertised coach support: an older advisor's
    /// mirror DROPS on any card-less combat action.</summary>
    private void SendEndTurn()
    {
        if (AdvisorCoachCapability < 1 || SimCombatUndo.Replaying)
        {
            ClearActedFrom();
            return;
        }
        (string? adviceId, long positionId, bool peeked) = TakeCombatCorrelation();
        SendHumanActionMessage(new Dictionary<string, object?>
        {
            ["type"] = "human_action",
            ["state_id"] = null,
            ["decision_type"] = "combat_action",
            ["action"] = "end_turn",
            ["detail"] = "end turn",
            ["advice_request_id"] = adviceId,
            ["position_id"] = positionId,
            ["peeked"] = peeked,
            ["card"] = null,
            ["potion"] = null,
            ["target_index"] = null,
        });
    }

    /// <summary>
    /// One non-combat pick (SimChoiceCapture): <paramref name="index"/> in the
    /// advice's option index space, null for a skip. Gated like the end turn.
    /// </summary>
    internal void SendChoice(
        string decisionType, int? index, string label, string? adviceRequestId, long adviceStateId, bool peeked)
    {
        if (SimRuntime.Mode != SimMode.Advisor || AdvisorCoachCapability < 1 || SimCombatUndo.Replaying)
        {
            return;
        }
        bool hasAdvice = adviceRequestId != null && adviceStateId >= 0;
        Logger.Log($"[SimAdvisor] Human pick on {decisionType}: {(index?.ToString() ?? "skip")} '{label}'" +
                   $" (advice {adviceRequestId ?? "none"})");
        SendHumanActionMessage(new Dictionary<string, object?>
        {
            ["type"] = "human_action",
            ["state_id"] = null,
            ["decision_type"] = decisionType,
            ["action"] = index == null ? "skip" : "choose",
            ["detail"] = label,
            ["advice_request_id"] = hasAdvice ? adviceRequestId : null,
            ["position_id"] = hasAdvice ? adviceStateId : SimProtocolHelpers.NextStateId(),
            ["peeked"] = hasAdvice && peeked,
            ["choice"] = new Dictionary<string, object?> { ["index"] = index, ["label"] = label },
        });
    }

    /// <summary>The `CardPlay` behind a history entry, when it was a card
    /// play. A potion use returns null here and carries its own machine form
    /// through <see cref="DrinkOf"/> instead.</summary>
    private static CardPlay? PlayOf(CombatHistoryEntry entry) =>
        entry is CardPlayFinishedEntry finished ? finished.CardPlay : null;

    /// <summary>The `PotionUsedEntry` behind a history entry, when it was a
    /// drink.
    ///
    /// <para>This used to return nothing at all: a potion use was reported
    /// with `card` null, which the advisor correctly read as "a real board
    /// change I cannot replay" and answered by dropping its mirror. Honest,
    /// but expensive -- every fight in which anything was drunk lost its
    /// mirror at that moment, and with it every searched decision for the rest
    /// of the fight. The engine models the drink as a first-class action
    /// (`Action::DrinkPotion`), so the id is all a client needs to follow
    /// it.</para></summary>
    private static PotionUsedEntry? DrinkOf(CombatHistoryEntry entry) =>
        entry as PotionUsedEntry;

    /// <summary>The played card's target as an index into the full
    /// <c>Enemies</c> list, or null when the card took no target.
    ///
    /// <para>Deliberately the SAME frame <see cref="SimCombatHandler.
    /// ResolveTarget"/> reads, not the hittable-only list: a corpse keeps its
    /// slot there, so the index stays stable across a kill within the same
    /// board. Null on any lookup failure, which the client must treat as "not
    /// replayable" rather than "untargeted".</para></summary>
    private static int? TargetIndexOf(CardPlay? play)
    {
        try
        {
            Creature? target = play?.Target;
            if (target == null)
            {
                return null;
            }
            List<Creature>? enemies = play?.Card?.CombatState?.Enemies?.ToList();
            int idx = enemies?.IndexOf(target) ?? -1;
            return idx >= 0 ? idx : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>The played card's target as an index into the board's
    /// <c>allies[]</c> (<see cref="AllyIndexOfTarget"/>) when it is a
    /// teammate, else null. Null too with fewer than two living teammates:
    /// the engine then has one untargeted play for the card (it offers
    /// <c>PlayCardAtAlly</c> only with two or more), and two-player messages
    /// stay as they were.</summary>
    private static int? AllyIndexOf(CardPlay? play)
    {
        try
        {
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            Player? me = LocalContext.GetMe(runState);
            if (runState == null || me == null ||
                runState.Players.Count(p => !ReferenceEquals(p, me) && (p.Creature?.IsAlive ?? false)) < 2)
            {
                return null;
            }
            return AllyIndexOfTarget(play?.Target);
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>A potion thrown at a teammate: their index into the board's
    /// <c>allies[]</c>, else null (drunk, at an enemy, or untargeted). A throw
    /// is a choice even with one teammate, so no living-count rule here
    /// (GH #1017; the engine's <c>DrinkPotionAtAlly</c>).</summary>
    private static int? PotionAllyIndexOf(PotionUsedEntry drink)
    {
        try
        {
            return AllyIndexOfTarget(drink.Target);
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary><paramref name="target"/>'s index into the board's
    /// <c>allies[]</c> (<see cref="TeammateTargetPick.AllyIndex"/>) when it is
    /// another player, else null. Only our own actions are reported, so "us"
    /// is the local player (not a card's owner, which The Ball changes after
    /// its play).</summary>
    private static int? AllyIndexOfTarget(Creature? target)
    {
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        if (target == null || !target.IsPlayer || runState == null || me == null)
        {
            return null;
        }
        var players = runState.Players.ToList();
        int idx = players.FindIndex(p => ReferenceEquals(p.Creature, target));
        var isMe = players.Select(p => ReferenceEquals(p, me)).ToList();
        int ally = TeammateTargetPick.AllyIndex(isMe, idx);
        return ally >= 0 ? ally : null;
    }

    /// <summary>The drink's target as an index into the full <c>Enemies</c>
    /// list, in the same frame <see cref="TargetIndexOf"/> uses, or null when
    /// the potion took no target.
    ///
    /// <para>Advisory only: the engine resolves a null potion target to the
    /// first alive enemy exactly as C# `RunSimulator.DoUsePotion` does, and no
    /// potion that opens a card-select is single-enemy targeted. Sent anyway
    /// so a targeted drink (FirePotion) is followed against the enemy it
    /// actually hit rather than the default.</para></summary>
    private static int? PotionTargetIndexOf(PotionUsedEntry drink)
    {
        try
        {
            Creature? target = drink.Target;
            if (target == null)
            {
                return null;
            }
            List<Creature>? enemies =
                drink.Potion?.Owner?.Creature?.CombatState?.Enemies?.ToList();
            int idx = enemies?.IndexOf(target) ?? -1;
            return idx >= 0 ? idx : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// Which history entries reach the action log. Every entry already
    /// renders itself (`CombatHistoryEntry.Description`), so this is purely a
    /// noise filter: card draw / discard / energy spend fire several times
    /// per turn and say nothing about what happened.
    /// </summary>
    private static bool ShouldLog(CombatHistoryEntry entry) => entry switch
    {
        CardDrawnEntry => false,
        // Not filtered: a discard / exhaust is the card a play CHOSE (Brand,
        // Survivor, True Grit), which the play row does not say (GH #1015).
        // The end-of-turn hand flush records no discard entries.
        EnergySpentEntry => false,
        // Not filtered either: a play's log row is written at its start, so
        // its effects follow it (see ReportNewHumanActions).
        CreatureAttackedEntry => false, // its DamageReceived entries say who took what
        _ => true,
    };

    private static string SafeDescription(CombatHistoryEntry entry)
    {
        // The getter itself dereferences null for a potion drunk on yourself;
        // on Linux no catch survives that (SimCombatLog.DescriptionIsSafe).
        if (!SimCombatLog.DescriptionIsSafe(entry))
        {
            return entry.GetType().Name;
        }
        try
        {
            return entry.Description;
        }
        catch
        {
            return entry.GetType().Name;
        }
    }

    // ------------------------------------------------------------------

    private static void RunOnMainThread(Action action)
    {
        try
        {
            if (NGame.IsMainThread())
            {
                Guarded(action);
            }
            else
            {
                Callable.From(() => Guarded(action)).CallDeferred();
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Dispatch failed: {ex.Message}");
        }
    }

    private static void Guarded(Action action)
    {
        try
        {
            action();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Ignoring error (never breaks gameplay): {ex.Message}");
        }
    }
}

/// <summary>
/// The cards a choose-a-card screen offers (a Skill Potion, Discovery), for
/// the combat log (<see cref="SimCombatLog.RecordOffer"/>). Runs on every
/// peer, for our screens and each teammate's. Target, identical in both
/// supported builds: <c>CardSelectCmd.FromChooseACardScreen(PlayerChoiceContext
/// context, IReadOnlyList&lt;CardModel&gt; cards, Player player, bool canSkip)</c>.
/// </summary>
[HarmonyLib.HarmonyPatch(typeof(CardSelectCmd), nameof(CardSelectCmd.FromChooseACardScreen))]
public static class ChooseACardOfferPatch
{
    [HarmonyLib.HarmonyPrefix]
    static void Prefix(IReadOnlyList<CardModel> cards, Player player)
    {
        try
        {
            SimCombatLog.RecordOffer(
                player.NetId.ToString(System.Globalization.CultureInfo.InvariantCulture),
                cards.Select(c => SimCombatLog.ChoiceCard(c.Id.Entry, c.IsUpgraded)).ToList());
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimAdvisor] Could not log a card offer: {ex.Message}");
        }
    }
}

// ---------------------------------------------------------------------------
// CombatEventText: combat-history entries as action-log lines.
//
// Lives in this file (its only caller) on purpose: the public export ratchets
// references to the game's namespaces (release/export_unit.py, content-marker
// baseline), and these types need exactly the ones SimAdvisor already imports.
// ---------------------------------------------------------------------------
// One combat-history entry as the workbench's combat-log
// display row (sts2-pycli/python/workbench/combatlog.py `display_row`: kind,
// verb, actor / target with their sides, amount, noun), with the game's
// display names ("Jaw Worm", "Strike", "Weak") instead of the debug
// Description's ids ("IRONCLAD played STRIKE_IRONCLAD targeting JAW_WORM").
//
// Display only: the action log (in-game it shows `Text`; the frame's log
// renders the row with the workbench's own LogLine, so a hit reads the same
// in both). The advisor still gets the raw Description in `human_action`.

internal sealed class CombatEvent
{
    /// <summary>The plain sentence (in-game log, and LogLine's fallback).</summary>
    public string Text = "";

    /// <summary>The workbench row kind: "damage" | "block" | "power" |
    /// "monster_move" | "potion" | "card_play" | "card_auto_played" |
    /// "card_replayed" | "card_exhausted" | "card_discarded" |
    /// "card_generated" | "other". The frame's net view keeps the card_*
    /// ones besides card_play (turnLedgerState.ts `keptInNet`).</summary>
    public string Kind = "other";

    public string? Verb;
    public string? Actor;
    public string? ActorSide;
    public string? Target;
    public string? TargetSide;
    public int? Amount;
    public string? Noun;

    /// <summary>Whose turn it was ("player" | "enemy"), from the entry's own
    /// CurrentSide; null when the game would not say. Not the actor's side:
    /// Thorns, Curl Up or a Strength-on-hit monster reacting to your Strike
    /// is an enemy actor on YOUR turn.</summary>
    public string? Side;

    /// <summary>Damage: the receiver died.</summary>
    public bool Killed;
}

internal static class CombatEventText
{
    public static CombatEvent Describe(CombatHistoryEntry entry, Creature? me)
    {
        CombatEvent ev = DescribeEntry(entry, me);
        ev.Side = TurnSide(entry);
        return ev;
    }

    // CombatHistoryEntry.CurrentSide is private in v0.107.1 and v0.111.0
    // (public in v0.103.2; see the decompiled CombatHistoryEntry.cs). The
    // constructor sets it, so it is the turn the event happened on, not the
    // turn we read it on.
    private static readonly PropertyInfo? CurrentSideProp =
        typeof(CombatHistoryEntry).GetProperty(
            "CurrentSide", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static string? TurnSide(CombatHistoryEntry entry)
    {
        try
        {
            return CurrentSideProp?.GetValue(entry) is CombatSide side
                ? side == CombatSide.Player ? "player" : "enemy"
                : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    private static CombatEvent DescribeEntry(CombatHistoryEntry entry, Creature? me)
    {
        try
        {
            return entry switch
            {
                CardPlayStartedEntry e => Play(e.CardPlay, e.Actor, me),
                CardPlayFinishedEntry e => Play(e.CardPlay, e.Actor, me),
                CardExhaustedEntry e => CardMoved(e.Card, e.Actor, "card_exhausted", "exhausted"),
                CardDiscardedEntry e => CardMoved(e.Card, e.Actor, "card_discarded", "discarded"),
                CardGeneratedEntry e => CardMoved(e.Card, e.Actor, "card_generated", "gained"),
                PotionUsedEntry e => Potion(e, me),
                DamageReceivedEntry e => Damage(e),
                BlockGainedEntry e => Block(e),
                PowerReceivedEntry e => Power(e),
                MonsterPerformedMoveEntry e => Move(e),
                _ when !SimCombatLog.DescriptionIsSafe(entry) => new CombatEvent { Text = entry.GetType().Name },
                _ => new CombatEvent { Text = Pretty(entry.Description) },
            };
        }
        catch (Exception)
        {
            return new CombatEvent { Text = entry.GetType().Name };
        }
    }

    private static CombatEvent Play(CardPlay play, Creature? actor, Creature? me)
    {
        string card = play.Card.Title;
        Creature? target = play.Target;
        string onTarget = target == null ? "" : $" → {Name(target)}";
        if (play.IsAutoPlay)
        {
            // The engine played it (Havoc, Stampede, Mayhem, ...): never the
            // card the step label names, so the row is what shows it (#1155).
            return new CombatEvent
            {
                Kind = "card_auto_played",
                Verb = "auto-played",
                Actor = Name(actor),
                ActorSide = SideOf(actor),
                Target = target == null ? null : Name(target),
                TargetSide = target == null ? null : SideOf(target),
                Noun = card,
                Text = L10n.F("{0} auto-played {1}{2}.", Name(actor), card, onTarget),
            };
        }
        if (play.PlayIndex > 0)
        {
            // A replay of the same card (Burst, Echo Form, Duplication): the
            // decision row already names it.
            return new CombatEvent
            {
                Kind = "card_replayed",
                Verb = "played",
                Actor = Name(actor),
                ActorSide = SideOf(actor),
                Noun = card,
                Text = L10n.F("{0} played {1} again{2}.", Name(actor), card, onTarget),
            };
        }
        bool mine = me != null && actor == me;
        return new CombatEvent
        {
            Kind = "card_play",
            Verb = "played",
            Actor = Name(actor),
            ActorSide = SideOf(actor),
            Target = target == null ? null : Name(target),
            TargetSide = target == null ? null : SideOf(target),
            Noun = card,
            // Yours is a decision row: its label, in the advice's own shape.
            Text = mine ? card + onTarget : L10n.F("{0} played {1}{2}", Name(actor), card, onTarget),
        };
    }

    /// <summary>A card a play (or a power) moved: Brand's exhaust pick,
    /// Survivor's discard, an added Shiv. The step label names only the card
    /// played, so this row is the one that says WHICH card (GH #1015).</summary>
    private static CombatEvent CardMoved(CardModel card, Creature? actor, string kind, string verb)
    {
        string name = card.Title;
        return new CombatEvent
        {
            Kind = kind,
            Verb = verb,
            Actor = Name(actor),
            ActorSide = SideOf(actor),
            Noun = name,
            Text = verb switch
            {
                "exhausted" => L10n.F("{0} exhausted {1}.", Name(actor), name),
                "discarded" => L10n.F("{0} discarded {1}.", Name(actor), name),
                "gained" => L10n.F("{0} gained {1}.", Name(actor), name),
                _ => $"{Name(actor)} {verb} {name}.",
            },
        };
    }

    private static CombatEvent Potion(PotionUsedEntry e, Creature? me)
    {
        string potion = e.Potion.Title.GetFormattedText();
        string onTarget = e.Target == null ? "" : $" → {Name(e.Target)}";
        bool mine = me != null && e.Actor == me;
        return new CombatEvent
        {
            Kind = "potion",
            Verb = "drank",
            Actor = Name(e.Actor),
            ActorSide = SideOf(e.Actor),
            Noun = potion,
            Text = mine ? potion + onTarget : L10n.F("{0} drank {1}.", Name(e.Actor), potion),
        };
    }

    private static CombatEvent Damage(DamageReceivedEntry e)
    {
        int dmg = e.Result.UnblockedDamage;
        string target = Name(e.Receiver);
        string? dealer = e.Dealer == null ? null : Name(e.Dealer);
        return new CombatEvent
        {
            Kind = "damage",
            Verb = dealer == null ? "took" : "dealt",
            Actor = dealer,
            ActorSide = e.Dealer == null ? null : SideOf(e.Dealer),
            Target = target,
            TargetSide = SideOf(e.Receiver),
            Amount = dmg,
            Killed = e.Result.WasTargetKilled,
            Text = dealer == null
                ? L10n.F("{0} took {1} damage.", target, dmg)
                : L10n.F("{0} dealt {1} damage to {2}.", dealer, dmg, target),
        };
    }

    private static CombatEvent Block(BlockGainedEntry e)
    {
        string actor = Name(e.Receiver);
        return new CombatEvent
        {
            Kind = "block",
            Verb = "gained",
            Actor = actor,
            ActorSide = SideOf(e.Receiver),
            Amount = e.Amount,
            Noun = "Block",
            Text = L10n.F("{0} gained {1} Block.", actor, e.Amount),
        };
    }

    private static CombatEvent Power(PowerReceivedEntry e)
    {
        string power = e.Power.Title.GetFormattedText();
        int amount = (int)e.Amount;
        string target = Name(e.Actor);
        string? applier = e.Applier == null ? null : Name(e.Applier);
        return new CombatEvent
        {
            Kind = "power",
            Verb = applier == null ? "gained" : "applied",
            Actor = applier ?? target,
            ActorSide = SideOf(e.Applier ?? e.Actor),
            Target = target,
            TargetSide = SideOf(e.Actor),
            Amount = amount,
            Noun = power,
            Text = applier == null
                ? L10n.F("{0} gained {1} {2}.", target, amount, power)
                : L10n.F("{0} applied {1} {2} to {3}.", applier, amount, power, target),
        };
    }

    private static CombatEvent Move(MonsterPerformedMoveEntry e)
    {
        string monster = e.Monster.Title.GetFormattedText() + TagSuffix(e.Actor);
        string move = MoveName(e.Move.Id);
        return new CombatEvent
        {
            Kind = "monster_move",
            Verb = "used",
            Actor = monster,
            ActorSide = "enemy",
            Noun = move,
            Text = L10n.F("{0} used {1}.", monster, move),
        };
    }

    private static string SideOf(Creature? c) => c != null && c.IsEnemy ? "enemy" : "player";

    /// <summary>The display name, with the "#k" the advisor and the HUD give
    /// an enemy that shares its name ("Two-Tailed Rat #2"), so the log says
    /// which rat was hit and a play matches the advice's label.</summary>
    private static string Name(Creature? c) => BareName(c) + TagSuffix(c);

    private static string BareName(Creature? c)
    {
        if (c == null)
        {
            return "?";
        }
        try
        {
            return c.Name;
        }
        catch (Exception)
        {
            return "?";
        }
    }

    /// <summary>" #k" for an enemy sharing its name, numbered over the combat's
    /// enemy list as EnemyTagText numbers it. The creature itself counts even
    /// when dead: the entry for the Strike that killed rat #2 is read after
    /// the kill, but the advice named that rat while it was alive.</summary>
    private static string TagSuffix(Creature? c)
    {
        if (c == null || !c.IsEnemy)
        {
            return "";
        }
        try
        {
            IReadOnlyList<Creature>? enemies = CombatManager.Instance?.DebugOnlyGetState()?.Enemies;
            if (enemies == null || enemies.Count < 2)
            {
                return "";
            }
            var names = new List<string?>(enemies.Count);
            int at = -1;
            for (int i = 0; i < enemies.Count; i++)
            {
                Creature e = enemies[i];
                if (e == c)
                {
                    at = i;
                }
                bool counted;
                try { counted = e == c || e.IsAlive; } catch (Exception) { counted = true; }
                names.Add(counted ? BareName(e) : null);
            }
            string? tag = at < 0 ? null : EnemyTagText.Tags(names)[at];
            return tag == null ? "" : " " + tag;
        }
        catch (Exception)
        {
            return "";
        }
    }

    /// <summary>Moves have no display title on this path: the id, prettified
    /// as the workbench does ("OIL_SPRAY_MOVE" -> "Oil Spray"; the "_MOVE"
    /// most ids end in says nothing).</summary>
    internal static string MoveName(string id)
    {
        string s = id ?? "";
        if (s.EndsWith("_MOVE", StringComparison.Ordinal))
        {
            s = s[..^5];
        }
        return Pretty(s);
    }

    /// <summary>"CHOMP" / "STRIKE_IRONCLAD" -> "Chomp" / "Strike Ironclad".
    /// Text that is not an all-caps id comes back as is.</summary>
    internal static string Pretty(string id)
    {
        if (string.IsNullOrEmpty(id) || id != id.ToUpperInvariant() || id.Contains(' '))
        {
            return id;
        }
        string[] words = id.Replace('-', '_').ToLowerInvariant().Split('_', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < words.Length; i++)
        {
            words[i] = char.ToUpperInvariant(words[i][0]) + words[i][1..];
        }
        return string.Join(' ', words);
    }
}
