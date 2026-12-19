// MpSyncObserverPatches.cs -- read-only Harmony instrumentation, fair-play comm gating,
// room-exit skip cleanup for virtual partners, and virtual partner lockstep lifecycle /
// hook-choice resume hooks.
//
// Design adapted from:
//   - Spire Mentor `spire-mentor-mod/SimAiPartnerBrain.cs` (SimAiPartnerPatches)
//     (MIT License, Copyright (c) 2026 Thomas Friedel; see repository NOTICE)
//   - SpireHost `SpireHost.Driver/DriverPatches.cs`, `Multiplayer/RemoteSeatPatches.cs`,
//     & `SpireHost.Driver.Rooms/RoomsPatches.cs`
//     (MIT License, Copyright (c) 2026 YuuLuo; see repository NOTICE)

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Patches;
using SpireMentor;
using Sts2AiMp.Mod.Entry;

namespace Sts2AiMp.Mod.Patches;

public static class MpSyncObserverPatches
{
    private static readonly List<Creature> ActedEnemies = new(8);
    private static CombatState? _actedState;
    private static int _actedRound = -1;

    // Fair-play gate: tracks players who have ACTUALLY opened a CardReward screen.
    private static readonly Dictionary<ulong, CardReward> OpenedCardRewards = new();

    private static readonly FieldInfo? HookContextLocalPlayer =
        AccessTools.Field(typeof(HookPlayerChoiceContext), "_localPlayerId");
    private static readonly FieldInfo? ReadyPlayersField =
        AccessTools.Field(typeof(ActChangeSynchronizer), "_readyPlayers");
    private static readonly FieldInfo? RewardStatesField =
        AccessTools.Field(typeof(RewardsSetSynchronizer), "_rewardStates");

    public static event Action<Player, uint>? OnRemoteChoiceAwaited;
    public static event Action<RewardsSet>? OnRewardsSetBegun;
    public static event Action<RewardsSetSynchronizer>? OnBeforeLeavingRoom;
    public static event Action<RestSiteSynchronizer>? OnBeforeLocalRestSiteExited;
    public static event Action<MerchantSynchronizer>? OnBeforeLocalMerchantExited;
    public static event Action<Player, Task<bool>>? OnRestOptionTaskStarted;
    public static event Action<Player, Task<int>>? OnTreasureGoldTaskStarted;
    public static event Action? OnCombatSyncStarted;
    public static event Action? OnHostReadyForEnemyTurn;
    public static event Action<int>? OnTeammateActionFinished;
    public static event Action<int>? OnSeatEndedTurn;

    public static void Install(Harmony harmony)
    {
        // 1. Read-only enemy intent performed tracker (ObsEncoder.Combat.cs:210)
        Patch(harmony, AccessTools.Method(typeof(Creature), nameof(Creature.TakeTurn)),
            prefix: nameof(TakeTurnPrefix));

        // 1b. Read-only DrawPileKnowledge instrumentation (ResetFlag.KnownDrawPositions, bit 11).
        // Compile-time linked directly from SpireHost.Driver/DrawPileKnowledgePatches.cs (14 patches).
        PatchRegistry.AttachHarmony(harmony);
        DrawPileKnowledgePatches.Install();
        ModLog.Info($"[MpSyncObserverPatches] Installed {PatchRegistry.InstalledCount} DrawPileKnowledge patches.");

        // 2. Combat sync start -> AI partners send SyncPlayerDataMessage + PeerInputMessage
        Patch(harmony, AccessTools.Method(typeof(CombatStateSynchronizer), nameof(CombatStateSynchronizer.StartSync)),
            postfix: nameof(StartSyncPostfix));

        // 3. Exact 15 CardSelectCmd.From* + Bundle + CardRewardAlternative + CrystalSphere capture
        CardSelectPromptCapture.IsActiveGate = () => SimMp.IsMultiplayer;
        CardSelectPromptCapture.Install(harmony);

        // 4. Remote choice waits + opened CardReward fair-play tracking
        Patch(harmony, AccessTools.Method(typeof(PlayerChoiceSynchronizer), nameof(PlayerChoiceSynchronizer.WaitForRemoteChoice)),
            prefix: nameof(WaitForRemoteChoicePrefix));
        Patch(harmony, AccessTools.Method(typeof(CardReward), "OnSelect"),
            prefix: nameof(CardRewardOnSelectPrefix), postfix: nameof(CardRewardOnSelectPostfix));

        // 5. RewardsSet tracking & room-exit skip cleanup (prevents deadlocks on untaken sets / rest sites)
        Patch(harmony, AccessTools.Method(typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeginRewardsSet)),
            postfix: nameof(BeginRewardsSetPostfix));
        Patch(harmony, AccessTools.Method(typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeforeLeavingRoom)),
            postfix: nameof(BeforeLeavingRoomPostfix));
        Patch(harmony, AccessTools.Method(typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.BeforeLocalRestSiteExited)),
            postfix: nameof(BeforeLocalRestSiteExitedPostfix));
        Patch(harmony, AccessTools.Method(typeof(MerchantSynchronizer), nameof(MerchantSynchronizer.BeforeLocalMerchantExited)),
            postfix: nameof(BeforeLocalMerchantExitedPostfix));

        // 6. Read-only task observation for remote rest success & treasure chest gold
        Patch(harmony, AccessTools.Method(typeof(RestSiteSynchronizer), "ChooseOption", new[] { typeof(Player), typeof(int) }),
            postfix: nameof(RestChooseOptionPostfix));
        Patch(harmony, AccessTools.Method(typeof(OneOffSynchronizer), "DoTreasureRoomRewards", new[] { typeof(Player) }),
            postfix: nameof(TreasureGoldPostfix));

        // 7. ReadyToBeginEnemyTurn relay (local player's RequestEnqueue) + teammate action/end-turn
        // wakeup. The wakeup observes the private EnqueueAction, which every action passes through on
        // the host: the local player's (RequestEnqueue -> EnqueueAction) AND remote humans' / AI
        // peers' (HandleRequestEnqueueActionMessage -> EnqueueAction). Observing RequestEnqueue alone
        // missed remote humans, so an AI waiting for a remote friend's card never woke up.
        Patch(harmony, AccessTools.Method(typeof(ActionQueueSynchronizer), nameof(ActionQueueSynchronizer.RequestEnqueue)),
            postfix: nameof(RequestEnqueuePostfix));
        Patch(harmony, AccessTools.Method(typeof(ActionQueueSynchronizer), "EnqueueAction", new[] { typeof(GameAction), typeof(ulong) }),
            postfix: nameof(EnqueueActionPostfix));

        // 8. Hook / GameAction choice resume for AI partner actions ONLY (never human clients).
        // Adapted from Spire Mentor SimAiPartnerPatches.InstallHookResumes (MIT).
        if (HookContextLocalPlayer != null)
        {
            Patch(harmony, AccessTools.Method(typeof(HookPlayerChoiceContext), nameof(HookPlayerChoiceContext.SignalPlayerChoiceBegun)),
                prefix: nameof(HookChoiceBegunPrefix));
        }
        else
        {
            ModLog.Warn("[MpSyncObserverPatches] HookPlayerChoiceContext._localPlayerId not found.");
        }
        Patch(harmony, AccessTools.Method(typeof(GameActionPlayerChoiceContext), nameof(GameActionPlayerChoiceContext.SignalPlayerChoiceEnded)),
            prefix: nameof(ActionChoiceEndedPrefix));

        // TODO(实机核实):
        //   - Verify EndPlayerTurnAction / PlayCardAction finish callbacks wake WaitCoordinator
        //     immediately across all human + AI mixed seats.
    }

    public static bool IntentPerformed(Creature creature)
    {
        if (_actedState == null || !ReferenceEquals(creature.CombatState, _actedState) ||
            _actedState.CurrentSide != CombatSide.Enemy || _actedState.RoundNumber != _actedRound)
        {
            return false;
        }
        for (int i = 0; i < ActedEnemies.Count; i++)
        {
            if (ReferenceEquals(ActedEnemies[i], creature))
            {
                return true;
            }
        }
        return false;
    }

    public static bool TryGetOpenedCardReward(ulong playerNetId, out CardReward? reward) =>
        OpenedCardRewards.TryGetValue(playerNetId, out reward);

    public static void ClearOpenedCardReward(ulong playerNetId) => OpenedCardRewards.Remove(playerNetId);

    public static void ResetForNewRun()
    {
        ActedEnemies.Clear();
        _actedState = null;
        _actedRound = -1;
        OpenedCardRewards.Clear();
        CardSelectPromptCapture.ResetForNewRun();
        DrawPileKnowledgePatches.ResetTransientState();
    }

    public static bool IsSeatActReady(int seat)
    {
        try
        {
            ActChangeSynchronizer? sync = RunManager.Instance?.ActChangeSynchronizer;
            if (sync != null && ReadyPlayersField?.GetValue(sync) is List<bool> ready && seat >= 0 && seat < ready.Count)
            {
                return ready[seat];
            }
        }
        catch
        {
        }
        return false;
    }

    public static bool HasOpenRewardSetForSeat(int seat)
    {
        try
        {
            RewardsSetSynchronizer? rss = RunManager.Instance?.RewardsSetSynchronizer;
            if (rss != null && RewardStatesField?.GetValue(rss) is System.Collections.IList states && seat >= 0 && seat < states.Count)
            {
                object? st = states[seat];
                FieldInfo? stackField = st?.GetType().GetField("rewardsStack", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                if (stackField?.GetValue(st) is System.Collections.ICollection stack)
                {
                    return stack.Count > 0;
                }
            }
        }
        catch
        {
        }
        return false;
    }

    private static void TakeTurnPrefix(Creature __instance)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        if (__instance.CombatState is not CombatState state)
        {
            return;
        }
        if (!ReferenceEquals(state, _actedState) || state.RoundNumber != _actedRound)
        {
            ActedEnemies.Clear();
            _actedState = state;
            _actedRound = state.RoundNumber;
        }
        ActedEnemies.Add(__instance);
    }

    private static void StartSyncPostfix()
    {
        if (SimMp.IsMultiplayer)
        {
            OnCombatSyncStarted?.Invoke();
        }
    }

    private static void WaitForRemoteChoicePrefix(Player player, uint choiceId)
    {
        if (SimMp.IsMultiplayer)
        {
            OnRemoteChoiceAwaited?.Invoke(player, choiceId);
        }
    }

    private static void CardRewardOnSelectPrefix(CardReward __instance)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        if (__instance.Player != null)
        {
            OpenedCardRewards[__instance.Player.NetId] = __instance;
        }
    }

    private static void CardRewardOnSelectPostfix(CardReward __instance)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        if (__instance.Player != null && __instance.SuccessfullySelected)
        {
            OpenedCardRewards.Remove(__instance.Player.NetId);
        }
    }

    private static void BeginRewardsSetPostfix(RewardsSet set)
    {
        if (SimMp.IsMultiplayer)
        {
            OnRewardsSetBegun?.Invoke(set);
        }
    }

    private static void BeforeLeavingRoomPostfix(RewardsSetSynchronizer __instance)
    {
        if (SimMp.IsMultiplayer)
        {
            OnBeforeLeavingRoom?.Invoke(__instance);
        }
    }

    private static void BeforeLocalRestSiteExitedPostfix(RestSiteSynchronizer __instance)
    {
        if (SimMp.IsMultiplayer)
        {
            OnBeforeLocalRestSiteExited?.Invoke(__instance);
        }
    }

    private static void BeforeLocalMerchantExitedPostfix(MerchantSynchronizer __instance)
    {
        if (SimMp.IsMultiplayer)
        {
            OnBeforeLocalMerchantExited?.Invoke(__instance);
        }
    }

    private static void RestChooseOptionPostfix(Player player, Task<bool> __result)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        if (player != null && __result != null)
        {
            OnRestOptionTaskStarted?.Invoke(player, __result);
        }
    }

    private static void TreasureGoldPostfix(Player player, Task<int> __result)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        if (player != null && __result != null)
        {
            OnTreasureGoldTaskStarted?.Invoke(player, __result);
        }
    }

    private static void RequestEnqueuePostfix(GameAction action)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        try
        {
            if (action is ReadyToBeginEnemyTurnAction && !SimAiPartner.IsPartner(action.OwnerId))
            {
                OnHostReadyForEnemyTurn?.Invoke();
            }
        }
        catch
        {
        }
    }

    private static void EnqueueActionPostfix(GameAction action, ulong actionOwnerId)
    {
        if (!SimMp.IsMultiplayer || action is ReadyToBeginEnemyTurnAction)
        {
            return;
        }
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null)
            {
                return;
            }
            int seat = -1;
            for (int i = 0; i < run.Players.Count; i++)
            {
                if (run.Players[i].NetId == actionOwnerId)
                {
                    seat = i;
                    break;
                }
            }
            if (seat < 0)
            {
                return;
            }
            if (action is EndPlayerTurnAction)
            {
                OnSeatEndedTurn?.Invoke(seat);
            }
            else if (action is PlayCardAction or UsePotionAction or DiscardPotionGameAction)
            {
                OnTeammateActionFinished?.Invoke(seat);
            }
        }
        catch
        {
        }
    }

    private static void HookChoiceBegunPrefix(HookPlayerChoiceContext __instance, object[] __args)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        try
        {
            Player? chooser = __args.OfType<Player>().FirstOrDefault() ?? __instance.Owner;
            if (chooser != null && SimAiPartner.IsPartner(chooser.NetId))
            {
                HookContextLocalPlayer?.SetValue(__instance, chooser.NetId);
            }
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpSyncObserverPatches] HookChoiceBegunPrefix error: {ex.Message}");
        }
    }

    private static void ActionChoiceEndedPrefix(GameActionPlayerChoiceContext __instance)
    {
        if (!SimMp.IsMultiplayer)
        {
            return;
        }
        try
        {
            GameAction? action = __instance.Action;
            if (action == null || !SimAiPartner.IsPartner(action.OwnerId))
            {
                return;
            }
            RunManager.Instance.ActionQueueSynchronizer.RequestResumeActionAfterPlayerChoice(action);
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpSyncObserverPatches] ActionChoiceEndedPrefix error: {ex.Message}");
        }
    }

    private static void Patch(Harmony harmony, MethodBase? target, string? prefix = null, string? postfix = null)
    {
        if (target == null)
        {
            return;
        }
        harmony.Patch(
            target,
            prefix: prefix != null ? new HarmonyMethod(typeof(MpSyncObserverPatches), prefix) : null,
            postfix: postfix != null ? new HarmonyMethod(typeof(MpSyncObserverPatches), postfix) : null);
    }
}
