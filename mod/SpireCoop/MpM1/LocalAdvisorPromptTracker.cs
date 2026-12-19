// LocalAdvisorPromptTracker.cs -- read-only prompt & overlay state adapter for
// the local human player's multiplayer M1 advisor queries.
//
// Invariant: NEVER mutates partner seat state in PartnerChoiceResolver or WaitCoordinator.

using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Execution;
using Sts2AiMp.Mod.Patches;

namespace SpireMentor;

internal sealed class LocalAdvisorPromptTracker : IPartnerDecisionState
{
    private readonly ClientObsStateProvider _stateProvider;
    private readonly PartnerChoiceResolver _partnerResolver;

    private PendingCardSelectPrompt? _localCardSelect;
    private PendingBundlePrompt? _localBundle;
    private PendingCrystalPrompt? _localCrystal;
    private readonly Stack<PartnerRewardScreen> _localRewardStack = new();
    private AbstractRoom? _lastRoom;
    private bool _localTreasureChestOpened;

    public LocalAdvisorPromptTracker(
        ClientObsStateProvider stateProvider,
        PartnerChoiceResolver partnerResolver)
    {
        _stateProvider = stateProvider;
        _partnerResolver = partnerResolver;
    }

    public void ResetForNewRun()
    {
        _localCardSelect = null;
        _localBundle = null;
        _localCrystal = null;
        _localRewardStack.Clear();
        _lastRoom = null;
        _localTreasureChestOpened = false;
    }

    public void OnCardSelectPromptCreated(CapturedCardSelectPrompt captured, RunContext? ctx)
    {
        if (!SimMp.IsMultiplayer || captured.Player == null || !LocalContext.IsMe(captured.Player) || ctx == null)
        {
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }
        int seat = ClientDecisionBuilder.ResolveLocalSeat(run);
        List<CardModel>? options = RemoteCardCandidateBuilder.Rebuild(captured);
        if (options == null || options.Count == 0)
        {
            return;
        }
        _localCardSelect = new PendingCardSelectPrompt(ctx, captured, seat, choiceId: 0, options);
    }

    public void OnBundlePromptCaptured(Player player, IReadOnlyList<IReadOnlyList<CardModel>> bundles, bool canSkip)
    {
        if (!SimMp.IsMultiplayer || !LocalContext.IsMe(player))
        {
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }
        int seat = ClientDecisionBuilder.ResolveLocalSeat(run);
        _localBundle = new PendingBundlePrompt(player, seat, choiceId: 0, bundles, canSkip);
    }

    public void OnCrystalPlayMinigame(CrystalSphereMinigame minigame)
    {
        if (!SimMp.IsMultiplayer || minigame.Owner == null || !LocalContext.IsMe(minigame.Owner))
        {
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }
        int seat = ClientDecisionBuilder.ResolveLocalSeat(run);
        _localCrystal = new PendingCrystalPrompt(minigame, seat);
    }

    public void OnRewardsSetBegun(RewardsSet set)
    {
        if (!SimMp.IsMultiplayer || set.Player == null || !LocalContext.IsMe(set.Player))
        {
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }
        int seat = ClientDecisionBuilder.ResolveLocalSeat(run);
        bool terminal = _localRewardStack.Count == 0;
        _localRewardStack.Push(new PartnerRewardScreen
        {
            Set = set,
            Player = set.Player,
            Seat = seat,
            Terminal = terminal,
        });
    }

    public void SyncLiveRoomState(RunState run)
    {
        if (!ReferenceEquals(run.CurrentRoom, _lastRoom))
        {
            _lastRoom = run.CurrentRoom;
            _localCardSelect = null;
            _localBundle = null;
            _localCrystal = null;
            _localRewardStack.Clear();
            _localTreasureChestOpened = false;
        }
    }

    public PendingCardSelectPrompt? GetPendingCardSelect(int seat)
    {
        if (_localCardSelect == null || _localCardSelect.Seat != seat)
        {
            return null;
        }
        if (!IsLocalCardSelectUiActive())
        {
            _localCardSelect = null;
            return null;
        }
        return _localCardSelect;
    }

    public PendingCardRewardPrompt? GetPendingCardReward(int seat)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || seat < 0 || seat >= run.Players.Count)
        {
            return null;
        }
        Player p = run.Players[seat];
        if (!MpSyncObserverPatches.TryGetOpenedCardReward(p.NetId, out CardReward? reward) || reward == null)
        {
            return null;
        }
        if (reward.SuccessfullySelected || PeekTopOverlay() is not NCardRewardSelectionScreen)
        {
            return null;
        }
        CardSelectPromptCapture.TryGetCardRewardAlternatives(reward, out var alts);
        return new PendingCardRewardPrompt(reward, seat, choiceId: 0, alts);
    }

    public PendingBundlePrompt? GetPendingBundle(int seat)
    {
        if (_localBundle == null || _localBundle.Seat != seat)
        {
            return null;
        }
        if (PeekTopOverlay() is not NChooseABundleSelectionScreen)
        {
            _localBundle = null;
            return null;
        }
        return _localBundle;
    }

    public PendingCrystalPrompt? GetPendingCrystal(int seat)
    {
        if (_localCrystal == null || _localCrystal.Seat != seat)
        {
            return null;
        }
        if (_localCrystal.Minigame.IsFinished)
        {
            _localCrystal = null;
            return null;
        }
        return _localCrystal;
    }

    public PartnerRewardScreen? GetTopRewardScreen(int seat)
    {
        while (_localRewardStack.Count > 0)
        {
            PartnerRewardScreen top = _localRewardStack.Peek();
            if (top.Seat != seat || top.Set.AllRewardsSuccessfullySelected)
            {
                _localRewardStack.Pop();
                continue;
            }
            if (PeekTopOverlay() is NRewardsScreen)
            {
                return top;
            }
            return null;
        }
        return null;
    }

    public bool TryAutoCloseCompletedRewardScreen(int seat, RewardsSetSynchronizer rss)
    {
        // Local player closes their own reward UI; never auto-close or send messages here.
        if (_localRewardStack.Count > 0 && _localRewardStack.Peek().Set.AllRewardsSuccessfullySelected)
        {
            _localRewardStack.Pop();
            return true;
        }
        return false;
    }

    public bool HasSeatProceeded(int seat)
    {
        try
        {
            NMapScreen? map = NMapScreen.Instance;
            if (map != null && GodotObject.IsInstanceValid(map) && map.IsOpen && map.IsTravelEnabled)
            {
                return true;
            }
        }
        catch
        {
        }
        return false;
    }

    public int GetRestSuccesses(int seat) => _stateProvider.GetRestSuccesses(seat);

    public bool HasOpenedTreasureChest(int seat)
    {
        if (_localTreasureChestOpened
            || _stateProvider.HasOpenedTreasureChest(seat)
            || _stateProvider.IsTreasureAwardFinished())
        {
            _localTreasureChestOpened = true;
            return true;
        }
        TreasureRoomRelicSynchronizer? ts = RunManager.Instance?.TreasureRoomRelicSynchronizer;
        if (ts?.CurrentRelics is { Count: > 0 })
        {
            _localTreasureChestOpened = true;
            return true;
        }
        return false;
    }

    public bool IsTreasureAwardFinished() => _stateProvider.IsTreasureAwardFinished();
    public bool IsTreasureEmpty() => _stateProvider.IsTreasureEmpty();
    public IReadOnlyList<RelicModel> GetTreasureAwarded() => _stateProvider.GetTreasureAwarded();
    public int GetTreasureGold(int seat) => _stateProvider.GetTreasureGold(seat);

    public bool HasVotedTreasure(int seat, out int voteIndex)
    {
        voteIndex = -1;
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        TreasureRoomRelicSynchronizer? ts = RunManager.Instance?.TreasureRoomRelicSynchronizer;
        if (run == null || ts == null || seat < 0 || seat >= run.Players.Count)
        {
            return false;
        }
        var vote = ts.GetPlayerVote(run.Players[seat]);
        if (vote is { voteReceived: true, index: int idx })
        {
            voteIndex = idx;
            return true;
        }
        return false;
    }

    public bool IsPotionPendingDiscard(PotionModel potion) => _partnerResolver.IsPotionPendingDiscard(potion);

    public bool IsRewardDeclined(int seat, Reward reward) =>
        reward is CardReward && SimScreenAdvice.IsDeclinedCardReward(reward);

    public bool TryGetOpenedCardReward(ulong playerNetId, out CardReward? reward) =>
        MpSyncObserverPatches.TryGetOpenedCardReward(playerNetId, out reward);

    private static IOverlayScreen? PeekTopOverlay()
    {
        try
        {
            NOverlayStack? stack = NOverlayStack.Instance;
            if (stack != null && GodotObject.IsInstanceValid(stack) && stack.ScreenCount > 0)
            {
                return stack.Peek();
            }
        }
        catch
        {
        }
        return null;
    }

    private static bool IsLocalCardSelectUiActive()
    {
        IOverlayScreen? top = PeekTopOverlay();
        if (top is NCardGridSelectionScreen or NChooseACardSelectionScreen)
        {
            return true;
        }
        try
        {
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
            {
                return true;
            }
        }
        catch
        {
        }
        return false;
    }
}
