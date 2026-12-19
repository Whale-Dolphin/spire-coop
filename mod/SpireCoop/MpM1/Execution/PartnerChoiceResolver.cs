// PartnerChoiceResolver.cs -- routes and resolves all non-combat / nested prompts for virtual
// AI partners: MEND target callback, Reward screen stack, CardReward, CardSelect (all 15
// CardSelectCmd.From* overloads including multi-select & hook prompts), Bundle, and CrystalSphere.
//
// Design adapted from:
//   - Spire Mentor `spire-mentor-mod/SimAiPartnerChoices.cs` (MIT, Copyright (c) 2026 Thomas Friedel)
//   - SpireHost `SpireHost.Driver.Rooms/RemoteRewards.cs`, `SpireHost.Driver.Combat/{CardSelection,RemoteSelection}.cs`,
//     & `SpireHost.Driver.Events/{Frames,EventPatches}.cs` (MIT, Copyright (c) 2026 YuuLuo)

using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;
using Sts2AiMp.Mod.Patches;
using Sts2AiMp.Mod.Transport;

namespace Sts2AiMp.Mod.Execution;

internal sealed class PartnerChoiceResolver : IPartnerDecisionState
{
    private const int MaxSeats = 4;

    private readonly SyncedActionDispatcher _dispatcher;
    private readonly ClientObsStateProvider _stateProvider;

    private readonly List<PartnerRewardScreen>[] _rewardScreens =
    {
        new(2), new(2), new(2), new(2),
    };
    private readonly PendingCardSelectPrompt?[] _cardSelect = new PendingCardSelectPrompt?[MaxSeats];
    private readonly PendingCardRewardPrompt?[] _cardReward = new PendingCardRewardPrompt?[MaxSeats];
    private readonly PendingBundlePrompt?[] _bundle = new PendingBundlePrompt?[MaxSeats];
    private readonly PendingCrystalPrompt?[] _crystal = new PendingCrystalPrompt?[MaxSeats];
    private readonly Queue<(uint ChoiceId, PlayerChoiceResult Result, string Reason)>[] _immediate =
    {
        new(), new(), new(), new(),
    };

    public PartnerChoiceResolver(SyncedActionDispatcher dispatcher, ClientObsStateProvider stateProvider)
    {
        _dispatcher = dispatcher;
        _stateProvider = stateProvider;
    }

    public void Reset()
    {
        for (int s = 0; s < MaxSeats; s++)
        {
            _rewardScreens[s].Clear();
            _cardSelect[s] = null;
            _cardReward[s] = null;
            _bundle[s] = null;
            _crystal[s] = null;
            _immediate[s].Clear();
        }
    }

    public void OnRoomEntered()
    {
        // Note: reward screens of an event combat survive entering the combat room;
        // room exits clear them via OnBeforeLeavingRoom. Clear crystal prompts on room change.
        for (int s = 0; s < MaxSeats; s++)
        {
            _crystal[s] = null;
        }
    }

    public bool HasOpenRewardScreen(int seat) =>
        (uint)seat < MaxSeats && _rewardScreens[seat].Count > 0;

    public bool HasAnyPendingPrompt(int seat) =>
        (uint)seat < MaxSeats
        && (_cardSelect[seat] != null
            || _bundle[seat] != null
            || _cardReward[seat] != null
            || _crystal[seat] != null
            || _immediate[seat].Count > 0);

    public (object? Token, int StepSerial) GetPendingPromptStamp(int seat)
    {
        if ((uint)seat >= MaxSeats)
        {
            return (null, 0);
        }
        if (_cardSelect[seat] is { } cs) return (cs, cs.StepSerial);
        if (_bundle[seat] is { } b) return (b, b.StepSerial);
        if (_cardReward[seat] is { } cr) return (cr, cr.StepSerial);
        if (_crystal[seat] is { } cy) return (cy, cy.StepSerial);
        return (null, 0);
    }

    // =========================================================================
    //  IPartnerDecisionState implementation
    // =========================================================================

    public PendingCardSelectPrompt? GetPendingCardSelect(int seat) =>
        (uint)seat < MaxSeats ? _cardSelect[seat] : null;

    public PendingCardRewardPrompt? GetPendingCardReward(int seat) =>
        (uint)seat < MaxSeats ? _cardReward[seat] : null;

    public PendingBundlePrompt? GetPendingBundle(int seat) =>
        (uint)seat < MaxSeats ? _bundle[seat] : null;

    public PendingCrystalPrompt? GetPendingCrystal(int seat) =>
        (uint)seat < MaxSeats ? _crystal[seat] : null;

    public PartnerRewardScreen? GetTopRewardScreen(int seat)
    {
        if ((uint)seat >= MaxSeats)
        {
            return null;
        }
        List<PartnerRewardScreen> stack = _rewardScreens[seat];
        return stack.Count > 0 ? stack[stack.Count - 1] : null;
    }

    public bool TryAutoCloseCompletedRewardScreen(int seat, RewardsSetSynchronizer rss)
    {
        if ((uint)seat >= MaxSeats)
        {
            return false;
        }
        List<PartnerRewardScreen> stack = _rewardScreens[seat];
        if (stack.Count == 0)
        {
            return false;
        }
        PartnerRewardScreen top = stack[stack.Count - 1];
        if (!top.Terminal && rss.IsRewardsSetCompleted(top.Set))
        {
            stack.RemoveAt(stack.Count - 1);
            return true;
        }
        return false;
    }

    public bool HasSeatProceeded(int seat) => _stateProvider.HasSeatProceeded(seat);
    public int GetRestSuccesses(int seat) => _stateProvider.GetRestSuccesses(seat);
    public bool HasOpenedTreasureChest(int seat) => _stateProvider.HasOpenedTreasureChest(seat);
    public bool IsTreasureAwardFinished() => _stateProvider.IsTreasureAwardFinished();
    public bool IsTreasureEmpty() => _stateProvider.IsTreasureEmpty();
    public IReadOnlyList<RelicModel> GetTreasureAwarded() => _stateProvider.GetTreasureAwarded();
    public int GetTreasureGold(int seat) => _stateProvider.GetTreasureGold(seat);
    public bool HasVotedTreasure(int seat, out int voteIndex) => _stateProvider.HasVotedTreasure(seat, out voteIndex);
    public bool IsPotionPendingDiscard(PotionModel potion) => _stateProvider.IsPotionPendingDiscard(potion);
    public bool TryGetOpenedCardReward(ulong playerNetId, out CardReward? reward) =>
        MpSyncObserverPatches.TryGetOpenedCardReward(playerNetId, out reward);

    // =========================================================================
    //  Event hooks from Harmony observers
    // =========================================================================

    public void OnRewardsSetBegun(RewardsSet set, int seat)
    {
        if ((uint)seat >= MaxSeats)
        {
            return;
        }
        bool terminal = set.Room is CombatRoom;
        if (set.Rewards.Count <= 0 && !terminal && !set._allowEmptyRewards)
        {
            return;
        }
        var screen = new PartnerRewardScreen
        {
            Set = set,
            Player = set.Player,
            Seat = seat,
            Terminal = terminal,
            OfferedAt = RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation,
        };
        screen.Context.Set = set;
        screen.Context.Terminal = terminal;
        _rewardScreens[seat].Add(screen);
    }

    public void OnBeforeLeavingRoom(RewardsSetSynchronizer rss, RunState run, Func<int, IVirtualPartnerPeer?> peerForSeat)
    {
        for (int seat = 0; seat < run.Players.Count && seat < MaxSeats; seat++)
        {
            IVirtualPartnerPeer? peer = peerForSeat(seat);
            if (peer == null || !peer.IsConnected)
            {
                continue;
            }
            var stack = rss._rewardStates[seat].rewardsStack;
            for (int guard = stack.Count; stack.Count > 0 && guard > 0; guard--)
            {
                RewardsSet top = stack[stack.Count - 1].set;
                _dispatcher.SendRewardSetSkip(peer, top, RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation);
            }
            _rewardScreens[seat].Clear();
            _cardReward[seat] = null;
        }
    }

    public void OnBeforeLocalRestSiteExited(RestSiteSynchronizer rss, RunState run, Func<int, IVirtualPartnerPeer?> peerForSeat)
    {
        for (int seat = 0; seat < run.Players.Count && seat < MaxSeats; seat++)
        {
            IVirtualPartnerPeer? peer = peerForSeat(seat);
            if (peer == null || !peer.IsConnected)
            {
                continue;
            }
            IReadOnlyList<MegaCrit.Sts2.Core.Entities.RestSite.RestSiteOption>? opts = rss.GetOptionsForPlayer(run.Players[seat]);
            if (opts != null && opts.Count > 0)
            {
                _dispatcher.SendRestSiteSkipped(peer);
            }
        }
    }

    public void OnBeforeLocalMerchantExited(MerchantSynchronizer ms, RunState run, Func<int, IVirtualPartnerPeer?> peerForSeat)
    {
        for (int seat = 0; seat < run.Players.Count && seat < MaxSeats; seat++)
        {
            IVirtualPartnerPeer? peer = peerForSeat(seat);
            if (peer == null || !peer.IsConnected)
            {
                continue;
            }
            _dispatcher.SendExitingMerchantRoom(peer);
        }
    }

    public void OnCrystalPlayMinigame(CrystalSphereMinigame minigame, int seat)
    {
        if ((uint)seat >= MaxSeats)
        {
            return;
        }
        _crystal[seat] = new PendingCrystalPrompt(minigame, seat);
        ModLog.Info($"[PartnerChoiceResolver] Parked CrystalSphere minigame for seat {seat} (divinations={minigame.DivinationCount}).");
    }

    /// <summary>
    /// Routes a <c>PlayerChoiceSynchronizer.WaitForRemoteChoice(player, choiceId)</c> call for an
    /// AI partner seat. Follows exact SpireHost router priority:
    ///   1. MEND immediate target (already chosen by model at Rest screen)
    ///   2. CardSelect (AsyncLocal CardSelectCmd.From* capture)
    ///   3. Bundle (FromChooseABundleScreen capture)
    ///   4. CardReward (active reward screen's Taking CardReward or OpenedCardReward)
    ///   5. Fallback (never softlock on unknown choice)
    /// </summary>
    public void OnRemoteChoiceAwaited(Player player, uint choiceId, int seat, RunState run, RunContext? obsCtx)
    {
        if ((uint)seat >= MaxSeats)
        {
            return;
        }

        // 1. MEND target already decided by the model at the rest site
        if (_dispatcher.TryConsumePendingMendTarget(player.NetId, out int targetSeat)
            && targetSeat >= 0 && targetSeat < run.Players.Count)
        {
            Player target = run.Players[targetSeat];
            _immediate[seat].Enqueue((choiceId, PlayerChoiceResult.FromPlayerId(target.NetId), $"MEND->seat{targetSeat}"));
            return;
        }

        // 2. CardSelect (all 15 CardSelectCmd.From* overloads, incl. prompts raised inside CardReward/hooks)
        CapturedCardSelectPrompt? prompt = CardSelectPromptCapture.Current;
        if (prompt != null && !prompt.Asked && ReferenceEquals(prompt.Player, player))
        {
            prompt.Asked = true;
            List<CardModel>? raw = RemoteCardCandidateBuilder.Rebuild(prompt);
            if (raw == null || raw.Count == 0)
            {
                ModLog.Warn($"[PartnerChoiceResolver] CardSelect rebuild empty for seat {seat} ({prompt}); answering empty.");
                _immediate[seat].Enqueue((
                    choiceId,
                    RemoteCardCandidateBuilder.Encode(prompt, Array.Empty<CardModel>(), Array.Empty<CardModel>()),
                    $"CardSelect-empty:{prompt.Entry}"));
                return;
            }
            _cardSelect[seat] = new PendingCardSelectPrompt(obsCtx, prompt, seat, choiceId, raw);
            return;
        }

        // 3. Bundle (Scroll Boxes)
        if (CardSelectPromptCapture.TryConsumeBundlePrompt(player.NetId, choiceId, out CapturedBundlePrompt? bundle) && bundle != null)
        {
            _bundle[seat] = new PendingBundlePrompt(player, seat, choiceId, bundle.Bundles, bundle.CanSkip);
            return;
        }

        // 4. CardReward (from top reward screen taking a CardReward, or opened CardReward)
        CardReward? cardReward = null;
        if (GetTopRewardScreen(seat) is { Taking: CardReward topCr })
        {
            cardReward = topCr;
        }
        else if (MpSyncObserverPatches.TryGetOpenedCardReward(player.NetId, out CardReward? openedCr))
        {
            cardReward = openedCr;
        }
        if (cardReward != null)
        {
            if (!CardSelectPromptCapture.TryGetCardRewardAlternatives(cardReward, out IReadOnlyList<CardRewardAlternative>? alts) || alts == null)
            {
                alts = CardRewardAlternative.Generate(cardReward);
            }
            _cardReward[seat] = new PendingCardRewardPrompt(cardReward, seat, choiceId, alts);
            return;
        }

        // 5. Defensive fallback (e.g. if a future patch adds a caller for RelicSelectCmd.FromChooseARelicScreen)
        ModLog.Warn($"[PartnerChoiceResolver] Unrecognized WaitForRemoteChoice(seat={seat}, choiceId={choiceId}); answering index 0 fallback.");
        _immediate[seat].Enqueue((choiceId, PlayerChoiceResult.FromIndex(0), "fallback-index-0"));
    }

    // =========================================================================
    //  Immediate resolution & hand revalidation (main thread)
    // =========================================================================

    public bool TryResolveImmediate(IVirtualPartnerPeer peer, int seat)
    {
        if ((uint)seat >= MaxSeats)
        {
            return false;
        }

        // Flush any queued immediate responses (MEND target, empty CardSelect, fallback)
        if (_immediate[seat].Count > 0)
        {
            (uint choiceId, PlayerChoiceResult result, string reason) = _immediate[seat].Dequeue();
            ModLog.Info($"[PartnerChoiceResolver] {peer.Label} answers choice {choiceId} ({reason}).");
            _dispatcher.SendPlayerChoice(peer, choiceId, result);
            return true;
        }

        // Multi-seat hand prompt revalidation (mirrors SpireHost CardSelectFrame.RevalidateHand)
        if (_cardSelect[seat] is { } cs
            && cs.Prompt.Kind is CardSelectKind.Hand or CardSelectKind.HandDiscard or CardSelectKind.HandUpgrade)
        {
            bool handExists = CombatManager.Instance.IsInProgress && cs.Prompt.Player.PlayerCombatState != null;
            List<CardModel>? live = handExists ? RemoteCardCandidateBuilder.Rebuild(cs.Prompt) : null;
            if ((live == null || live.Count == 0) && cs.Context.Picked.Count == 0)
            {
                _cardSelect[seat] = null;
                ModLog.Info($"[PartnerChoiceResolver] {peer.Label} hand prompt {cs.ChoiceId} closed empty on state change.");
                _dispatcher.SendPlayerChoice(
                    peer,
                    cs.ChoiceId,
                    RemoteCardCandidateBuilder.Encode(cs.Prompt, cs.Raw, Array.Empty<CardModel>()));
                return true;
            }
        }

        return false;
    }

    // =========================================================================
    //  Model-selected action execution for nested & reward screens
    // =========================================================================

    public bool TryApplyModelAction(IVirtualPartnerPeer peer, RunState run, Player owner, Decision decision, LegalAction action)
    {
        int seat = peer.SeatIndex;
        if ((uint)seat >= MaxSeats)
        {
            return false;
        }

        switch (decision.Kind)
        {
            case DecisionKind.CardSelect:
                ApplyCardSelect(peer, seat, action);
                return true;
            case DecisionKind.CardReward:
                ApplyCardReward(peer, seat, action);
                return true;
            case DecisionKind.Bundle:
                ApplyBundle(peer, seat, action);
                return true;
            case DecisionKind.Crystal:
                ApplyCrystal(peer, seat, action);
                return true;
            case DecisionKind.Reward:
                ApplyReward(peer, run, owner, seat, action);
                return true;
            default:
                return false;
        }
    }

    private void ApplyCardSelect(IVirtualPartnerPeer peer, int seat, LegalAction action)
    {
        PendingCardSelectPrompt? pending = _cardSelect[seat];
        if (pending == null)
        {
            return;
        }
        if (pending.TryApplyAction(action, out CardModel[] finalPicked))
        {
            _cardSelect[seat] = null;
            PlayerChoiceResult result = RemoteCardCandidateBuilder.Encode(pending.Prompt, pending.Raw, finalPicked);
            _dispatcher.SendPlayerChoice(peer, pending.ChoiceId, result);
        }
    }

    private void ApplyCardReward(IVirtualPartnerPeer peer, int seat, LegalAction action)
    {
        PendingCardRewardPrompt? pending = _cardReward[seat];
        if (pending == null)
        {
            return;
        }
        int index = action.Verb == Verb.PickOfferCard
            ? action.Source.Index
            : pending.Reward._cards.Count + action.Source.Index;
        _cardReward[seat] = null;
        _dispatcher.SendPlayerChoice(peer, pending.ChoiceId, PlayerChoiceResult.FromIndex(index));
    }

    private void ApplyBundle(IVirtualPartnerPeer peer, int seat, LegalAction action)
    {
        PendingBundlePrompt? pending = _bundle[seat];
        if (pending == null)
        {
            return;
        }
        int index = action.Verb == Verb.Skip ? -1 : action.Source.Index;
        _bundle[seat] = null;
        _dispatcher.SendPlayerChoice(peer, pending.ChoiceId, PlayerChoiceResult.FromIndex(index));
    }

    private void ApplyCrystal(IVirtualPartnerPeer peer, int seat, LegalAction action)
    {
        PendingCrystalPrompt? pending = _crystal[seat];
        if (pending == null || action.Source.Object is not CrystalSphereCell cell)
        {
            return;
        }
        CrystalSphereMinigame m = pending.Minigame;
        var tool = (CrystalSphereMinigame.CrystalSphereToolType)action.Aux;
        if (m.CrystalSphereTool != tool)
        {
            m.SetTool(tool);
        }
        bool last = m.DivinationCount == 1;
        pending.ClickInFlight = true;
        pending.StepSerial++;
        if (last)
        {
            _crystal[seat] = null;
        }
        TaskHelper.RunSafely(RunCrystalClickAsync(peer, pending, m, cell, last));
    }

    private async Task RunCrystalClickAsync(
        IVirtualPartnerPeer peer,
        PendingCrystalPrompt pending,
        CrystalSphereMinigame minigame,
        CrystalSphereCell cell,
        bool last)
    {
        try
        {
            await minigame.CellClicked(cell);
            if (last)
            {
                var msg = new CrystalSphereRewardsMessage
                {
                    Location = RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation,
                };
                foreach (CrystalSphereItem item in minigame._revealed)
                {
                    msg.rewards.Add(item.ToSerializable());
                }
                _dispatcher.SendCrystalSphereRewards(peer, msg);
            }
        }
        catch (Exception ex)
        {
            ModLog.Error($"[PartnerChoiceResolver] CrystalSphere click error for {peer.Label}: {ex}");
        }
        finally
        {
            pending.ClickInFlight = false;
        }
    }

    private void ApplyReward(IVirtualPartnerPeer peer, RunState run, Player owner, int seat, LegalAction action)
    {
        List<PartnerRewardScreen> stack = _rewardScreens[seat];
        if (stack.Count == 0)
        {
            return;
        }
        PartnerRewardScreen screen = stack[stack.Count - 1];
        RewardsSet set = screen.Set;
        RewardsSetSynchronizer rss = RunManager.Instance.RewardsSetSynchronizer;

        if (action.Verb == Verb.ChooseOption)
        {
            Reward r = action.Source.Reward;
            screen.Taking = r;
            _dispatcher.SendRewardTake(peer, set, action.Source.Index, RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation);
            return;
        }

        if (action.Verb != Verb.Proceed)
        {
            // OOC potion actions on a Reward screen are handled by SyncedActionDispatcher.
            return;
        }

        stack.RemoveAt(stack.Count - 1);
        if (!screen.Terminal)
        {
            if (!rss.IsRewardsSetCompleted(set))
            {
                _dispatcher.SendRewardSetSkip(peer, set, RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation);
            }
            return;
        }

        // Exact RemoteRewards.TerminalProceed tree (SpireHost.Driver.Rooms/RemoteRewards.cs:383-411)
        AbstractRoom? room = run.CurrentRoom;
        ActMap map = run.Map;
        MapPoint? current = run.CurrentMapPoint;
        bool firstOfTwoBosses = map.SecondBossMapPoint != null && current == map.BossMapPoint;
        bool lastBossOfAct = room != null
            && (room.RoomType == RoomType.Boss || room.IsVictoryRoom)
            && current == (map.SecondBossMapPoint ?? map.BossMapPoint);

        if (firstOfTwoBosses)
        {
            _stateProvider.MarkSeatProceeded(seat);
        }
        else if (lastBossOfAct)
        {
            _dispatcher.SendActChangeVote(peer, owner, run.CurrentActIndex, run.ActFloor);
        }
        else
        {
            _stateProvider.MarkSeatProceeded(seat);
        }
    }
}
