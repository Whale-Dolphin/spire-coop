// SyncedActionDispatcher.cs -- translates policy LegalActions into native STS2 multiplayer
// messages through the game's synchronized action queue.
//
// Multiplayer safety rule (adapted from Spire Mentor `SimMp.cs` & `SimAiPartnerBrain.cs`, MIT,
// Copyright (c) 2026 Thomas Friedel; and SpireHost `VirtualClient.cs`, MIT, Copyright (c) 2026 YuuLuo):
//   - NEVER mutate RunState / CombatState / Player directly.
//   - EVERY AI partner action is sent as the exact INetMessage a remote client would send.
//   - Voting (map, shared event, treasure relic, act change) goes strictly through native
//     voting synchronizers and once-only VoteKeys.

using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;
using Sts2AiMp.Mod.Transport;

namespace Sts2AiMp.Mod.Execution;

internal sealed class SyncedActionDispatcher
{
    private readonly HashSet<string> _sentVoteKeys = new();
    private readonly Dictionary<string, string> _lastMapVoteChange = new();
    private readonly Dictionary<ulong, int> _pendingMendTargetSeat = new();

    public void ResetForNewRun()
    {
        _sentVoteKeys.Clear();
        _lastMapVoteChange.Clear();
        _pendingMendTargetSeat.Clear();
    }

    public bool TryConsumePendingMendTarget(ulong partnerNetId, out int targetSeat)
    {
        if (_pendingMendTargetSeat.TryGetValue(partnerNetId, out targetSeat))
        {
            _pendingMendTargetSeat.Remove(partnerNetId);
            return true;
        }
        return false;
    }

    public static bool IsMultiplayerActive
    {
        get
        {
            try
            {
                NetGameType? t = RunManager.Instance?.NetService?.Type;
                return t == NetGameType.Host || t == NetGameType.Client;
            }
            catch
            {
                return false;
            }
        }
    }

    public static bool IsHostQueueIdle()
    {
        RunManager rm = RunManager.Instance;
        return rm.ActionQueueSet is { IsEmpty: true } && rm.ActionExecutor is { CurrentlyRunningAction: null };
    }

    private static RunLocation CurrentLocation => RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation;

    /// <summary>
    /// Executes one chosen <see cref="LegalAction"/> from <paramref name="decision"/> by sending
    /// the corresponding native remote-client <see cref="INetMessage"/> through <paramref name="peer"/>.
    /// </summary>
    public void DispatchLegalAction(
        IVirtualPartnerPeer peer,
        RunState run,
        Player owner,
        Decision decision,
        LegalAction action,
        ClientObsStateProvider stateProvider,
        PartnerChoiceResolver choiceResolver)
    {
        bool inCombat = CombatManager.Instance.IsInProgress;
        int turn = owner.PlayerCombatState?.TurnNumber
            ?? CombatManager.Instance.DebugOnlyGetState()?.RoundNumber
            ?? 1;

        // OOC potion use / discard on any non-nested room frame (incl. Reward/Map/Shop/Rest/Event/Treasure)
        if (action.Verb == Verb.UsePotion)
        {
            int slot = action.Source.Index;
            if (slot >= 0 && slot < owner.PotionSlots.Count && owner.PotionSlots[slot] is { } potion)
            {
                Creature? target = action.Target.Object as Creature ?? action.Payload as Creature;
                SendUsePotion(peer, owner, potion, target, inCombat);
            }
            return;
        }
        if (action.Verb == Verb.DiscardPotion)
        {
            int slot = action.Source.Index;
            if (slot >= 0)
            {
                if (!inCombat && action.Payload is PotionModel p)
                {
                    stateProvider.MarkPotionPendingDiscard(p);
                }
                SendDiscardPotion(peer, owner, (uint)slot, inCombat);
            }
            return;
        }

        // Nested prompts (CardSelect, CardReward, Bundle, Crystal) and Reward screens
        if (choiceResolver.TryApplyModelAction(peer, run, owner, decision, action))
        {
            return;
        }

        switch (action.Verb)
        {
            case Verb.PlayCard:
            {
                if (action.Source.Object is CardModel card)
                {
                    Creature? target = action.Target.Object as Creature;
                    SendPlayCard(peer, card, target);
                }
                break;
            }
            case Verb.EndTurn:
                SendEndTurn(peer, owner, turn);
                break;
            case Verb.UndoEndTurn:
                SendUndoEndTurn(peer, owner, turn);
                break;
            case Verb.Travel:
            {
                if (action.Source.Object is MapPoint pt)
                {
                    MapSelectionSynchronizer ms = RunManager.Instance.MapSelectionSynchronizer;
                    MapCoord cur = run.CurrentMapPoint?.coord ?? new MapCoord { row = -1, col = -1 };
                    var vote = new MapVote
                    {
                        coord = pt.coord,
                        mapGenerationCount = ms.MapGenerationCount,
                    };
                    SendMapVote(peer, run.CurrentActIndex, ms.MapGenerationCount, cur.row, cur.col, vote);
                }
                break;
            }
            case Verb.ChooseOption:
                DispatchChooseOption(peer, run, owner, decision, action, stateProvider);
                break;
            case Verb.Proceed:
                stateProvider.MarkSeatProceeded(peer.SeatIndex);
                break;
            case Verb.OpenChest:
                stateProvider.MarkTreasureChestOpened(peer.SeatIndex);
                SendOpenTreasureChest(peer);
                break;
            default:
                ModLog.Warn($"[SyncedActionDispatcher] Unhandled verb {action.Verb} for {peer.Label} in {decision.Kind}.");
                break;
        }
    }

    private void DispatchChooseOption(
        IVirtualPartnerPeer peer,
        RunState run,
        Player owner,
        Decision decision,
        LegalAction action,
        ClientObsStateProvider stateProvider)
    {
        int optIdx = action.Source.Index;
        switch (decision.Kind)
        {
            case DecisionKind.Rest when decision.Context is RestContext rc:
            {
                if (optIdx >= 0 && optIdx < rc.Options.Count)
                {
                    RestSiteOption opt = rc.Options[optIdx];
                    if (opt is MendRestSiteOption && action.Aux >= 0)
                    {
                        _pendingMendTargetSeat[peer.NetId] = action.Aux;
                    }
                    SendRestSiteOption(peer, (uint)optIdx);
                }
                break;
            }
            case DecisionKind.Shop:
            {
                if (action.Source.Object is MerchantEntry entry)
                {
                    SendShopPurchase(peer, entry);
                }
                break;
            }
            case DecisionKind.Event when decision.Context is EventContext ec:
            {
                if (ec.Event.IsShared && run.Players.Count > 1)
                {
                    uint pageIndex = RunManager.Instance.EventSynchronizer._pageIndex;
                    SendSharedEventVote(peer, run.CurrentActIndex, run.ActFloor, ec.Event.Id.Entry, pageIndex, (uint)optIdx);
                }
                else
                {
                    SendNonSharedEventOption(peer, (uint)optIdx);
                }
                break;
            }
            case DecisionKind.Treasure:
            {
                TreasureRoomRelicSynchronizer ts = RunManager.Instance.TreasureRoomRelicSynchronizer;
                if (SendTreasureRelicVote(peer, owner, run.CurrentActIndex, run.ActFloor, optIdx, ts._currentRound))
                {
                    stateProvider.RecordTreasureVote(peer.SeatIndex, optIdx);
                }
                break;
            }
            default:
                ModLog.Warn($"[SyncedActionDispatcher] Unhandled ChooseOption in {decision.Kind} (optIdx={optIdx}).");
                break;
        }
    }

    public void SendPlayCard(IVirtualPartnerPeer peer, CardModel card, Creature? target) =>
        SendGameAction(peer, new PlayCardAction(card, target));

    public void SendUsePotion(IVirtualPartnerPeer peer, Player owner, PotionModel potion, Creature? target, bool inCombat)
    {
        if (target == null && potion.IsValidTarget(owner.Creature))
        {
            target = owner.Creature;
        }
        peer.MarkPotionQueued(potion);
        SendGameAction(peer, new UsePotionAction(potion, target, inCombat));
    }

    public void SendDiscardPotion(IVirtualPartnerPeer peer, Player owner, uint slotIndex, bool inCombat) =>
        SendGameAction(peer, new DiscardPotionGameAction(owner, slotIndex, inCombat));

    public void SendEndTurn(IVirtualPartnerPeer peer, Player owner, int turnNumber) =>
        SendGameAction(peer, new EndPlayerTurnAction(owner, turnNumber));

    public void SendUndoEndTurn(IVirtualPartnerPeer peer, Player owner, int turnNumber) =>
        SendGameAction(peer, new UndoEndPlayerTurnAction(owner, turnNumber));

    public void SendReadyForEnemyTurn(IVirtualPartnerPeer peer, Player owner) =>
        SendGameAction(peer, new ReadyToBeginEnemyTurnAction(owner));

    public bool SendMapVote(IVirtualPartnerPeer peer, int actIndex, int mapGenCount, int curRow, int curCol, MapVote destination)
    {
        string key = $"{peer.NetId}:{VoteKeys.MapVote(actIndex, mapGenCount, curRow, curCol)}";
        if (!_sentVoteKeys.Add(key))
        {
            return false;
        }
        SendNetAction(peer, new NetVoteForMapCoordAction
        {
            source = CurrentLocation.mapLocation,
            destination = destination,
        });
        return true;
    }

    /// <summary>Changes an AI peer's existing map vote (re-follow a human). Sends at most once per
    /// distinct target in a row, so A -> B -> A human switches are followed each time.</summary>
    public bool SendMapVoteChange(IVirtualPartnerPeer peer, int actIndex, int mapGenCount, int curRow, int curCol, MapVote destination)
    {
        string screen = $"{peer.NetId}:{VoteKeys.MapVote(actIndex, mapGenCount, curRow, curCol)}";
        string target = $"{destination.coord.row},{destination.coord.col}";
        if (_lastMapVoteChange.TryGetValue(screen, out string? last) && last == target)
        {
            return false;
        }
        _lastMapVoteChange[screen] = target;
        SendNetAction(peer, new NetVoteForMapCoordAction
        {
            source = CurrentLocation.mapLocation,
            destination = destination,
        });
        return true;
    }

    public bool SendSharedEventVote(IVirtualPartnerPeer peer, int actIndex, int actFloor, string eventId, uint pageIndex, uint optionIndex)
    {
        string key = $"{peer.NetId}:{VoteKeys.SharedEventVote(actIndex, actFloor, eventId, pageIndex)}";
        if (!_sentVoteKeys.Add(key))
        {
            return false;
        }
        peer.Send(new VotedForSharedEventOptionMessage
        {
            optionIndex = optionIndex,
            pageIndex = pageIndex,
            location = CurrentLocation,
        });
        return true;
    }

    public bool SendTreasureRelicVote(IVirtualPartnerPeer peer, Player owner, int actIndex, int actFloor, int relicIndex, int roundIndex)
    {
        string key = $"{peer.NetId}:{VoteKeys.TreasureRelicVote(actIndex, actFloor)}:r{roundIndex}";
        if (!_sentVoteKeys.Add(key))
        {
            return false;
        }
        SendGameAction(peer, new PickRelicAction(owner, relicIndex, roundIndex));
        return true;
    }

    public void SendOpenTreasureChest(IVirtualPartnerPeer peer) =>
        peer.Send(new TreasureChestOpenedMessage { Location = CurrentLocation });

    public bool SendActChangeVote(IVirtualPartnerPeer peer, Player owner, int actIndex, int actFloor)
    {
        string key = $"{peer.NetId}:{VoteKeys.ActChange(actIndex, actFloor)}";
        if (!_sentVoteKeys.Add(key))
        {
            return false;
        }
        SendGameAction(peer, new VoteToMoveToNextActAction(owner, actIndex));
        return true;
    }

    public void SendNonSharedEventOption(IVirtualPartnerPeer peer, uint optionIndex) =>
        peer.Send(new OptionIndexChosenMessage
        {
            type = OptionIndexType.Event,
            optionIndex = optionIndex,
            location = CurrentLocation,
        });

    public void SendRestSiteOption(IVirtualPartnerPeer peer, uint optionIndex) =>
        peer.Send(new OptionIndexChosenMessage
        {
            type = OptionIndexType.RestSite,
            optionIndex = optionIndex,
            location = CurrentLocation,
        });

    public void SendRestSiteSkipped(IVirtualPartnerPeer peer) =>
        peer.Send(new RestSiteSkippedMessage { Location = CurrentLocation });

    public void SendExitingMerchantRoom(IVirtualPartnerPeer peer) =>
        peer.Send(new ExitingMerchantRoomMessage { Location = CurrentLocation });

    public void SendShopPurchase(IVirtualPartnerPeer peer, MerchantEntry entry)
    {
        if (!entry.Id.HasValue)
        {
            throw new InvalidOperationException("MerchantEntry has no synced id.");
        }
        peer.Send(new MerchantEntryPurchasedMessage
        {
            Location = CurrentLocation,
            id = entry.Id.Value,
        });
    }

    public void SendRewardTake(IVirtualPartnerPeer peer, RewardsSet set, int rewardIndex, RunLocation offeredAt) =>
        peer.Send(new RewardSelectedMessage
        {
            setId = set.Id,
            rewardIndex = rewardIndex,
            location = offeredAt,
        });

    public void SendRewardSetSkip(IVirtualPartnerPeer peer, RewardsSet set, RunLocation offeredAt) =>
        peer.Send(new RewardSetSkippedMessage
        {
            setId = set.Id,
            location = offeredAt,
        });

    public void SendPlayerChoice(IVirtualPartnerPeer peer, uint choiceId, PlayerChoiceResult result) =>
        peer.Send(new PlayerChoiceMessage
        {
            choiceId = choiceId,
            result = result.ToNetData(),
        });

    public void SendCrystalSphereRewards(IVirtualPartnerPeer peer, CrystalSphereRewardsMessage message) =>
        peer.Send(message);

    public void SendCombatSync(IVirtualPartnerPeer peer, Player owner)
    {
        peer.Send(new SyncPlayerDataMessage { player = owner.ToSerializable() });
        peer.Send(new PeerInputMessage());
    }

    private static void SendGameAction(IVirtualPartnerPeer peer, GameAction action) =>
        SendNetAction(peer, action.ToNetAction());

    private static void SendNetAction(IVirtualPartnerPeer peer, INetAction netAction) =>
        peer.Send(new RequestEnqueueActionMessage
        {
            action = netAction,
            location = CurrentLocation,
        });
}
