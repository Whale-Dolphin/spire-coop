using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Mod.Patches;

namespace Sts2AiMp.Mod.Encoding;

/// <summary>
/// Real-client implementation of <see cref="IObsStateProvider"/> reading directly from
/// live game managers (RunManager.Instance, CombatManager.Instance, Synchronizers)
/// and read-only Harmony observers (<see cref="MpSyncObserverPatches"/>).
/// </summary>
public sealed class ClientObsStateProvider : IObsStateProvider
{
    private readonly bool[] _seatProceeded = new bool[4];
    private readonly int[] _seatRestSuccesses = new int[4];
    private readonly bool[] _treasureOpened = new bool[4];
    private readonly int[] _treasureGold = new int[4];
    private readonly int[] _treasureVote = { -1, -1, -1, -1 };
    private readonly List<RelicModel> _treasureAwarded = new(4);
    private bool _treasureAwardFinished;
    private bool _treasureEmpty;
    private readonly HashSet<PotionModel> _pendingDiscardPotions = new();
    private readonly Func<PotionModel, bool> _virtualClientPotionQueued;
    private readonly Func<int, bool>? _hasRewardScreenOverride;

    public ClientObsStateProvider(
        Func<PotionModel, bool> virtualClientPotionQueued,
        Func<int, bool>? hasRewardScreenOverride = null)
    {
        _virtualClientPotionQueued = virtualClientPotionQueued;
        _hasRewardScreenOverride = hasRewardScreenOverride;
    }

    public RunState Run => RunManager.Instance.DebugOnlyGetState()
        ?? throw new InvalidOperationException("No active RunState.");

    public RunManager RunManager => RunManager.Instance;

    public PublicRunCounters Counters { get; } = new();

    public DrawPileKnowledge DrawKnowledge { get; } = new();

    public void OnNewRun()
    {
        Counters.Reset();
        DrawKnowledge.Clear();
        Array.Clear(_seatProceeded);
        Array.Clear(_seatRestSuccesses);
        ResetTreasureRoomState();
        _pendingDiscardPotions.Clear();
    }

    public void OnRoomEntered()
    {
        Array.Clear(_seatProceeded);
        Array.Clear(_seatRestSuccesses);
        ResetTreasureRoomState();
    }

    private void ResetTreasureRoomState()
    {
        Array.Clear(_treasureOpened);
        Array.Clear(_treasureGold);
        Array.Fill(_treasureVote, -1);
        _treasureAwarded.Clear();
        _treasureAwardFinished = false;
        _treasureEmpty = false;
    }

    public void OnCombatWon(CombatRoom room)
    {
        Counters.CombatsWon++;
        if (room.RoomType == RoomType.Elite)
        {
            Counters.ElitesWon++;
        }
        else if (room.RoomType == RoomType.Boss)
        {
            Counters.BossesWon++;
        }
        Counters.LastWonRoomType = (int)room.RoomType;
        Counters.LastWonTotalFloor = RunManager.Instance.DebugOnlyGetState()?.TotalFloor ?? -1;
    }

    public void MarkSeatProceeded(int seat)
    {
        if ((uint)seat < (uint)_seatProceeded.Length)
        {
            _seatProceeded[seat] = true;
        }
    }

    public bool HasSeatProceeded(int seat) =>
        (uint)seat < (uint)_seatProceeded.Length && _seatProceeded[seat];

    public void RecordRestSuccess(int seat)
    {
        if ((uint)seat < (uint)_seatRestSuccesses.Length)
        {
            _seatRestSuccesses[seat]++;
        }
    }

    public int GetRestSuccesses(int seat) =>
        (uint)seat < (uint)_seatRestSuccesses.Length ? _seatRestSuccesses[seat] : 0;

    public void MarkTreasureChestOpened(int seat)
    {
        if ((uint)seat < (uint)_treasureOpened.Length)
        {
            _treasureOpened[seat] = true;
        }
    }

    public bool HasOpenedTreasureChest(int seat) =>
        (uint)seat < (uint)_treasureOpened.Length && _treasureOpened[seat];

    public void RecordTreasureGold(int seat, int gold)
    {
        if ((uint)seat < (uint)_treasureGold.Length)
        {
            _treasureGold[seat] = gold;
        }
    }

    public int GetTreasureGold(int seat) =>
        (uint)seat < (uint)_treasureGold.Length ? _treasureGold[seat] : 0;

    public void RecordTreasureVote(int seat, int relicIndex)
    {
        if ((uint)seat < (uint)_treasureVote.Length)
        {
            _treasureVote[seat] = relicIndex;
        }
    }

    public bool HasVotedTreasure(int seat, out int voteIndex)
    {
        if ((uint)seat < (uint)_treasureVote.Length && _treasureVote[seat] >= 0)
        {
            voteIndex = _treasureVote[seat];
            return true;
        }
        voteIndex = -1;
        return false;
    }

    public void OnTreasureRelicsAwarded(List<RelicPickingResult> results, bool isFinished)
    {
        if (results.Count == 0 && isFinished)
        {
            _treasureEmpty = true;
        }
        for (int i = 0; i < results.Count; i++)
        {
            if (results[i].type != RelicPickingResultType.Skipped && results[i].relic != null)
            {
                _treasureAwarded.Add(results[i].relic);
            }
        }
        if (isFinished)
        {
            _treasureAwardFinished = true;
        }
        else
        {
            // Next relic-picking round after a tie: clear prior round's local vote cache.
            Array.Fill(_treasureVote, -1);
        }
    }

    public bool IsTreasureAwardFinished() => _treasureAwardFinished;
    public bool IsTreasureEmpty() => _treasureEmpty;
    public IReadOnlyList<RelicModel> GetTreasureAwarded() => _treasureAwarded;

    public void MarkPotionPendingDiscard(PotionModel potion) => _pendingDiscardPotions.Add(potion);

    public bool IsPotionPendingDiscard(PotionModel potion)
    {
        if (_pendingDiscardPotions.Count == 0)
        {
            return false;
        }
        if (potion.HasBeenRemovedFromState || potion.Owner.GetPotionSlotIndex(potion) < 0)
        {
            _pendingDiscardPotions.Remove(potion);
            return false;
        }
        return _pendingDiscardPotions.Contains(potion);
    }

    public DecisionKind SeatScreen(int seat)
    {
        if (CombatManager.Instance.IsInProgress)
        {
            return DecisionKind.Combat;
        }
        RunState run = Run;
        if (seat < 0 || seat >= run.Players.Count)
        {
            return DecisionKind.None;
        }
        if ((_hasRewardScreenOverride?.Invoke(seat) ?? false) || MpSyncObserverPatches.HasOpenRewardSetForSeat(seat))
        {
            return DecisionKind.Reward;
        }
        if (MpSyncObserverPatches.IsSeatActReady(seat))
        {
            return DecisionKind.None;
        }
        AbstractRoom? room = run.CurrentRoom;
        if (_seatProceeded[seat] || room is MapRoom)
        {
            return DecisionKind.Map;
        }
        // TODO(实机核实): Also inspect PeerInputSynchronizer remote screen enum for human
        // teammates who clicked Proceed (NMultiplayerPlayerState displays each peer's screen).
        return room switch
        {
            EventRoom => DecisionKind.Event,
            MerchantRoom => DecisionKind.Shop,
            RestSiteRoom => DecisionKind.Rest,
            TreasureRoom => DecisionKind.Treasure,
            _ => DecisionKind.None,
        };
    }

    public int SeatStatusBits(int seat)
    {
        RunState run = Run;
        if (seat < 0 || seat >= run.Players.Count)
        {
            return 0;
        }
        Player p = run.Players[seat];
        int bits = 0;

        if (_seatProceeded[seat])
        {
            bits |= (int)SeatStatus.Proceeded;
        }
        try
        {
            MapSelectionSynchronizer mapSync = RunManager.Instance.MapSelectionSynchronizer;
            if (mapSync.GetVote(p) is MapVote v && v.mapGenerationCount == mapSync.MapGenerationCount)
            {
                bits |= (int)SeatStatus.VotedMap;
            }
        }
        catch
        {
        }

        if (MpSyncObserverPatches.IsSeatActReady(seat))
        {
            bits |= (int)SeatStatus.ActReady;
        }
        try
        {
            EventSynchronizer evSync = RunManager.Instance.EventSynchronizer;
            if (evSync.IsShared && evSync.GetPlayerVote(p).HasValue)
            {
                bits |= (int)SeatStatus.VotedSharedPage;
            }
        }
        catch
        {
        }

        try
        {
            if (HasVotedTreasure(seat, out _)
                || RunManager.Instance.TreasureRoomRelicSynchronizer.GetPlayerVote(p)?.voteReceived == true)
            {
                bits |= (int)SeatStatus.VotedTreasure;
            }
        }
        catch
        {
        }

        if (_seatRestSuccesses[seat] > 0)
        {
            bits |= (int)SeatStatus.RestDone;
        }
        return bits;
    }

    public bool IntentPerformed(Creature enemy) => MpSyncObserverPatches.IntentPerformed(enemy);

    public bool IsPotionQueued(PotionModel potion) => potion.IsQueued || _virtualClientPotionQueued(potion);
}
