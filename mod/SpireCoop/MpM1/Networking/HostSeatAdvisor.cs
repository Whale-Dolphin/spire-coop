// HostSeatAdvisor.cs -- the host computes advice FOR its subscribed friends' seats.
//
// Independent of the host's own coach: its F8 (off / Coach / Hints), its advice view
// ("AI only" hides the host's own advice) and whether the host's own seat still has a
// move this turn change nothing here. Triggers: a new board epoch, a room / combat
// change, a friend's pull request (their screen changed), and a slow refresh out of
// combat (votes and event pages move without an epoch).
//
//   * Combat with a team model (HELLO_ACK global_actions): ONE global forward (the
//     server caches the frame per board_epoch) scores every seat's rows; each friend
//     gets their own rows, renormalised, plus the team ranking and AI partners.
//   * Otherwise (out of combat, or a seat model): one mode="advisor" request per
//     subscribed seat over that seat's filtered action table.
//   * A friend's private prompt (card select / card reward / bundle / crystal) lives on
//     the friend's machine; the host cannot build it and says so (Unsupported).
//
// Main thread only, except the awaited inference reply (marshalled back).

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Core.Perspective;
using Sts2AiMp.Core.Protocol;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;

namespace SpireMentor;

internal sealed class HostSeatAdvisor
{
    /// <summary>Out of combat nothing bumps the epoch when a vote or an event page
    /// changes, so the host looks again this often while friends are subscribed.</summary>
    private const double OutOfCombatRefreshSeconds = 3.0;

    private readonly MpAdviceSyncManager _sync;
    private bool _inflight;
    private long _generation;
    private ulong _lastEpoch = ulong.MaxValue;
    private object? _lastRoom;
    private bool _lastInCombat;
    private double _lastRunAt = -100;
    private bool _pullRequested;

    public HostSeatAdvisor(MpAdviceSyncManager sync) => _sync = sync;

    public void Reset()
    {
        Interlocked.Increment(ref _generation);
        _inflight = false;
        _lastEpoch = ulong.MaxValue;
        _lastRoom = null;
        _lastRunAt = -100;
        _pullRequested = false;
    }

    /// <summary>A friend's screen changed (rate limited by the caller).</summary>
    public void RequestRefresh() => _pullRequested = true;

    public void Tick(RunState run, double now)
    {
        if (_inflight || !SimMpM1Runtime.IsReady)
        {
            return;
        }
        ulong epoch = SimMpM1Runtime.Controller?.WaitCoordinator?.BoardEpoch ?? 0UL;
        bool inCombat = CombatManager.Instance.IsInProgress;
        bool changed = epoch != _lastEpoch || !ReferenceEquals(run.CurrentRoom, _lastRoom) || inCombat != _lastInCombat;
        bool due = changed || _pullRequested || (!inCombat && now - _lastRunAt >= OutOfCombatRefreshSeconds);
        if (!due)
        {
            return;
        }
        _pullRequested = false;
        _lastEpoch = epoch;
        _lastRoom = run.CurrentRoom;
        _lastInCombat = inCombat;
        _lastRunAt = now;
        try
        {
            Run(run, epoch, inCombat);
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[HostSeatAdvisor] skipped: {ex.Message}");
        }
    }

    private void Run(RunState run, ulong epoch, bool inCombat)
    {
        ClientObsEncoder? encoder = SimMpM1Runtime.Encoder;
        ClientDecisionBuilder? builder = SimMpM1Runtime.LocalAdvisorBuilder;
        InferenceClient? client = SimMpM1Runtime.Client;
        if (encoder == null || builder == null || client == null)
        {
            return;
        }
        int[] seats = _sync.SubscribedSeats().Where(s => s >= 0 && s < run.Players.Count).Distinct().ToArray();
        if (seats.Length == 0)
        {
            return;
        }
        SimMpM1Runtime.LocalPromptTracker?.SyncLiveRoomState(run);
        bool global = inCombat && client.LastHandshake?.GlobalActions == true;
        long gen = Interlocked.Read(ref _generation);
        if (global && TryGlobal(run, epoch, seats, encoder, builder, client, gen))
        {
            return;
        }
        var jobs = new List<Task>();
        foreach (int seat in seats)
        {
            if (TryBuildSeatQuery(run, seat, epoch, encoder, builder, client, out Task? job))
            {
                jobs.Add(job!);
            }
        }
        if (jobs.Count > 0)
        {
            _inflight = true;
            _ = FinishAsync(jobs, gen);
        }
    }

    private async Task FinishAsync(List<Task> jobs, long gen)
    {
        try
        {
            await Task.WhenAll(jobs).ConfigureAwait(false);
        }
        catch (Exception)
        {
            // Each job logged its own failure.
        }
        Callable.From(() =>
        {
            if (gen == Interlocked.Read(ref _generation))
            {
                _inflight = false;
            }
        }).CallDeferred();
    }

    /// <summary>One global forward for every subscribed seat (combat, team model).</summary>
    private bool TryGlobal(RunState run, ulong epoch, int[] seats, ClientObsEncoder encoder,
        ClientDecisionBuilder builder, InferenceClient client, long gen)
    {
        // The frame needs a perspective seat that can act now; a friend's first.
        int hostSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        foreach (int perspective in seats.Append(hostSeat).Where(s => s >= 0 && s < run.Players.Count).Distinct())
        {
            Player p = run.Players[perspective];
            Decision? decision = ClientDecisionBuilder.RunWithSeatContext(p, () => builder.BuildForSeat(encoder.RunContext, perspective, perspective));
            if (decision == null || decision.Actions.Count == 0 || decision.Kind != DecisionKind.Combat)
            {
                continue;
            }
            byte[] raw = ClientDecisionBuilder.RunWithSeatContext(p, () => encoder.Encode(decision, SimMpM1Runtime.EpisodeId));
            byte[] spob = SeatPerspectiveFilter.GlobalSpobForSeat(raw, perspective, out int[] rowSeats);
            int[] kept = Enumerable.Range(0, rowSeats.Length).ToArray();
            var meta = new DecisionRequestMeta
            {
                Seat = perspective,
                NSeats = run.Players.Count,
                Mode = "advisor",
                AllowWait = false,
                CommMode = false,
                BoardEpoch = epoch,
                TeammateComm = new List<TeammateCommEntry>(),
                WaitingRelSeats = SimMpM1Runtime.Controller?.WaitCoordinator?.GetWaitingRelSeats(perspective),
                GlobalActions = true,
                HumanSeats = Enumerable.Range(0, run.Players.Count).Where(s => !SimAiPartner.IsPartner(run.Players[s].NetId)).ToArray(),
            };
            _inflight = true;
            _ = QueryAsync(client, meta, spob, gen, reply => _sync.PublishGlobalFrame(run, decision, kept, rowSeats, reply, epoch, true));
            return true;
        }
        return false;
    }

    private bool TryBuildSeatQuery(RunState run, int seat, ulong epoch, ClientObsEncoder encoder,
        ClientDecisionBuilder builder, InferenceClient client, out Task? job)
    {
        job = null;
        Player player = run.Players[seat];
        Decision? decision;
        try
        {
            decision = ClientDecisionBuilder.RunWithSeatContext(player, () => builder.BuildForSeat(encoder.RunContext, seat, seat));
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[HostSeatAdvisor] seat {seat} build failed: {ex.Message}");
            decision = null;
        }
        if (decision == null || decision.Actions.Count == 0)
        {
            // Nothing to compute for this seat right now: tell the friend instead of
            // leaving the previous screen's advice up. In a fight that just means no
            // move (turn ended, enemy turn); out of combat it is a screen only the
            // friend's machine holds (card select, card reward, bundle, crystal).
            bool inCombat = CombatManager.Instance.IsInProgress;
            _sync.RecordSeatAdvice(seat, new List<WireOptionEntry>(), epoch,
                inCombat ? AdviceScreenKind.Combat : AdviceScreenKind.None, unsupported: !inCombat, commOn: false);
            return false;
        }
        int autoGoldIdx = ClientDecisionBuilder.FindAutoGoldActionIndex(decision);
        if (autoGoldIdx >= 0)
        {
            string goldLabel = MpM1AdviceMapper.RowLabel(run, decision, autoGoldIdx, seat);
            var goldOpts = new List<WireOptionEntry>
            {
                new WireOptionEntry
                {
                    Label = goldLabel,
                    Action = "choose",
                    ProbPermille = 1000,
                    IsBest = true,
                },
            };
            _sync.RecordSeatAdvice(seat, goldOpts, epoch, (AdviceScreenKind)(byte)decision.Kind, unsupported: false, commOn: false);
            return false;
        }
        byte[] raw = ClientDecisionBuilder.RunWithSeatContext(player, () => encoder.Encode(decision, SimMpM1Runtime.EpisodeId));
        byte[] spob = SeatPerspectiveFilter.FilterSpobActionsForSeat(raw, seat, out int[] kept);
        if (kept.Length == 0)
        {
            _sync.RecordSeatAdvice(seat, new List<WireOptionEntry>(), epoch, (AdviceScreenKind)(byte)decision.Kind, unsupported: false, commOn: false);
            return false;
        }
        // The host is the comm hub, so a friend's seat may ask comm_on like the host's own.
        bool comm = SimMpM1Runtime.Settings.CommMode && client.LastHandshake?.SupportsComm == true;
        var meta = new DecisionRequestMeta
        {
            Seat = seat,
            NSeats = run.Players.Count,
            Mode = "advisor",
            AllowWait = false,
            CommMode = comm,
            BoardEpoch = epoch,
            TeammateComm = builder.CollectTeammateComm(seat, comm),
            WaitingRelSeats = SimMpM1Runtime.Controller?.WaitCoordinator?.GetWaitingRelSeats(seat),
            GlobalActions = false,
        };
        long gen = Interlocked.Read(ref _generation);
        job = QueryAsync(client, meta, spob, gen, reply =>
        {
            List<WireOptionEntry> opts = MpAdviceSyncManager.BuildSeatOptionsWire(run, seat, decision, kept, rowSeats: null, reply);
            _sync.RecordSeatAdvice(seat, opts, epoch, (AdviceScreenKind)(byte)decision.Kind, unsupported: false, commOn: reply.CommUsed);
        });
        return true;
    }

    private async Task QueryAsync(InferenceClient client, DecisionRequestMeta meta, byte[] spob, long gen, Action<DecisionReplyMessage> onMainThread)
    {
        try
        {
            DecisionReplyMessage reply = await client
                .RequestDecisionAsync(meta, spob, TimeSpan.FromMilliseconds(SimMpM1Runtime.Settings.InferenceTimeoutMs), CancellationToken.None)
                .ConfigureAwait(false);
            Callable.From(() =>
            {
                if (gen != Interlocked.Read(ref _generation))
                {
                    return;
                }
                try
                {
                    onMainThread(reply);
                }
                catch (Exception ex)
                {
                    ModLog.Warn($"[HostSeatAdvisor] reply for seat {meta.Seat} dropped: {ex.Message}");
                }
                if (meta.GlobalActions)
                {
                    _inflight = false;
                }
            }).CallDeferred();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[HostSeatAdvisor] query for seat {meta.Seat} failed: {ex.Message}");
            if (meta.GlobalActions)
            {
                Callable.From(() =>
                {
                    if (gen == Interlocked.Read(ref _generation))
                    {
                        _inflight = false;
                    }
                }).CallDeferred();
            }
        }
    }
}
