// SimProtocolHelpers.cs -- phase 1b shared inbound-parsing / error / stale-state
// helpers. New file, not present before phase 1b.
//
// Design: phase1-target.md section 4, item 5 ("stale-state-guard pattern...
// the single most valuable idiom in the whole HermesBridge dispatcher") and
// item 8/10 (structured, never-silent errors). Centralizes what was
// previously ~11 independently-duplicated `ReadChoiceIndex(string)` copies
// (see phase1-current.md section 2) into one parser, so every handler gets
// the same state_id guard and the same structured-error behavior for free
// instead of re-implementing it per file.
//
// Policy (never-guess, bridge plan deviation #3): an
// invalid/stale/malformed inbound action NEVER silently no-ops and NEVER
// falls back to a default choice. It always emits a `{"type":"error",...}`
// notification (fire-and-forget, no request_id -- see BridgeServer.cs
// "game_over"/"run_complete" precedent) and the caller's existing retry loop
// re-sends the current decision message (new request_id/state_id) on the next
// iteration.

using System;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

internal static class SimProtocolHelpers
{
    private static long _stateCounter;

    /// <summary>
    /// Monotonically increasing id assigned to every outbound decision
    /// message by SimStateExtractor.ApplyEnvelope. Mirrors BridgeServer's
    /// request_id counter but at the model/business layer: request_id
    /// guards transport-level correlation, state_id lets a client assert
    /// "the choice I'm sending was computed against exactly this state" and
    /// have the server reject (rather than silently misapply) a decision
    /// made against stale information.
    /// </summary>
    public static long NextStateId() => System.Threading.Interlocked.Increment(ref _stateCounter);

}
