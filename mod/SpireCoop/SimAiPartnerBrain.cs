// SimAiPartnerBrain.cs -- an AI partner's per-turn wait state, shown by the
// toolbar's "Partner go" and written by the M1 runtime
// (MpM1/Execution/PartnerBrainController.cs), which makes every decision.
//
// The old first-legal / :9002-advisor partner brain is gone: AI partners are
// played by the multiplayer M1 server only (SimAiPartner.IsSupported).

namespace SpireMentor;

internal sealed class SimAiPartnerBrain
{
    /// <summary>What the partner is waiting for in its combat turn, for the
    /// toolbar's "Partner go" (main thread).</summary>
    public PartnerWait Waiting { get; private set; }

    internal void SetWaiting(PartnerWait wait) => Waiting = wait;

    /// <summary>"Partner go" (toolbar, Shift+F6): play the rest of this turn
    /// now. False when nothing was released.</summary>
    public bool Go()
    {
#if SPIRE_MP_M1
        if (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            return SimMpM1Runtime.TriggerPartnerGo();
        }
#endif
        return false;
    }
}

/// <summary>Why an AI partner is not playing its combat turn yet
/// (SimAiPartnerBrain.Waiting); "Partner go" releases any of them.</summary>
internal enum PartnerWait
{
    None,
    /// <summary>"waits for your first play": a human has not played a card.</summary>
    FirstPlay,
    /// <summary>"waits until you end your turn".</summary>
    EndTurn,
    /// <summary>Its best move gets better after a human's setup play
    /// (wait_for_ally); held up to "holds for your setup play".</summary>
    SetupHold,
}
