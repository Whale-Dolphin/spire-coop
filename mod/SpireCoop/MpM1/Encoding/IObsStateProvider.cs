using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;

namespace Sts2AiMp.Mod.Encoding;

/// <summary>
/// Public combat-history counters required by obs-schema-v1 GLOBAL 44..48
/// (mirrors SpireHost.Driver.EpisodeCounters without any RunDriver dependency).
/// </summary>
public sealed class PublicRunCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;

    public void Reset()
    {
        CombatsWon = 0;
        ElitesWon = 0;
        BossesWon = 0;
        LastWonRoomType = -1;
        LastWonTotalFloor = -1;
    }
}

/// <summary>
/// Minimal state surface decoupling SpireHost.Obs.ObsEncoder from SpireHost.Driver.RunContext.
/// Covers ALL 10 _ctx.* call sites in SpireHost.Obs/Encoding:
///   1. Run (ObsEncoder.cs:160)
///   2. RunManager (ObsEncoder.PublicV2.cs:1016, 1080, 1141)
///   3. Counters (ObsEncoder.cs:413)
///   4. SeatScreen (ObsEncoder.cs:425)
///   5. SeatStatusBits (ObsEncoder.cs:426)
///   6. IntentPerformed (ObsEncoder.Combat.cs:210)
///   7. IsPotionQueued (ObsEncoder.Items.cs:183)
///   8. DrawKnowledge (ObsEncoder.Cards.cs:186, 249)
/// </summary>
public interface IObsStateProvider
{
    RunState Run { get; }
    RunManager RunManager { get; }
    PublicRunCounters Counters { get; }

    /// <summary>obs-schema-v1 DecisionKind currently open on seat s (GLOBAL 52+s).</summary>
    DecisionKind SeatScreen(int seat);

    /// <summary>Erratum H5 SeatStatus bitmask for seat s (GLOBAL 56+s).</summary>
    int SeatStatusBits(int seat);

    /// <summary>True if enemy has started its move in the current enemy turn (hidden intent).</summary>
    bool IntentPerformed(Creature enemy);

    /// <summary>True if potion use has been requested and not yet resolved.</summary>
    bool IsPotionQueued(PotionModel potion);

    /// <summary>Per-player publicly known draw-pile top/bottom slots (when KnownDrawPositions is set).</summary>
    DrawPileKnowledge DrawKnowledge { get; }
}
