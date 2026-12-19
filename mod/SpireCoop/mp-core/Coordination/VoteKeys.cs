// VoteKeys.cs -- once-only idempotency keys for native multiplayer vote rounds.
//
// ActChange(actIndex, actFloor) preserves the bug-fix insight from Spire Mentor's
// `spire-mentor-mod/PartnerVotes.cs`:
// MIT License, Copyright (c) 2026 Thomas Friedel (see repository NOTICE).
// The final act can have two distinct act-change rounds (after the final boss and at The Architect),
// distinguished by actFloor.

namespace Sts2AiMp.Core.Coordination;

public static class VoteKeys
{
    public static string ActChange(int actIndex, int actFloor) => $"act:{actIndex}:{actFloor}";

    public static string MapVote(int actIndex, int mapGenerationCount, int curRow, int curCol) =>
        $"map:{actIndex}:{mapGenerationCount}:{curRow}:{curCol}";

    public static string SharedEventVote(int actIndex, int actFloor, string eventId, uint pageIndex) =>
        $"event:{actIndex}:{actFloor}:{eventId}:{pageIndex}";

    public static string TreasureRelicVote(int actIndex, int actFloor) =>
        $"treasure:{actIndex}:{actFloor}";
}
