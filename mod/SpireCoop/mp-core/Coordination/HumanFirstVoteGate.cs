// HumanFirstVoteGate.cs -- "human first" timing for AI partner votes on shared screens
// (map travel, shared event page, treasure relic pick).
//
// The server follows the humans' map / shared-event vote and avoids a relic another seat already
// picked, which only works when the AI asks AFTER the humans voted. So an AI seat holds its
// DECISION_REQUEST while any human seat has not voted yet on that screen, for at most a grace
// period counted from when this seat first had this screen's decision available.

using System.Collections.Generic;

namespace Sts2AiMp.Core.Coordination;

public enum HumanFirstVerdict
{
    /// <summary>Not a vote screen, gate disabled, or no human seats: submit as before.</summary>
    NoWait,
    /// <summary>Some human seat has not voted yet and the grace period is still running.</summary>
    Wait,
    /// <summary>Every human seat has voted: submit now.</summary>
    HumansVoted,
    /// <summary>Humans still missing, but the grace period ran out: submit anyway.</summary>
    GraceExpired,
}

public static class HumanFirstVoteRule
{
    /// <param name="isHumanSeat">Per seat 0..n-1: true for a human, false for an AI partner.</param>
    /// <param name="hasVoted">Per seat 0..n-1: whether that seat already voted on this screen.</param>
    /// <param name="waitedSeconds">Time since this seat first had this screen's decision.</param>
    /// <param name="graceSeconds">Maximum hold; &lt;= 0 disables the gate.</param>
    /// <param name="requireAllHumans">true: hold until every human voted (treasure: avoid all their
    /// picks). false: release as soon as any human voted (map / shared event: follow that human and
    /// keep re-following later vote changes).</param>
    public static HumanFirstVerdict Evaluate(
        bool isVoteScreen,
        IReadOnlyList<bool> isHumanSeat,
        IReadOnlyList<bool> hasVoted,
        double waitedSeconds,
        double graceSeconds,
        bool requireAllHumans = true)
    {
        if (!isVoteScreen || graceSeconds <= 0)
        {
            return HumanFirstVerdict.NoWait;
        }
        bool anyHuman = false;
        bool anyHumanVoted = false;
        bool allHumansVoted = true;
        for (int s = 0; s < isHumanSeat.Count; s++)
        {
            if (!isHumanSeat[s])
            {
                continue;
            }
            anyHuman = true;
            if (s >= hasVoted.Count || !hasVoted[s])
            {
                allHumansVoted = false;
            }
            else
            {
                anyHumanVoted = true;
            }
        }
        if (!anyHuman)
        {
            return HumanFirstVerdict.NoWait;
        }
        if (allHumansVoted || (!requireAllHumans && anyHumanVoted))
        {
            return HumanFirstVerdict.HumansVoted;
        }
        return waitedSeconds >= graceSeconds ? HumanFirstVerdict.GraceExpired : HumanFirstVerdict.Wait;
    }
}

/// <summary>Result of one <see cref="HumanFirstWaitTracker.Step"/>: the verdict plus whether this
/// step started or ended a wait (each at most once per seat and screen, for logging).</summary>
public readonly record struct HumanFirstStep(HumanFirstVerdict Verdict, bool WaitStarted, bool WaitEnded, double WaitedSeconds)
{
    public bool ShouldHold => Verdict == HumanFirstVerdict.Wait;
}

/// <summary>
/// Per-seat first-seen timer for <see cref="HumanFirstVoteRule"/>. The timer restarts whenever
/// the seat's screen key changes (new act / floor / event page / map generation / relic round).
/// </summary>
public sealed class HumanFirstWaitTracker
{
    private sealed class SeatScreen
    {
        public string Key = "";
        public double FirstSeenSeconds;
        public bool WaitStarted;
        public bool WaitEnded;
    }

    private readonly Dictionary<int, SeatScreen> _bySeat = new();

    public void Reset() => _bySeat.Clear();

    public HumanFirstStep Step(
        int seat,
        string screenKey,
        bool isVoteScreen,
        IReadOnlyList<bool> isHumanSeat,
        IReadOnlyList<bool> hasVoted,
        double nowSeconds,
        double graceSeconds,
        bool requireAllHumans = true)
    {
        if (!isVoteScreen)
        {
            return new HumanFirstStep(HumanFirstVerdict.NoWait, false, false, 0);
        }
        if (!_bySeat.TryGetValue(seat, out SeatScreen? st) || st.Key != screenKey)
        {
            st = new SeatScreen { Key = screenKey, FirstSeenSeconds = nowSeconds };
            _bySeat[seat] = st;
        }
        double waited = nowSeconds - st.FirstSeenSeconds;
        HumanFirstVerdict verdict = HumanFirstVoteRule.Evaluate(isVoteScreen, isHumanSeat, hasVoted, waited, graceSeconds, requireAllHumans);
        bool started = false;
        bool ended = false;
        if (verdict == HumanFirstVerdict.Wait)
        {
            started = !st.WaitStarted;
            st.WaitStarted = true;
        }
        else if (st.WaitStarted && !st.WaitEnded)
        {
            ended = true;
            st.WaitEnded = true;
        }
        return new HumanFirstStep(verdict, started, ended, waited);
    }
}
