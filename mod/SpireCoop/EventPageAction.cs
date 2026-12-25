namespace SpireMentor;

internal enum EventPageAction { Wait, Choose, Proceed }

internal static class EventPageRule
{
    public static EventPageAction Evaluate(
        bool resolving, bool finished, bool voted, int buttonCount, bool singleProceed)
    {
        // The shared vote clears BEFORE the event's animation and rewards complete.
        if (resolving || buttonCount == 0)
        {
            return EventPageAction.Wait;
        }
        // The game synthesizes this button locally. It does not cast a vote,
        // so a stale vote must not hide it.
        if (finished)
        {
            return buttonCount == 1 && singleProceed ? EventPageAction.Proceed : EventPageAction.Wait;
        }
        return voted ? EventPageAction.Wait : EventPageAction.Choose;
    }
}
