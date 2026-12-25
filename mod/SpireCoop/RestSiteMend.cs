namespace SpireMentor;

internal static class RestSiteMend
{
    // The wire ally index skips the actor. Never default a missing target
    // to the first teammate or reinterpret it as the exit button.
    public static int TargetSeat(int playerCount, int actor, int ally)
    {
        if (actor < 0 || actor >= playerCount || ally < 0 || ally >= playerCount - 1)
        {
            return -1;
        }
        return ally < actor ? ally : ally + 1;
    }
}
