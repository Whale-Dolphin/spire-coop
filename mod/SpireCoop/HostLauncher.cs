namespace SpireMentor;

/// <summary>Optional, locally installed host integration. No URI or command is supplied by the game.</summary>
public static class HostLauncher
{
    internal static Func<bool>? Request { get; private set; }

    public static void Register(Func<bool> start) => Request = start;
}
