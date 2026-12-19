// SimShutdown.cs -- one idempotent teardown for every exit path.
//
// There are two ways the mod can learn the game is going away, and neither
// is reliable on its own:
//
//   1. GameQuitPatch (NGame.Quit)      -- the main menu's Quit button. This
//      is the one that actually fires in practice.
//   2. AppDomain.ProcessExit           -- only if Godot happens to shut the
//      .NET runtime down gracefully.
//
// So this may be called more than once, from more than one thread, possibly
// while the scene tree is already half torn down. It runs once, in order,
// and swallows everything: nothing here may turn a quit into a hang. The mod
// starts no external process, so only its own sockets need closing.

using System;
using System.Threading;

namespace SpireMentor;

internal static class SimShutdown
{
    private static int _done;

    public static void Run(string reason)
    {
        if (Interlocked.Exchange(ref _done, 1) != 0)
        {
            return;
        }
        Logger.Log($"Shutting down ({reason}).");

#if SPIRE_MP_M1
        Guard(() => SimMpM1Runtime.Shutdown());
#endif
        Guard(() => BridgeServer.Instance.Stop());
    }

    private static void Guard(Action action)
    {
        try
        {
            action();
        }
        catch (Exception ex)
        {
            Logger.Log($"Shutdown step failed (ignored): {ex.Message}");
        }
    }
}
