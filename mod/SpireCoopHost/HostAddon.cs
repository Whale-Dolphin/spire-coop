using Godot;
using MegaCrit.Sts2.Core.Modding;

namespace SpireCoopHost;

[ModInitializer(nameof(Initialize))]
public static class HostAddon
{
    public static void Initialize()
    {
        SpireMentor.HostLauncher.Register(() => OS.ShellOpen("spirecoop://start") == Error.Ok);
        GD.Print("[SpireCoopHost] In-game AI start available.");
    }
}
