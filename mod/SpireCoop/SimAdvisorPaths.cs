// SimAdvisorPaths.cs -- where the externally launched advisor keeps its files.
//
// The mod never starts or stops another program (Mega Crit's Workshop rules):
// the player runs the SpireCoop Launcher, which starts the single-player
// advisor (connects to BridgeServer, 127.0.0.1:9002) and the multiplayer M1
// server (127.0.0.1:19042). The mod only reads the paths both sides agree on.

using System;
using System.IO;

namespace SpireMentor;

internal static class SimAdvisorPaths
{
    private const int DefaultPort = 9002;
    private const int DefaultControlPort = 8079;

    /// <summary>
    /// <c>advisor_stdout.log</c>, or <c>advisor_stdout.&lt;port&gt;.log</c> off the
    /// default port (one log per game instance, as the launcher writes them).
    /// </summary>
    internal static string StdoutLogPath(int port) =>
        Path.Combine(AppDataDir(), port == 0 || port == DefaultPort
            ? "advisor_stdout.log"
            : $"advisor_stdout.{port}.log");

    /// <summary>The advisor's control-plane port for a bridge port: the
    /// default 8079, shifted by the bridge's offset from 9002.</summary>
    internal static int ControlPort(int bridgePort) =>
        bridgePort == 0 || bridgePort == DefaultPort
            ? DefaultControlPort
            : DefaultControlPort + bridgePort - DefaultPort;

    /// <summary>
    /// %LOCALAPPDATA%\SpireCoop -- the one user-writable home for advisor
    /// logs and (packaged installs) the config. The mod dir itself is
    /// Program Files on a default Steam install.
    /// </summary>
    internal static string AppDataDir()
    {
        string dir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "SpireCoop");
        Directory.CreateDirectory(dir);
        return dir;
    }
}
