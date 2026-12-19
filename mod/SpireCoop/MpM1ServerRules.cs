// MpM1ServerRules.cs -- game-free rules for auto-starting the multiplayer M1
// inference server (MpM1/MpM1ServerProcess.cs owns the process itself).
//
// Lives outside MpM1/ so SimConfig (compiled in every build) can hold the
// parsed config and tests/unit can link it without the game.

using System;
using System.Net.Sockets;
using System.Text.Json;

namespace SpireMentor;

/// <summary>The four <c>mp_m1_server_*</c> fields of SpireMentor.conf.</summary>
public sealed record MpM1ServerConfig(bool Autostart, string Cmd, string Args, string Log)
{
    public static readonly MpM1ServerConfig Default = new(Autostart: true, Cmd: "", Args: "", Log: "");

    /// <summary>Missing or wrongly typed fields keep their default, like every
    /// other SimConfig field.</summary>
    public static MpM1ServerConfig FromJson(JsonElement root) => new(
        Autostart: root.TryGetProperty("mp_m1_server_autostart", out JsonElement a) &&
                   (a.ValueKind == JsonValueKind.True || a.ValueKind == JsonValueKind.False)
            ? a.GetBoolean()
            : Default.Autostart,
        Cmd: ReadString(root, "mp_m1_server_cmd").Trim(),
        Args: ReadString(root, "mp_m1_server_args").Trim(),
        Log: ReadString(root, "mp_m1_server_log").Trim());

    private static string ReadString(JsonElement root, string name) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString() ?? ""
            : "";
}

public enum MpM1ServerDecision
{
    Start,
    /// <summary>mp_m1_server_autostart=false.</summary>
    Disabled,
    /// <summary>mp_m1_server_cmd empty: the pre-autostart behaviour (connect only).</summary>
    NoCommand,
    /// <summary>Something already listens on the port (e.g. a server the user
    /// started by hand): connect to it, never start a competitor.</summary>
    AlreadyListening,
}

public static class MpM1ServerRules
{
    public const int MaxRestarts = 3;

    public static MpM1ServerDecision Decide(MpM1ServerConfig config, bool portListening)
    {
        if (!config.Autostart)
        {
            return MpM1ServerDecision.Disabled;
        }
        if (config.Cmd.Length == 0)
        {
            return MpM1ServerDecision.NoCommand;
        }
        return portListening ? MpM1ServerDecision.AlreadyListening : MpM1ServerDecision.Start;
    }

    /// <summary>Delay before restart number <paramref name="attempt"/> (1-based):
    /// 2 s, 4 s, 8 s.</summary>
    public static TimeSpan RestartDelay(int attempt) => TimeSpan.FromSeconds(1 << Math.Clamp(attempt, 1, 10));

    /// <summary>Whether a TCP connect to 127.0.0.1:<paramref name="port"/>
    /// succeeds. The M1 server treats a connect-then-close as a clean EOF
    /// (spire_coop.mod_bridge.protocol.read_envelope returns None).
    /// Blocks up to <paramref name="timeout"/>; call it off the main thread.</summary>
    public static bool IsPortListening(int port, TimeSpan timeout)
    {
        try
        {
            using var client = new TcpClient();
            return client.ConnectAsync("127.0.0.1", port).Wait(timeout) && client.Connected;
        }
        catch (Exception)
        {
            // Refused (nobody listening) surfaces as an AggregateException.
            return false;
        }
    }

    /// <summary>
    /// The <c>/bin/sh -c</c> script that runs the server on Linux/macOS. The
    /// command line is <c>"&lt;cmd&gt;" &lt;args&gt;</c>, args parsed by the shell.
    /// A background watcher polls the shell's parent (the game) once a second
    /// and sends SIGTERM to the server once the game is gone -- the Unix
    /// stand-in for the Windows kill-on-close job, covering a crash or
    /// SIGKILL of the game that never reaches managed shutdown code.
    /// The server's direct children are signalled first: with a launcher
    /// script (or /usr/bin/env) that does not exec, $c is the launcher and
    /// python is its child, which would otherwise outlive the game and keep
    /// the port busy.
    /// </summary>
    public static string UnixWatchdogScript(MpM1ServerConfig config)
    {
        string line = ShQuote(config.Cmd) + (config.Args.Length > 0 ? " " + config.Args : "");
        const string stop = "pkill -TERM -P $c 2>/dev/null; kill -TERM $c 2>/dev/null";
        return
            line + " </dev/null &\n" +
            "c=$!\n" +
            "( while kill -0 $PPID 2>/dev/null; do sleep 1; done; " + stop + " ) </dev/null >/dev/null 2>&1 &\n" +
            "w=$!\n" +
            "trap '" + stop + "' TERM INT HUP\n" +
            "wait $c; rc=$?\n" +
            // A trapped signal interrupts the first wait; wait for the server to finish.
            "kill -0 $c 2>/dev/null && { wait $c; rc=$?; }\n" +
            "kill $w 2>/dev/null\n" +
            "exit $rc\n";
    }

    /// <summary>Single-quote for /bin/sh: <c>'</c> becomes <c>'\''</c>.</summary>
    public static string ShQuote(string s) => "'" + s.Replace("'", "'\\''") + "'";

    /// <summary>Windows: a .cmd/.bat runs through cmd.exe, a .ps1 through
    /// powershell.exe (CreateProcess cannot start either), anything else directly.</summary>
    public static (string FileName, string Arguments) WindowsLaunch(MpM1ServerConfig config)
    {
        string ext = System.IO.Path.GetExtension(config.Cmd).ToLowerInvariant();
        if (ext is ".cmd" or ".bat")
        {
            return ("cmd.exe", $"/s /c \"\"{config.Cmd}\" {config.Args}\"");
        }
        if (ext == ".ps1")
        {
            string args = $"-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{config.Cmd}\"";
            return ("powershell.exe", config.Args.Length > 0 ? args + " " + config.Args : args);
        }
        return (config.Cmd, config.Args);
    }
}
