// MpM1ServerRulesTests.cs -- auto-start rules for the M1 inference server:
// conf parsing, "empty cmd / port taken -> do not start", restart backoff,
// and (Unix) the /bin/sh watchdog script really runs the command.

using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using SpireMentor;

internal static class MpM1ServerRulesTests
{
    public static void Run(Action<string, string?, string?> check)
    {
        // --- conf parsing ---
        MpM1ServerConfig empty = Parse("{}");
        check("m1 server conf: defaults", empty.ToString(), MpM1ServerConfig.Default.ToString());
        check("m1 server conf: autostart defaults on", empty.Autostart.ToString(), "True");
        MpM1ServerConfig full = Parse("""
            {"mp_m1_server_autostart": false, "mp_m1_server_cmd": "  /opt/m1/run.sh ",
             "mp_m1_server_args": "--port 19042", "mp_m1_server_log": "/tmp/m1.log"}
            """);
        check("m1 server conf: autostart", full.Autostart.ToString(), "False");
        check("m1 server conf: cmd trimmed", full.Cmd, "/opt/m1/run.sh");
        check("m1 server conf: args", full.Args, "--port 19042");
        check("m1 server conf: log", full.Log, "/tmp/m1.log");
        MpM1ServerConfig wrongTypes = Parse("""{"mp_m1_server_autostart": "no", "mp_m1_server_cmd": 3}""");
        check("m1 server conf: wrong types keep defaults", wrongTypes.ToString(), MpM1ServerConfig.Default.ToString());

        // --- launch decision ---
        var withCmd = MpM1ServerConfig.Default with { Cmd = "/opt/m1/run.sh" };
        check("m1 server: cmd set, port free -> start",
            MpM1ServerRules.Decide(withCmd, portListening: false).ToString(), "Start");
        check("m1 server: port already listening -> do not start",
            MpM1ServerRules.Decide(withCmd, portListening: true).ToString(), "AlreadyListening");
        check("m1 server: empty cmd -> do not start",
            MpM1ServerRules.Decide(MpM1ServerConfig.Default, portListening: false).ToString(), "NoCommand");
        check("m1 server: autostart off -> do not start",
            MpM1ServerRules.Decide(withCmd with { Autostart = false }, portListening: false).ToString(), "Disabled");

        // --- restart backoff ---
        check("m1 server: backoff",
            string.Join(",", Enumerable.Range(1, MpM1ServerRules.MaxRestarts)
                .Select(i => MpM1ServerRules.RestartDelay(i).TotalSeconds)), "2,4,8");

        // --- port probe against a real listener on an ephemeral port ---
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        check("m1 server: probe sees a listener",
            MpM1ServerRules.IsPortListening(port, TimeSpan.FromSeconds(2)).ToString(), "True");
        listener.Stop();
        check("m1 server: probe sees a closed port",
            MpM1ServerRules.IsPortListening(port, TimeSpan.FromSeconds(2)).ToString(), "False");

        // --- Windows command line ---
        var bat = withCmd with { Cmd = @"C:\m1\run server.cmd", Args = "--x 1" };
        check("m1 server: windows .cmd via cmd.exe",
            MpM1ServerRules.WindowsLaunch(bat).ToString(), "(cmd.exe, /s /c \"\"C:\\m1\\run server.cmd\" --x 1\")");
        check("m1 server: windows exe direct",
            MpM1ServerRules.WindowsLaunch(withCmd with { Cmd = @"C:\m1\server.exe", Args = "" }).ToString(),
            "(C:\\m1\\server.exe, )");
        check("m1 server: windows .ps1 via powershell.exe",
            MpM1ServerRules.WindowsLaunch(withCmd with { Cmd = @"C:\m1\start server.ps1", Args = "--port 19042 --allow-compat-vocab" }).ToString(),
            "(powershell.exe, -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"C:\\m1\\start server.ps1\" --port 19042 --allow-compat-vocab)");

        check("m1 server: sh quote", MpM1ServerRules.ShQuote("/a b/it's.sh"), "'/a b/it'\\''s.sh'");
        if (!OperatingSystem.IsWindows())
        {
            check("m1 server: watchdog runs cmd with args and keeps its exit code", RunWatchdog(), "hello world|7");
            check("m1 server: SIGTERM to the watchdog also stops a non-exec launcher's child",
                RunWatchdogLauncherChildCleanup(), "child stopped");
        }
    }

    /// <summary>A launcher script that runs the "server" as a child without exec
    /// (like `python ...` in a .sh, or /usr/bin/env): stopping the watchdog
    /// must not leave that child running (it would keep the port busy).</summary>
    private static string RunWatchdogLauncherChildCleanup()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"m1 launcher {Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        string script = Path.Combine(dir, "launcher.sh");
        string pidFile = Path.Combine(dir, "child.pid");
        File.WriteAllText(script, "#!/bin/sh\nsleep 300 &\necho $! > \"$1\"\nwait\n");
        File.SetUnixFileMode(script, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        Process? p = null;
        try
        {
            var psi = new ProcessStartInfo { FileName = "/bin/sh" };
            psi.ArgumentList.Add("-c");
            psi.ArgumentList.Add(MpM1ServerRules.UnixWatchdogScript(
                MpM1ServerConfig.Default with { Cmd = script, Args = MpM1ServerRules.ShQuote(pidFile) }));
            psi.ArgumentList.Add("mp-m1-server");
            p = Process.Start(psi)!;
            int childPid = 0;
            for (int i = 0; i < 100 && childPid == 0; i++)
            {
                Thread.Sleep(50);
                if (File.Exists(pidFile) && int.TryParse(File.ReadAllText(pidFile).Trim(), out int v))
                {
                    childPid = v;
                }
            }
            if (childPid == 0)
            {
                return "no child pid";
            }
            using (Process term = Process.Start("kill", $"-TERM {p.Id}")!)
            {
                term.WaitForExit();
            }
            for (int i = 0; i < 100; i++)
            {
                if (!IsAlive(childPid))
                {
                    return "child stopped";
                }
                Thread.Sleep(50);
            }
            using (Process cleanup = Process.Start("kill", $"-KILL {childPid}")!)
            {
                cleanup.WaitForExit();
            }
            return "child survived";
        }
        finally
        {
            if (p != null && !p.HasExited)
            {
                p.Kill(entireProcessTree: true);
            }
            p?.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    private static bool IsAlive(int pid)
    {
        using Process probe = Process.Start(new ProcessStartInfo("kill", $"-0 {pid}") { RedirectStandardError = true })!;
        probe.WaitForExit();
        return probe.ExitCode == 0;
    }

    private static MpM1ServerConfig Parse(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return MpM1ServerConfig.FromJson(doc.RootElement);
    }

    /// <summary>The script /bin/sh really runs: a command path with a space,
    /// args parsed by the shell, stdout reaches us, the exit code survives.</summary>
    private static string RunWatchdog()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"m1 watchdog {Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        string script = Path.Combine(dir, "fake server.sh");
        File.WriteAllText(script, "#!/bin/sh\necho \"$1 $2\"\nexit 7\n");
        File.SetUnixFileMode(script, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        try
        {
            var psi = new ProcessStartInfo { FileName = "/bin/sh", RedirectStandardOutput = true };
            psi.ArgumentList.Add("-c");
            psi.ArgumentList.Add(MpM1ServerRules.UnixWatchdogScript(
                MpM1ServerConfig.Default with { Cmd = script, Args = "hello 'world'" }));
            psi.ArgumentList.Add("mp-m1-server");
            using Process p = Process.Start(psi)!;
            string output = p.StandardOutput.ReadToEnd().Trim();
            if (!p.WaitForExit(10_000))
            {
                p.Kill(entireProcessTree: true);
                return "timeout";
            }
            return $"{output}|{p.ExitCode}";
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
