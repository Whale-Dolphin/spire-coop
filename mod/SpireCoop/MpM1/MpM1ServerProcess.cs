// MpM1ServerProcess.cs -- auto-start the local M1 inference server
// (127.0.0.1:<mp_m1_port>) when the mod loads, so multiplayer AI partners and
// the co-op advisor work without the player starting it in a terminal.
//
// Rules (MpM1ServerRules.cs): mp_m1_server_cmd empty or autostart off -> do
// nothing (SimMpM1Runtime only connects, as before); something already
// listening on the port -> use it, never start a competitor.
//
// The server we start:
//   - stdout/stderr appended to mp_m1_server_log (default
//     <LocalApplicationData>/SpireMentor/mp_m1_server.log).
//   - Windows: started suspended and adopted into SimJobObject's
//     kill-on-close job, like the advisor.
//   - Linux/macOS: runs under MpM1ServerRules.UnixWatchdogScript, which
//     SIGTERMs it once the game process is gone.
//   - Stopped by SimShutdown (whole process tree).
//   - An unexpected exit restarts it up to MaxRestarts times (2/4/8 s apart);
//     after that the action log says where the log is.
//
// SimMpM1Runtime's background reconnect (every 2 s in multiplayer) picks the
// server up once it listens -- it only opens the port after the model loads.
// Nothing here runs on the main thread except Start()'s Task.Run.

using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;

namespace SpireMentor;

internal static class MpM1ServerProcess
{
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromMilliseconds(500);
    /// <summary>A server that ran this long before dying earns its restarts back.</summary>
    private static readonly TimeSpan HealthyUptime = TimeSpan.FromSeconds(60);

    private static readonly object _lock = new();
    private static IAdvisorChild? _child;
    private static StopFlag? _currentStopFlag;
    private static bool _stopped;
    private static int _restarts;
    private static int _port;
    private static MpM1ServerConfig _config = MpM1ServerConfig.Default;

    /// <summary>Per-launch "we killed it on purpose" flag (see SimAdvisorProcess.StopFlag).</summary>
    private sealed class StopFlag { public bool Value; }

    public static void Start(MpM1ServerConfig config, int port)
    {
        _config = config;
        _port = port;
        _ = Task.Run(() => Launch(isRestart: false));
    }

    private static void Launch(bool isRestart)
    {
        bool listening = MpM1ServerRules.IsPortListening(_port, ProbeTimeout);
        MpM1ServerDecision decision = MpM1ServerRules.Decide(_config, listening);
        switch (decision)
        {
            case MpM1ServerDecision.Disabled:
                Logger.Log("[MpM1Server] Autostart off (mp_m1_server_autostart=false); connecting only.");
                return;
            case MpM1ServerDecision.NoCommand:
                Logger.Log("[MpM1Server] mp_m1_server_cmd not set; start the M1 server yourself.");
                return;
            case MpM1ServerDecision.AlreadyListening:
                Logger.Log($"[MpM1Server] 127.0.0.1:{_port} already listening; using that server, not starting one.");
                return;
        }

        string logPath = LogPath();
        lock (_lock)
        {
            if (_stopped || _child != null)
            {
                return;
            }
            TextWriter? logWriter = null;
            IAdvisorChild? child = null;
            try
            {
                if (!File.Exists(_config.Cmd))
                {
                    throw new FileNotFoundException($"mp_m1_server_cmd not found: {_config.Cmd}");
                }
                Directory.CreateDirectory(Path.GetDirectoryName(logPath)!);
                SimAdvisorProcess.RotateOversizedLog(logPath);
                logWriter = TextWriter.Synchronized(new StreamWriter(new FileStream(
                    logPath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete)));
                SimAdvisorProcess.TryWrite(logWriter,
                    $"--- M1 server {(isRestart ? "restarted" : "launched")} {DateTime.Now:yyyy-MM-dd HH:mm:ss}: {_config.Cmd} {_config.Args} ---");
                child = AdvisorChild.Start(BuildStartInfo(), process => SimJobObject.Adopt(process));
                _child = child;
                var stopFlag = new StopFlag();
                _currentStopFlag = stopFlag;
                Logger.Log($"[MpM1Server] Started M1 server (pid {child.Process.Id}); output -> {logPath}");
                _ = MonitorAsync(child, logWriter, stopFlag, DateTime.UtcNow);
            }
            catch (Exception ex)
            {
                if (child != null)
                {
                    KillTree(child.Process);
                    child.Dispose();
                }
                _child = null;
                if (logWriter != null)
                {
                    SimAdvisorProcess.TryWrite(logWriter, $"--- launch failed: {ex.Message} ---");
                    logWriter.Dispose();
                }
                Logger.Log($"[MpM1Server] Launch failed: {ex.Message}");
                ScheduleRestartLocked(logPath);
            }
        }
    }

    private static ProcessStartInfo BuildStartInfo()
    {
        if (OperatingSystem.IsWindows())
        {
            (string fileName, string arguments) = MpM1ServerRules.WindowsLaunch(_config);
            return new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                WorkingDirectory = Path.GetDirectoryName(_config.Cmd),
            };
        }
        var psi = new ProcessStartInfo
        {
            FileName = "/bin/sh",
            WorkingDirectory = Path.GetDirectoryName(_config.Cmd),
        };
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(MpM1ServerRules.UnixWatchdogScript(_config));
        psi.ArgumentList.Add("mp-m1-server"); // $0
        // A pipe makes Python block-buffer stdout; the log should be live.
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        return psi;
    }

    private static async Task MonitorAsync(IAdvisorChild child, TextWriter logWriter, StopFlag stopFlag, DateTime startedUtc)
    {
        int code = -1;
        try
        {
            await Task.WhenAll(
                ReadOutputAsync(child.StandardOutput, logWriter),
                ReadOutputAsync(child.StandardError, logWriter),
                child.Process.WaitForExitAsync()).ConfigureAwait(false);
            code = child.Process.ExitCode;
            SimAdvisorProcess.TryWrite(logWriter, $"--- M1 server exited ({code}) ---");
        }
        catch (Exception ex)
        {
            Logger.Log($"[MpM1Server] Output/exit monitoring failed: {ex.Message}");
        }
        finally
        {
            lock (_lock)
            {
                if (ReferenceEquals(_child, child))
                {
                    _child = null;
                    if (!stopFlag.Value && !_stopped)
                    {
                        Logger.Log($"[MpM1Server] M1 server exited unexpectedly (code {code}).");
                        if (DateTime.UtcNow - startedUtc >= HealthyUptime)
                        {
                            _restarts = 0;
                        }
                        ScheduleRestartLocked(LogPath());
                    }
                }
            }
            // After _child is cleared, so Stop() never kills a disposed Process.
            try
            {
                logWriter.Dispose();
            }
            catch (IOException)
            {
            }
            child.Dispose();
        }
    }

    private static void ScheduleRestartLocked(string logPath)
    {
        if (_stopped)
        {
            return;
        }
        if (_restarts >= MpM1ServerRules.MaxRestarts)
        {
            Logger.Log($"[MpM1Server] Giving up after {MpM1ServerRules.MaxRestarts} restarts; see {logPath}");
            SimActionLog.Note(L10n.F("M1 server failed to start, see the log: {0}", logPath));
            return;
        }
        _restarts++;
        TimeSpan delay = MpM1ServerRules.RestartDelay(_restarts);
        Logger.Log($"[MpM1Server] Restart {_restarts}/{MpM1ServerRules.MaxRestarts} in {delay.TotalSeconds:0} s.");
        _ = Task.Delay(delay).ContinueWith(_ => Launch(isRestart: true), TaskScheduler.Default);
    }

    private static async Task ReadOutputAsync(StreamReader reader, TextWriter logWriter)
    {
        while (await reader.ReadLineAsync().ConfigureAwait(false) is { } line)
        {
            SimAdvisorProcess.TryWrite(logWriter, line);
            // spire_coop.mod_bridge.server prints this once the model is loaded.
            if (line.Contains("listening on 127.0.0.1"))
            {
                Logger.Log($"[MpM1Server] {line}");
            }
        }
    }

    /// <summary>SimShutdown: stop the server we started (never one we found
    /// already listening) and cancel any pending restart.</summary>
    public static void Stop()
    {
        lock (_lock)
        {
            _stopped = true;
            if (_currentStopFlag != null)
            {
                _currentStopFlag.Value = true;
            }
            if (_child != null)
            {
                KillTree(_child.Process);
                Logger.Log("[MpM1Server] M1 server stopped.");
            }
            _child = null;
        }
    }

    private static void KillTree(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[MpM1Server] Stop failed: {ex.Message}");
        }
    }

    private static string LogPath() =>
        _config.Log.Length > 0 ? _config.Log : Path.Combine(SimAdvisorProcess.AppDataDir(), "mp_m1_server.log");
}
