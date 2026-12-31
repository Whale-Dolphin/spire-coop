// SimMpM1Runtime.cs -- unified multiplayer M1 runtime inside SpireMentor.
//
// Owns:
//   - Fail-closed ClientObsEncoder (vocab.json / catalog.json + sts2.dll SHA-256).
//   - Single loopback TCP InferenceClient to 127.0.0.1:<mp_m1_port> (default 19042),
//     shared by AI partner decisions (mode="partner") and local advisor queries (mode="advisor").
//   - PartnerBrainController + ClientObsStateProvider + SyncedActionDispatcher + PartnerChoiceResolver.
//   - Throttled background reconnect when :19042 is not yet started or restarts (never blocks main thread,
//     never falls back to old SimAiPartnerBrain or :9002 graft).
//
// Solo isolation:
//   - Every tick and event handler exits immediately when !SimMp.IsMultiplayer.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;
using Sts2AiMp.Core.Config;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Core.Protocol;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;
using Sts2AiMp.Mod.Execution;
using Sts2AiMp.Mod.Patches;
using Sts2AiMp.Mod.Transport;

namespace SpireMentor;

internal static class SimMpM1Runtime
{
    private static readonly TimeSpan ReconnectInterval = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan ConnectTimeout = TimeSpan.FromSeconds(3);

    private static bool _installed;
    private static bool _eventsWired;
    private static string _modDir = ".";
    private static ModSettings _settings = new();
    private static InferenceClient? _client;
    private static ClientObsEncoder? _encoder;
    private static ClientObsStateProvider? _stateProvider;
    private static SyncedActionDispatcher? _dispatcher;
    private static PartnerChoiceResolver? _choiceResolver;
    private static ClientDecisionBuilder? _builder;
    private static LocalAdvisorPromptTracker? _localPromptTracker;
    private static ClientDecisionBuilder? _localAdvisorBuilder;
    private static PartnerBrainController? _controller;
    private static RunState? _configuredRun;
    private static TreasureRoomRelicSynchronizer? _subscribedTreasureSync;

    private static int _connecting;
    private static DateTime _lastConnectAttemptUtc = DateTime.MinValue;
    private static DateTime _lastVocabRetryUtc = DateTime.MinValue;
    private static DateTime _lastInstalledCheckUtc = DateTime.MinValue;
    private static bool _cachedLauncherInstalled;
    private static DateTime _lastAutoWakeUtc = DateTime.MinValue;
    private static long _lastSeedLength = -1;
    private static DateTime _lastSeedWriteUtc = DateTime.MinValue;
    private static string? _lastLoggedConnectError;

    public static bool Enabled => SimConfig.Instance.MpM1Enabled;
    public static bool IsInstalled => _installed;
    public static bool IsConnected => _client is { IsConnected: true };
    public static bool IsReady => _installed && Enabled && _encoder != null && IsConnected;
    public static string? LoadError { get; private set; }
    public static string? LastConnectError { get; private set; }
    public static int EpisodeId => _controller?.EpisodeId ?? 1;

    public static string InstalledMarkerPath => Path.Combine(SimAdvisorPaths.AppDataDir(), "installed.json");

    public static bool IsLauncherInstalled
    {
        get
        {
            DateTime now = DateTime.UtcNow;
            if ((now - _lastInstalledCheckUtc) >= TimeSpan.FromSeconds(2))
            {
                _lastInstalledCheckUtc = now;
                try
                {
                    _cachedLauncherInstalled = File.Exists(InstalledMarkerPath);
                }
                catch
                {
                    _cachedLauncherInstalled = false;
                }
            }
            return _cachedLauncherInstalled;
        }
    }

    private static DateTime _nextPhaseRead;
    private static string _phase = "";
    public static string StartupPhase
    {
        get
        {
            if (IsConnected) return "ready";
            var now = DateTime.UtcNow;
            if (now >= _nextPhaseRead)
            {
                _nextPhaseRead = now.AddMilliseconds(500);
                _phase = "";
                try
                {
                    var info = new FileInfo(Path.Combine(SimAdvisorPaths.AppDataDir(), "startup.txt"));
                    if (info.Exists && info.Length <= 32 && (info.LastWriteTimeUtc - _lastAutoWakeUtc).TotalSeconds >= -1)
                    {
                        var value = File.ReadAllText(info.FullName).Trim();
                        double age = (now - info.LastWriteTimeUtc).TotalSeconds;
                        _phase = value switch
                        {
                            "tables" when age < 305 => value,
                            "starting" or "model" when age < 120 => value,
                            "listening" when age < 8 => value,
                            "failed" when age < 600 => value,
                            _ => "",
                        };
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            if (_phase.Length > 0) return _phase;
            return (now - _lastAutoWakeUtc).TotalSeconds < 15 ? "starting" : "";
        }
    }

    public static bool IsAutoWakePending => StartupPhase is "tables" or "starting" or "model" or "listening";
    public static string StartupLabel => StartupPhase switch
    {
        "tables" => L10n.IsZh ? "等待游戏词表 · 请回主菜单" : "Waiting for data · open main menu",
        "model" => L10n.IsZh ? "正在加载 AI 模型…" : "Loading AI model…",
        "listening" => L10n.IsZh ? "正在连接 AI…" : "Connecting to AI…",
        "failed" => L10n.IsZh ? "启动失败 · 请运行 Diagnose-SpireCoop" : "Start failed · run Diagnose-SpireCoop",
        _ => L10n.IsZh ? "正在启动 AI…" : "Starting AI…",
    };

    public static bool CopyDiagnostics()
    {
        try
        {
            string device = IsConnected ? ConnectedDeviceLabel : "offline";
            string phase = StartupPhase;
            if (phase.Length == 0) phase = "idle";
            string text = $"SpireCoop {MainFile.ModVersion} | {Godot.OS.GetName()} | installed={IsLauncherInstalled} | " +
                $"host={CanStart} | tables={_encoder != null} | state={phase} | AI={device}";
            Godot.DisplayServer.ClipboardSet(text);
            return Godot.DisplayServer.ClipboardGet() == text;
        }
        catch { return false; }
    }

    public static string ConnectedDeviceLabel
    {
        get
        {
            HelloAckMessage? ack = _client?.LastHandshake;
            if (ack == null || !ack.Ok)
            {
                return "";
            }
            if (!string.IsNullOrWhiteSpace(ack.DeviceLabel))
            {
                return ack.DeviceLabel;
            }
            return ack.Device switch
            {
                "dml-hybrid" => "DirectML GPU",
                "cuda" or "cuda-hybrid" => "CUDA GPU",
                "mps" or "mps-hybrid" => "Apple MPS",
                _ => ack.Device,
            };
        }
    }

    internal static ModSettings Settings => _settings;
    internal static InferenceClient? Client => _client;
    internal static ClientObsEncoder? Encoder => _encoder;
    internal static ClientObsStateProvider? StateProvider => _stateProvider;
    internal static ClientDecisionBuilder? Builder => _builder;
    internal static LocalAdvisorPromptTracker? LocalPromptTracker => _localPromptTracker;
    internal static ClientDecisionBuilder? LocalAdvisorBuilder => _localAdvisorBuilder;
    internal static PartnerChoiceResolver? ChoiceResolver => _choiceResolver;
    internal static PartnerBrainController? Controller => _controller;

    public static void Install(Harmony harmony)
    {
        if (_installed)
        {
            return;
        }
        if (!Enabled)
        {
            Logger.Log("[MpM1] Disabled by config (mp_m1_enabled=false).");
            return;
        }

        _installed = true;
        _modDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) ?? ".";
        _settings = BuildModSettings(SimConfig.Instance);

        Logger.Log($"[MpM1] Installing unified multiplayer M1 runtime (port={_settings.ServerPort}, comm={_settings.CommMode}, wait={_settings.EnableWait}, reset_flags={_settings.ResetFlags}).");

        MpSyncObserverPatches.Install(harmony);
        HostModPresence.Install(harmony);

        _client = new InferenceClient(_settings.ServerPort)
        {
            OnFrame = CommunityRecorder.Frame,
            OnReply = CommunityRecorder.Reply,
            OnEstimate = CommunityRecorder.Estimate,
        };
        _stateProvider = new ClientObsStateProvider(
            IsAnyPartnerPotionQueued,
            seat => _choiceResolver?.HasOpenRewardScreen(seat) ?? false);
        _dispatcher = new SyncedActionDispatcher();
        _choiceResolver = new PartnerChoiceResolver(_dispatcher, _stateProvider);
        _builder = new ClientDecisionBuilder(_choiceResolver);
        _localPromptTracker = new LocalAdvisorPromptTracker(_stateProvider, _choiceResolver);
        _localAdvisorBuilder = new ClientDecisionBuilder(_localPromptTracker);
        _controller = new PartnerBrainController(
            _client,
            _stateProvider,
            _builder,
            _dispatcher,
            _choiceResolver,
            _settings);

        WireEvents();
        TryLoadEncoder();
        if (_encoder != null)
        {
            // The player starts the M1 server (SpireCoop Launcher); the mod
            // only connects, retrying every 2 s in the background.
            TriggerReconnectIfNeeded(force: true);
        }
    }

    public static void TickMainThread()
    {
        if (!_installed || !Enabled || _controller == null)
        {
            return;
        }

        bool showWin = SpireMentorModConfig.AiTeamWin && SimMp.IsMultiplayer && !SimActions.HostSyncOnly;
        if (_client != null && _client.TeamWin.SetEnabled(showWin) && !showWin && _client.IsConnected)
            _ = StopTeamWinAsync(_client);

        // Auto-export vocab.json + catalog.json on main menu as soon as ModelDb is ready,
        // and hot-re-export if SpireCoop Launcher later drops/updates vocab_seed.json while
        // the game is already sitting on the main menu or not yet connected.
        if ((DateTime.UtcNow - _lastVocabRetryUtc) >= ReconnectInterval)
        {
            if (_encoder == null)
            {
                _lastVocabRetryUtc = DateTime.UtcNow;
                TryLoadEncoder();
                if (_encoder != null && SimMp.IsMultiplayer)
                {
                    TriggerReconnectIfNeeded(force: true);
                }
            }
            else if (!SimMp.IsMultiplayer || !IsConnected)
            {
                _lastVocabRetryUtc = DateTime.UtcNow;
                TryReloadIfSeedChanged();
            }
        }

        if (!SimMp.IsMultiplayer)
        {
            return;
        }

        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run != null && !ReferenceEquals(run, _configuredRun))
        {
            ConfigureControllerForRun(run);
        }

        // Before the local-server check: a host must tell friends its server went
        // offline, and a friend needs no local server at all.
        MpAdviceSyncManager.Instance.TickMainThread();

        if (_encoder != null && _client != null && !_client.IsConnected)
        {
            TriggerReconnectIfNeeded(force: false);
            return;
        }

        // P0-5: a friend showing the host's advice must not let its own controller
        // re-stamp the shared board with a local epoch (the host's team moves would
        // read as stale and flicker).
        if (MpAdviceSyncManager.Instance.IsRemoteAuthoritative)
        {
            return;
        }
        _controller.TickMainThread();
    }

    private static async Task StopTeamWinAsync(InferenceClient client)
    {
        try { await client.SendStateEventAsync(new StateEventMessage { Event = "team_win_off" }); }
        catch (Exception ex) { ModLog.Warn($"Team win stop skipped: {ex.Message}"); }
    }

    public static void EnsureRunConfigured(RunState run)
    {
        if (_installed && Enabled && !ReferenceEquals(run, _configuredRun))
        {
            ConfigureControllerForRun(run);
        }
    }

    public static bool TriggerPartnerGo() => _controller?.TriggerPartnerGo() ?? false;

    public const string ReleasesUrl = "https://github.com/Whale-Dolphin/spire-coop/releases";
    private const string InstallerRoot = "https://spirecoop.yf-cheng.com/downloads/v0.1.6/";
    private static string HostPlatform => Godot.OS.GetName() switch
    {
        "Windows" => "Windows",
        "macOS" when System.Runtime.InteropServices.RuntimeInformation.OSArchitecture ==
            System.Runtime.InteropServices.Architecture.Arm64 => "Mac",
        _ => ""
    };
    public static string WorkshopInstallerUrl => HostPlatform switch
    {
        "Windows" => InstallerRoot + "SpireCoop-Workshop-Windows-x64.zip",
        "Mac" => InstallerRoot + "SpireCoop-Workshop-Mac-arm64.zip",
        _ => ReleasesUrl + "/tag/v0.1.6"
    };
    public static string DownloadLabel => HostPlatform.Length == 0
        ? (L10n.IsZh ? "复制发布页链接" : "Copy release link")
        : (L10n.IsZh ? $"复制 {HostPlatform} 下载链接" : $"Copy {HostPlatform} link");
    public static string SetupHint
    {
        get
        {
            if (HostPlatform.Length == 0)
                return L10n.IsZh ? "好友可直接查看提示。房主安装包支持 Windows x64 和 Apple Silicon Mac。"
                    : "Guests can view advice. Host installers support Windows x64 and Apple Silicon Macs.";
            string file = HostPlatform == "Windows" ? "Install-SpireCoop.bat" : "Install-SpireCoop.command";
            return L10n.IsZh ? $"加入好友的房间可直接看提示。房主请先等工坊下载完毕。复制链接下载离线包，解压后双击 {file}，重启游戏并启用 SpireCoop Host。"
                : $"Guests can view advice. Hosts should finish the Workshop download, copy the link, extract the offline ZIP, run {file}, restart the game and enable SpireCoop Host.";
        }
    }

    // The Steam overlay can prompt for an empty filename on ZIP links.
    // Only write to the clipboard in response to an explicit button press.
    public static string BackupInstallerUrl => WorkshopInstallerUrl.Replace(InstallerRoot, ReleasesUrl + "/download/v0.1.6/");
    public static bool TryCopyInstallerLink(bool backup = false)
    {
        try
        {
            if (!Godot.DisplayServer.HasFeature(Godot.DisplayServer.Feature.Clipboard))
            {
                return false;
            }
            string url = backup ? BackupInstallerUrl : WorkshopInstallerUrl;
            Godot.DisplayServer.ClipboardSet(url);
            return Godot.DisplayServer.ClipboardGet() == url;
        }
        catch (Exception ex)
        {
            ModLog.Warn($"Could not copy installer link ({ex.Message}).");
            return false;
        }
    }

    public static string LinkCopiedHint =>
        HostPlatform.Length == 0 ? (L10n.IsZh ? "已复制发布页链接。" : "Release link copied.") :
        L10n.IsZh ? $"已复制 {HostPlatform} 工坊助手链接，请粘贴到浏览器下载。"
            : $"{HostPlatform} helper link copied. Paste it into your browser to download.";

    public static bool CanStart =>
#if SPIRE_WORKSHOP
        HostLauncher.Request != null;
#else
        true;
#endif

    public static string PatchHint => L10n.IsZh ? "房主安装 GitHub 补丁并启用 SpireCoop Host 后可在游戏内启动 AI。" :
        "Hosts can install the GitHub patch and enable SpireCoop Host to start AI in game.";

#if !SPIRE_WORKSHOP
    public const string AutoWakeUri = "spirecoop://start";
    public const string WinInstallCommand =
        "irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1 | iex";
    public const string MacInstallCommand =
        "curl -fsSL https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh | bash";

#endif
    public static bool TryAutoWakeLauncher(string reason, bool force = false)
    {
        if (!_installed || !Enabled || IsConnected)
        {
            return false;
        }
        if (!IsLauncherInstalled || !CanStart || IsAutoWakePending)
        {
            return false;
        }
        DateTime now = DateTime.UtcNow;
        if (!force && (now - _lastAutoWakeUtc) < TimeSpan.FromSeconds(15))
        {
            return false;
        }
        try
        {
#if SPIRE_WORKSHOP
            if (HostLauncher.Request?.Invoke() != true) return false;
#else
            if (Godot.OS.ShellOpen(AutoWakeUri) != Godot.Error.Ok) return false;
#endif
            _lastAutoWakeUtc = now;
            _nextPhaseRead = DateTime.MinValue;
            ModLog.Info($"Local AI start requested ({reason}).");
            TriggerReconnectIfNeeded(force: true);
            return true;
        }
        catch (Exception ex)
        {
            ModLog.Warn($"Local AI start failed: {ex.Message}");
            return false;
        }
    }

    /// <summary>Gentle reconnect probe used while sitting on the Main Menu so installing
    /// or launching the AI engine turns the main-menu status badge green automatically.</summary>
    public static void PollMainMenuConnection()
    {
        if (!_installed || !Enabled || IsConnected)
        {
            return;
        }
        if (_encoder == null)
        {
            TryLoadEncoder();
        }
        else
        {
            TryReloadIfSeedChanged();
        }
        if (_encoder != null)
        {
            TriggerReconnectIfNeeded(force: false);
        }
    }

#if !SPIRE_WORKSHOP
    public static string LauncherSetupCommand()
    {
        string os = Godot.OS.GetName();
        if (string.Equals(os, "Windows", StringComparison.OrdinalIgnoreCase))
        {
            return WinInstallCommand;
        }
        if (string.Equals(os, "macOS", StringComparison.OrdinalIgnoreCase))
        {
            return MacInstallCommand;
        }
        return ReleasesUrl;
    }
#endif
    public static string DescribeUnavailableReason()
    {
        if (!Enabled)
        {
            return L10n.T("Multiplayer AI is disabled (mp_m1_enabled=false).");
        }
        if (!string.IsNullOrEmpty(LoadError))
        {
            return LoadError;
        }
        if (!IsConnected)
        {
            if (IsAutoWakePending || StartupPhase == "failed")
            {
                return StartupLabel;
            }
            string port = $"127.0.0.1:{_settings.ServerPort}";
            if (!string.IsNullOrEmpty(LastConnectError)
                && (LastConnectError.Contains("protocol_version", StringComparison.OrdinalIgnoreCase)
                    || LastConnectError.Contains("schema_version", StringComparison.OrdinalIgnoreCase)
                    || LastConnectError.Contains("mod_version", StringComparison.OrdinalIgnoreCase)
                    || LastConnectError.Contains("min_mod_version", StringComparison.OrdinalIgnoreCase)))
            {
                return L10n.F(
                    "SpireCoop Launcher version mismatch ({0}). Restart the Launcher to auto-update, or download the latest release: {1}",
                    LastConnectError,
                    WorkshopInstallerUrl);
            }
            if (IsLauncherInstalled)
            {
                if (!CanStart) return PatchHint;
                return L10n.IsZh ? "点击右上角「启动 AI」即可连接。" : "Click Start AI at the top right to connect.";
            }
            // The mod never starts external processes (Workshop rules): guide the host cleanly.
            return L10n.F(
                "Local AI engine not installed yet ({0}). Only the host needs it (co-op friends need nothing).\nClick \"Copy download link\" and paste the link into your browser. {1}",
                port,
                WorkshopInstallerUrl);
        }
        return "";
    }

    public static void Shutdown()
    {
        SimMpM1Advisor.Instance.CancelInflight();
        MpAdviceSyncManager.Instance.OnRunEnded();
        if (_subscribedTreasureSync != null)
        {
            _subscribedTreasureSync.RelicsAwarded -= OnTreasureRelicsAwarded;
            _subscribedTreasureSync = null;
        }
        _client?.Dispose();
        _client = null;
        _configuredRun = null;
        _installed = false;
    }

    private static ModSettings BuildModSettings(SimConfig cfg) => new()
    {
        ServerPort = cfg.MpM1Port,
        VocabDir = cfg.MpM1VocabDir,
        CommMode = cfg.MpM1CommMode,
        EnableWait = cfg.MpM1EnableWait,
        ResetFlags = cfg.MpM1ResetFlags,
        L3SelfCheck = cfg.MpM1L3SelfCheck,
        FrameDumpDir = cfg.MpM1FrameDumpDir,
        InferenceTimeoutMs = cfg.MpM1InferenceTimeoutMs,
        HumanFirstWaitSeconds = cfg.MpM1HumanFirstWaitS,
        GlobalWait = cfg.MpM1GlobalWait,
    };

    private static string ResolveVocabDir()
    {
        if (!string.IsNullOrWhiteSpace(_settings.VocabDir))
        {
            return _settings.VocabDir;
        }
        string appDataVocab = Path.Combine(SimAdvisorPaths.AppDataDir(), "vocab");
        string modVocab = Path.Combine(_modDir, "vocab");
        if (Directory.Exists(appDataVocab) && File.Exists(Path.Combine(appDataVocab, "vocab.json")))
        {
            return appDataVocab;
        }
        if (Directory.Exists(modVocab) && File.Exists(Path.Combine(modVocab, "vocab.json")))
        {
            return modVocab;
        }
        return appDataVocab;
    }

    private static void TryLoadEncoder()
    {
        string vocabDir = ResolveVocabDir();
        ClientVocabExporter.EnsureExported(vocabDir, out string? exportNote);
        if (!Directory.Exists(vocabDir) || !File.Exists(Path.Combine(vocabDir, "vocab.json")))
        {
            LoadError = exportNote
                ?? $"M1 vocab.json missing (set mp_m1_vocab_dir in SpireCoop.conf; checked '{vocabDir}')";
            ModLog.Warn(LoadError);
            return;
        }
        try
        {
            ClientObsEncoder encoder = ClientObsEncoder.Load(vocabDir, _stateProvider!, _settings.ResetFlags);
            _encoder = encoder;
            _controller!.AttachEncoder(encoder);
            LoadError = null;
            RecordSeedStamp(vocabDir);
            ModLog.Info($"Loaded ObsEncoder vocab_hash={encoder.VocabHash} catalog_hash={encoder.CatalogHash} sts2_sha256={encoder.LiveSts2Sha256}");
        }
        catch (Exception ex)
        {
            LoadError = $"M1 vocab/build mismatch: {ex.Message}";
            ModLog.Error($"Fail-closed ObsEncoder load error: {ex}");
        }
    }

    private static void RecordSeedStamp(string vocabDir)
    {
        try
        {
            string seedPath = Path.Combine(vocabDir, ClientVocabExporter.SeedFileName);
            if (File.Exists(seedPath))
            {
                var info = new FileInfo(seedPath);
                _lastSeedLength = info.Length;
                _lastSeedWriteUtc = info.LastWriteTimeUtc;
            }
            else
            {
                _lastSeedLength = -1;
                _lastSeedWriteUtc = DateTime.MinValue;
            }
        }
        catch
        {
        }
    }

    private static void TryReloadIfSeedChanged()
    {
        if (_encoder == null)
        {
            return;
        }
        try
        {
            string vocabDir = ResolveVocabDir();
            string seedPath = Path.Combine(vocabDir, ClientVocabExporter.SeedFileName);
            if (!File.Exists(seedPath))
            {
                return;
            }
            var info = new FileInfo(seedPath);
            if (info.Length == _lastSeedLength && info.LastWriteTimeUtc == _lastSeedWriteUtc)
            {
                return;
            }
            _lastSeedLength = info.Length;
            _lastSeedWriteUtc = info.LastWriteTimeUtc;
            if (ClientVocabExporter.IsCompatibleWithSeed(_encoder.Vocab, seedPath))
            {
                return;
            }
            ModLog.Info($"[VocabExport] Detected new/updated {ClientVocabExporter.SeedFileName}; re-exporting aligned vocab.json and reloading ObsEncoder.");
            TryLoadEncoder();
            if (_encoder != null && SimMp.IsMultiplayer)
            {
                TriggerReconnectIfNeeded(force: true);
            }
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[VocabExport] Failed to check {ClientVocabExporter.SeedFileName}: {ex.Message}");
        }
    }

    private static void TriggerReconnectIfNeeded(bool force)
    {
        if (_encoder == null || _client == null || _client.IsConnected)
        {
            return;
        }
        DateTime now = DateTime.UtcNow;
        if (!force && (now - _lastConnectAttemptUtc) < ReconnectInterval)
        {
            return;
        }
        if (Interlocked.CompareExchange(ref _connecting, 1, 0) != 0)
        {
            return;
        }
        _lastConnectAttemptUtc = now;

        string role = RunManager.Instance?.NetService?.Type == NetGameType.Client ? "client" : "host";
        var hello = new HelloMessage
        {
            ProtocolVersion = 1,
            SchemaVersion = 1,
            VocabHash = _encoder.VocabHash,
            CatalogHash = _encoder.CatalogHash,
            Sts2Sha256 = _encoder.LiveSts2Sha256,
            GameVersion = _encoder.Vocab.GameVersion,
            ResetFlags = _encoder.ResetFlags,
            ClientRole = role,
            ModVersion = MainFile.ModVersion,
        };
        TaskHelper.RunSafely(ConnectAsync(hello));
    }

    private static async Task ConnectAsync(HelloMessage hello)
    {
        try
        {
            if (_client == null)
            {
                return;
            }
            HelloAckMessage ack = await _client
                .ConnectAndHandshakeAsync(hello, ConnectTimeout)
                .ConfigureAwait(false);
            LastConnectError = null;
            _lastLoggedConnectError = null;
            // Subscribed friends hear about it from MpAdviceSyncManager's next main-thread tick.
            ModLog.Info($"Connected to M1 server 127.0.0.1:{_client.Port} (format={ack.ModelFormat}, device={ack.Device}, wait={ack.SupportsWait}, comm={ack.SupportsComm})");
        }
        catch (Exception ex)
        {
            LastConnectError = ex.Message;
            if (!string.Equals(_lastLoggedConnectError, ex.Message, StringComparison.Ordinal))
            {
                _lastLoggedConnectError = ex.Message;
                ModLog.Warn($"Could not connect to M1 server 127.0.0.1:{_settings.ServerPort} ({ex.Message}). Retrying in background...");
            }
        }
        finally
        {
            Interlocked.Exchange(ref _connecting, 0);
        }
    }

    private static void ConfigureControllerForRun(RunState run)
    {
        _configuredRun = run;
        CommunityRecorder.Begin(run);
        _client?.TeamWin.Reset();
        bool isHost = RunManager.Instance?.NetService?.Type != NetGameType.Client || SimAiPartnerSession.Active != null;
        if (!IsConnected && isHost)
        {
            TryAutoWakeLauncher("mp_run_started");
        }
        if (_subscribedTreasureSync != null)
        {
            _subscribedTreasureSync.RelicsAwarded -= OnTreasureRelicsAwarded;
            _subscribedTreasureSync = null;
        }
        if (RunManager.Instance?.TreasureRoomRelicSynchronizer is { } ts)
        {
            _subscribedTreasureSync = ts;
            _subscribedTreasureSync.RelicsAwarded += OnTreasureRelicsAwarded;
        }

        MpSyncObserverPatches.ResetForNewRun();
        _localPromptTracker?.ResetForNewRun();

        int n = run.Players.Count;
        var modes = new SeatControlMode[n];
        var peers = new List<IVirtualPartnerPeer>();
        for (int s = 0; s < n; s++)
        {
            ulong netId = run.Players[s].NetId;
            SimAiPartner? partner = SimAiPartner.All.FirstOrDefault(p => p.NetId == netId);
            if (partner != null)
            {
                partner.SeatIndex = s;
                modes[s] = SeatControlMode.AiPartner;
                peers.Add(partner);
            }
            else
            {
                modes[s] = SeatControlMode.Human;
            }
        }
        _controller?.ConfigureSession(modes, peers);
        MpAdviceSyncManager.Instance.OnRunStarted(run);
        ModLog.Info($"Configured M1 controller for {n}-seat run ({peers.Count} AI partner(s)).");
    }

    private static void WireEvents()
    {
        if (_eventsWired)
        {
            return;
        }
        _eventsWired = true;

        MpSyncObserverPatches.OnCombatSyncStarted += () =>
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || _dispatcher == null)
            {
                return;
            }
            foreach (SimAiPartner p in SimAiPartner.All)
            {
                Player? owner = run.Players.FirstOrDefault(pl => pl.NetId == p.NetId);
                if (owner != null && p.Joined)
                {
                    _dispatcher.SendCombatSync(p, owner);
                }
            }
        };

        MpSyncObserverPatches.OnHostReadyForEnemyTurn += () =>
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || _dispatcher == null)
            {
                return;
            }
            foreach (SimAiPartner p in SimAiPartner.All)
            {
                Player? owner = run.Players.FirstOrDefault(pl => pl.NetId == p.NetId);
                if (owner != null && p.Joined)
                {
                    _dispatcher.SendReadyForEnemyTurn(p, owner);
                }
            }
        };

        MpSyncObserverPatches.OnRemoteChoiceAwaited += (player, choiceId) =>
        {
            if (!SimAiPartner.IsPartner(player.NetId))
            {
                return;
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            int seat = SeatOfPlayer(run, player);
            if (run != null && seat >= 0)
            {
                _choiceResolver?.OnRemoteChoiceAwaited(player, choiceId, seat, run, _controller?.Encoder?.RunContext);
            }
        };

        MpSyncObserverPatches.OnRewardsSetBegun += set =>
        {
            if (set.Player == null)
            {
                return;
            }
            if (!SimAiPartner.IsPartner(set.Player.NetId))
            {
                _localPromptTracker?.OnRewardsSetBegun(set);
                return;
            }
            int seat = SeatOfPlayer(RunManager.Instance?.DebugOnlyGetState(), set.Player);
            if (seat >= 0)
            {
                _choiceResolver?.OnRewardsSetBegun(set, seat);
            }
        };

        MpSyncObserverPatches.OnBeforeLeavingRoom += rss =>
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run != null && _controller != null)
            {
                _choiceResolver?.OnBeforeLeavingRoom(rss, run, _controller.PeerForSeat);
            }
        };

        MpSyncObserverPatches.OnBeforeLocalRestSiteExited += rss =>
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run != null && _controller != null)
            {
                _choiceResolver?.OnBeforeLocalRestSiteExited(rss, run, _controller.PeerForSeat);
            }
        };

        MpSyncObserverPatches.OnBeforeLocalMerchantExited += ms =>
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run != null && _controller != null)
            {
                _choiceResolver?.OnBeforeLocalMerchantExited(ms, run, _controller.PeerForSeat);
            }
        };

        // Record rest successes & treasure gold for ALL seats (both AI partners and local player advisor).
        MpSyncObserverPatches.OnRestOptionTaskStarted += (player, task) =>
        {
            int seat = SeatOfPlayer(RunManager.Instance?.DebugOnlyGetState(), player);
            if (seat >= 0)
            {
                TaskHelper.RunSafely(ObserveRestSuccessAsync(seat, task));
            }
        };

        MpSyncObserverPatches.OnTreasureGoldTaskStarted += (player, task) =>
        {
            int seat = SeatOfPlayer(RunManager.Instance?.DebugOnlyGetState(), player);
            if (seat >= 0)
            {
                _stateProvider?.MarkTreasureChestOpened(seat);
                TaskHelper.RunSafely(ObserveTreasureGoldAsync(seat, task));
            }
        };

        CardSelectPromptCapture.OnCardSelectPromptCreated += captured =>
            _localPromptTracker?.OnCardSelectPromptCreated(captured, _encoder?.RunContext);

        CardSelectPromptCapture.OnBundlePromptCaptured += bundle =>
            _localPromptTracker?.OnBundlePromptCaptured(bundle.Player, bundle.Bundles, bundle.CanSkip);

        CardSelectPromptCapture.OnCrystalPlayMinigame += minigame =>
        {
            if (minigame.Owner == null)
            {
                return;
            }
            if (!SimAiPartner.IsPartner(minigame.Owner.NetId))
            {
                _localPromptTracker?.OnCrystalPlayMinigame(minigame);
                return;
            }
            int seat = SeatOfPlayer(RunManager.Instance?.DebugOnlyGetState(), minigame.Owner);
            if (seat >= 0)
            {
                _choiceResolver?.OnCrystalPlayMinigame(minigame, seat);
            }
        };

        MpSyncObserverPatches.OnTeammateActionFinished += seat =>
        {
            _controller?.OnTeammateActed(seat);
            SimAdvisor.Instance.OnMpTeammateBoardChanged(seat);
        };
        MpSyncObserverPatches.OnSeatEndedTurn += seat =>
        {
            _controller?.OnSeatEndedTurn(seat);
            SimAdvisor.Instance.OnMpTeammateBoardChanged(seat);
        };

        CombatManager.Instance.CombatWon += room =>
        {
            if (SimMp.IsMultiplayer)
            {
                _stateProvider?.OnCombatWon(room);
            }
        };
    }

    private static bool IsAnyPartnerPotionQueued(PotionModel potion)
    {
        foreach (SimAiPartner p in SimAiPartner.All)
        {
            if (p.IsPotionQueued(potion))
            {
                return true;
            }
        }
        return false;
    }

    private static int SeatOfPlayer(RunState? run, Player? player)
    {
        if (run == null || player == null)
        {
            return -1;
        }
        for (int i = 0; i < run.Players.Count; i++)
        {
            if (ReferenceEquals(run.Players[i], player) || run.Players[i].NetId == player.NetId)
            {
                return i;
            }
        }
        return -1;
    }

    private static async Task ObserveRestSuccessAsync(int seat, Task<bool> task)
    {
        try
        {
            if (await task)
            {
                _stateProvider?.RecordRestSuccess(seat);
            }
        }
        catch
        {
        }
    }

    private static async Task ObserveTreasureGoldAsync(int seat, Task<int> task)
    {
        try
        {
            int gold = await task;
            _stateProvider?.RecordTreasureGold(seat, gold);
        }
        catch
        {
        }
    }

    private static void OnTreasureRelicsAwarded(List<RelicPickingResult> results, bool isFinished) =>
        _stateProvider?.OnTreasureRelicsAwarded(results, isFinished);
}
