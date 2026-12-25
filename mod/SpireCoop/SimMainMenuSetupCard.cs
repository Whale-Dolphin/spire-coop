// SimMainMenuSetupCard.cs -- Main-menu first-launch welcome & AI runtime status card.
//
// Gives Steam Workshop players a zero-PowerShell, point-and-click onboarding flow right on
// the Slay the Spire 2 main menu:
//   * Not installed yet: sleek bottom-right card explaining that only the host / 1P+AI needs
//     the one-time local AI engine, with a one-click browser download button (OS.ShellOpen,
//     0 Process.Start) and a persistent "I'm a co-op friend · Skip" dismiss button.
//   * Installed, standby / waking: compact unobtrusive status pill ("SpireCoop AI installed ·
//     auto-starts in lobby") with an optional one-click "Warm up now" trigger (spirecoop://start).
//   * Connected & ready: compact emerald pill ("● SpireCoop AI ready · DirectML GPU") —
//     automatically updates live on the main menu without restarting the game!

using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Nodes;

namespace SpireMentor;

internal sealed class SimMainMenuSetupCard
{
    public static readonly SimMainMenuSetupCard Instance = new();

    private const string MainMenuNodePath = "/root/Game/RootSceneContainer/MainMenu";
    private const int LayerIndex = 97;
    private const float CardWidth = 390f;
    private const float EdgeMargin = 22f;

    private CanvasLayer? _layer;
    private PanelContainer? _card;
    private VBoxContainer? _body;
    private string _renderedKey = "";
    private string? _actionFeedback;
    private bool _dismissedInSession;

    private SimMainMenuSetupCard()
    {
    }

    private static string SkipFlagPath => Path.Combine(SimAdvisorPaths.AppDataDir(), "friend_skip.flag");

    private bool IsDismissed => _dismissedInSession || File.Exists(SkipFlagPath);

    public async Task InstallWhenReadyAsync()
    {
        try
        {
            var cts = new CancellationTokenSource(TimeSpan.FromSeconds(180));
            await WaitHelper.Until(() => NGame.Instance != null, cts.Token,
                TimeSpan.FromSeconds(180), "NGame not available for SimMainMenuSetupCard");
            Callable.From(() =>
            {
                EnsureBuilt();
                Refresh();
            }).CallDeferred();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimMainMenuSetupCard] InstallWhenReadyAsync stopped: {ex.Message}");
        }
    }

    public void ResetDismissed()
    {
        _dismissedInSession = false;
        try
        {
            if (File.Exists(SkipFlagPath))
            {
                File.Delete(SkipFlagPath);
            }
        }
        catch
        {
        }
        _renderedKey = "";
        Callable.From(Refresh).CallDeferred();
    }

    private bool EnsureBuilt()
    {
        if (_layer != null && GodotObject.IsInstanceValid(_layer))
        {
            return true;
        }
        try
        {
            if (Engine.GetMainLoop() is not SceneTree tree)
            {
                return false;
            }
            var layer = new CanvasLayer
            {
                Name = "SpireCoopMainMenuSetupLayer",
                Layer = LayerIndex,
            };

            var card = new PanelContainer
            {
                Name = "SpireCoopMainMenuSetupCard",
                MouseFilter = Control.MouseFilterEnum.Stop,
                Visible = false,
            };
            card.AddThemeStyleboxOverride("panel", SpireCoopTheme.HudCardStyle());

            var body = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            body.AddThemeConstantOverride("separation", 8);
            card.AddChild(body);
            layer.AddChild(card);

            var timer = new Godot.Timer
            {
                Name = "SpireCoopMainMenuTimer",
                WaitTime = 1.0,
                Autostart = true,
                OneShot = false,
            };
            timer.Connect(Godot.Timer.SignalName.Timeout, Callable.From(OnTick));
            layer.AddChild(timer);

            tree.Root.AddChildSafely(layer);
            _layer = layer;
            _card = card;
            _body = body;
            return true;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimMainMenuSetupCard] Build failed: {ex.Message}");
            return false;
        }
    }

    private void OnTick()
    {
        try
        {
            Refresh();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimMainMenuSetupCard] Tick error: {ex.Message}");
        }
    }

    private static bool IsMainMenuVisible()
    {
        if (Engine.GetMainLoop() is not SceneTree tree)
        {
            return false;
        }
        if (SimMp.IsMultiplayer)
        {
            return false;
        }
        Control? menu = tree.Root.GetNodeOrNull<Control>(MainMenuNodePath);
        return menu != null && GodotObject.IsInstanceValid(menu) && menu.IsVisibleInTree();
    }

    private void Refresh()
    {
        if (_card == null || !GodotObject.IsInstanceValid(_card) || _body == null || !GodotObject.IsInstanceValid(_body))
        {
            return;
        }
        if (!IsMainMenuVisible())
        {
            if (_card.Visible)
            {
                _card.Visible = false;
            }
            return;
        }

#if SPIRE_MP_M1
        if (!SimMpM1Runtime.Enabled)
        {
            _card.Visible = false;
            return;
        }

        // Gently probe local connection while sitting on the main menu so installing or starting
        // the launcher flips this badge to green immediately with zero game restart.
        if (!SimMpM1Runtime.IsConnected)
        {
            SimMpM1Runtime.PollMainMenuConnection();
        }

        bool connected = SimMpM1Runtime.IsConnected;
        bool installed = SimMpM1Runtime.IsLauncherInstalled;
        bool waking = SimMpM1Runtime.IsAutoWakePending;
        string deviceLabel = SimMpM1Runtime.ConnectedDeviceLabel;

        // If the user explicitly clicked "I'm a co-op friend · Skip" and isn't installed/connected, stay hidden.
        if (!connected && !installed && IsDismissed)
        {
            _card.Visible = false;
            return;
        }

        string stateKey = $"{L10n.Lang}|{connected}|{installed}|{waking}|{deviceLabel}|{_actionFeedback ?? ""}";
        if (stateKey != _renderedKey)
        {
            _renderedKey = stateKey;
            RebuildContent(connected, installed, waking, deviceLabel);
        }

        _card.Visible = true;
        Reposition();
#else
        _card.Visible = false;
#endif
    }

#if SPIRE_MP_M1
    private void RebuildContent(bool connected, bool installed, bool waking, string deviceLabel)
    {
        foreach (Node child in _body!.GetChildren())
        {
            _body.RemoveChild(child);
            child.QueueFreeSafely();
        }

        if (connected)
        {
            _card!.CustomMinimumSize = new Vector2(0f, 0f);
            _card.AddThemeStyleboxOverride("panel", SpireCoopTheme.HudCardStyle(new Color(SpireCoopTheme.Emerald.R, SpireCoopTheme.Emerald.G, SpireCoopTheme.Emerald.B, 0.55f)));
            var row = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            row.AddThemeConstantOverride("separation", 8);
            row.AddChild(SimUiKit.SmallLabel("●", SpireCoopTheme.Emerald, 14));
            string readyTxt = string.IsNullOrEmpty(deviceLabel)
                ? L10n.T("SpireCoop AI ready")
                : L10n.F("SpireCoop AI ready · {0}", deviceLabel);
            row.AddChild(SimUiKit.SmallLabel(readyTxt, SpireCoopTheme.TextPrimary, 14));
            _body.AddChild(row);
            return;
        }

        if (installed)
        {
            _card!.CustomMinimumSize = new Vector2(0f, 0f);
            Color accent = waking ? SpireCoopTheme.Amber : SpireCoopTheme.Cyan;
            _card.AddThemeStyleboxOverride("panel", SpireCoopTheme.HudCardStyle(new Color(accent.R, accent.G, accent.B, 0.55f)));

            var row = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            row.AddThemeConstantOverride("separation", 8);
            row.AddChild(SimUiKit.SmallLabel(waking ? "◐" : "●", accent, 14));
#if SPIRE_WORKSHOP
            string txt = SimMpM1Runtime.StartHint;
#else
            string txt = waking
                ? L10n.T("SpireCoop AI initializing…")
                : L10n.T("SpireCoop AI installed · auto-starts in lobby");
#endif
            Label lbl = SimUiKit.SmallLabel(txt, SpireCoopTheme.TextPrimary, 14);
            lbl.VerticalAlignment = VerticalAlignment.Center;
            row.AddChild(lbl);

#if !SPIRE_WORKSHOP
            if (!waking)
            {
                Button warmBtn = SimUiKit.MakeButton(L10n.T("Start now"), "", () =>
                {
                    if (SimMpM1Runtime.TryAutoWakeLauncher("main_menu_start_now", force: true))
                    {
                        _actionFeedback = L10n.T("Starting local AI engine…");
                        _renderedKey = "";
                        Refresh();
                    }
                });
                SpireCoopTheme.StylePrimaryButton(warmBtn, SpireCoopTheme.Cyan);
                row.AddChild(warmBtn);
            }
#endif
            _body.AddChild(row);
            return;
        }

        // First-launch onboarding card (Steam Workshop user without local AI engine installed yet)
        _card!.CustomMinimumSize = new Vector2(CardWidth, 0f);
        _card.AddThemeStyleboxOverride("panel", SpireCoopTheme.HudCardStyle(SpireCoopTheme.GoldBorder));

        var head = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        head.AddThemeConstantOverride("separation", 6);
        Label title = SimUiKit.SmallLabel($"✦ {L10n.T("SpireCoop AI Setup")}", SpireCoopTheme.Gold, 16);
        title.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        head.AddChild(title);
        Label tag = SimUiKit.SmallLabel(L10n.T("Host / 1P+AI"), SpireCoopTheme.TextMuted, 12);
        tag.VerticalAlignment = VerticalAlignment.Center;
        head.AddChild(tag);
        _body.AddChild(head);

        _body.AddChild(SpireCoopTheme.MakeDivider());

        Label desc = SimUiKit.SmallLabel(
            L10n.T("Install the local AI runtime once to play with AI teammates or host advice (double-click installer script, GPU accelerated, no Python needed). Co-op friends joining a host can skip."),
            SpireCoopTheme.TextPrimary, 13);
        desc.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        desc.CustomMinimumSize = new Vector2(CardWidth - 28f, 0f);
        _body.AddChild(desc);

        if (!string.IsNullOrEmpty(_actionFeedback))
        {
            Label fb = SimUiKit.SmallLabel(_actionFeedback, SpireCoopTheme.Emerald, 12);
            fb.AutowrapMode = TextServer.AutowrapMode.WordSmart;
            fb.CustomMinimumSize = new Vector2(CardWidth - 28f, 0f);
            _body.AddChild(fb);
        }

        var actions = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        actions.AddThemeConstantOverride("separation", 8);

        Button downloadBtn = SimUiKit.MakeButton($"↓ {L10n.T("Download Installer Script")}", "", () =>
        {
            SimMpM1Runtime.OpenLauncherDownloadPage();
            _actionFeedback = L10n.T("Download page opened! Double-click the install script to finish — this badge turns green automatically (no game restart needed).");
            _renderedKey = "";
            Refresh();
        });
        SpireCoopTheme.StylePrimaryButton(downloadBtn, SpireCoopTheme.Gold);
        downloadBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        actions.AddChild(downloadBtn);

        Button skipBtn = SimUiKit.MakeButton(L10n.T("Friend · Skip"), "", () =>
        {
            _dismissedInSession = true;
            try
            {
                string dir = SimAdvisorPaths.AppDataDir();
                Directory.CreateDirectory(dir);
                File.WriteAllText(SkipFlagPath, "skipped\n");
            }
            catch
            {
            }
            _card!.Visible = false;
        });
        actions.AddChild(skipBtn);
        _body.AddChild(actions);
    }
#endif

    private void Reposition()
    {
        if (_card == null || !GodotObject.IsInstanceValid(_card))
        {
            return;
        }
        Callable.From(() =>
        {
            if (_card == null || !GodotObject.IsInstanceValid(_card))
            {
                return;
            }
            _card.Size = Vector2.Zero;
            Vector2 vp = _card.GetViewportRect().Size;
            Vector2 sz = _card.GetCombinedMinimumSize();
            float x = Math.Max(EdgeMargin, vp.X - sz.X - EdgeMargin);
            float y = Math.Max(EdgeMargin, vp.Y - sz.Y - EdgeMargin);
            _card.Position = new Vector2(x, y);
        }).CallDeferred();
    }
}
