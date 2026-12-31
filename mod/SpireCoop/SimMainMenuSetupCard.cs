// SimMainMenuSetupCard.cs -- Main-menu first-launch welcome & AI runtime status card.
//
// Hosts can copy the installer URL or select the address directly. The card
// watches the local connection while the player sets up the launcher.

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
    private bool? _linkCopied;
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
        CommunityConsent.PromptIfNeeded();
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
        bool installed = SimMpM1Runtime.IsLauncherInstalled && SimMpM1Runtime.CanStart;
        bool waking = SimMpM1Runtime.IsAutoWakePending;
        string deviceLabel = SimMpM1Runtime.ConnectedDeviceLabel;

        // If the user explicitly clicked "I'm a co-op friend · Skip" and isn't installed/connected, stay hidden.
        if (!connected && !installed && IsDismissed && !SimMpM1Runtime.IsLauncherInstalled)
        {
            _card.Visible = false;
            return;
        }

        if (installed || connected)
        {
            _linkCopied = null;
        }
        string stateKey = $"{L10n.Lang}|{connected}|{installed}|{waking}|{SimMpM1Runtime.StartupPhase}|{deviceLabel}|{_linkCopied}";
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
    private static void AddDiagnostics(HBoxContainer row)
    {
        Button? diag = null;
        diag = SimUiKit.MakeButton(L10n.IsZh ? "复制诊断" : "Copy diagnostics", "", () =>
        {
            if (diag != null)
                diag.Text = SimMpM1Runtime.CopyDiagnostics()
                    ? (L10n.IsZh ? "已复制" : "Copied") : (L10n.IsZh ? "复制失败" : "Copy failed");
        });
        row.AddChild(diag);
    }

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
            AddDiagnostics(row);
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
            string txt = waking || SimMpM1Runtime.StartupPhase == "failed"
                ? SimMpM1Runtime.StartupLabel
                : L10n.T("SpireCoop AI installed · auto-starts in lobby");
            Label lbl = SimUiKit.SmallLabel(txt, SpireCoopTheme.TextPrimary, 14);
            lbl.VerticalAlignment = VerticalAlignment.Center;
            row.AddChild(lbl);

            if (!waking)
            {
                Button warmBtn = SimUiKit.MakeButton(L10n.T("Start now"), "", () =>
                {
                    if (SimMpM1Runtime.TryAutoWakeLauncher("main_menu_start_now", force: true))
                    {
                        _renderedKey = "";
                        Refresh();
                    }
                });
                SpireCoopTheme.StylePrimaryButton(warmBtn, SpireCoopTheme.Cyan);
                row.AddChild(warmBtn);
            }
            AddDiagnostics(row);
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
            SimMpM1Runtime.SetupHint,
            SpireCoopTheme.TextPrimary, 13);
        desc.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        desc.CustomMinimumSize = new Vector2(CardWidth - 28f, 0f);
        _body.AddChild(desc);

        var address = new RichTextLabel
        {
            Text = SimMpM1Runtime.WorkshopInstallerUrl,
            SelectionEnabled = true,
            ContextMenuEnabled = true,
            FitContent = true,
            ScrollActive = false,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            CustomMinimumSize = new Vector2(CardWidth - 28f, 0f),
        };
        address.AddThemeFontSizeOverride("normal_font_size", 13);
        address.AddThemeColorOverride("default_color", SpireCoopTheme.Cyan);
        _body.AddChild(address);

        if (_linkCopied is bool copied)
        {
            string message = copied ? SimMpM1Runtime.LinkCopiedHint
                : L10n.T("Select the link above and copy it manually.");
            Label fb = SimUiKit.SmallLabel(message, copied ? SpireCoopTheme.Emerald : SpireCoopTheme.Amber, 12);
            fb.AutowrapMode = TextServer.AutowrapMode.WordSmart;
            fb.CustomMinimumSize = new Vector2(CardWidth - 28f, 0f);
            _body.AddChild(fb);
        }

        var actions = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        actions.AddThemeConstantOverride("separation", 8);

        Button copyBtn = SimUiKit.MakeButton(SimMpM1Runtime.DownloadLabel, "", () =>
        {
            _linkCopied = SimMpM1Runtime.TryCopyInstallerLink();
            Refresh();
        });
        SpireCoopTheme.StylePrimaryButton(copyBtn, SpireCoopTheme.Gold);
        copyBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        actions.AddChild(copyBtn);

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
        var extra = new HBoxContainer();
        extra.AddThemeConstantOverride("separation", 8);
        extra.AddChild(SimUiKit.MakeButton(L10n.IsZh ? "复制 GitHub 备用链接" : "Copy GitHub backup", "", () =>
        {
            _linkCopied = SimMpM1Runtime.TryCopyInstallerLink(backup: true);
            Refresh();
        }));
        AddDiagnostics(extra);
        _body.AddChild(extra);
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
