// SimUiKit.cs -- shared building blocks for the mod's hand-built UI.
//
// SpireMentor ships no .pck (see SpireMentor.csproj), so there are no scenes,
// no theme resources and no loc table: every control is composed in code
// and styled with StyleBoxFlat + AddTheme*Override. This file keeps the
// look consistent between the HUD, the toolbar and the settings panel.
//
// Input-safety contract (the "panel ate combat clicks" regression class):
//   * containers, labels, gaps: MouseFilter.Ignore -- transparent to the game
//   * buttons: MouseFilter.Stop but FocusMode.None. A FOCUSED button would
//     swallow Space/Enter via ui_accept and join arrow-key navigation;
//     hotkeys dispatch from NHotkeyManager._UnhandledInput, so a click
//     consumed by a button never reaches them, which is exactly right.
//   * no native tooltips: TooltipText has zero uses in the v0.107.1 decomp,
//     so its rendering (default-theme popup, embedded-window behavior) is
//     unproven in this game. Buttons wire MouseEntered/MouseExited into an
//     owned hover-hint label instead (see MakeButton's hintSink).

using System;
using System.Collections.Generic;
using Godot;

namespace SpireMentor;

internal static class SimUiKit
{
    /// <summary>The mod's elevated dark-arcane panel (SpireCoopTheme).</summary>
    public static StyleBoxFlat PanelStyle() => SpireCoopTheme.HudCardStyle();

    private static StyleBoxFlat ButtonStyle(Color bg)
    {
        var style = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = SpireCoopTheme.SubtleBorder,
            ContentMarginLeft = 9f,
            ContentMarginRight = 9f,
            ContentMarginTop = 4f,
            ContentMarginBottom = 4f,
            AntiAliasing = true,
        };
        style.SetBorderWidthAll(1);
        style.SetCornerRadiusAll(6);
        return style;
    }

    /// <summary>
    /// A toolbar-sized button following the input-safety contract. The click
    /// handler is exception-guarded: UI failure must never break gameplay.
    /// <paramref name="hintSink"/> receives the hint on hover and null on
    /// leave (the owned-hover-label replacement for native tooltips).
    /// </summary>
    public static Button MakeButton(string text, string hint, Action onPressed,
        Action<string?>? hintSink = null)
    {
        var button = new Button { Text = text };
        StyleToolbarButton(button);
        button.Connect(BaseButton.SignalName.Pressed, Callable.From(() =>
        {
            try
            {
                onPressed();
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimUiKit] Button '{text}' handler threw: {ex.Message}");
            }
        }));
        WireHint(button, hint, hintSink);
        return button;
    }

    /// <summary>One entry of a <see cref="MakeMenuButton"/> dropdown.</summary>
    public readonly record struct MenuEntry(string Label, string Hint, Action OnPressed);

    /// <summary>
    /// A toolbar-sized dropdown following the same input-safety contract as
    /// <see cref="MakeButton"/>: the trigger is the only Stop region; the
    /// popup is a Godot <see cref="PopupMenu"/> (its own window, closes on a
    /// click outside or Escape, so it never sits over combat unasked). Entry
    /// handlers are exception-guarded. The trigger's hover hint lists the
    /// entries so the hint label stays the one tooltip surface.
    /// </summary>
    public static MenuButton MakeMenuButton(string text, string hint,
        IReadOnlyList<MenuEntry> entries, Action<string?>? hintSink = null)
    {
        var button = new MenuButton { Text = text + " ▾", Flat = false };
        StyleToolbarButton(button);
        PopupMenu popup = button.GetPopup();
        for (int i = 0; i < entries.Count; i++)
        {
            popup.AddItem(entries[i].Label, i);
        }
        popup.AddThemeFontSizeOverride("font_size", 14);
        popup.Connect(PopupMenu.SignalName.IdPressed, Callable.From((long id) =>
        {
            if (id < 0 || id >= entries.Count)
            {
                return;
            }
            try
            {
                entries[(int)id].OnPressed();
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimUiKit] Menu '{text}' entry '{entries[(int)id].Label}' threw: {ex.Message}");
            }
        }));
        WireHint(button, hint, hintSink);
        return button;
    }

    private static void WireHint(Control control, string hint, Action<string?>? hintSink)
    {
        if (hintSink != null)
        {
            control.Connect(Control.SignalName.MouseEntered, Callable.From(() => hintSink(hint)));
            control.Connect(Control.SignalName.MouseExited, Callable.From(() => hintSink(null)));
        }
    }

    /// <summary>
    /// Paint a button as lit -- the chosen segment of a switch, a state that
    /// is on -- in <paramref name="accent"/>, or (null) back to the plain look.
    /// Only the colours change: the input-safety flags stay as MakeButton set
    /// them.
    /// </summary>
    public static void SetLit(Button button, Color? accent)
    {
        if (accent is not { } a)
        {
            ApplyButtonColors(button);
            return;
        }
        button.AddThemeStyleboxOverride("normal", ButtonStyle(new Color(a.R * 0.55f, a.G * 0.55f, a.B * 0.55f, 0.95f), a));
        button.AddThemeStyleboxOverride("hover", ButtonStyle(new Color(a.R * 0.70f, a.G * 0.70f, a.B * 0.70f, 0.98f), a));
        button.AddThemeStyleboxOverride("pressed", ButtonStyle(new Color(a.R * 0.45f, a.G * 0.45f, a.B * 0.45f, 0.98f), a));
    }

    /// <summary>The SpireCoop badge's look: obsidian-slate pill with a luminous left accent edge
    /// and soft drop shadow so the mode reads at a glance.</summary>
    public static StyleBoxFlat BadgeStyle(Color accent, bool hover)
    {
        StyleBoxFlat style = ButtonStyle(
            hover ? new Color(0.14f, 0.18f, 0.27f, 0.96f) : new Color(0.06f, 0.08f, 0.13f, 0.92f),
            new Color(accent.R, accent.G, accent.B, hover ? 0.95f : 0.72f));
        style.BorderWidthLeft = 5;
        style.ContentMarginLeft = 10f;
        style.ContentMarginRight = 10f;
        style.ContentMarginTop = 5f;
        style.ContentMarginBottom = 5f;
        style.ShadowColor = new Color(0f, 0f, 0f, 0.42f);
        style.ShadowSize = 6;
        style.ShadowOffset = new Vector2(0f, 2f);
        style.SetCornerRadiusAll(8);
        return style;
    }

    private static StyleBoxFlat ButtonStyle(Color bg, Color border)
    {
        StyleBoxFlat style = ButtonStyle(bg);
        style.BorderColor = border;
        style.BorderWidthLeft = 1;
        style.BorderWidthRight = 1;
        style.BorderWidthTop = 1;
        style.BorderWidthBottom = 1;
        return style;
    }

    /// <summary>A refined slate section caption (click-through).</summary>
    public static Label Caption(string text) =>
        SmallLabel(text, SpireCoopTheme.TextMuted, 13);

    /// <summary>The strip's button look + the input-safety flags, shared by
    /// plain buttons and menu triggers.</summary>
    private static void StyleToolbarButton(Button button)
    {
        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseFilter = Control.MouseFilterEnum.Stop;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
        ApplyButtonColors(button);
        StyleToolbarText(button);
    }

    private static void ApplyButtonColors(Button button)
    {
        button.AddThemeStyleboxOverride("normal", ButtonStyle(new Color(0.11f, 0.14f, 0.21f, 0.92f)));
        button.AddThemeStyleboxOverride("hover", ButtonStyle(new Color(0.19f, 0.24f, 0.35f, 0.96f), SpireCoopTheme.GoldBorder));
        button.AddThemeStyleboxOverride("pressed", ButtonStyle(new Color(0.08f, 0.10f, 0.15f, 0.96f)));
    }

    private static void StyleToolbarText(Button button)
    {
        button.AddThemeStyleboxOverride("disabled", ButtonStyle(new Color(0.12f, 0.12f, 0.13f, 0.6f)));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());
        button.AddThemeColorOverride("font_color", Colors.White);
        button.AddThemeColorOverride("font_hover_color", Colors.White);
        button.AddThemeColorOverride("font_pressed_color", new Color(0.85f, 0.85f, 0.85f));
        button.AddThemeColorOverride("font_disabled_color", new Color(0.6f, 0.6f, 0.6f));
        button.AddThemeColorOverride("font_outline_color", Colors.Black);
        button.AddThemeConstantOverride("outline_size", 2);
        button.AddThemeFontSizeOverride("font_size", 14);
    }

    /// <summary>Small outlined label, click-through (HUD idiom).</summary>
    public static Label SmallLabel(string text, Color color, int fontSize = 14)
    {
        var label = new Label
        {
            Text = text,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        label.AddThemeColorOverride("font_color", color);
        label.AddThemeColorOverride("font_outline_color", Colors.Black);
        label.AddThemeConstantOverride("outline_size", 3);
        label.AddThemeFontSizeOverride("font_size", fontSize);
        return label;
    }
}
