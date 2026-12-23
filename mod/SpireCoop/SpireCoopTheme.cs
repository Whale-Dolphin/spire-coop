// SpireCoopTheme.cs -- SpireCoop's dark-arcane & warm-gold visual identity.
//
// Shared StyleBoxFlat / Color helpers for the HUD cards, toolbar badge/popover,
// and main-menu setup card. Every style keeps SimUiKit's input-safety rules
// (click-through labels/containers, FocusMode.None buttons, no native tooltips).

using System;
using Godot;

namespace SpireMentor;

internal static class SpireCoopTheme
{
    // ---- Core obsidian-slate & warm-gold arcane palette ----
    public static readonly Color CardBg = new(0.06f, 0.08f, 0.13f, 0.90f);
    public static readonly Color PopoverBg = new(0.05f, 0.07f, 0.11f, 0.96f);
    public static readonly Color HeaderStripBg = new(0.10f, 0.13f, 0.20f, 0.72f);
    public static readonly Color TopRowHighlightBg = new(0.96f, 0.76f, 0.30f, 0.12f);

    public static readonly Color Gold = new(0.96f, 0.79f, 0.38f);
    public static readonly Color GoldBorder = new(0.82f, 0.67f, 0.35f, 0.48f);
    public static readonly Color SubtleBorder = new(0.55f, 0.65f, 0.82f, 0.24f);
    public static readonly Color Divider = new(0.82f, 0.72f, 0.45f, 0.22f);

    public static readonly Color Emerald = new(0.35f, 0.88f, 0.58f);
    public static readonly Color Cyan = new(0.36f, 0.82f, 0.96f);
    public static readonly Color Amber = new(1.00f, 0.68f, 0.32f);
    public static readonly Color Violet = new(0.76f, 0.56f, 0.98f);
    public static readonly Color Coral = new(0.98f, 0.50f, 0.58f);
    public static readonly Color TextPrimary = new(0.95f, 0.96f, 0.99f);
    public static readonly Color TextMuted = new(0.68f, 0.73f, 0.83f);
    public static readonly Color TextDim = new(0.54f, 0.60f, 0.70f);
    public static readonly Color BarTrack = new(1f, 1f, 1f, 0.10f);

    /// <summary>Distinct harmonious pill colour per seat so 4-player Global view scans at a glance.</summary>
    public static Color SeatColor(int seat, bool isLocal, bool isAi)
    {
        if (isLocal)
        {
            return Emerald;
        }
        if (!isAi)
        {
            return Coral;
        }
        return (Math.Abs(seat) % 3) switch
        {
            1 => Gold,
            2 => Cyan,
            _ => Violet,
        };
    }

    /// <summary>Elevated dark-arcane HUD card with crisp gilded accent edge and soft drop shadow.</summary>
    public static StyleBoxFlat HudCardStyle(Color? accentBorder = null)
    {
        var style = new StyleBoxFlat
        {
            BgColor = CardBg,
            BorderColor = accentBorder ?? GoldBorder,
            BorderWidthLeft = 1,
            BorderWidthRight = 1,
            BorderWidthTop = 2,
            BorderWidthBottom = 1,
            ContentMarginLeft = 12f,
            ContentMarginRight = 12f,
            ContentMarginTop = 9f,
            ContentMarginBottom = 9f,
            ShadowColor = new Color(0f, 0f, 0f, 0.45f),
            ShadowSize = 8,
            ShadowOffset = new Vector2(0f, 3f),
            AntiAliasing = true,
        };
        style.SetCornerRadiusAll(10);
        return style;
    }

    /// <summary>Popover drawer surface with richer obsidian backing and warm gilded outline.</summary>
    public static StyleBoxFlat PopoverStyle()
    {
        var style = new StyleBoxFlat
        {
            BgColor = PopoverBg,
            BorderColor = new Color(Gold.R, Gold.G, Gold.B, 0.52f),
            BorderWidthLeft = 1,
            BorderWidthRight = 1,
            BorderWidthTop = 2,
            BorderWidthBottom = 1,
            ContentMarginLeft = 14f,
            ContentMarginRight = 14f,
            ContentMarginTop = 12f,
            ContentMarginBottom = 12f,
            ShadowColor = new Color(0f, 0f, 0f, 0.58f),
            ShadowSize = 12,
            ShadowOffset = new Vector2(0f, 4f),
            AntiAliasing = true,
        };
        style.SetCornerRadiusAll(12);
        return style;
    }

    /// <summary>Subtle highlighted pill background for the #1 recommended action row.</summary>
    public static StyleBoxFlat TopRowHighlightStyle(Color accent)
    {
        var style = new StyleBoxFlat
        {
            BgColor = new Color(accent.R, accent.G, accent.B, 0.13f),
            BorderColor = new Color(accent.R, accent.G, accent.B, 0.35f),
            BorderWidthLeft = 2,
            BorderWidthRight = 0,
            BorderWidthTop = 0,
            BorderWidthBottom = 0,
            ContentMarginLeft = 5f,
            ContentMarginRight = 5f,
            ContentMarginTop = 3f,
            ContentMarginBottom = 3f,
            AntiAliasing = true,
        };
        style.SetCornerRadiusAll(6);
        return style;
    }

    /// <summary>Primary gilded CTA button (e.g., Main Menu download/install action).</summary>
    public static void StylePrimaryButton(Button button, Color accent)
    {
        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseFilter = Control.MouseFilterEnum.Stop;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;

        StyleBoxFlat Make(float bgScale, float bgAlpha, float borderAlpha)
        {
            var s = new StyleBoxFlat
            {
                BgColor = new Color(accent.R * bgScale, accent.G * bgScale, accent.B * bgScale, bgAlpha),
                BorderColor = new Color(accent.R, accent.G, accent.B, borderAlpha),
                ContentMarginLeft = 12f,
                ContentMarginRight = 12f,
                ContentMarginTop = 6f,
                ContentMarginBottom = 6f,
                AntiAliasing = true,
            };
            s.SetBorderWidthAll(1);
            s.SetCornerRadiusAll(7);
            return s;
        }

        button.AddThemeStyleboxOverride("normal", Make(0.45f, 0.94f, 0.85f));
        button.AddThemeStyleboxOverride("hover", Make(0.62f, 0.98f, 1.0f));
        button.AddThemeStyleboxOverride("pressed", Make(0.34f, 0.98f, 0.90f));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());
        button.AddThemeColorOverride("font_color", Colors.White);
        button.AddThemeColorOverride("font_hover_color", Colors.White);
        button.AddThemeColorOverride("font_pressed_color", new Color(0.92f, 0.92f, 0.95f));
        button.AddThemeColorOverride("font_outline_color", new Color(0f, 0f, 0f, 0.85f));
        button.AddThemeConstantOverride("outline_size", 2);
        button.AddThemeFontSizeOverride("font_size", 14);
    }

    /// <summary>Rounded probability bar track + fill (`Panel` controls, zero sharp raw rectangles).</summary>
    public static Panel MakeRoundedBar(double fraction, Color fillColor, float width = 56f, float height = 7f)
    {
        double f = Math.Clamp(fraction, 0.0, 1.0);
        var trackStyle = new StyleBoxFlat
        {
            BgColor = BarTrack,
            AntiAliasing = true,
        };
        trackStyle.SetCornerRadiusAll(4);
        var track = new Panel
        {
            CustomMinimumSize = new Vector2(width, height),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddThemeStyleboxOverride("panel", trackStyle);

        if (f > 0.002)
        {
            var fillStyle = new StyleBoxFlat
            {
                BgColor = fillColor,
                AntiAliasing = true,
            };
            fillStyle.SetCornerRadiusAll(4);
            var fill = new Panel
            {
                MouseFilter = Control.MouseFilterEnum.Ignore,
                AnchorRight = (float)Math.Max(f, 0.05),
                AnchorBottom = 1f,
            };
            fill.AddThemeStyleboxOverride("panel", fillStyle);
            track.AddChild(fill);
        }
        return track;
    }

    /// <summary>Crisp 1px gilded horizontal divider.</summary>
    public static ColorRect MakeDivider() => new()
    {
        Color = Divider,
        CustomMinimumSize = new Vector2(0, 1),
        MouseFilter = Control.MouseFilterEnum.Ignore,
    };
}
