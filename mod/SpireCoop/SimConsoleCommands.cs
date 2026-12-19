// SimConsoleCommands.cs -- `spirementor` dev-console command.
//
// The game's DevConsole auto-registers AbstractConsoleCmd subtypes from mod
// assemblies (DevConsole.cs:33, ReflectionHelper.GetSubtypesInMods). The
// console itself is available whenever mods are loaded
// (ModManager.IsRunningModded()). DebugOnly=false so the command registers
// even outside Autopilot, where IsReleaseGame() reports a release build.
//
// This is the only control surface that can touch the Autopilot wait/anim
// multipliers -- deliberately not on the settings page, so a persisted UI
// value can never silently retune the sweep lane.

using System;
using System.Globalization;
using MegaCrit.Sts2.Core.DevConsole;
using MegaCrit.Sts2.Core.DevConsole.ConsoleCommands;
using MegaCrit.Sts2.Core.Entities.Players;

namespace SpireMentor;

public class SpireMentorConsoleCmd : AbstractConsoleCmd
{
    public override string CmdName => "spirementor";

    public override string Args => "[mode off|advisor|hints|coach] [speed <0.1-8.0>] [hud on|off] [log] [bugreport [note...]]";

    public override string Description => L10n.T("Spire Mentor control: show status, switch mode, set game speed / HUD, open the log or a bug report.");

    public override bool IsNetworked => false;

    public override bool DebugOnly => false;

    public override CmdResult Process(Player? issuingPlayer, string[] args)
    {
        if (args.Length == 0)
        {
            return new CmdResult(success: true,
                $"mode={SimRuntime.Mode} style={SimRuntime.Style} speed={SimSpeed.Current:0.0}x hud={(SpireMentorModConfig.ShowHud ? "on" : "off")} ");
        }

        string sub = args[0].ToLowerInvariant();
        string? value = args.Length > 1 ? args[1] : null;
        switch (sub)
        {
            case "mode":
                return SetMode(value);
            case "speed":
                if (!TryParseFloat(value, out float speed))
                {
                    return new CmdResult(success: false, L10n.F("usage: {0}", "spirementor speed <0.1-8.0>"));
                }
                SimSpeed.Apply(speed);
                SpireMentorModConfig.RememberSpeed();
                return new CmdResult(success: true, $"speed -> {SimSpeed.Current:0.0}x");
            case "hud":
                if (value is not ("on" or "off"))
                {
                    return new CmdResult(success: false, L10n.F("usage: {0}", "spirementor hud on|off"));
                }
                SimActions.SetHud(value == "on");
                return new CmdResult(success: true, $"hud -> {value}");
            case "log":
                SimActions.ToggleLog();
                return new CmdResult(success: true, L10n.T("toggled action-log panel"));
            case "bugreport":
                if (args.Length == 1)
                {
                    SimActions.ReportBug();
                    return new CmdResult(success: true, L10n.T("opened the bug report dialog"));
                }
                // A note on the command line: send straight away (the action
                // log says where it went).
                SimBugReport.SendNow(string.Join(" ", args, 1, args.Length - 1));
                return new CmdResult(success: true,
                    SimBugReport.Site != null ? L10n.T("sending a bug report (see the action log)") : L10n.T("saving a bug report (see the action log)"));
            default:
                return new CmdResult(success: false, L10n.F("unknown subcommand '{0}'. {1}", sub, Args));
        }
    }

    public override CompletionResult GetArgumentCompletions(Player? player, string[] args)
    {
        if (args.Length <= 1)
        {
            return CompleteArgument(
                ["mode", "speed", "hud", "log", "bugreport"],
                [], args.Length == 1 ? args[0] : "");
        }
        if (args.Length == 2)
        {
            string[] candidates = args[0].ToLowerInvariant() switch
            {
                "mode" => ["off", "advisor", "hints", "coach"],
                "hud" => ["on", "off"],
                _ => [],
            };
            if (candidates.Length > 0)
            {
                return CompleteArgument(candidates, [args[0]], args[1]);
            }
        }
        return base.GetArgumentCompletions(player, args);
    }

    private static CmdResult SetMode(string? value)
    {
        string? target = value?.ToLowerInvariant();
        AdviceStyle? style = CoachStyle.Parse(target);
        if (style is AdviceStyle s)
        {
            SimRuntime.SetModeAndStyle(SimMode.Advisor, s);
            return new CmdResult(success: true, $"mode -> Advisor, style -> {s}");
        }
        switch (target)
        {
            case "off":
                SimRuntime.Mode = SimMode.Off;
                return new CmdResult(success: true, $"mode -> Off");
            case "advisor":
                // Keeps the current style (hints / coach pick one explicitly).
                SimRuntime.Mode = SimMode.Advisor;
                return new CmdResult(success: true, $"mode -> Advisor ({SimRuntime.Style})");
            default:
                return new CmdResult(success: false, L10n.F("usage: {0}", "spirementor mode off|advisor|hints|coach"));
        }
    }

    private static bool TryParseFloat(string? value, out float result)
    {
        result = 0f;
        return value != null &&
               float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out result);
    }
}
