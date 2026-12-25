// MpM1AdviceMapper.cs -- bridges live SpireHost Decision + LegalAction + SimScreenDecision
// into pure MpM1AdviceMapping and converts the result into SpireMentor's SimAdvice for SimHud.

using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Core.Advisor;
using Sts2AiMp.Core.Protocol;

namespace SpireMentor;

internal static class MpM1AdviceMapper
{
    public static SimAdvice Unavailable(string reason) =>
        ToSimAdvice(MpM1AdviceMapping.BuildUnavailable(reason));

    public static List<MpM1ActionDescriptor> DescribeSeatActions(
        Decision decision,
        int[] keptOrigIndices,
        RunState run,
        int localSeat,
        SimScreenDecision? screen)
    {
        var list = new List<MpM1ActionDescriptor>(keptOrigIndices.Length);
        Player me = run.Players[localSeat];
        MpM1DecisionKind kind = MapKind(decision.Kind);

        for (int i = 0; i < keptOrigIndices.Length; i++)
        {
            int origIdx = keptOrigIndices[i];
            if (origIdx < 0 || origIdx >= decision.Actions.Count)
            {
                list.Add(new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.Unknown,
                    MappingError = $"orig action index {origIdx} out of range",
                });
                continue;
            }
            LegalAction act = decision.Actions[origIdx];
            list.Add(DescribeOne(decision, kind, act, run, localSeat, me, screen));
        }

        return list;
    }

    /// <summary>One decision action in the HUD's words (PartnerIntentText.Label);
    /// <paramref name="ownerSeat"/> owns the action (a global frame holds every
    /// seat's rows). -1 = the WAIT pseudo-row.</summary>
    public static string RowLabel(RunState run, Decision decision, int origIdx, int ownerSeat)
    {
        if (origIdx < 0)
        {
            return PartnerIntentText.Label("Wait");
        }
        MpM1ActionDescriptor d = DescribeSeatActions(decision, new[] { origIdx }, run, ownerSeat, null)[0];
        return PartnerIntentText.Label(string.IsNullOrWhiteSpace(d.Label) ? d.Verb.ToString() : d.Label);
    }

    /// <summary>A seat's player name as the game shows it ("AI partner 2 (Defect)"
    /// for a partner, via SimAiPartnerNames), else "Seat N".</summary>
    public static string SeatName(RunState run, int seat)
    {
        try
        {
            ulong netId = run.Players[seat].NetId;
            PlatformType platform = RunManager.Instance.NetService.Platform;
            string name = PlatformUtil.GetPlayerNameRaw(platform, netId);
            if (!string.IsNullOrWhiteSpace(name))
            {
                return name;
            }
        }
        catch (Exception)
        {
            // fall through to the seat number
        }
        return L10n.F("Seat {0}", seat + 1);
    }

    /// <summary>
    /// The team part of the multiplayer Advice view from a global reply (rows of
    /// every seat; <paramref name="rowSeats"/> names each row's owner): the top
    /// rows of every seat <paramref name="isHumanTeammate"/> accepts, and the
    /// team-wide best row. Probabilities stay team-wide (the reply's softmax
    /// over all rows). Main thread.
    /// </summary>
    public static void RecordTeamView(
        PartnerIntentBoard board,
        RunState run,
        Decision decision,
        int[] keptOrigIndices,
        int[] rowSeats,
        IReadOnlyList<double> probs,
        ulong epoch,
        int localSeat,
        Func<int, bool> isAiPartner)
    {
        int nRows = keptOrigIndices.Length;
        foreach ((int seat, List<IntentRow> rows) in PartnerIntentRanking.RowsBySeat(probs, nRows, rowSeats))
        {
            if (seat == localSeat || isAiPartner(seat))
            {
                continue;
            }
            var options = new List<IntentOption>();
            foreach (IntentRow r in rows.GetRange(0, Math.Min(rows.Count, PartnerIntentBoard.TopK)))
            {
                options.Add(new IntentOption(RowLabel(run, decision, keptOrigIndices[r.Row], seat), r.Prob));
            }
            board.OnHumanSuggestion(seat, new HumanSuggestion(SeatName(run, seat), options, epoch));
        }

        List<TeamBestRow> allRows = PartnerIntentRanking.TeamAllRows(probs, nRows, rowSeats);
        var teamMoves = new List<TeamRankedMove>(Math.Min(allRows.Count, PartnerIntentBoard.TeamTopK));
        for (int i = 0; i < allRows.Count && i < PartnerIntentBoard.TeamTopK; i++)
        {
            TeamBestRow r = allRows[i];
            teamMoves.Add(new TeamRankedMove(
                r.Seat,
                SeatName(run, r.Seat),
                r.Seat == localSeat,
                isAiPartner(r.Seat),
                RowLabel(run, decision, keptOrigIndices[r.Row], r.Seat),
                r.Prob));
        }
        board.OnTeamMoves(teamMoves, epoch);

        if (PartnerIntentRanking.TeamBest(probs, nRows, rowSeats) is { } tb)
        {
            board.OnTeamBest(new TeamBestIntent(SeatName(run, tb.Seat),
                RowLabel(run, decision, keptOrigIndices[tb.Row], tb.Seat), tb.Prob, epoch));
        }
    }

    public static SimAdvice MapReply(
        DecisionReplyMessage reply,
        IReadOnlyList<MpM1ActionDescriptor> descriptors) =>
        ToSimAdvice(MpM1AdviceMapping.MapReply(reply, descriptors));

    public static SimAdvice ToSimAdvice(MpM1MappedAdvice mapped)
    {
        var advice = new SimAdvice
        {
            Brain = mapped.Brain,
            Note = mapped.Note,
            HandBack = mapped.HandBack,
            PWin = null,
        };

        if (mapped.Best != null)
        {
            advice.Best = new SimBestAction
            {
                Action = mapped.Best.Action,
                CardIndex = mapped.Best.CardIndex,
                TargetIndex = mapped.Best.TargetIndex,
                AllyIndex = mapped.Best.AllyIndex,
                Slot = mapped.Best.Slot,
                Index = mapped.Best.Index,
                Label = mapped.Best.Label,
            };
        }

        for (int i = 0; i < mapped.Options.Count; i++)
        {
            MpM1MappedOption o = mapped.Options[i];
            advice.Options.Add(new SimAdviceOption
            {
                Label = o.Label,
                Action = o.Action,
                VisitShare = o.Probability,
                PWin = null,
                Q = null,
                IsBest = o.IsBest,
                CardIndex = o.CardIndex,
                TargetIndex = o.TargetIndex,
                AllyIndex = o.AllyIndex,
                Slot = o.Slot,
                Index = o.Index,
                Col = o.Col,
                Row = o.Row,
            });
        }

        return advice;
    }

    private static MpM1ActionDescriptor DescribeOne(
        Decision decision,
        MpM1DecisionKind kind,
        LegalAction act,
        RunState run,
        int localSeat,
        Player me,
        SimScreenDecision? screen)
    {
        bool isCombat = decision.Kind == DecisionKind.Combat;

        switch (act.Verb)
        {
            case Verb.PlayCard:
            {
                CardModel? card = act.Source.Object as CardModel;
                string cardName = SafeCardTitle(card, act.Source.Index);
                ResolveCombatTarget(decision, act.Target, run, me, out int? enemyIdx, out int? allyIdx, out string? targetName);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.PlayCard,
                    Label = targetName != null ? $"{cardName} -> {targetName}" : cardName,
                    CardIndex = act.Source.Index,
                    TargetIndex = enemyIdx,
                    AllyIndex = allyIdx,
                };
            }

            case Verb.UsePotion:
            {
                int slot = act.Source.Index;
                PotionModel? potion = (slot >= 0 && slot < me.PotionSlots.Count) ? me.PotionSlots[slot] : null;
                string potName = SafePotionTitle(potion, slot);
                int? enemyIdx = null;
                int? allyIdx = null;
                string? targetName = null;
                if (isCombat)
                {
                    ResolveCombatTarget(decision, act.Target, run, me, out enemyIdx, out allyIdx, out targetName);
                }
                else if (act.Payload is Creature c && c.IsPlayer && !ReferenceEquals(c, me.Creature))
                {
                    allyIdx = AllyIndexOfCreature(run, me, c);
                    targetName = c.Name;
                }
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.UsePotion,
                    Label = targetName != null ? $"{potName} -> {targetName}" : potName,
                    Slot = slot,
                    TargetIndex = enemyIdx,
                    AllyIndex = allyIdx,
                    IsOutOfCombatPotion = !isCombat,
                };
            }

            case Verb.DiscardPotion:
            {
                int slot = act.Source.Index;
                PotionModel? potion = (slot >= 0 && slot < me.PotionSlots.Count) ? me.PotionSlots[slot] : null;
                string potName = SafePotionTitle(potion, slot);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.DiscardPotion,
                    Label = $"Discard {potName}",
                    Slot = slot,
                    IsOutOfCombatPotion = !isCombat,
                };
            }

            case Verb.EndTurn:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.EndTurn,
                    Label = "End turn",
                };

            case Verb.Travel:
            {
                MapPoint? pt = act.Source.Object as MapPoint;
                if (pt == null)
                {
                    return new MpM1ActionDescriptor
                    {
                        Kind = kind,
                        Verb = MpM1ActionVerb.Travel,
                        MappingError = "Map Travel missing MapPoint",
                    };
                }
                int col = pt.coord.col;
                int row = pt.coord.row;
                int? screenIdx = FindMapOptionIndex(screen, col, row);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.Travel,
                    Label = $"{pt.PointType} ({col},{row})",
                    Col = col,
                    Row = row,
                    ScreenIndex = screenIdx,
                    RequiresScreenMapping = false,
                };
            }

            case Verb.SelectCard:
            {
                CardModel? card = act.Source.Object as CardModel;
                string cardName = SafeCardTitle(card, act.Source.Index);
                int? uiIdx = FindRefIndex(screen, card) ?? ClampScreenIndex(screen, act.Source.Index);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.SelectCard,
                    Label = cardName,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null,
                };
            }

            case Verb.ConfirmSelection:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ConfirmSelection,
                    Label = "Confirm",
                    ScreenIndex = 0,
                };

            case Verb.Skip:
            case Verb.Cancel:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = act.Verb == Verb.Cancel ? MpM1ActionVerb.Cancel : MpM1ActionVerb.Skip,
                    Label = act.Verb == Verb.Cancel ? "Cancel" : "Skip",
                };

            case Verb.PickOfferCard:
            {
                CardModel? card = act.Source.Object as CardModel;
                string cardName = SafeCardTitle(card, act.Source.Index);
                int? uiIdx = FindLabelIndex(screen, cardName) ?? ClampScreenIndex(screen, act.Source.Index);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.PickOfferCard,
                    Label = cardName,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null,
                };
            }

            case Verb.CrystalClick:
            {
                CrystalSphereCell? cell = act.Source.Object as CrystalSphereCell;
                string tool = act.Aux == (int)CrystalSphereMinigame.CrystalSphereToolType.Small ? "Small" : "Big";
                string label = cell != null ? $"Divine ({cell.X},{cell.Y}) [{tool}]" : $"Divine cell {act.Source.Index} [{tool}]";
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.CrystalClick,
                    Label = label,
                    ScreenIndex = ClampScreenIndex(screen, act.Source.Index) ?? act.Source.Index,
                };
            }

            case Verb.Proceed:
                return DescribeProceed(kind, screen);

            case Verb.OpenChest:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.OpenChest,
                    Label = "Open chest",
                    ScreenIndex = 0,
                };

            case Verb.ChooseOption:
                return DescribeChooseOption(kind, act, run, localSeat, me, screen);

            default:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.Unknown,
                    MappingError = $"unsupported verb {act.Verb} in {decision.Kind}",
                };
        }
    }

    private static MpM1ActionDescriptor DescribeProceed(MpM1DecisionKind kind, SimScreenDecision? screen)
    {
        if (kind == MpM1DecisionKind.Rest)
        {
            return new MpM1ActionDescriptor
            {
                Kind = kind,
                Verb = MpM1ActionVerb.Proceed,
                Label = L10n.T("Proceed"),
                ScreenIndex = screen?.RestProceedIndex,
                RequiresScreenMapping = screen != null,
            };
        }
        if (kind == MpM1DecisionKind.Shop)
        {
            return new MpM1ActionDescriptor
            {
                Kind = kind,
                Verb = MpM1ActionVerb.Proceed,
                Label = "Leave shop",
                ScreenIndex = 0,
            };
        }
        if (kind == MpM1DecisionKind.Reward)
        {
            int proceedIdx = screen != null && screen.OptionCount > 0 ? screen.OptionCount - 1 : 0;
            return new MpM1ActionDescriptor
            {
                Kind = kind,
                Verb = MpM1ActionVerb.Proceed,
                Label = "Proceed",
                ScreenIndex = proceedIdx,
            };
        }
        return new MpM1ActionDescriptor
        {
            Kind = kind,
            Verb = MpM1ActionVerb.Proceed,
            Label = "Proceed",
            ScreenIndex = 0,
        };
    }

    private static MpM1ActionDescriptor DescribeChooseOption(
        MpM1DecisionKind kind,
        LegalAction act,
        RunState run,
        int localSeat,
        Player me,
        SimScreenDecision? screen)
    {
        switch (kind)
        {
            case MpM1DecisionKind.Rest:
            {
                RestSiteOption? opt = act.Source.Object as RestSiteOption;
                string title = SafeLocTitle(opt?.Title, opt?.OptionId ?? $"Rest option {act.Source.Index}");
                int? uiIdx = FindRefIndex(screen, opt) ?? FindRestOptionIndexById(screen, opt?.OptionId) ?? ClampScreenIndex(screen, act.Source.Index);
                if (opt is MendRestSiteOption)
                {
                    int targetSeat = act.Aux;
                    string allyName = (targetSeat >= 0 && targetSeat < run.Players.Count)
                        ? $"{SeatName(run, targetSeat)} (P{targetSeat + 1})"
                        : $"P{targetSeat + 1}";
                    int? allyIdx = AllyIndexForSeat(run, localSeat, targetSeat);
                    return new MpM1ActionDescriptor
                    {
                        Kind = kind,
                        Verb = MpM1ActionVerb.ChooseOption,
                        Label = $"{title} -> {allyName}",
                        ScreenIndex = uiIdx,
                        AllyIndex = allyIdx,
                        IsMend = true,
                        RequiresScreenMapping = screen != null,
                    };
                }
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = title,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null,
                };
            }

            case MpM1DecisionKind.Event:
            {
                EventOption? eo = act.Source.Object as EventOption;
                string title = SafeLocTitle(eo?.Title, eo?.TextKey ?? $"Event option {act.Source.Index}");
                int? uiIdx = FindRefIndex(screen, eo) ?? ClampScreenIndex(screen, act.Source.Index);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = title,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null,
                };
            }

            case MpM1DecisionKind.Shop:
            {
                MerchantEntry? entry = act.Source.Object as MerchantEntry;
                string label = DescribeMerchantEntry(entry, act.Source.Index);
                int? uiIdx = FindShopSlotIndex(screen, entry);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = label,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null && screen.AdviceFor == NonCombatBridgeProtocol.ShopState && !screen.Local,
                };
            }

            case MpM1DecisionKind.CardReward:
            {
                CardRewardAlternative? alt = act.Source.Object as CardRewardAlternative;
                if (alt != null && string.Equals(alt.OptionId, "SKIP", StringComparison.OrdinalIgnoreCase))
                {
                    return new MpM1ActionDescriptor
                    {
                        Kind = kind,
                        Verb = MpM1ActionVerb.Skip,
                        Label = "Skip",
                    };
                }
                string title = SafeLocTitle(alt?.Title, alt?.OptionId ?? $"Alternative {act.Source.Index}");
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = title,
                    ScreenIndex = null,
                    RequiresScreenMapping = false,
                };
            }

            case MpM1DecisionKind.Reward:
            {
                Reward? reward = act.Source.Object as Reward;
                string label = DescribeReward(reward, act.Source.Index);
                int? uiIdx;
                bool requiresMap = false;
                string? mapErr = null;
                if (screen?.Screen is NRewardsScreen rwScreen && reward != null)
                {
                    // Match live NRewardButton by Reward reference instead of stale RewardsSet.Rewards index:
                    // ClaimableRewards omits already-taken / declined buttons, so a stale index would overshoot
                    // into ChooseReward's Proceed fallback and skip remaining rewards (e.g. free potions).
                    uiIdx = SimScreenAdvice.FindRewardButtonIndex(rwScreen, reward);
                    if (!uiIdx.HasValue)
                    {
                        requiresMap = true;
                        mapErr = $"reward button '{label}' is not currently claimable";
                    }
                }
                else
                {
                    uiIdx = ClampScreenIndex(screen, act.Source.Index);
                }
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = label,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = requiresMap,
                    MappingError = mapErr,
                };
            }

            case MpM1DecisionKind.Treasure:
            {
                RelicModel? relic = act.Source.Object as RelicModel;
                string title = relic != null ? SafeLocTitle(relic.Title, relic.Id.Entry) : $"Treasure option {act.Source.Index}";
                int? uiIdx = FindLabelIndex(screen, title) ?? ClampScreenIndex(screen, act.Source.Index);
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = title,
                    ScreenIndex = uiIdx,
                    RequiresScreenMapping = screen != null && !screen.Local,
                };
            }

            case MpM1DecisionKind.Bundle:
            {
                int idx = act.Source.Index;
                string label = $"Bundle {idx + 1}";
                if (act.Source.Object is IReadOnlyList<CardModel> bundle && bundle.Count > 0)
                {
                    var names = new List<string>(bundle.Count);
                    for (int i = 0; i < bundle.Count; i++)
                    {
                        names.Add(SafeCardTitle(bundle[i], i));
                    }
                    label = $"Bundle {idx + 1}: {string.Join(", ", names)}";
                }
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = label,
                    ScreenIndex = ClampScreenIndex(screen, idx),
                    RequiresScreenMapping = screen != null,
                };
            }

            default:
                return new MpM1ActionDescriptor
                {
                    Kind = kind,
                    Verb = MpM1ActionVerb.ChooseOption,
                    Label = $"Option {act.Source.Index}",
                    ScreenIndex = ClampScreenIndex(screen, act.Source.Index),
                };
        }
    }

    private static void ResolveCombatTarget(
        Decision decision,
        GameRef target,
        RunState run,
        Player me,
        out int? enemyIdx,
        out int? allyIdx,
        out string? targetName)
    {
        enemyIdx = null;
        allyIdx = null;
        targetName = null;
        if (target.Kind != RefKind.Creature || decision.Context is not CombatContext cc)
        {
            return;
        }
        int cIdx = target.Index;
        if (cIdx < 0 || cIdx >= cc.Creatures.Count)
        {
            return;
        }
        Creature c = cc.Creatures[cIdx];
        targetName = c.Name;
        if (cIdx >= cc.AllyCount)
        {
            enemyIdx = cIdx - cc.AllyCount;
        }
        else if (!ReferenceEquals(c, me.Creature))
        {
            allyIdx = AllyIndexOfCreature(run, me, c);
        }
    }

    private static int? AllyIndexOfCreature(RunState run, Player me, Creature target)
    {
        int allyIdx = 0;
        for (int s = 0; s < run.Players.Count; s++)
        {
            Player p = run.Players[s];
            if (ReferenceEquals(p, me))
            {
                continue;
            }
            if (ReferenceEquals(p.Creature, target))
            {
                return allyIdx;
            }
            allyIdx++;
        }
        return null;
    }

    private static int? AllyIndexForSeat(RunState run, int localSeat, int targetSeat)
    {
        int allyIdx = 0;
        for (int s = 0; s < run.Players.Count; s++)
        {
            if (s == localSeat)
            {
                continue;
            }
            if (s == targetSeat)
            {
                return allyIdx;
            }
            allyIdx++;
        }
        return null;
    }

    private static int? FindRefIndex(SimScreenDecision? screen, object? target)
    {
        if (screen == null || target == null)
        {
            return null;
        }
        for (int i = 0; i < screen.OptionRefs.Count; i++)
        {
            if (ReferenceEquals(screen.OptionRefs[i], target))
            {
                return i;
            }
        }
        return null;
    }

    private static int? FindRestOptionIndexById(SimScreenDecision? screen, string? optionId)
    {
        if (screen == null || string.IsNullOrEmpty(optionId))
        {
            return null;
        }
        for (int i = 0; i < screen.OptionRefs.Count; i++)
        {
            if (screen.OptionRefs[i] is RestSiteOption rso &&
                string.Equals(rso.OptionId, optionId, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }
        return null;
    }

    private static int? FindShopSlotIndex(SimScreenDecision? screen, MerchantEntry? entry)
    {
        if (screen == null || entry == null)
        {
            return null;
        }
        // OptionNodes[0] is null ("Leave shop"); OptionNodes[1..n] are NMerchantSlot controls.
        for (int i = 1; i < screen.OptionNodes.Count; i++)
        {
            if (screen.OptionNodes[i] is NMerchantSlot slot && GodotObject.IsInstanceValid(slot) &&
                ReferenceEquals(slot.Entry, entry))
            {
                return i;
            }
        }
        return null;
    }

    private static int? FindMapOptionIndex(SimScreenDecision? screen, int col, int row)
    {
        if (screen == null)
        {
            return null;
        }
        object? optsObj = null;
        if (!screen.State.TryGetValue("nodes", out optsObj) && !screen.State.TryGetValue("options", out optsObj))
        {
            return null;
        }
        if (optsObj is not System.Collections.IEnumerable opts)
        {
            return null;
        }
        int i = 0;
        foreach (object? item in opts)
        {
            if (item is System.Collections.IDictionary d && d.Contains("col") && d.Contains("row"))
            {
                int c = Convert.ToInt32(d["col"]);
                int r = Convert.ToInt32(d["row"]);
                if (c == col && r == row)
                {
                    return d.Contains("index") && d["index"] != null ? Convert.ToInt32(d["index"]) : i;
                }
            }
            i++;
        }
        return null;
    }

    private static int? FindLabelIndex(SimScreenDecision? screen, string label)
    {
        if (screen == null || string.IsNullOrEmpty(label))
        {
            return null;
        }
        for (int i = 0; i < screen.OptionLabels.Count; i++)
        {
            if (string.Equals(screen.OptionLabels[i], label, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }
        return null;
    }

    private static int? ClampScreenIndex(SimScreenDecision? screen, int idx)
    {
        if (screen == null)
        {
            return idx >= 0 ? idx : null;
        }
        return idx >= 0 && idx < screen.OptionCount ? idx : null;
    }

    private static string SafeCardTitle(CardModel? card, int fallbackIdx)
    {
        if (card == null)
        {
            return $"Card #{fallbackIdx}";
        }
        try
        {
            string title = card.Title;
            return string.IsNullOrWhiteSpace(title) ? card.Id.Entry : title;
        }
        catch
        {
            return card.Id.Entry;
        }
    }

    private static string SafePotionTitle(PotionModel? potion, int slot)
    {
        if (potion == null)
        {
            return $"Potion #{slot + 1}";
        }
        try
        {
            string title = potion.Title.GetFormattedText();
            return string.IsNullOrWhiteSpace(title) ? potion.Id.Entry : title;
        }
        catch
        {
            return potion.Id.Entry;
        }
    }

    private static string SafeLocTitle(MegaCrit.Sts2.Core.Localization.LocString? loc, string fallback)
    {
        if (loc == null)
        {
            return fallback;
        }
        try
        {
            string text = loc.GetFormattedText();
            return string.IsNullOrWhiteSpace(text) ? fallback : text;
        }
        catch
        {
            return fallback;
        }
    }

    private static string DescribeMerchantEntry(MerchantEntry? entry, int idx) => entry switch
    {
        MerchantCardEntry ce when ce.CreationResult != null =>
            $"{SafeCardTitle(ce.CreationResult.Card, idx)} ({entry.Cost}g)",
        MerchantRelicEntry re when re.Model != null =>
            $"{SafeLocTitle(re.Model.Title, re.Model.Id.Entry)} ({entry.Cost}g)",
        MerchantPotionEntry pe when pe.Model != null =>
            $"{SafePotionTitle(pe.Model, idx)} ({entry.Cost}g)",
        MerchantCardRemovalEntry =>
            $"Card Removal ({entry.Cost}g)",
        _ => $"Shop item #{idx + 1}",
    };

    private static string DescribeReward(Reward? reward, int idx) => reward switch
    {
        GoldReward g => $"{g.Amount} Gold",
        RelicReward r when r.Relic != null => SafeLocTitle(r.Relic.Title, r.Relic.Id.Entry),
        PotionReward p when p.Potion != null => SafePotionTitle(p.Potion, idx),
        CardReward => "Card Reward",
        _ => reward?.GetType().Name ?? $"Reward #{idx + 1}",
    };

    private static MpM1DecisionKind MapKind(DecisionKind kind) => kind switch
    {
        DecisionKind.Map => MpM1DecisionKind.Map,
        DecisionKind.Combat => MpM1DecisionKind.Combat,
        DecisionKind.CardSelect => MpM1DecisionKind.CardSelect,
        DecisionKind.Reward => MpM1DecisionKind.Reward,
        DecisionKind.CardReward => MpM1DecisionKind.CardReward,
        DecisionKind.Event => MpM1DecisionKind.Event,
        DecisionKind.Shop => MpM1DecisionKind.Shop,
        DecisionKind.Rest => MpM1DecisionKind.Rest,
        DecisionKind.Treasure => MpM1DecisionKind.Treasure,
        DecisionKind.Confirm => MpM1DecisionKind.Confirm,
        DecisionKind.Bundle => MpM1DecisionKind.Bundle,
        DecisionKind.Crystal => MpM1DecisionKind.Crystal,
        DecisionKind.Terminal => MpM1DecisionKind.Terminal,
        _ => MpM1DecisionKind.None,
    };
}
