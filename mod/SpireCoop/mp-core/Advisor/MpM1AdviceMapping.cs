using System;
using System.Collections.Generic;
using Sts2AiMp.Core.Protocol;

namespace Sts2AiMp.Core.Advisor;

public enum MpM1AdvisorRoute
{
    SoloBridge9002 = 0,
    MultiplayerM1 = 1,
}

public enum MpM1DecisionKind
{
    None = 0,
    Map = 1,
    Combat = 2,
    CardSelect = 3,
    Reward = 4,
    CardReward = 5,
    Event = 6,
    Shop = 7,
    Rest = 8,
    Treasure = 9,
    Confirm = 10,
    Bundle = 11,
    Crystal = 12,
    Terminal = 13,
}

public enum MpM1ActionVerb
{
    Unknown = 0,
    PlayCard = 1,
    UsePotion = 2,
    DiscardPotion = 3,
    EndTurn = 4,
    Wait = 5,
    SelectCard = 6,
    ConfirmSelection = 7,
    Cancel = 8,
    Skip = 9,
    PickOfferCard = 10,
    ChooseOption = 11,
    CrystalClick = 12,
    Proceed = 13,
    Travel = 14,
    OpenChest = 15,
}

/// <summary>
/// Pure, game-free representation of one seat-local legal action produced by
/// ClientDecisionBuilder + live screen matching. Indexed identically to the
/// seat-filtered SPOB ACTIONS table sent to :19042.
/// </summary>
public sealed class MpM1ActionDescriptor
{
    public MpM1DecisionKind Kind { get; init; }
    public MpM1ActionVerb Verb { get; init; }
    public string Label { get; init; } = "";
    public int? CardIndex { get; init; }
    public int? TargetIndex { get; init; }
    public int? AllyIndex { get; init; }
    public int? Slot { get; init; }
    public int? ScreenIndex { get; init; }
    public int? Col { get; init; }
    public int? Row { get; init; }
    public bool IsMend { get; init; }
    public bool IsOutOfCombatPotion { get; init; }
    public bool RequiresScreenMapping { get; init; }
    public string? MappingError { get; init; }
}

public sealed class MpM1MappedOption
{
    public string Label { get; init; } = "";
    public string Action { get; init; } = "";
    public double Probability { get; init; }
    public bool IsBest { get; init; }
    public int? CardIndex { get; init; }
    public int? TargetIndex { get; init; }
    public int? AllyIndex { get; init; }
    public int? Slot { get; init; }
    public int? Index { get; init; }
    public int? Col { get; init; }
    public int? Row { get; init; }
}

public sealed class MpM1MappedBest
{
    public string Action { get; init; } = "";
    public int CardIndex { get; init; } = -1;
    public int TargetIndex { get; init; } = -1;
    public int AllyIndex { get; init; } = -1;
    public int Slot { get; init; } = -1;
    public int Index { get; init; } = -1;
    public string Label { get; init; } = "";
}

public sealed class MpM1MappedAdvice
{
    public bool Success { get; init; }

    /// <summary>
    /// Multiplayer M1 advisor NEVER silently falls back to :9002 single-player graft.
    /// Kept explicit on the model so callers and unit tests enforce this invariant.
    /// </summary>
    public bool FallbackToGraft => false;

    public string Brain { get; init; } = "instinct";
    public string Note { get; init; } = "";
    public string? HandBack { get; init; }
    public bool CommUsed { get; init; }
    public MpM1MappedBest? Best { get; init; }
    public List<MpM1MappedOption> Options { get; init; } = new();
}

/// <summary>
/// Pure routing + reply-to-HUD mapper for the unified multiplayer M1 advisor.
/// </summary>
public static class MpM1AdviceMapping
{
    public static MpM1AdvisorRoute DecideRoute(bool isMultiplayer, bool mpM1Enabled) =>
        isMultiplayer && mpM1Enabled
            ? MpM1AdvisorRoute.MultiplayerM1
            : MpM1AdvisorRoute.SoloBridge9002;

    public static MpM1MappedAdvice BuildUnavailable(string reason, bool commUsed = false)
    {
        string clean = string.IsNullOrWhiteSpace(reason) ? "M1 unavailable" : reason.Trim();
        return new MpM1MappedAdvice
        {
            Success = false,
            Brain = "instinct",
            Note = $"M1: {clean}",
            HandBack = clean,
            CommUsed = commUsed,
            Best = null,
            Options = new List<MpM1MappedOption>(),
        };
    }

    public static MpM1MappedAdvice MapReply(
        DecisionReplyMessage reply,
        IReadOnlyList<MpM1ActionDescriptor> seatActions)
    {
        if (reply == null)
        {
            return BuildUnavailable("empty M1 reply");
        }
        if (seatActions == null || seatActions.Count == 0)
        {
            return BuildUnavailable("no legal actions for local seat", reply.CommUsed);
        }

        var entries = new List<TopKAction>();
        if (reply.TopK != null && reply.TopK.Count > 0)
        {
            entries.AddRange(reply.TopK);
        }
        else
        {
            entries.Add(new TopKAction
            {
                ActionIndex = reply.ActionIndex,
                IsWait = reply.IsWait,
                Prob = reply.ActionProb > 0 ? reply.ActionProb : 1.0,
                Logit = 0.0,
            });
        }

        // Ensure chosen action (reply.ActionIndex / reply.IsWait) is rank 0 if TopK wasn't already ordered that way.
        int bestPos = -1;
        for (int i = 0; i < entries.Count; i++)
        {
            if (reply.IsWait ? entries[i].IsWait : (!entries[i].IsWait && entries[i].ActionIndex == reply.ActionIndex))
            {
                bestPos = i;
                break;
            }
        }
        if (bestPos > 0)
        {
            TopKAction chosen = entries[bestPos];
            entries.RemoveAt(bestPos);
            entries.Insert(0, chosen);
        }
        else if (bestPos < 0)
        {
            entries.Insert(0, new TopKAction
            {
                ActionIndex = reply.ActionIndex,
                IsWait = reply.IsWait,
                Prob = reply.ActionProb > 0 ? reply.ActionProb : 1.0,
                Logit = 0.0,
            });
        }

        var mappedOptions = new List<MpM1MappedOption>(entries.Count);
        string? top1Error = null;

        for (int i = 0; i < entries.Count; i++)
        {
            TopKAction entry = entries[i];
            bool isBest = i == 0;
            if (entry.IsWait)
            {
                mappedOptions.Add(new MpM1MappedOption
                {
                    Label = "Wait for teammate",
                    Action = "wait",
                    Probability = ClampProb(entry.Prob),
                    IsBest = isBest,
                });
                continue;
            }

            if (entry.ActionIndex < 0 || entry.ActionIndex >= seatActions.Count)
            {
                string err = $"action_index {entry.ActionIndex} out of range [0, {seatActions.Count})";
                if (isBest)
                {
                    top1Error = err;
                    break;
                }
                continue;
            }

            MpM1ActionDescriptor desc = seatActions[entry.ActionIndex];
            if (!TryMapDescriptor(desc, ClampProb(entry.Prob), isBest, out MpM1MappedOption? opt, out string? mapErr))
            {
                if (isBest)
                {
                    top1Error = mapErr ?? $"cannot map {desc.Kind}/{desc.Verb} to HUD";
                    break;
                }
                continue;
            }
            mappedOptions.Add(opt!);
        }

        if (top1Error != null || mappedOptions.Count == 0)
        {
            return BuildUnavailable(top1Error ?? "no options could be mapped to HUD", reply.CommUsed);
        }

        MpM1MappedOption bestOpt = mappedOptions[0];
        MpM1MappedBest? best = bestOpt.Action is "wait" or "discard_potion"
            ? null
            : new MpM1MappedBest
            {
                Action = bestOpt.Action,
                CardIndex = bestOpt.CardIndex ?? -1,
                TargetIndex = bestOpt.TargetIndex ?? -1,
                AllyIndex = bestOpt.AllyIndex ?? -1,
                Slot = bestOpt.Slot ?? -1,
                Index = bestOpt.Index ?? -1,
                Label = bestOpt.Label,
            };

        string commTag = reply.CommUsed ? "comm_on" : "comm_off";
        return new MpM1MappedAdvice
        {
            Success = true,
            Brain = "instinct",
            Note = $"M1 ({commTag})",
            HandBack = null,
            CommUsed = reply.CommUsed,
            Best = best,
            Options = mappedOptions,
        };
    }

    private static bool TryMapDescriptor(
        MpM1ActionDescriptor desc,
        double prob,
        bool isBest,
        out MpM1MappedOption? option,
        out string? error)
    {
        option = null;
        error = null;

        if (!string.IsNullOrEmpty(desc.MappingError))
        {
            error = desc.MappingError;
            return false;
        }
        if (desc.IsMend && desc.AllyIndex is not >= 0)
        {
            error = "Mend requires a teammate target";
            return false;
        }

        string label = string.IsNullOrWhiteSpace(desc.Label) ? desc.Verb.ToString() : desc.Label;

        switch (desc.Verb)
        {
            case MpM1ActionVerb.PlayCard:
                if (!desc.CardIndex.HasValue || desc.CardIndex.Value < 0)
                {
                    error = $"PlayCard missing valid hand CardIndex ({desc.Label})";
                    return false;
                }
                option = new MpM1MappedOption
                {
                    Label = label,
                    Action = "play",
                    Probability = prob,
                    IsBest = isBest,
                    CardIndex = desc.CardIndex,
                    TargetIndex = desc.TargetIndex,
                    AllyIndex = desc.AllyIndex,
                };
                return true;

            case MpM1ActionVerb.UsePotion:
                if (!desc.Slot.HasValue || desc.Slot.Value < 0)
                {
                    error = $"UsePotion missing valid belt Slot ({desc.Label})";
                    return false;
                }
                option = new MpM1MappedOption
                {
                    Label = label,
                    Action = "potion",
                    Probability = prob,
                    IsBest = isBest,
                    Slot = desc.Slot,
                    TargetIndex = desc.TargetIndex,
                    AllyIndex = desc.AllyIndex,
                };
                return true;

            case MpM1ActionVerb.DiscardPotion:
                if (!desc.Slot.HasValue || desc.Slot.Value < 0)
                {
                    error = $"DiscardPotion missing valid belt Slot ({desc.Label})";
                    return false;
                }
                option = new MpM1MappedOption
                {
                    Label = label,
                    Action = "discard_potion",
                    Probability = prob,
                    IsBest = isBest,
                    Slot = desc.Slot,
                };
                return true;

            case MpM1ActionVerb.EndTurn:
                option = new MpM1MappedOption
                {
                    Label = string.IsNullOrWhiteSpace(desc.Label) ? "End turn" : desc.Label,
                    Action = "end_turn",
                    Probability = prob,
                    IsBest = isBest,
                };
                return true;

            case MpM1ActionVerb.Wait:
                option = new MpM1MappedOption
                {
                    Label = string.IsNullOrWhiteSpace(desc.Label) ? "Wait for teammate" : desc.Label,
                    Action = "wait",
                    Probability = prob,
                    IsBest = isBest,
                };
                return true;

            case MpM1ActionVerb.Travel:
                if (!desc.Col.HasValue || !desc.Row.HasValue)
                {
                    error = $"Map Travel missing (Col, Row) coordinates ({desc.Label})";
                    return false;
                }
                if (desc.RequiresScreenMapping && (!desc.ScreenIndex.HasValue || desc.ScreenIndex.Value < 0))
                {
                    error = $"Map node ({desc.Col},{desc.Row}) not found on map screen";
                    return false;
                }
                option = new MpM1MappedOption
                {
                    Label = label,
                    Action = "choose",
                    Probability = prob,
                    IsBest = isBest,
                    Index = desc.ScreenIndex,
                    Col = desc.Col,
                    Row = desc.Row,
                };
                return true;

            case MpM1ActionVerb.Skip:
            case MpM1ActionVerb.Cancel:
                option = new MpM1MappedOption
                {
                    Label = string.IsNullOrWhiteSpace(desc.Label) ? "Skip" : desc.Label,
                    Action = "skip",
                    Probability = prob,
                    IsBest = isBest,
                    Index = desc.ScreenIndex,
                };
                return true;

            case MpM1ActionVerb.SelectCard:
            case MpM1ActionVerb.ConfirmSelection:
            case MpM1ActionVerb.PickOfferCard:
            case MpM1ActionVerb.ChooseOption:
            case MpM1ActionVerb.CrystalClick:
            case MpM1ActionVerb.Proceed:
            case MpM1ActionVerb.OpenChest:
                if (desc.RequiresScreenMapping && (!desc.ScreenIndex.HasValue || desc.ScreenIndex.Value < 0))
                {
                    error = $"{desc.Kind} action '{label}' could not be matched to a live UI option";
                    return false;
                }
                option = new MpM1MappedOption
                {
                    Label = label,
                    Action = "choose",
                    Probability = prob,
                    IsBest = isBest,
                    Index = desc.ScreenIndex,
                    AllyIndex = desc.AllyIndex,
                };
                return true;

            default:
                error = $"unsupported action verb {desc.Verb} in {desc.Kind}";
                return false;
        }
    }

    private static double ClampProb(double p)
    {
        if (double.IsNaN(p) || double.IsInfinity(p))
        {
            return 0.0;
        }
        return Math.Clamp(p, 0.0, 1.0);
    }
}
