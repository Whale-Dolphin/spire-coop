// PartnerCharacters.cs -- character cycling and per-seat preference persistence for AI partners.
//
// Adapted from Spire Mentor's `spire-mentor-mod/PartnerCharacters.cs`:
// MIT License, Copyright (c) 2026 Thomas Friedel (see repository NOTICE).

using System;
using System.Collections.Generic;
using System.Linq;

namespace Sts2AiMp.Core.Coordination;

public static class PartnerCharacters
{
    /// <summary>
    /// Steps <paramref name="direction"/> (+1 next, -1 previous) from <paramref name="current"/>
    /// among <paramref name="count"/> characters, wrapping around.
    /// </summary>
    public static int Cycle(int current, int count, int direction)
    {
        if (count <= 0)
        {
            return -1;
        }
        if (current < 0 || current >= count)
        {
            return direction < 0 ? count - 1 : 0;
        }
        int step = Math.Sign(direction);
        return ((current + step) % count + count) % count;
    }

    /// <summary>Default character index for a 0-based partner slot when unset.</summary>
    public static int DefaultIndex(int partnerSlot, int count) => count <= 0 ? -1 : (partnerSlot + 1) % count;

    /// <summary>Returns the saved character id for 0-based <paramref name="partnerSlot"/>, or null.</summary>
    public static string? ForSeat(string? prefs, int partnerSlot)
    {
        string[] ids = Split(prefs);
        return partnerSlot >= 0 && partnerSlot < ids.Length && ids[partnerSlot].Length > 0
            ? ids[partnerSlot]
            : null;
    }

    /// <summary>Returns <paramref name="prefs"/> updated with <paramref name="id"/> at <paramref name="partnerSlot"/>.</summary>
    public static string WithSeat(string? prefs, int partnerSlot, string id)
    {
        if (partnerSlot < 0)
        {
            return prefs ?? "";
        }
        List<string> ids = Split(prefs).ToList();
        while (ids.Count <= partnerSlot)
        {
            ids.Add("");
        }
        ids[partnerSlot] = id.Replace(",", "").Trim();
        while (ids.Count > 0 && ids[^1].Length == 0)
        {
            ids.RemoveAt(ids.Count - 1);
        }
        return string.Join(",", ids);
    }

    private static string[] Split(string? prefs) =>
        (prefs ?? "").Split(',').Select(s => s.Trim()).ToArray();
}
