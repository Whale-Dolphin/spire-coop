// SimMapHandler.cs -- the map's travelable nodes (map_select options).
// Originally ported from zhiyue/sts2-rl-agent (STS2BridgeMod); rewritten clean-room.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay;
using MegaCrit.Sts2.Core.AutoSlay.Handlers;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

/// <summary>The map's travelable nodes in the order the advisor numbers them.</summary>
internal static class SimMapHandler
{

    // The game's own MapScreenHandler bounds the point-enable and room-enter
    // waits at 30 s (AutoSlayConfig.mapPointEnabledTimeout / roomEnterTimeout).
    // Hard-coded here rather than read off AutoSlayConfig: roomEnterTimeout
    // only exists from v0.113.0 and mapPointEnabledTimeout from v0.111.0, and
    // the one shipped DLL must bind against v0.107.1 too.

    /// <summary>
    /// The map points the player can travel to next: row 0 before the first
    /// move, otherwise the points reachable from the last visited one. Shared with
    /// advisor mode so both lanes offer the same set.
    ///
    /// Only nodes of the act being played: right after an act change the
    /// previous act's start/boss nodes are still in the tree
    /// (NMapScreen.RemoveAllMapPointsAndPaths frees them deferred), so its
    /// Ancient showed up next to the new one. Picking the stale one waited
    /// for a point that never enables and ended the run (GH #1287, Silent
    /// seed 1000 act 2; Ironclad act 3 was offered (3,0) twice).
    /// </summary>
    internal static List<NMapPoint> AvailableNodes(Node mapScreen, RunState runState)
    {
        List<NMapPoint> points = UiHelper.FindAll<NMapPoint>(mapScreen)
            .Where(p => GodotObject.IsInstanceValid(p) && !p.IsQueuedForDeletion()
                && p.Point != null && ReferenceEquals(runState.Map.GetPoint(p.Point.coord), p.Point))
            .ToList();
        if (runState.VisitedMapCoords.Count == 0)
        {
            return points.Where(p => p.Point.coord.row == 0).ToList();
        }

        MapCoord current = runState.VisitedMapCoords[runState.VisitedMapCoords.Count - 1];
        NMapPoint? here = points.FirstOrDefault(p => p.Point.coord.Equals(current));
        if (here == null)
        {
            return new List<NMapPoint>();
        }

        // The game's rule (NMapScreen.RecalculateTravelability): the boss
        // follows the last row through Children; any other point goes through
        // MapTravel, which opens the whole next row while Winged Boots has
        // charges (GH #1287, Ironclad seed 1005 was offered only the children).
        IEnumerable<MapPoint> reachable = current.row >= runState.Map.GetRowCount() - 1
            ? here.Point.Children
            : MapTravel.GetTravelablePointsFrom(runState, here.Point);
        var next = new HashSet<MapCoord>(reachable.Select(point => point.coord));
        return points.Where(p => next.Contains(p.Point.coord)).ToList();
    }

}
