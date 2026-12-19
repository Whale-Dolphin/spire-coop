// IVirtualPartnerPeer.cs -- lightweight virtual peer interface implemented by SimAiPartner,
// plus ModLog adapter forwarding to SpireMentor.Logger.
//
// Architecture adapted from Spire Mentor & Sts2AiMp (MIT License).

using System;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;

namespace Sts2AiMp.Mod.Transport
{
    public interface IVirtualPartnerPeer
    {
        ulong NetId { get; }
        int PartnerSlot { get; }
        int SeatIndex { get; set; }
        string Label { get; }
        bool IsJoined { get; }
        bool IsConnected { get; }

        void Send<T>(T message) where T : INetMessage;

        bool IsPotionQueued(PotionModel potion);
        void MarkPotionQueued(PotionModel potion);
        void PruneQueuedPotions(Func<PotionModel, bool> stillOnBelt);
    }
}

namespace Sts2AiMp.Mod.Entry
{
    internal static class ModLog
    {
        public static void Info(string msg) => SpireMentor.Logger.Log($"[MpM1] {msg}");
        public static void Warn(string msg) => SpireMentor.Logger.Log($"[MpM1] [WARN] {msg}");
        public static void Error(string msg) => SpireMentor.Logger.Log($"[MpM1] [ERROR] {msg}");
    }
}
