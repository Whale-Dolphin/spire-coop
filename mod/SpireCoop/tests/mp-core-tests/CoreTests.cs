using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Sts2AiMp.Core.Advisor;
using Sts2AiMp.Core.Config;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Core.Perspective;
using Sts2AiMp.Core.Protocol;

namespace Sts2AiMp.Core.Tests;

internal static class Program
{
    private static int _passed;
    private static int _failed;

    public static async Task<int> Main()
    {
        Run("WireCodec_HelloRoundTrip", TestWireHelloRoundTrip);
        Run("WireCodec_DecisionRequestWithSpob", TestWireDecisionRequestWithSpob);
        Run("WireCodec_RejectsHttpAndMalformed", TestWireRejectsHttpAndMalformed);
        await RunAsync("WireCodec_AsyncStreamChunkedRead", TestWireAsyncStreamChunkedRead);
        Run("WaitCoordinator_TwoAiDeadlockGuard", TestWaitTwoAiDeadlockGuard);
        Run("WaitCoordinator_ThreeAiConcurrentDeadlockBreak", TestWaitThreeAiConcurrentDeadlockBreak);
        Run("WaitCoordinator_HumanAndAiEventDrivenWakeup", TestWaitHumanAndAiEventDrivenWakeup);
        Run("WaitCoordinator_StaleEpochIgnoredAndPartnerGo", TestWaitStaleEpochAndPartnerGo);
        Run("WaitCoordinator_RelativeWaitingSeats", TestWaitRelativeSeats);
        Run("SeatPerspectiveFilter_SpobActionsAndTrailerShift", TestSpobFilterWithTrailer);
        Run("SeatPerspectiveFilter_CommModeAndFairPlayGuards", TestCommModeAndFairPlayGuards);
        Run("SeatPerspectiveFilter_GlobalActionTableKeepsAllSeats", TestGlobalSpobForSeat);
        Run("WireCodec_GlobalActionsHelloMetaAndReply", TestWireGlobalActionsFields);
        Run("VoteKeys_ActChangeDistinguishesBossAndArchitect", TestVoteKeys);
        Run("HumanFirstVoteRule_Verdicts", TestHumanFirstVoteRule);
        Run("HumanFirstWaitTracker_TimerResetAndLogOnce", TestHumanFirstWaitTracker);
        Run("PartnerCharacters_CycleAndPersistence", TestPartnerCharacters);
        Run("ModSettings_SaveLoadAndDefaults", TestModSettingsRoundTrip);
        Run("WireCodec_DecisionReplyCommUsed", TestWireDecisionReplyCommUsed);
        Run("MpM1AdvisorRoute_NeverUses9002InMultiplayer", TestMpM1AdvisorRoute);
        Run("MpM1Mapper_Combat_CardEnemyAllyPotionEndTurnWait", TestMpM1MapperCombat);
        Run("MpM1Mapper_Map_TravelCoordAndScreenIndex", TestMpM1MapperMap);
        Run("MpM1Mapper_CardSelect_SelectConfirmSkip", TestMpM1MapperCardSelect);
        Run("MpM1Mapper_Reward_TakeAndProceed", TestMpM1MapperReward);
        Run("MpM1Mapper_CardReward_PickSkipAndReroll", TestMpM1MapperCardReward);
        Run("MpM1Mapper_Event_ChooseOptionAndProceed", TestMpM1MapperEvent);
        Run("MpM1Mapper_Shop_BuySlotAndLeave", TestMpM1MapperShop);
        Run("MpM1Mapper_Rest_HealSmithAndMendAlly", TestMpM1MapperRestAndMend);
        Run("MpM1Mapper_Treasure_VoteRelicAndProceed", TestMpM1MapperTreasure);
        Run("MpM1Mapper_Bundle_ChooseBundleAndSkip", TestMpM1MapperBundle);
        Run("MpM1Mapper_Crystal_DivineCellAndProceed", TestMpM1MapperCrystal);
        Run("MpM1Mapper_OocPotions_UseAndDiscard", TestMpM1MapperOocPotions);
        Run("MpM1Mapper_FailureAndUnavailable_ExplicitHudReasonNoGraftFallback", TestMpM1MapperFailureNoGraft);
        Run("AdviceSync_SubscribeClampRejectAndDebounce", TestAdviceSyncStateMachine);

        Console.WriteLine($"[Sts2AiMp.Core.Tests] Passed={_passed} Failed={_failed}");
        return _failed == 0 ? 0 : 1;
    }

    private static void Run(string name, Action test)
    {
        try
        {
            test();
            _passed++;
            Console.WriteLine($"  PASS  {name}");
        }
        catch (Exception ex)
        {
            _failed++;
            Console.WriteLine($"  FAIL  {name}: {ex}");
        }
    }

    private static async Task RunAsync(string name, Func<Task> test)
    {
        try
        {
            await test();
            _passed++;
            Console.WriteLine($"  PASS  {name}");
        }
        catch (Exception ex)
        {
            _failed++;
            Console.WriteLine($"  FAIL  {name}: {ex}");
        }
    }

    private static void Assert(bool cond, string msg)
    {
        if (!cond)
        {
            throw new Exception("Assertion failed: " + msg);
        }
    }

    private static void AssertThrows<TException>(Action action, string msg) where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }
        throw new Exception($"Expected {typeof(TException).Name}: {msg}");
    }

    private static byte[] BuildSyntheticSpob(int actingSeat, int[][] actions, int trailerCols = 0, int[]? trailerData = null)
    {
        int nActions = actions.Length;
        bool hasTrailer = trailerCols > 0 && trailerData != null;
        int nTables = 16 + (hasTrailer ? 1 : 0);
        int actBytes = nActions * 7 * 4;
        int trailerBytes = hasTrailer ? (5 + trailerData!.Length) * 4 : 0;
        int totalBytes = 640 + actBytes + trailerBytes;

        byte[] buf = new byte[totalBytes];
        void Put(int wordIdx, int val) => BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(wordIdx * 4, 4), val);

        Put(0, SeatPerspectiveFilter.SpobMagic);
        Put(1, 1);
        Put(2, 1);
        Put(7, totalBytes);
        Put(8, nTables);
        Put(9, 64);
        Put(12, nActions);

        Put(16 + 0, 2);
        Put(16 + 2, 2);
        Put(16 + 5, actingSeat);
        Put(16 + 19, 1);

        int[] nCols = { 32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7 };
        int emptyHash = unchecked((int)SeatPerspectiveFilter.Fnv1a32(ReadOnlySpan<byte>.Empty));

        int pos = 640;
        for (int r = 0; r < nActions; r++)
        {
            for (int c = 0; c < 7; c++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(pos + (r * 7 + c) * 4, 4), actions[r][c]);
            }
        }
        int actHash = unchecked((int)SeatPerspectiveFilter.Fnv1a32(buf.AsSpan(pos, actBytes)));

        for (int t = 0; t < 16; t++)
        {
            int d = 80 + t * 5;
            Put(d + 0, t);
            Put(d + 1, t == 15 ? nActions : 0);
            Put(d + 2, nCols[t]);
            Put(d + 3, 640);
            Put(d + 4, t == 15 ? actHash : emptyHash);
        }

        if (hasTrailer)
        {
            int tOff = 640 + actBytes;
            int tRows = trailerData!.Length / trailerCols;
            int dataOff = tOff + 20;
            for (int i = 0; i < trailerData.Length; i++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(dataOff + i * 4, 4), trailerData[i]);
            }
            int tHash = unchecked((int)SeatPerspectiveFilter.Fnv1a32(buf.AsSpan(dataOff, trailerData.Length * 4)));
            BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(tOff + 0, 4), 16);
            BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(tOff + 4, 4), tRows);
            BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(tOff + 8, 4), trailerCols);
            BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(tOff + 12, 4), dataOff);
            BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(tOff + 16, 4), tHash);
        }

        return buf;
    }

    private static void TestWireHelloRoundTrip()
    {
        var hello = new HelloMessage
        {
            VocabHash = -42,
            CatalogHash = 999,
            Sts2Sha256 = "abc123",
            GameVersion = "v0.114.0",
            ResetFlags = 15131,
            ClientRole = "host",
        };
        byte[] raw = WireCodec.Encode(WireMessageType.Hello, hello);
        WireEnvelope env = WireCodec.DecodeFrame(raw);
        Assert(env.Type == WireMessageType.Hello, "type");
        Assert(env.Flags == WireFlags.None, "flags");
        Assert(env.BinaryPayload.Length == 0, "no binary payload");
        HelloMessage decoded = WireCodec.DeserializeJson<HelloMessage>(env);
        Assert(decoded.VocabHash == -42 && decoded.CatalogHash == 999 && decoded.ResetFlags == 15131, "hello fields");
    }

    private static void TestWireDecisionRequestWithSpob()
    {
        byte[] spob = BuildSyntheticSpob(1, new[] { new[] { 3, 1, 1, 0, 1, 0, 0 } });
        var meta = new DecisionRequestMeta
        {
            RequestId = 7,
            Seat = 1,
            NSeats = 2,
            AllowWait = true,
            CommMode = false,
            BoardEpoch = 3,
            WaitingRelSeats = new[] { false, true },
            WaitStreak = 2,
        };
        byte[] raw = WireCodec.Encode(WireMessageType.DecisionRequest, meta, spob);
        WireEnvelope env = WireCodec.DecodeFrame(raw);
        Assert(env.Type == WireMessageType.DecisionRequest, "type");
        Assert((env.Flags & WireFlags.HasSpobBinary) != 0, "has spob flag");
        Assert(env.BinaryPayload.AsSpan().SequenceEqual(spob), "spob byte-identical");
        DecisionRequestMeta decoded = WireCodec.DeserializeJson<DecisionRequestMeta>(env);
        Assert(decoded.RequestId == 7 && decoded.Seat == 1 && decoded.AllowWait && decoded.WaitStreak == 2, "meta fields");
        Assert(decoded.WaitingRelSeats != null && decoded.WaitingRelSeats.Length == 2 && decoded.WaitingRelSeats[1], "waiting_rel_seats");
    }

    private static void TestWireRejectsHttpAndMalformed()
    {
        Assert(WireCodec.LooksLikeHttpPrefix("GET / HTTP/1.1"u8), "GET detected");
        Assert(WireCodec.LooksLikeHttpPrefix("POST /api HTTP/1.1"u8), "POST detected");
        AssertThrows<WireProtocolException>(() => WireCodec.DecodeFrame("GET / HTTP/1.1"u8), "HTTP rejected");
        AssertThrows<WireProtocolException>(
            () => WireCodec.Encode(WireMessageType.DecisionRequest, new DecisionRequestMeta(), new byte[] { 1, 2, 3, 4 }),
            "non-SPOB rejected");
    }

    private static async Task TestWireAsyncStreamChunkedRead()
    {
        byte[] spob = BuildSyntheticSpob(0, new[] { new[] { 1, 0, -1, -1, -1, 0, 0 } });
        byte[] frame1 = WireCodec.Encode(WireMessageType.Ping, new PingPongMessage { TsMs = 1234 });
        byte[] frame2 = WireCodec.Encode(WireMessageType.DecisionRequest, new DecisionRequestMeta { RequestId = 9, Seat = 0, NSeats = 2 }, spob);
        byte[] combined = new byte[frame1.Length + frame2.Length];
        frame1.CopyTo(combined, 0);
        frame2.CopyTo(combined, frame1.Length);

        using var ms = new MemoryStream(combined);
        WireEnvelope? e1 = await WireCodec.ReadAsync(ms);
        WireEnvelope? e2 = await WireCodec.ReadAsync(ms);
        WireEnvelope? e3 = await WireCodec.ReadAsync(ms);
        Assert(e1.HasValue && e1.Value.Type == WireMessageType.Ping, "first msg ping");
        Assert(e2.HasValue && e2.Value.Type == WireMessageType.DecisionRequest && e2.Value.BinaryPayload.Length == spob.Length, "second msg decision");
        Assert(!e3.HasValue, "clean EOF");
    }

    private static void TestWaitTwoAiDeadlockGuard()
    {
        var wc = new WaitCoordinator(new[] { SeatControlMode.AiPartner, SeatControlMode.AiPartner });
        wc.OnCombatStarted();
        Assert(wc.CanOfferWait(0), "seat 0 can wait when seat 1 active");
        Assert(wc.CanOfferWait(1), "seat 1 can wait when seat 0 active");

        int woken = wc.OnModelChoseWait(0, wc.BoardEpoch);
        Assert(woken == -1, "no deadlock yet");
        Assert(!wc.ShouldQuerySeat(0), "seat 0 now waiting");
        Assert(!wc.CanOfferWait(1), "seat 1 MUST NOT be offered WAIT when seat 0 is already waiting");

        wc.OnTeammateActed(1);
        Assert(wc.ShouldQuerySeat(0), "seat 0 woken by seat 1 play");
        Assert(wc.CanOfferWait(0) && wc.CanOfferWait(1), "both can wait again after board change");

        wc.OnSeatEndedTurn(1);
        Assert(!wc.CanOfferWait(0), "last active seat cannot WAIT");
    }

    private static void TestWaitThreeAiConcurrentDeadlockBreak()
    {
        var wc = new WaitCoordinator(new[] { SeatControlMode.AiPartner, SeatControlMode.AiPartner, SeatControlMode.AiPartner });
        wc.OnCombatStarted();
        ulong ep = wc.BoardEpoch;

        Assert(wc.OnModelChoseWait(1, ep) == -1, "seat 1 waits");
        Assert(wc.OnModelChoseWait(2, ep) == -1, "seat 2 waits");
        Assert(!wc.CanOfferWait(0), "seat 0 cannot wait when 1 & 2 waiting");

        int woken = wc.OnModelChoseWait(0, ep);
        Assert(woken == 0, "seat 0 woken to break deadlock");
        Assert(!wc.GetSeat(0).Waiting && wc.GetSeat(0).ForcedNoWait, "seat 0 forced no-wait");
        Assert(!wc.CanOfferWait(0), "seat 0 cannot wait while ForcedNoWait");
    }

    private static void TestWaitHumanAndAiEventDrivenWakeup()
    {
        var wc = new WaitCoordinator(new[] { SeatControlMode.Human, SeatControlMode.AiPartner });
        wc.OnCombatStarted();
        Assert(wc.CanOfferWait(1), "AI can wait for living human");
        int woken = wc.OnModelChoseWait(1, wc.BoardEpoch);
        Assert(woken == -1, "AI stays waiting for human without any timer");
        Assert(!wc.ShouldQuerySeat(1), "AI does not re-query while waiting");

        wc.OnTeammateActed(0);
        Assert(wc.ShouldQuerySeat(1), "AI woken by human card play");
        Assert(wc.CanOfferWait(1), "AI can still wait if human hasn't ended turn");

        wc.OnModelChoseWait(1, wc.BoardEpoch);
        wc.OnSeatEndedTurn(0);
        Assert(wc.ShouldQuerySeat(1), "AI woken when human ends turn");
        Assert(!wc.CanOfferWait(1), "AI cannot wait after human ended turn");
    }

    private static void TestWaitStaleEpochAndPartnerGo()
    {
        var wc = new WaitCoordinator(new[] { SeatControlMode.Human, SeatControlMode.AiPartner });
        wc.OnCombatStarted();
        ulong oldEpoch = wc.BoardEpoch;
        wc.OnTeammateActed(0);
        Assert(wc.OnModelChoseWait(1, oldEpoch) == -1, "stale epoch ignored");
        Assert(wc.ShouldQuerySeat(1), "stale wait did not sleep seat 1");

        wc.OnModelChoseWait(1, wc.BoardEpoch);
        Assert(!wc.ShouldQuerySeat(1), "seat 1 waiting");
        wc.TriggerPartnerGo();
        Assert(wc.ShouldQuerySeat(1), "PartnerGo wakes AI");
        Assert(!wc.CanOfferWait(1), "after PartnerGo, AI proceeds without waiting for human this turn");

        wc.OnTurnStarted(2);
        Assert(wc.CanOfferWait(1), "next turn restores normal WAIT eligibility");
    }

    private static void TestWaitRelativeSeats()
    {
        var wc = new WaitCoordinator(new[] { SeatControlMode.Human, SeatControlMode.AiPartner, SeatControlMode.AiPartner, SeatControlMode.AiPartner });
        wc.OnCombatStarted();
        wc.OnModelChoseWait(3, wc.BoardEpoch);
        bool[] relForSeat1 = wc.GetWaitingRelSeats(1);
        Assert(relForSeat1.Length == 4 && !relForSeat1[0] && !relForSeat1[1] && relForSeat1[2] && !relForSeat1[3], "seat 3 is rel_seat 2 for seat 1");
    }

    private static void TestSpobFilterWithTrailer()
    {
        int[][] actions =
        {
            new[] { 1, 0, -1, -1, -1, 0, 0 },
            new[] { 1, 1, -1, -1, -1, 0, 0 },
            new[] { 3, 0, 1, 0, 1, 0, 0 },
            new[] { 3, 1, 1, 2, 1, 0, 0 },
            new[] { 3, 1, 1, 3, 1, 0, 0 },
        };
        int[] trailer = { 10, 20, 30, 40 };
        byte[] teamSpob = BuildSyntheticSpob(actingSeat: -1, actions, trailerCols: 2, trailerData: trailer);

        byte[] seat1Spob = SeatPerspectiveFilter.FilterSpobActionsForSeat(teamSpob, seat: 1, out int[] kept);
        Assert(kept.Length == 3 && kept[0] == 1 && kept[1] == 3 && kept[2] == 4, "kept indices for seat 1");
        Assert(BinaryPrimitives.ReadInt32LittleEndian(seat1Spob.AsSpan(12 * 4, 4)) == 3, "HEADER.N_ACTIONS == 3");
        Assert(BinaryPrimitives.ReadInt32LittleEndian(seat1Spob.AsSpan((16 + 5) * 4, 4)) == 1, "GLOBAL.ACTING_SEAT == 1");

        int newActBytes = 3 * 7 * 4;
        int trailerDirOff = 640 + newActBytes;
        int shiftedDataOff = BinaryPrimitives.ReadInt32LittleEndian(seat1Spob.AsSpan(trailerDirOff + 12, 4));
        Assert(shiftedDataOff == trailerDirOff + 20, "trailer byte_offset shifted accurately");
        Assert(BinaryPrimitives.ReadInt32LittleEndian(seat1Spob.AsSpan(shiftedDataOff, 4)) == 10, "trailer data preserved");
    }

    private static void TestGlobalSpobForSeat()
    {
        int[][] actions =
        {
            new[] { 1, 0, -1, -1, -1, 0, 0 },
            new[] { 1, 1, -1, -1, -1, 0, 0 },
            new[] { 3, 2, 1, 0, 1, 0, 0 },
        };
        byte[] teamSpob = BuildSyntheticSpob(actingSeat: -1, actions, trailerCols: 2, trailerData: new[] { 10, 20 });
        byte[] g = SeatPerspectiveFilter.GlobalSpobForSeat(teamSpob, seat: 1, out int[] rowSeats);
        Assert(rowSeats.Length == 3 && rowSeats[0] == 0 && rowSeats[1] == 1 && rowSeats[2] == 2, "row owner seats");
        Assert(g.Length == teamSpob.Length, "global frame keeps every row");
        Assert(BinaryPrimitives.ReadInt32LittleEndian(g.AsSpan(12 * 4, 4)) == 3, "HEADER.N_ACTIONS unchanged");
        Assert(BinaryPrimitives.ReadInt32LittleEndian(g.AsSpan((16 + 5) * 4, 4)) == 1, "GLOBAL.ACTING_SEAT == requesting seat");
        for (int i = 0; i < g.Length; i++)
        {
            if (i / 4 != 16 + 5)
            {
                Assert(g[i] == teamSpob[i], "only ACTING_SEAT changes");
            }
        }
        Assert(BinaryPrimitives.ReadInt32LittleEndian(teamSpob.AsSpan((16 + 5) * 4, 4)) == -1, "input untouched");
    }

    private static void TestWireGlobalActionsFields()
    {
        string hello = System.Text.Json.JsonSerializer.Serialize(new HelloMessage(), WireCodec.JsonOptions);
        Assert(hello.Contains("\"global_actions\":true"), "HELLO advertises global_actions");
        var ack = System.Text.Json.JsonSerializer.Deserialize<HelloAckMessage>("{\"ok\":true}", WireCodec.JsonOptions)!;
        Assert(!ack.GlobalActions, "old server ACK without the key -> single-seat mode");
        string meta = System.Text.Json.JsonSerializer.Serialize(
            new DecisionRequestMeta { Seat = 2, GlobalActions = true, HumanSeats = new[] { 0, 1 } }, WireCodec.JsonOptions);
        Assert(meta.Contains("\"global_actions\":true") && meta.Contains("\"human_seats\":[0,1]"), "request meta fields");
        var reply = System.Text.Json.JsonSerializer.Deserialize<DecisionReplyMessage>(
            "{\"is_wait\":true,\"action_index\":-1,\"assist\":{\"followed\":true},\"wait_for\":{\"seat\":0,\"action_index\":4,\"is_human\":true}}",
            WireCodec.JsonOptions)!;
        Assert(reply.WaitFor is { Seat: 0, ActionIndex: 4, IsHuman: true }, "wait_for parsed");
        Assert(reply.Assist.HasValue, "assist parsed");
        var plain = System.Text.Json.JsonSerializer.Deserialize<DecisionReplyMessage>("{\"action_index\":1}", WireCodec.JsonOptions)!;
        Assert(plain.WaitFor == null && !plain.Assist.HasValue, "old reply without extras");
    }

    private static void TestCommModeAndFairPlayGuards()
    {
        var raw = new List<TeammateCommEntry>
        {
            new() { Seat = 1, Screen = "shop", Options = { new PrivateOptionEntry { Kind = "shop_card", Id = "SELF_CARD" } } },
            new()
            {
                Seat = 0,
                Screen = "card_reward",
                CardRewardOpened = false,
                Options = { new PrivateOptionEntry { Kind = "card_reward", Id = "SECRET_RARE" } },
            },
            new()
            {
                Seat = 2,
                Screen = "card_reward",
                CardRewardOpened = true,
                Options = { new PrivateOptionEntry { Kind = "card_reward", Id = "VISIBLE_CARD" } },
            },
            new()
            {
                Seat = 3,
                Screen = "crystal",
                Options =
                {
                    new PrivateOptionEntry { Kind = "cell", Id = "0,0", Hidden = true },
                    new PrivateOptionEntry { Kind = "cell", Id = "1,0", Hidden = false },
                },
            },
        };

        var off = SeatPerspectiveFilter.FilterTeammateComm(actingSeat: 1, commMode: false, raw);
        Assert(off.Count == 0, "commMode=false strips all teammate private options");

        var on = SeatPerspectiveFilter.FilterTeammateComm(actingSeat: 1, commMode: true, raw);
        Assert(on.Count == 2, "only seat 2 (opened) and seat 3 (revealed cell) survive");
        Assert(on[0].Seat == 2 && on[0].Options.Count == 1 && on[0].Options[0].Id == "VISIBLE_CARD", "seat 2 opened card reward kept");
        Assert(on[1].Seat == 3 && on[1].Options.Count == 1 && on[1].Options[0].Id == "1,0", "seat 3 hidden crystal cell stripped");
    }

    private static void TestVoteKeys()
    {
        string bossKey = VoteKeys.ActChange(actIndex: 2, actFloor: 17);
        string architectKey = VoteKeys.ActChange(actIndex: 2, actFloor: 18);
        Assert(bossKey != architectKey, "ActChange distinguishes boss vs Architect in same act");
    }

    private static void TestHumanFirstVoteRule()
    {
        // 2 seats: human=0, AI=1.
        bool[] h01 = { true, false };
        Assert(HumanFirstVoteRule.Evaluate(true, new[] { false, false }, new[] { false, false }, 0, 30) == HumanFirstVerdict.NoWait,
            "all-AI -> no wait");
        Assert(HumanFirstVoteRule.Evaluate(true, h01, new[] { false, false }, 1, 30) == HumanFirstVerdict.Wait,
            "1 human not voted -> wait");
        Assert(HumanFirstVoteRule.Evaluate(true, h01, new[] { true, false }, 1, 30) == HumanFirstVerdict.HumansVoted,
            "human voted -> go");
        Assert(HumanFirstVoteRule.Evaluate(true, h01, new[] { false, false }, 30, 30) == HumanFirstVerdict.GraceExpired,
            "grace expired -> go");
        Assert(HumanFirstVoteRule.Evaluate(false, h01, new[] { false, false }, 1, 30) == HumanFirstVerdict.NoWait,
            "non-vote screen -> no wait");
        Assert(HumanFirstVoteRule.Evaluate(true, h01, new[] { false, false }, 1, 0) == HumanFirstVerdict.NoWait,
            "grace 0 disables the gate");
        // 3 seats: humans 0,1; AI 2; only seat 0 voted.
        bool[] h012 = { true, true, false };
        Assert(HumanFirstVoteRule.Evaluate(true, h012, new[] { true, false, false }, 5, 30) == HumanFirstVerdict.Wait,
            "3-seat, one human still missing -> wait");
        Assert(HumanFirstVoteRule.Evaluate(true, h012, new[] { true, true, false }, 5, 30) == HumanFirstVerdict.HumansVoted,
            "3-seat, both humans voted -> go");
        // Another AI seat's vote does not matter.
        Assert(HumanFirstVoteRule.Evaluate(true, new[] { true, false, false }, new[] { false, true, false }, 5, 30) == HumanFirstVerdict.Wait,
            "other AI voted, human not -> wait");
        // Map / shared event (requireAllHumans=false): the first human vote releases the AI.
        Assert(HumanFirstVoteRule.Evaluate(true, h012, new[] { true, false, false }, 5, 30, requireAllHumans: false) == HumanFirstVerdict.HumansVoted,
            "map: one of two humans voted -> follow now");
        Assert(HumanFirstVoteRule.Evaluate(true, h012, new[] { false, false, false }, 5, 30, requireAllHumans: false) == HumanFirstVerdict.Wait,
            "map: no human voted -> wait");
        Assert(HumanFirstVoteRule.Evaluate(true, new[] { true, false, false }, new[] { false, true, false }, 5, 30, requireAllHumans: false) == HumanFirstVerdict.Wait,
            "map: only another AI voted -> wait");
    }

    private static void TestHumanFirstWaitTracker()
    {
        var t = new HumanFirstWaitTracker();
        bool[] humans = { true, false };
        bool[] none = { false, false };
        HumanFirstStep a = t.Step(1, "map:0:1", true, humans, none, nowSeconds: 100, graceSeconds: 30);
        Assert(a.ShouldHold && a.WaitStarted && !a.WaitEnded, "first sight: wait starts");
        HumanFirstStep b = t.Step(1, "map:0:1", true, humans, none, 110, 30);
        Assert(b.ShouldHold && !b.WaitStarted, "still waiting, start logged once");
        HumanFirstStep c = t.Step(1, "map:0:1", true, humans, none, 130, 30);
        Assert(c.Verdict == HumanFirstVerdict.GraceExpired && c.WaitEnded, "grace measured from first sight");
        HumanFirstStep c2 = t.Step(1, "map:0:1", true, humans, none, 131, 30);
        Assert(!c2.ShouldHold && !c2.WaitEnded, "end logged once");

        // New screen key: timer restarts.
        HumanFirstStep d = t.Step(1, "map:0:2", true, humans, none, 140, 30);
        Assert(d.ShouldHold && d.WaitStarted && d.WaitedSeconds == 0, "new screen resets the timer");
        HumanFirstStep e = t.Step(1, "map:0:2", true, humans, new[] { true, false }, 141, 30);
        Assert(e.Verdict == HumanFirstVerdict.HumansVoted && e.WaitEnded, "humans voted ends the wait");

        // Humans already voted at first sight: no wait, nothing to log.
        HumanFirstStep f = t.Step(1, "event:x", true, humans, new[] { true, false }, 200, 30);
        Assert(f.Verdict == HumanFirstVerdict.HumansVoted && !f.WaitStarted && !f.WaitEnded, "no wait when humans voted first");

        // Non-vote screen passes through.
        HumanFirstStep g = t.Step(1, "shop", false, humans, none, 300, 30);
        Assert(g.Verdict == HumanFirstVerdict.NoWait, "non-vote screen");
    }

    private static void TestPartnerCharacters()
    {
        Assert(PartnerCharacters.Cycle(0, 5, 1) == 1, "cycle forward");
        Assert(PartnerCharacters.Cycle(0, 5, -1) == 4, "cycle backward wrap");
        Assert(PartnerCharacters.DefaultIndex(0, 5) == 1, "default partner slot 0 -> index 1");

        string prefs = PartnerCharacters.WithSeat("", 0, "SILENT");
        prefs = PartnerCharacters.WithSeat(prefs, 2, "DEFECT");
        Assert(prefs == "SILENT,,DEFECT", "sparse prefs formatting");
        Assert(PartnerCharacters.ForSeat(prefs, 0) == "SILENT", "slot 0");
        Assert(PartnerCharacters.ForSeat(prefs, 1) == null, "slot 1 unset");
        Assert(PartnerCharacters.ForSeat(prefs, 2) == "DEFECT", "slot 2");
    }

    private static void TestModSettingsRoundTrip()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"sts2aimp_cfg_{Guid.NewGuid():N}.json");
        try
        {
            ModSettings def = ModSettings.LoadOrDefault(tmp);
            Assert(def.ServerPort == 19042 && def.CommMode && !def.EnableWait && def.ResetFlags == 15131, "safe defaults");

            def.ServerPort = 19100;
            def.EnableWait = true;
            def.PartnerCharacters = "SILENT,DEFECT";
            def.L3SelfCheck = true;
            def.Save(tmp);

            ModSettings loaded = ModSettings.LoadOrDefault(tmp);
            Assert(loaded.ServerPort == 19100 && loaded.EnableWait && loaded.PartnerCharacters == "SILENT,DEFECT" && loaded.L3SelfCheck, "roundtrip persisted");
        }
        finally
        {
            if (File.Exists(tmp))
            {
                File.Delete(tmp);
            }
        }
    }

    private static void TestWireDecisionReplyCommUsed()
    {
        var reply = new DecisionReplyMessage
        {
            RequestId = 42,
            Seat = 0,
            BoardEpoch = 3,
            IsWait = false,
            ActionIndex = 1,
            ActionProb = 0.75,
            Probs = new List<double> { 0.25, 0.75 },
            CommUsed = true,
            LatencyMs = 12.5,
        };
        byte[] raw = WireCodec.Encode(WireMessageType.DecisionReply, reply);
        WireEnvelope env = WireCodec.DecodeFrame(raw);
        DecisionReplyMessage decoded = WireCodec.DeserializeJson<DecisionReplyMessage>(env);
        Assert(decoded.RequestId == 42 && decoded.ActionIndex == 1 && decoded.CommUsed, "comm_used preserved");
    }

    private static DecisionReplyMessage MakeReply(int chosenIndex, bool commUsed, params (int idx, double prob, bool isWait)[] topK)
    {
        var list = new List<TopKAction>();
        foreach (var (idx, prob, isWait) in topK)
        {
            list.Add(new TopKAction { ActionIndex = idx, Prob = prob, Logit = prob, IsWait = isWait });
        }
        return new DecisionReplyMessage
        {
            RequestId = 1,
            Seat = 0,
            ActionIndex = chosenIndex,
            IsWait = chosenIndex < 0,
            CommUsed = commUsed,
            TopK = list,
        };
    }

    private static void TestMpM1AdvisorRoute()
    {
        Assert(MpM1AdviceMapping.DecideRoute(isMultiplayer: false, mpM1Enabled: true) == MpM1AdvisorRoute.SoloBridge9002,
            "solo always uses 9002");
        Assert(MpM1AdviceMapping.DecideRoute(isMultiplayer: false, mpM1Enabled: false) == MpM1AdvisorRoute.SoloBridge9002,
            "solo disabled uses 9002");
        Assert(MpM1AdviceMapping.DecideRoute(isMultiplayer: true, mpM1Enabled: true) == MpM1AdvisorRoute.MultiplayerM1,
            "multiplayer with M1 enabled MUST use M1 and never 9002");
    }

    private static void TestMpM1MapperCombat()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Combat, Verb = MpM1ActionVerb.PlayCard, Label = "Strike -> Cultist", CardIndex = 2, TargetIndex = 0 },
            new() { Kind = MpM1DecisionKind.Combat, Verb = MpM1ActionVerb.PlayCard, Label = "Defend Ally -> Silent", CardIndex = 1, AllyIndex = 0 },
            new() { Kind = MpM1DecisionKind.Combat, Verb = MpM1ActionVerb.UsePotion, Label = "Fire Potion -> Cultist", Slot = 0, TargetIndex = 0 },
            new() { Kind = MpM1DecisionKind.Combat, Verb = MpM1ActionVerb.EndTurn, Label = "End turn" },
        };
        var reply = MakeReply(0, commUsed: true, (0, 0.65f, false), (1, 0.20f, false), (2, 0.10f, false), (3, 0.05f, false));
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(reply, actions);

        Assert(mapped.Success && !mapped.FallbackToGraft, "combat mapped ok");
        Assert(mapped.Brain == "instinct" && mapped.Note == "M1 (comm_on)" && mapped.CommUsed, "brain/note comm_on");
        Assert(mapped.Best != null && mapped.Best.Action == "play" && mapped.Best.CardIndex == 2 && mapped.Best.TargetIndex == 0, "best play enemy");
        Assert(mapped.Options.Count == 4, "4 options");
        Assert(mapped.Options[1].Action == "play" && mapped.Options[1].CardIndex == 1 && mapped.Options[1].AllyIndex == 0, "ally card");
        Assert(mapped.Options[2].Action == "potion" && mapped.Options[2].Slot == 0 && mapped.Options[2].TargetIndex == 0, "combat potion");
        Assert(mapped.Options[3].Action == "end_turn", "end turn");

        var waitReply = MakeReply(-1, commUsed: false, (-1, 0.90f, true), (3, 0.10f, false));
        MpM1MappedAdvice waitMapped = MpM1AdviceMapping.MapReply(waitReply, actions);
        Assert(waitMapped.Success && waitMapped.Best == null && waitMapped.Options[0].Action == "wait" && waitMapped.Note == "M1 (comm_off)", "wait option + comm_off");
    }

    private static void TestMpM1MapperMap()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Map, Verb = MpM1ActionVerb.Travel, Label = "Elite (3,4)", Col = 3, Row = 4, ScreenIndex = 1, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Map, Verb = MpM1ActionVerb.Travel, Label = "Monster (2,4)", Col = 2, Row = 4, ScreenIndex = 0, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, true, (0, 0.72f, false), (1, 0.28f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 1, "map best screen index");
        Assert(mapped.Options[0].Col == 3 && mapped.Options[0].Row == 4 && mapped.Options[1].Col == 2 && mapped.Options[1].Row == 4, "map coords");
    }

    private static void TestMpM1MapperCardSelect()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.CardSelect, Verb = MpM1ActionVerb.SelectCard, Label = "Bash", ScreenIndex = 3, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.CardSelect, Verb = MpM1ActionVerb.ConfirmSelection, Label = "Confirm", ScreenIndex = 0 },
            new() { Kind = MpM1DecisionKind.CardSelect, Verb = MpM1ActionVerb.Skip, Label = "Skip" },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, false, (0, 0.80f, false), (1, 0.15f, false), (2, 0.05f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 3, "card select index");
        Assert(mapped.Options[2].Action == "skip", "card select skip");
    }

    private static void TestMpM1MapperReward()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Reward, Verb = MpM1ActionVerb.ChooseOption, Label = "Gold (24)", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Reward, Verb = MpM1ActionVerb.ChooseOption, Label = "Card Reward", ScreenIndex = 1, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Reward, Verb = MpM1ActionVerb.Proceed, Label = "Proceed", ScreenIndex = 2, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(1, true, (1, 0.60f, false), (0, 0.35f, false), (2, 0.05f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Index == 1 && mapped.Best.Label == "Card Reward", "reward best");
        Assert(mapped.Options[2].Index == 2 && mapped.Options[2].Action == "choose", "reward proceed");
    }

    private static void TestMpM1MapperCardReward()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.CardReward, Verb = MpM1ActionVerb.PickOfferCard, Label = "Pommel Strike", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.CardReward, Verb = MpM1ActionVerb.ChooseOption, Label = "Reroll", ScreenIndex = 3, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.CardReward, Verb = MpM1ActionVerb.Skip, Label = "Skip" },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, true, (0, 0.55f, false), (1, 0.30f, false), (2, 0.15f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 0, "card reward pick");
        Assert(mapped.Options[1].Index == 3 && mapped.Options[1].Label == "Reroll", "card reward alt");
        Assert(mapped.Options[2].Action == "skip", "card reward skip");
    }

    private static void TestMpM1MapperEvent()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Event, Verb = MpM1ActionVerb.ChooseOption, Label = "Gain 100 Gold", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Event, Verb = MpM1ActionVerb.ChooseOption, Label = "Leave", ScreenIndex = 1, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, false, (0, 0.88f, false), (1, 0.12f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 0, "event choice");
    }

    private static void TestMpM1MapperShop()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Shop, Verb = MpM1ActionVerb.ChooseOption, Label = "Shrug It Off (50g)", ScreenIndex = 2, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Shop, Verb = MpM1ActionVerb.Proceed, Label = "Leave shop", ScreenIndex = 0, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, true, (0, 0.70f, false), (1, 0.30f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Index == 2 && mapped.Options[1].Index == 0, "shop buy slot 2 & leave 0");
    }

    private static void TestMpM1MapperRestAndMend()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.ChooseOption, Label = "Rest", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.ChooseOption, Label = "Smith", ScreenIndex = 1, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.ChooseOption, Label = "Mend -> Silent (P2)", ScreenIndex = 2, AllyIndex = 0, IsMend = true, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(2, true, (2, 0.62f, false), (1, 0.28f, false), (0, 0.10f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 2 && mapped.Best.AllyIndex == 0,
            "MEND maps to campfire button index + target ally");
        Assert(mapped.Best!.Label.Contains("Mend", StringComparison.Ordinal), "MEND label preserved");
    }

    private static void TestMpM1MapperTreasure()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Treasure, Verb = MpM1ActionVerb.ChooseOption, Label = "Vajra", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Treasure, Verb = MpM1ActionVerb.ChooseOption, Label = "Anchor", ScreenIndex = 1, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(1, true, (1, 0.58f, false), (0, 0.42f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Index == 1 && mapped.Best.Label == "Anchor", "treasure relic vote");
    }

    private static void TestMpM1MapperBundle()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Bundle, Verb = MpM1ActionVerb.ChooseOption, Label = "Bundle 1", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Bundle, Verb = MpM1ActionVerb.ChooseOption, Label = "Bundle 2", ScreenIndex = 1, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Bundle, Verb = MpM1ActionVerb.Skip, Label = "Skip" },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(1, false, (1, 0.77f, false), (0, 0.20f, false), (2, 0.03f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Index == 1 && mapped.Options[2].Action == "skip", "bundle pick & skip");
    }

    private static void TestMpM1MapperCrystal()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Crystal, Verb = MpM1ActionVerb.CrystalClick, Label = "Divine (3,2) [Big]", ScreenIndex = 5, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Crystal, Verb = MpM1ActionVerb.Proceed, Label = "Proceed", ScreenIndex = 0 },
        };
        MpM1MappedAdvice mapped = MpM1AdviceMapping.MapReply(MakeReply(0, false, (0, 0.84f, false), (1, 0.16f, false)), actions);
        Assert(mapped.Success && mapped.Best != null && mapped.Best.Action == "choose" && mapped.Best.Index == 5, "crystal click");
    }

    private static void TestMpM1MapperOocPotions()
    {
        var actions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.ChooseOption, Label = "Smith", ScreenIndex = 0, RequiresScreenMapping = true },
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.UsePotion, Label = "Fruit Juice", Slot = 1, IsOutOfCombatPotion = true },
            new() { Kind = MpM1DecisionKind.Rest, Verb = MpM1ActionVerb.DiscardPotion, Label = "Discard Fire Potion", Slot = 0, IsOutOfCombatPotion = true },
        };
        MpM1MappedAdvice useMapped = MpM1AdviceMapping.MapReply(MakeReply(1, false, (1, 0.75f, false), (0, 0.20f, false), (2, 0.05f, false)), actions);
        Assert(useMapped.Success && useMapped.Best != null && useMapped.Best.Action == "potion" && useMapped.Best.Slot == 1, "OOC use potion");
        Assert(useMapped.Options[2].Action == "discard_potion" && useMapped.Options[2].Slot == 0, "OOC discard potion");

        MpM1MappedAdvice discMapped = MpM1AdviceMapping.MapReply(MakeReply(2, false, (2, 0.80f, false)), actions);
        Assert(discMapped.Success && discMapped.Best == null && discMapped.Options[0].Action == "discard_potion" && discMapped.Options[0].Slot == 0,
            "OOC discard shown on HUD without auto-clicking");
    }

    private static void TestMpM1MapperFailureNoGraft()
    {
        // Case 1: explicit mapping error on top-1 action -> HUD reason, NEVER fallback to graft
        var errActions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Shop, Verb = MpM1ActionVerb.ChooseOption, Label = "Mystery Item", MappingError = "shop slot missing in UI" },
        };
        MpM1MappedAdvice r1 = MpM1AdviceMapping.MapReply(MakeReply(0, false, (0, 1.0f, false)), errActions);
        Assert(!r1.Success && !r1.FallbackToGraft && r1.Best == null && r1.Options.Count == 0, "explicit error no graft");
        Assert(r1.HandBack == "shop slot missing in UI" && r1.Note == "M1: shop slot missing in UI", "explicit error HUD text");

        // Case 2: RequiresScreenMapping with null ScreenIndex -> HUD reason, no graft
        var unmappedActions = new List<MpM1ActionDescriptor>
        {
            new() { Kind = MpM1DecisionKind.Event, Verb = MpM1ActionVerb.ChooseOption, Label = "Hidden Option", ScreenIndex = null, RequiresScreenMapping = true },
        };
        MpM1MappedAdvice r2 = MpM1AdviceMapping.MapReply(MakeReply(0, false, (0, 1.0f, false)), unmappedActions);
        Assert(!r2.Success && !r2.FallbackToGraft && r2.Best == null && !string.IsNullOrEmpty(r2.HandBack) && r2.Note.StartsWith("M1: ", StringComparison.Ordinal),
            "unmapped screen option shows explicit HUD reason");

        // Case 3: out-of-range action_index from server -> HUD reason, no graft
        MpM1MappedAdvice r3 = MpM1AdviceMapping.MapReply(MakeReply(99, false, (99, 1.0f, false)), unmappedActions);
        Assert(!r3.Success && !r3.FallbackToGraft && r3.Best == null && r3.Note.Contains("out of range", StringComparison.Ordinal),
            "out-of-range action_index handled safely");

        // Case 4: server disconnected / vocab mismatch -> BuildUnavailable
        MpM1MappedAdvice r4 = MpM1AdviceMapping.BuildUnavailable("M1 not connected (127.0.0.1:19042)");
        Assert(!r4.Success && !r4.FallbackToGraft && r4.Best == null && r4.HandBack == "M1 not connected (127.0.0.1:19042)",
            "disconnected shows explicit reason and never falls back to graft");
    }

    private static void TestAdviceSyncStateMachine()
    {
        var sm = new AdviceSyncStateMachine { ShareMode = AdviceShareMode.TeamAll };

        // 1. Protocol mismatch rejected without subscribing
        var (stBadVer, scBadVer) = sm.HandleSubscribe(101, 1, protocolVersion: 99, subscribed: true, requestedView: 2, hostServerOnline: true);
        Assert(stBadVer == AdviceSessionStatus.ProtocolMismatch && scBadVer == AdviceShareMode.Off && sm.SubscriberCount == 0,
            "protocol mismatch must be rejected");

        // 2. Anti-spoofing: invalid seat (< 0) rejected without subscribing
        var (stSpoof, _) = sm.HandleSubscribe(102, -1, AdviceSyncStateMachine.ProtocolVersion, subscribed: true, requestedView: 2, hostServerOnline: true);
        Assert(stSpoof == AdviceSessionStatus.DisabledByHost && sm.SubscriberCount == 0, "spoofed peer outside run rejected");

        // 3. Valid subscribe when Host server offline still registers subscriber and reports ServerOffline
        var (stOff, scOff) = sm.HandleSubscribe(201, 1, AdviceSyncStateMachine.ProtocolVersion, subscribed: true, requestedView: 2, hostServerOnline: false);
        Assert(stOff == AdviceSessionStatus.ServerOffline && scOff == AdviceShareMode.TeamAll && sm.SubscriberCount == 1,
            "offline host registers subscriber with ServerOffline status");

        // 4. Valid subscribe when online -> Active
        var (stOn, scOn) = sm.HandleSubscribe(202, 2, AdviceSyncStateMachine.ProtocolVersion, subscribed: true, requestedView: 1, hostServerOnline: true);
        Assert(stOn == AdviceSessionStatus.Active && scOn == AdviceShareMode.TeamAll && sm.SubscriberCount == 2,
            "online host accepts subscriber");

        // 5. Disconnect & unsubscribe cleanup
        sm.OnPeerDisconnected(201);
        Assert(sm.SubscriberCount == 1, "disconnect removes peer");
        var (stUnsub, _) = sm.HandleSubscribe(202, 2, AdviceSyncStateMachine.ProtocolVersion, subscribed: false, requestedView: 1, hostServerOnline: true);
        Assert(stUnsub == AdviceSessionStatus.DisabledByHost && sm.SubscriberCount == 0, "unsubscribe removes peer");

        // 6. ShareMode.Off rejects subscription
        sm.ShareMode = AdviceShareMode.Off;
        var (stDisabled, scDisabled) = sm.HandleSubscribe(203, 3, AdviceSyncStateMachine.ProtocolVersion, subscribed: true, requestedView: 2, hostServerOnline: true);
        Assert(stDisabled == AdviceSessionStatus.DisabledByHost && scDisabled == AdviceShareMode.Off && sm.SubscriberCount == 0,
            "ShareMode.Off refuses subscriptions");

        // 7. Debounce: new epoch bypasses interval; same epoch throttled within 150ms
        sm.ShareMode = AdviceShareMode.OwnSeat;
        sm.HandleSubscribe(203, 3, AdviceSyncStateMachine.ProtocolVersion, subscribed: true, requestedView: 2, hostServerOnline: true);
        Assert(sm.ShouldPublish(epoch: 10, nowSeconds: 1.00), "first publish allowed");
        uint s1 = sm.MarkPublished(10, 1.00);
        Assert(!sm.ShouldPublish(epoch: 10, nowSeconds: 1.10), "same epoch within 150ms throttled");
        Assert(sm.ShouldPublish(epoch: 10, nowSeconds: 1.20), "same epoch after 150ms allowed");
        Assert(sm.ShouldPublish(epoch: 11, nowSeconds: 1.01), "new epoch bypasses debounce");
        uint s2 = sm.MarkPublished(11, 1.01);
        Assert(s2 == s1 + 1, "sequence strictly monotonic");

        // 8. Client monotonic sequence guard & permille conversion
        Assert(sm.AcceptReceivedSeq(1) && !sm.AcceptReceivedSeq(1) && !sm.AcceptReceivedSeq(0) && sm.AcceptReceivedSeq(5),
            "client drops stale/duplicate sequence numbers");
        Assert(AdviceSyncStateMachine.ToPermille(0.3846) == 385 && AdviceSyncStateMachine.ToPermille(-1) == 0 && AdviceSyncStateMachine.ToPermille(2.0) == 1000,
            "permille encoding clamps and rounds");
        Assert(Math.Abs(AdviceSyncStateMachine.FromPermille(385) - 0.385) < 1e-9, "permille decoding matches");
    }
}
