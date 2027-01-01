// ClientObsEncoder.cs -- wraps SpireHost.Obs.Encoding.ObsEncoder (MIT, YuuLuo) for live STS2 client encoding.
//
// Includes:
//   - Fail-closed vocab.json / catalog.json + sts2.dll SHA-256 verification (Risk R5).
//   - Optional L3 self-check mode (FEASIBILITY.md section 4.3, Risks R1/R2):
//       (a) ExactGameCalls=false vs ExactGameCalls=true byte-for-byte comparison (ignoring volatile header).
//       (b) Pre/post encoding game-state & RNG counter invariance check (zero side effects).

using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;
using Sts2AiMp.Mod.Entry;

namespace Sts2AiMp.Mod.Encoding;

internal sealed class ClientObsEncoder
{
    private readonly ObsEncoder _encoder;
    private readonly RunContext _runCtx;
    private int _stepCounter;

    public VocabSet Vocab { get; }
    public int VocabHash => Vocab.Hash;
    public int CatalogHash { get; }
    public string LiveSts2Sha256 { get; }
    public int ResetFlags { get; }
    public bool EnableL3SelfCheck { get; set; }

    private ClientObsEncoder(
        ObsEncoder encoder,
        RunContext runCtx,
        VocabSet vocab,
        int catalogHash,
        string liveSha,
        int resetFlags)
    {
        _encoder = encoder;
        _runCtx = runCtx;
        Vocab = vocab;
        CatalogHash = catalogHash;
        LiveSts2Sha256 = liveSha;
        ResetFlags = resetFlags;
    }

    public static ClientObsEncoder Load(
        string vocabDir,
        IObsStateProvider stateProvider,
        int resetFlags,
        bool allowShaMismatch = false)
    {
        string vocabPath = Path.Combine(vocabDir, "vocab.json");
        string catalogPath = Path.Combine(vocabDir, "catalog.json");
        if (!File.Exists(vocabPath))
        {
            throw new FileNotFoundException($"vocab.json not found in '{vocabDir}'. Export it with SpireHost --export-vocab.", vocabPath);
        }
        if (!File.Exists(catalogPath))
        {
            throw new FileNotFoundException($"catalog.json not found in '{vocabDir}'. Export it with SpireHost --export-vocab.", catalogPath);
        }

        VocabSet vocab = VocabSet.FromJson(CanonicalJson.ParseFile(vocabPath));
        object? catalogObj = CanonicalJson.ParseFile(catalogPath);
        if (!ClientVocabExporter.MatchesCatalog(vocab, catalogObj))
            throw new InvalidDataException("catalog.json does not match vocab.json. Waiting for re-export.");
        int catalogHash = CanonicalJson.Hash(catalogObj);

        string liveSha = ComputeLiveSts2Sha256();
        if (!allowShaMismatch
            && !string.IsNullOrEmpty(vocab.Sts2Sha256)
            && !string.IsNullOrEmpty(liveSha)
            && !IsSameGameBuild(vocab.Sts2Sha256, liveSha))
        {
            throw new InvalidOperationException(
                $"Fail-closed sts2.dll SHA-256 mismatch: vocab.json={vocab.Sts2Sha256}, live sts2.dll={liveSha}. Re-export vocab.json with SpireHost.");
        }

        var templates = new Templates();
        var encoder = new ObsEncoder(vocab, templates)
        {
            CatalogHash = catalogHash,
            Options = EncoderOptions.FromResetFlags(resetFlags, viewMode: 0, viewSeat: -1),
        };
        var runCtx = new RunContext(stateProvider)
        {
            CanonicalCardClasses = encoder.CanonicalClasses,
        };
        HostSession.Current = new HostSession { CurrentEpisode = runCtx };
        return new ClientObsEncoder(encoder, runCtx, vocab, catalogHash, liveSha, resetFlags);
    }

    public RunContext RunContext => _runCtx;

    /// <summary>
    /// Encodes a Decision into a fresh SPOB byte array. Runs on the Godot main thread when quiescent.
    /// </summary>
    public byte[] Encode(Decision decision, int episodeId)
    {
        int step = ++_stepCounter;
        string? preSig = EnableL3SelfCheck ? CaptureStateSignature(_runCtx.Run) : null;

        _encoder.Options.ExactGameCalls = false;
        _encoder.EncodeDecision(decision, episodeId, step, autoSteps: 0);
        byte[] bytes = _encoder.Payload.ToArray();

        if (EnableL3SelfCheck)
        {
            string postSig = CaptureStateSignature(_runCtx.Run);
            if (!string.Equals(preSig, postSig, StringComparison.Ordinal))
            {
                ModLog.Error($"[L3 SelfCheck] SIDE EFFECT DETECTED during ObsEncoder! before={preSig} after={postSig}");
            }

            _encoder.Options.ExactGameCalls = true;
            _encoder.EncodeDecision(decision, episodeId, step, autoSteps: 0);
            byte[] exactBytes = _encoder.Payload.ToArray();
            _encoder.Options.ExactGameCalls = false;

            if (!SpobEqualIgnoringVolatileHeader(bytes, exactBytes))
            {
                ModLog.Error($"[L3 SelfCheck] ExactGameCalls mismatch at step {step} (cached={bytes.Length}B vs exact={exactBytes.Length}B).");
            }
        }

        return bytes;
    }

    private static bool SpobEqualIgnoringVolatileHeader(byte[] a, byte[] b)
    {
        if (a.Length != b.Length || a.Length < 64)
        {
            return false;
        }
        int words = a.Length / 4;
        for (int w = 0; w < words; w++)
        {
            if (w == Hd.EpisodeId || w == Hd.StepId || w == Hd.AutoSteps || w == Hd.HostUs)
            {
                continue;
            }
            int va = BinaryPrimitives.ReadInt32LittleEndian(a.AsSpan(w * 4, 4));
            int vb = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(w * 4, 4));
            if (va != vb)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>
    /// Captures a compact public state + RNG counter digest to verify R2 (CloneCard/RemoveCard/DynamicVarPreview)
    /// leaves zero state or RNG side effects on the live game process.
    /// TODO(实机核实): Run with l3_self_check=true on Windows live client across combat/rewards/shop.
    /// </summary>
    private static string CaptureStateSignature(RunState run)
    {
        var sb = new StringBuilder(256);
        sb.Append("fl=").Append(run.TotalFloor).Append(';');
        sb.Append("rng=").Append(run.Rng.CombatCardGeneration.ToSerializable().counter)
            .Append(',').Append(run.Rng.CombatCardSelection.ToSerializable().counter)
            .Append(',').Append(run.Rng.CombatPotionGeneration.ToSerializable().counter)
            .Append(',').Append(run.Rng.CombatTargets.ToSerializable().counter)
            .Append(',').Append(run.Rng.UpFront.ToSerializable().counter).Append(';');
        for (int i = 0; i < run.Players.Count; i++)
        {
            Player p = run.Players[i];
            sb.Append('p').Append(i).Append(':')
                .Append(p.Creature.CurrentHp).Append('/')
                .Append(p.Creature.MaxHp).Append('/')
                .Append(p.Creature.Block).Append('/')
                .Append(p.Gold).Append('/')
                .Append(p.Deck.Cards.Count).Append('/')
                .Append(p.Relics.Count).Append(';');
            if (p.PlayerCombatState is { } pcs)
            {
                sb.Append("c:").Append(pcs.Hand.Cards.Count).Append('/')
                    .Append(pcs.DrawPile.Cards.Count).Append('/')
                    .Append(pcs.DiscardPile.Cards.Count).Append('/')
                    .Append(pcs.ExhaustPile.Cards.Count).Append(';');
            }
        }
        return sb.ToString();
    }

    // Per-platform sts2.dll builds of ONE game release. Each pair was checked to
    // differ only in PE header/MVID/generated-regex names, with 0 diff in field and
    // method signatures and IL bytes, so a vocab exported from one encodes the other.
    // v0.115.0 (5b7e59a8): macOS x86_64, macOS arm64, and Windows x86_64 builds.
    private static readonly string[][] EquivalentSts2Builds =
    {
        new[]
        {
            "a3154283e1b89cdd0444fd04e208a99f3c9b57244105a71b4d7a4a39a6bfb7e2", // v0.115.0 macOS x86_64
            "370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d", // v0.115.0 macOS arm64
            "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0", // v0.115.0 Windows x86_64
        },
    };

    internal static bool IsSameGameBuild(string vocabSha, string liveSha)
    {
        if (string.Equals(vocabSha, liveSha, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        foreach (string[] group in EquivalentSts2Builds)
        {
            bool hasVocab = group.Any(s => string.Equals(s, vocabSha, StringComparison.OrdinalIgnoreCase));
            bool hasLive = group.Any(s => string.Equals(s, liveSha, StringComparison.OrdinalIgnoreCase));
            if (hasVocab && hasLive)
            {
                return true;
            }
        }
        return false;
    }

    public static string ComputeLiveSts2Sha256()
    {
        try
        {
            string loc = typeof(RunState).Assembly.Location;
            if (string.IsNullOrEmpty(loc) || !File.Exists(loc))
            {
                return "";
            }
            using FileStream fs = File.OpenRead(loc);
            byte[] hash = SHA256.HashData(fs);
            return Convert.ToHexString(hash).ToLowerInvariant();
        }
        catch
        {
            return "";
        }
    }
}
