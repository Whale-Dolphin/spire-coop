#if SPIRE_MP_M1
using Godot;
using System.IO.Compression;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace SpireMentor;

internal static class CommunityConsent
{
    internal static string Mode { get; private set; } = "ask";
    private static string root = "";
    private static bool prompted;
    private static CanvasLayer? dialog;
    private static readonly SemaphoreSlim Serial = new(1);
    private static CancellationTokenSource revision = new();
    private static string T(string zh, string en) => L10n.IsZh ? zh : en;

    internal static void Init()
    {
        try
        {
            root=Path.Combine(SimAdvisorPaths.AppDataDir(),"community-v1");
            Directory.CreateDirectory(root);
            string path=Path.Combine(root,"choice-v1");
            string saved=File.Exists(path)?File.ReadAllText(path):"ask";
            Mode=saved switch {
#if SPIRE_COMMUNITY_LIVE
                "stats" or "replay" => saved,
#endif
                "off" or "local" => saved,
                _ => "ask" };
            if (Mode!="ask") RunWorker(null, null, Mode, revision.Token);
        }
        catch { Mode="off"; root=""; }
    }

    internal static Button SettingsButton() => SimUiKit.MakeButton(
        T("对局数据共享","Run data sharing"), "", Show);

    internal static void PromptIfNeeded()
    {
        if (Mode=="ask" && !prompted) Show();
    }

    private static void Show()
    {
        if (root=="" || Engine.GetMainLoop() is not SceneTree tree || GodotObject.IsInstanceValid(dialog)) return;
        prompted=true;
        var layer = new CanvasLayer { Layer = 125, Name = "SpireCoopConsent" };
        dialog = layer;
        var shade = new ColorRect { Color = new Color(0.01f, 0.02f, 0.05f, 0.55f),
            MouseFilter = Control.MouseFilterEnum.Stop };
        layer.AddChild(shade);
        shade.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        var center = new CenterContainer();
        shade.AddChild(center);
        center.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        var panel = new PanelContainer();
        var style = SpireCoopTheme.PopoverStyle();
        style.ContentMarginLeft = style.ContentMarginRight = 24;
        style.ContentMarginTop = style.ContentMarginBottom = 20;
        panel.AddThemeStyleboxOverride("panel", style);
        center.AddChild(panel);
        var content = new VBoxContainer();
        content.AddThemeConstantOverride("separation", 15);
        panel.AddChild(content);
        var title = SimUiKit.SmallLabel(T("SpireCoop · 对局数据共享","SpireCoop · Run sharing"), SpireCoopTheme.Gold, 21);
        title.HorizontalAlignment = HorizontalAlignment.Center;
        content.AddChild(title);
        content.AddChild(SpireCoopTheme.MakeDivider());
#if SPIRE_COMMUNITY_LIVE
        const string agree = "replay";
        string question = T("是否同意上传阵容、难度、胜负、种子、牌序、战斗状态、操作记录和 AI 预测，用于社区统计和改进 AI？",
            "Share your party, difficulty, result, seed, card order, combat states, actions and AI predictions for community statistics and AI training?");
#else
        const string agree = "local";
        string question = T("是否在本机保存对局和战斗回放，用于复盘？","Save runs and combat replays on this device for review?");
#endif
        var body = SimUiKit.SmallLabel(question, SpireCoopTheme.TextPrimary, 16);
        body.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        body.CustomMinimumSize = new Vector2(Math.Clamp(tree.Root.GetVisibleRect().Size.X - 88, 230, 424), 0);
        body.AddThemeConstantOverride("line_spacing", 5);
        content.AddChild(body);
        var buttons = new HBoxContainer();
        buttons.AddThemeConstantOverride("separation", 14);
        content.AddChild(buttons);
        Button Option(string label, string mode)
        {
            var button = SimUiKit.MakeButton(label, "", () =>
            {
                if (dialog != layer) return;
                dialog = null;
                layer.QueueFree();
                Change(mode);
            });
            SpireCoopTheme.StylePrimaryButton(button, SpireCoopTheme.Gold);
            button.CustomMinimumSize = new Vector2(0, 40);
            button.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            button.FocusMode = Control.FocusModeEnum.All;
            var focus = new StyleBoxFlat { DrawCenter = false, BorderColor = SpireCoopTheme.Cyan };
            focus.SetBorderWidthAll(2);
            focus.SetCornerRadiusAll(7);
            button.AddThemeStyleboxOverride("focus", focus);
            buttons.AddChild(button);
            return button;
        }
        var decline = Option(T("不同意","Decline"), "off");
        var accept = Option(T("同意","Agree"), agree);
        tree.Root.AddChild(layer);
        decline.FocusNeighborRight = decline.GetPathTo(accept);
        accept.FocusNeighborLeft = accept.GetPathTo(decline);
        decline.GrabFocus();
    }

    private static void Change(string mode)
    {
        if (mode is not ("off" or "local" or "stats" or "replay") || mode==Mode) return;
        CommunityRecorder.Discard();
        revision.Cancel();
        revision=new();
        Mode="off";
        try
        {
            // Persist a downgrade even if another setting change cancels its worker.
            if (mode!="replay") File.WriteAllText(Path.Combine(root,mode=="stats"?"withdraw-replay":"withdraw-all"),"");
            string path=Path.Combine(root,"choice-v1");
            File.WriteAllText(path+".tmp",mode);
            File.Move(path+".tmp",path,true);
            Mode=mode;
        }
        catch { Logger.Log("[Community] settings could not be saved"); }
        RunWorker(null,null,Mode,revision.Token);
    }

    internal static void Finish(Guid id, object run, string mode)
    {
        if (mode!=Mode || mode is not ("local" or "stats" or "replay")) return;
        if (mode!="local")
        {
            // Validate the typed envelope before it enters the retry queue.
            var t=run.GetType();
            if (t.GetProperty("run_id")?.GetValue(run) is not Guid body || body!=id ||
                t.GetProperty("scope")?.GetValue(run) as string!=mode ||
                t.GetProperty("source")?.GetValue(run) as string!="client" ||
                t.GetProperty("local_combat_replays")!=null) return;
        }
        RunWorker(id,run,mode,revision.Token);
    }

    private sealed class LimitedWriter(Stream output,long limit) : Stream
    {
        private long bytes;
        public override void Write(byte[] b,int off,int count) => Write(b.AsSpan(off,count));
        public override void Write(ReadOnlySpan<byte> b)
        {
            if ((bytes+=b.Length)>limit) throw new InvalidDataException();
            output.Write(b);
        }
        public override void Flush() => output.Flush();
        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => bytes;
        public override long Position { get=>bytes; set=>throw new NotSupportedException(); }
        public override int Read(byte[] b,int off,int count) => throw new NotSupportedException();
        public override long Seek(long off,SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }

    // No live game objects cross this boundary. Retry only finalized files.
    private static void RunWorker(Guid? id, object? run, string mode, CancellationToken token)
    {
        _=Task.Run(async () => {
            await Serial.WaitAsync();
            try
            {
                if (token.IsCancellationRequested || mode!=Mode) return;
                foreach (var path in Directory.EnumerateFiles(root,"*.partial")) File.Delete(path);
#if SPIRE_COMMUNITY_LIVE
                MarkWithdrawals(mode);
#endif
                if (id!=null && run!=null)
                {
                    string folder=Path.Combine(root,mode=="local"?"local":"pending");
                    Directory.CreateDirectory(folder);
                    string path=Path.Combine(folder,id+".json.gz");
                    string tmp=Path.Combine(root,id+".partial");
                    try
                    {
                        using (var file=File.Create(tmp))
                        using (var gzip=new GZipStream(file,CompressionLevel.Fastest))
                        using (var bounded=new LimitedWriter(gzip,(mode=="local"?320L:192L)<<20))
                            JsonSerializer.Serialize(bounded,run,new JsonSerializerOptions{IncludeFields=true});
                        token.ThrowIfCancellationRequested();
                        if (new FileInfo(tmp).Length > ((mode=="local"?96:32)<<20))
                        {
                            Logger.Log("[Community] file exceeds compressed size limit");
                            return;
                        }
                        if (mode!="local")
                        {
                            var key=Convert.ToHexStringLower(System.Security.Cryptography.RandomNumberGenerator.GetBytes(32));
                            using var input=File.OpenRead(tmp);
                            string hash=Convert.ToHexStringLower(SHA256.HashData(input));
                            File.WriteAllText(Path.Combine(root,id+".receipt"),mode+"\n"+key+"\n"+hash);
                        }
                        File.Move(tmp,path);
                    }
                    finally { if(File.Exists(tmp)) File.Delete(tmp); }
                }
#if SPIRE_COMMUNITY_LIVE
                await Flush(mode,token);
#endif
            }
            catch (OperationCanceledException) { }
            catch (Exception e) { Logger.Log("[Community] local operation failed: "+e.GetType().Name); }
            finally { Serial.Release(); }
        });
    }

#if SPIRE_COMMUNITY_LIVE
    private static readonly System.Net.Http.HttpClient Client=new(new HttpClientHandler {AllowAutoRedirect=false,UseCookies=false})
        {Timeout=TimeSpan.FromSeconds(45)};
    // Finish revocations locally before processing any new uploads, even after a restart.
    private static void MarkWithdrawals(string mode)
    {
        string all=Path.Combine(root,"withdraw-all"), detail=Path.Combine(root,"withdraw-replay");
        bool every=mode is "off" or "local" || File.Exists(all);
        if (!every && mode!="stats" && !File.Exists(detail)) return;
        foreach (string receipt in Directory.EnumerateFiles(root,"*.receipt"))
        {
            string[] lines=File.ReadAllLines(receipt);
            if (lines.Length<2 || lines[0]=="delete" || (!every && lines[0]!="replay")) continue;
            File.WriteAllText(receipt+".tmp","delete\n"+lines[1]);
            File.Move(receipt+".tmp",receipt,true);
            File.Delete(receipt+".retry");
            File.Delete(Path.Combine(root,"pending",Path.GetFileNameWithoutExtension(receipt)+".json.gz"));
        }
        if (every) File.Delete(all);
        File.Delete(detail);
    }

    private static CancellationTokenSource? wake;
    private static async Task WakeAt(DateTime when,string mode,CancellationToken token,CancellationToken consent)
    {
        try
        {
            var delay=when-DateTime.UtcNow;
            await Task.Delay(delay>TimeSpan.Zero?delay:TimeSpan.FromSeconds(1),token);
            if (!token.IsCancellationRequested) RunWorker(null,null,mode,consent);
        }
        catch (OperationCanceledException) { }
    }

    private static async Task Flush(string mode, CancellationToken token)
    {
        if (mode=="ask") return;
        DateTime next=DateTime.MaxValue;
        void Schedule(DateTime at) { if (at<next) next=at; }
        foreach (var receipt in Directory.EnumerateFiles(root,"*.receipt"))
        {
            token.ThrowIfCancellationRequested();
            string name=Path.GetFileNameWithoutExtension(receipt);
            if (!Guid.TryParseExact(name,"D",out var id) || name!=id.ToString("D") || name[14]!='4') continue;
            string file=Path.Combine(root,"pending",name+".json.gz");
            string retry=receipt+".retry";
            string[] lines=File.ReadAllLines(receipt);
            if (lines.Length<2 || lines[1].Length!=64 || lines[1].Any(c=>!char.IsAsciiHexDigitLower(c))) continue;
            bool revoke=lines[0]=="delete";
            if (revoke) File.Delete(file);
            else if (lines[0] is not ("stats" or "replay") || (mode!=lines[0] && mode!="replay")) continue;
            else if (!File.Exists(file))
            {
                if (File.GetLastWriteTimeUtc(receipt)<DateTime.UtcNow.AddDays(-98)) File.Delete(receipt);
                File.Delete(retry);
                continue;
            }
            DateTime now=DateTime.UtcNow;
            DateTime expiry=revoke?DateTime.MaxValue:File.GetLastWriteTimeUtc(file).AddDays(7);
            if (now>=expiry) { File.Delete(file); File.Delete(retry); continue; }
            int attempt=0;
            if (File.Exists(retry))
            {
                var state=File.ReadAllLines(retry);
                if (state.Length==2 && int.TryParse(state[0],out attempt) &&
                    long.TryParse(state[1],out long ticks) && ticks>now.Ticks && ticks<=DateTime.MaxValue.Ticks)
                {
                    Schedule(new DateTime(Math.Min(ticks,expiry.Ticks),DateTimeKind.Utc));
                    continue;
                }
            }
            using var req=new HttpRequestMessage(revoke?HttpMethod.Delete:HttpMethod.Post,
                "https://spirecoop.yf-cheng.com/api/community/v1/runs");
            req.Headers.Authorization=new AuthenticationHeaderValue("Bearer",lines[1]);
            req.Headers.Add("X-Run-Id",name);
            string? digest=null;
            if (!revoke)
            {
                if (lines.Length!=3 || new FileInfo(file).Length is <=0 or > (32<<20)) { Schedule(expiry); continue; }
                byte[] bytes=await File.ReadAllBytesAsync(file,token);
                digest=Convert.ToHexStringLower(SHA256.HashData(bytes));
                if (lines[2]!=digest) { Schedule(expiry); continue; }
                req.Content=new ByteArrayContent(bytes);
                req.Content.Headers.ContentType=new MediaTypeHeaderValue("application/gzip");
                req.Content.Headers.ContentLength=bytes.Length;
            }
            int status=0;
            bool matched=false;
            DateTime due=DateTime.UtcNow.AddSeconds(Math.Min(3600,30*(1<<Math.Clamp(attempt,0,7))));
            try
            {
                using var res=await Client.SendAsync(req,HttpCompletionOption.ResponseHeadersRead,token);
                status=(int)res.StatusCode;
                if (!revoke && status is 200 or 201 && res.Headers.TryGetValues("X-Content-Sha256",out var hashes))
                    matched=hashes.SequenceEqual(new[]{digest});
                if (status is 429 or 503 && res.Headers.RetryAfter is {} wait)
                {
                    DateTime later=wait.Date?.UtcDateTime ?? DateTime.UtcNow.AddSeconds(
                        Math.Clamp(wait.Delta?.TotalSeconds??0,0,604800));
                    if (later>due) due=later;
                }
            }
            catch (HttpRequestException) { }
            catch (OperationCanceledException) when (!token.IsCancellationRequested) { }
            token.ThrowIfCancellationRequested();
            Logger.Log($"[Community] {MainFile.ModVersion} {DateTime.UtcNow:O} scope={lines[0]} status={status} receipt={matched}");
            if (revoke && status==204)
            {
                File.Delete(receipt);
                File.Delete(retry);
                continue;
            }
            if (!revoke && matched)
            {
                File.SetLastWriteTimeUtc(receipt,DateTime.UtcNow);
                File.Delete(file);
                File.Delete(retry);
                continue;
            }
            // Permanent rejection is never an ACK. Keep the original until expiry.
            if (!revoke && status is >=400 and <500 and not (408 or 429)) due=expiry;
            if (due>expiry) due=expiry;
            File.WriteAllLines(retry,new[]{(Math.Clamp(attempt,0,7)+1).ToString(),due.Ticks.ToString()});
            Schedule(due);
        }
        wake?.Cancel();
        wake?.Dispose();
        wake=null;
        if (next!=DateTime.MaxValue)
        {
            wake=CancellationTokenSource.CreateLinkedTokenSource(token);
            _=WakeAt(next,mode,wake.Token,token);
        }
    }
#endif
}
#endif
