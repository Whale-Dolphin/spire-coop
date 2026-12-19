# 4-Player Multiplayer Advice Sync Design (Host Inference → Steam P2P → Zero-Config Clients)

> **Goal**: In a 2–4 player Steam co-op run, only the **Host** runs the local Python inference server (`127.0.0.1:19042`, Global B2 `team_global_b2/1` or M1/M2 `mp_spire_student/1`). Connected friends who subscribe to the Workshop mod (with **zero Python, zero GPU, zero weights, zero `vocab.json`**) receive live, low-latency action probabilities and team advice over Steam P2P and render them directly in the native HUD — while **unmodded friends** and **BaseLib-only friends** remain 100% unaffected.

---

## 1. Verified `BaseLib` & `sts2.dll` Networking Primitives

All APIs below were verified directly against `BaseLib.dll` (`v3.4.10`, Steam Workshop ID `3737335127`) and `sts2.dll` (baseline `v0.114`/`v0.115`):

### 1.1 `sts2.dll` Core Interfaces (`MegaCrit.Sts2.Core.Multiplayer.*`)

| Type | Key Members | Behavior & Notes |
|---|---|---|
| `Serialization.IPacketSerializable` | `void Serialize(PacketWriter writer)`, `void Deserialize(PacketReader reader)` | Bit-packed binary serialization (`WriteBool`, `WriteByte(val, bits)`, `WriteUShort(val, bits)`, `WriteInt(val, bits)`, `WriteULong(val, bits)`, `WriteFloat`, `WriteString`, `WriteBytes`). `PacketWriter` auto-resizes its buffer. |
| `Serialization.INetMessage : IPacketSerializable` | `bool ShouldBroadcast`, `bool ShouldBuffer`, `NetTransferMode Mode`, `LogLevel LogLevel` | Registered in `MessageTypes` (54 vanilla subtypes in `INetMessageSubtypes`). `NetMessageBus.SerializeMessage<T>` writes `[1B messageId][8B senderId][payload]`. |
| `Transport.NetTransferMode` | `None`, `Unreliable`, `Reliable` | Mapped to Steam P2P channels via `NetTransferModeExtensions.ToChannelId`. Advice snapshots are idempotent state updates, so `Reliable` (with throttling/coalescing) or `Unreliable` (with monotonic `seq` drop-stale) both work. |
| `Game.INetGameService` | `ulong NetId`, `NetGameType Type`, `bool IsConnected`, `SendMessage<T>(T msg)`, `SendMessage<T>(T msg, ulong playerId)`, `RegisterMessageHandler<T>(...)`, `UnregisterMessageHandler<T>(...)` | Exposed during runs as `RunManager.Instance.NetService`. The 2-argument overload `SendMessage<T>(msg, playerId)` performs **targeted unicast** to a single peer without broadcasting to unmodded clients. |
| `Game.INetHostGameService : INetGameService` | `IReadOnlyList<NetClientData> ConnectedPeers`, `event Action<ulong> ClientConnected`, `event Action<ulong, NetErrorInfo> ClientDisconnected`, `PeerVersionInfo? GetVersionInfoForPeer(ulong peerId)` | Host-only interface (`NetHostGameService`). |
| `PeerVersionInfo` | `string version`, `PlatformBranch branch`, `uint idDatabaseHash`, `List<string> gameplayAffectingMods`, `List<string> otherMods` | Populated from `ModManager.GetGameplayRelevantModNameList()` and `ModManager.GetNonGameplayRelevantModNameList()`. Because our manifest sets `"affects_gameplay": false`, our Mod appears in `otherMods`. |

### 1.2 `BaseLib.dll` Custom Networking (`BaseLib.Abstracts.*` & `BaseLib.Patches.Networking.*`)

| Component | Exact Behavior Verified in `BaseLib.dll` (`v3.4.10`) |
|---|---|
| `BaseLib.Abstracts.ICustomMessage : IPacketSerializable` | Interface for mod-defined messages: `void HandleMessage(ulong senderId)`, `bool ShouldBroadcast`, `bool ShouldBuffer` (default), `NetTransferMode Mode` (default), `LogLevel LogLevel` (default). **Must have a public parameterless constructor** (`Activator.CreateInstance` is used during deserialization). |
| `BaseLib.Abstracts.CustomMessageWrapper : INetMessage` | Wraps an `ICustomMessage`. `Initialize()` auto-discovers every `ICustomMessage` across loaded mods via `ReflectionHelper.GetSubtypesInMods<ICustomMessage>()`, sorts them, and maps each type to an `int` ID using `StringExtensions.ComputeBasicHash(type.FullName ?? type.Name)`. On the wire, `Serialize` writes `[4B int MessageType][payload]`. |
| `BaseLib.Abstracts.CustomTargetedMessageWrapper : IRunLocationTargetedMessage, INetMessage` | Same pattern for `ICustomTargetedMessage`, registered on `RunManager.RunLocationTargetedBuffer` (buffers messages by `RunLocation`). Not needed for live HUD advice snapshots — plain `ICustomMessage` is simpler and never stalls behind room-location buffers. |
| `BaseLib.Patches.Networking.AdjustCustomMessageKeys` & `GetCustomTypes` | Post-patches `MessageTypes` to place `CustomMessageWrapper` and `CustomTargetedMessageWrapper` IDs at the end of the vanilla message table (`>= INetMessageSubtypes.Count`), so vanilla message IDs never shift. |
| `BaseLib.Patches.Networking.NetHostCustomMessagePatches` & `NetClientCustomMessagePatches` | **Critical verified caveat in BaseLib `v3.4.10`**: `NetClientCustomMessagePatches.TargetMethod()` mistakenly targets `typeof(NetHostGameService)` instead of `typeof(NetClientGameService)`! Therefore, **lobby-only** (pre-run) custom messages are NOT automatically registered on clients in BaseLib `v3.4.10`. |
| `BaseLib.Patches.Networking.RunManagerPatches` | Post-patches `RunManager` initialization and disposal to call `CustomMessageWrapper.Unregister` + `CustomMessageWrapper.Register(RunManager.Instance.NetService)` on **both host and client**! Thus, **in-run** custom messaging works reliably on all 4 peers without any Harmony hack in our mod. |

### 1.3 Why Naive Broadcast Breaks Mixed Lobbies (and How We Prevent It)

1. `CustomMessageWrapper.Send(msg, netService)` calls the 1-arg `netService.SendMessage(wrapper)` which loops over **every** `readyForBroadcasting` peer.
2. On an **unmodded** peer (`ModManager.IsRunningModded() == false`), `NetMessageBus.TryDeserializeMessage` hits `Log.Error("...that is not a valid message ID!")` because `WrapperMessageId >= MessageTypes.Count`.
3. On a **BaseLib-only** peer (has BaseLib, does NOT have our Mod), `CustomMessageWrapper.Deserialize` reads the 4-byte `MessageType` and indexes `IdToCustomMessage[msgType]`, throwing `KeyNotFoundException`!
4. Furthermore, if a client sends an `ICustomMessage` with `ShouldBroadcast = true`, the host automatically relays it to every other peer (including unmodded peers).

**Hard Design Rule**:
- **ALL** advice sync `ICustomMessage` types MUST return `ShouldBroadcast => false` and `ShouldBuffer => false`.
- **Host NEVER calls 1-arg `CustomMessageWrapper.Send(msg, netService)`**. Instead, the host maintains an explicit set of verified, opted-in subscriber `peerId`s and calls the **targeted unicast** overload:
  ```csharp
  hostNetService.SendMessage(new CustomMessageWrapper { Message = msg }, peerId);
  ```

---

## 2. Architecture Overview

```mermaid
sequenceDiagram
    participant C as Modded Friend (Client, seat k)
    participant U as Vanilla / BaseLib-Only Friend
    participant H as Host Mod (seat 0, RunManager)
    participant S as Local Python Server (127.0.0.1:19042)

    Note over H,U: RunStarted -> BaseLib RunManagerPatches registers CustomMessageWrapper on Host & Modded Client
    C->>H: AdviceSubscribeMessage (ProtocolVer=1, ViewMode, SeatIdx) [ShouldBroadcast=false]
    Note over H: Verify peerId in ConnectedPeers + PeerVersionInfo.otherMods + Host privacy switch
    H->>C: AdviceSessionStateMessage (SyncEnabled, ModelKind, AllowedScope) [unicast to C]
    Note over U: U never subscribes and never receives ANY custom packet

    loop On combat state / board epoch / screen change (debounced >= 150 ms)
        H->>S: DECISION_REQUEST (Global B2 global_actions=true OR per-seat M1 query)
        S-->>H: DECISION_REPLY (probs[], top_k[], team_best, value)
        H->>C: HostAdviceSnapshotMessage (unicast to subscribed peer C only)
        Note over C: Render in SimHud / MpTeamView (0 local inference)
    end
```

### 2.1 Zero-Extra-Inference Advantage for Global B2 (`team_global_b2/1`)

- In **combat**, Global B2 already scores **all active seats in a single forward pass** (`global_actions = true`, ~21–25 ms on CPU / ~5 ms on CUDA) and returns `probs[]` over every seat's legal action rows plus `team_best`.
- The host splits that single reply into per-seat top-K summaries (`seat 0..3`) and unicasts a compact `HostAdviceSnapshotMessage` to each subscribed human peer — **0 extra model forward passes** for up to 4 players!
- **Out of combat** (map, shared event, treasure, rest, shop, card rewards):
  - For **shared screens** (map travel, shared event, treasure relics), the host sees the full public options and can score or summarize each seat on demand (throttled, max 1 inference per seat per screen change).
  - For **private client screens** (a friend's own card reward, shop, or card selection modal that the host does not own locally), the host respects fair play and either displays `"Waiting / Private screen"` or skips pushing advice for that screen unless the client explicitly chooses to send a lightweight public-screen key in a future protocol v2 (v1 intentionally avoids sending private client frames to keep bandwidth tiny and fair-play strict).

---

## 3. Binary Message Schema & Byte Budget

All messages live in a **frozen namespace** (e.g. `SpireCoop.Networking`) so BaseLib's `ComputeBasicHash(type.FullName)` remains identical across releases.

### 3.1 Fixed Packet Overhead

Every `CustomMessageWrapper` packet has a fixed **13-byte** envelope:
- `1 byte`: `CustomMessageWrapper.WrapperMessageId` (`NetMessageBus`)
- `8 bytes`: `ulong senderId` (`NetMessageBus`)
- `4 bytes`: `int MessageType` hash (`CustomMessageWrapper`)

### 3.2 Message 1: `AdviceSubscribeMessage` (Client → Host, ~18 bytes total)

Sent once on `RunStarted` (if client has `mp_receive_host_advice = true`), and whenever the client toggles view mode (`Shift+F4`) or disables/enables HUD (`F8`).

| Field | Wire Type | Bits / Bytes | Description |
|---|---|---:|---|
| `ProtocolVersion` | `byte` | 8 bits (1 B) | `1` (reject mismatched versions cleanly) |
| `Flags` | `byte` | 8 bits (1 B) | Bit 0: `Subscribed` (`1`=on, `0`=unsubscribe); Bit 1: `WantTeamSummary`; Bit 2: `WantOwnMoves` |
| `ClientSeatHint` | `byte` | 3 bits | Local seat index `0..3` (host cross-checks against `RunState.Players` via `senderId`!) |
| `RequestedView` | `byte` | 3 bits | `0=Off, 1=Me, 2=Ai, 3=AiAndMe, 4=All` |
| `ClientModVersionHash` | `ushort` | 16 bits (2 B) | Short version tag for diagnostics |

- **Payload**: **5 bytes** (+ 13 B header = **18 bytes** total).
- **`Mode`**: `NetTransferMode.Reliable`, **`ShouldBroadcast`**: `false`, **`ShouldBuffer`**: `false`.

### 3.3 Message 2: `AdviceSessionStateMessage` (Host → Client unicast, ~24 bytes total)

Sent immediately in response to `AdviceSubscribeMessage`, or whenever the host flips its sharing privacy setting or the local `:19042` server connects/disconnects.

| Field | Wire Type | Bits / Bytes | Description |
|---|---|---:|---|
| `ProtocolVersion` | `byte` | 1 B | `1` |
| `Status` | `byte` | 1 B | `0=DisabledByHost, 1=ServerOffline, 2=Active, 3=ProtocolMismatch` |
| `AllowedScope` | `byte` | 1 B | `0=None, 1=OwnSeatOnly, 2=TeamAll` (clamped by host privacy setting) |
| `ModelKind` | `byte` | 1 B | `0=Unknown, 1=M1M2, 2=GlobalB2` |
| `StatusReason` | `string` (UTF-8, capped ≤ 48 chars) | ~2–20 B | Short status code/message when not active (e.g. `"host_sharing_off"`, `"server_disconnected"`) |

- **Payload**: ~6–24 bytes (+ 13 B header = **19–37 bytes** total).
- **`Mode`**: `NetTransferMode.Reliable`, **`ShouldBroadcast`**: `false`, **`ShouldBuffer`**: `false`.

### 3.4 Message 3: `HostAdviceSnapshotMessage` (Host → Client unicast, ~140–320 bytes total)

Broadcast (via per-subscriber unicast) whenever a new inference result arrives for a board state, debounced to at most **1 snapshot per 150 ms** and deduplicated by `(BoardEpoch, ScreenKind, ActionHash)`.

| Field | Wire Type | Bits / Bytes | Description |
|---|---|---:|---|
| `ProtocolVersion` | `byte` | 1 B | `1` |
| `Seq` | `uint` (24-bit) | 3 B | Monotonically increasing sequence number; client drops packets with `seq <= lastSeq` |
| `BoardEpoch` | `ushort` | 2 B | Combat turn/action counter (`CombatState` epoch) so stale packets from a previous action are discarded |
| `ScreenKind` | `byte` | 4 bits | `0=Combat, 1=Map, 2=Event, 3=Treasure, 4=Rest, 5=Rewards, 6=Shop, 7=Other` |
| `Flags` | `byte` | 4 bits | Bit 0: `IsGlobalModel`, Bit 1: `CommOn`, Bit 2: `HasWinProb`, Bit 3: `HasTeamBest` |
| `WinProbPermille` | `ushort` (10 bits, optional) | 0 or 2 B | `0..1000` (0.0%–100.0%) |
| `TeamBestSeat` | `byte` (2 bits, optional) | 1 B | Seat `0..3` owning the team-wide #1 action (Global B2) |
| `TeamBestProbPermille` | `ushort` (10 bits, optional) | 2 B | `0..1000` |
| `SeatCount` | `byte` (3 bits) | 1 B | Number of seat advice blocks included (`1` if `OwnSeatOnly`, up to `4` if `TeamAll`) |
| `Seats[0..SeatCount-1]` | repeated struct | ~35–75 B / seat | See per-seat layout below |

**Per-Seat Advice Block (`SeatAdviceWire`)**:

| Field | Wire Type | Bits / Bytes | Description |
|---|---|---:|---|
| `SeatIndex` | `byte` | 2 bits | Absolute seat `0..3` |
| `TopKCount` | `byte` | 3 bits | `0..5` (default `3` for teammates, `5` for recipient's own seat) |
| `IsWaiting` | `bool` | 1 bit | True if AI/team policy recommends waiting for another seat |
| `WaitForSeat` | `byte` | 2 bits | Target seat `0..3` when `IsWaiting == true` |
| `Entries[0..TopKCount-1]` | repeated struct | ~8–16 B / entry | `Verb` (5 bits), `CardOrSlotIndex` (6 bits), `TargetIndex` (4 bits, `15`=none), `ProbPermille` (10 bits = `0..1000`), `Label` (optional short UTF-8 string ≤ 24 B, or empty if client resolves locally from card/enemy index!) |

### 3.5 Exact Byte-Size & Bandwidth Budget

| Scenario | Payload Size | Total Wire Size (+13 B header) | Peak Rate (1 update / 300 ms, 3 clients) |
|---|---:|---:|---:|
| **Compact index-only** (1 seat, top-5, no UTF-8 labels; client renders local card/enemy names in its own language!) | ~42 B | **55 bytes** | 3 × 55 B / 0.3 s ≈ **0.55 KB/s** |
| **Compact 4-seat team view** (own seat top-5 + 3 teammates top-2, index-only) | ~88 B | **101 bytes** | 3 × 101 B / 0.3 s ≈ **1.0 KB/s** |
| **Label-annotated 4-seat team view** (with short fallback labels for non-combat options) | ~260 B | **273 bytes** | 3 × 273 B / 0.3 s ≈ **2.7 KB/s** |

- Every snapshot fits cleanly inside a **single Steam P2P UDP MTU (~1,200 bytes)** with >4× headroom!
- **Bonus localization benefit**: Sending `(Verb, HandSlot/PotionSlot/MapCoord, TargetSlot)` + `ProbPermille` instead of host-rendered strings means a Chinese host and an English friend each see card/enemy labels rendered in **their own game language**!

---

## 4. Host Privacy & View Controls

Add two explicit host-side controls (in `<ModId>.conf` and BaseLib Mod Configuration page) and one client-side toggle:

| Setting | Owner | Default | Values & Semantics |
|---|---|---|---|
| `mp_share_advice_mode` | **Host** | `"team_all"` (or `"off"` if conservative — configurable) | `"off"`: reject all `AdviceSubscribeMessage` with `Status=DisabledByHost`; `"own_seat"`: send each friend **only** their own seat's advice (hides host's own advice & private hand); `"team_all"`: send own seat + team summary / AI partner intent |
| `mp_share_host_hand_advice` | **Host** | `false` | Even under `"team_all"`, never leak host's own private hand cards/advice unless explicitly enabled (combat hands are public in STS2, but private reward/shop choices are never sent) |
| `mp_receive_host_advice` | **Client** | `true` | Client opt-in toggle; when `false`, client never sends `AdviceSubscribeMessage` and can still use its own local setup if desired |

**Anti-Spoofing & Fair-Play Checks on Host**:
1. Never trust `ClientSeatHint` blindly: derive the peer's true seat index on the host via `RunState.Players.FindIndex(p => p.NetId == senderId)`. Drop the message if `senderId` is not an active player in the current run.
2. Never trust a client-sent `HostAdviceSnapshotMessage`: clients verify `senderId == hostNetId` (from `NetClientGameService.HostNetId`) and ignore any snapshot not sent by the host.

---

## 5. Compatibility, Disconnect & Failure Matrix

| Scenario | Behavior | Guaranteed Invariant |
|---|---|---|
| **Vanilla friend (no BaseLib, no Mod)** | Never sends `AdviceSubscribeMessage`; host's `PeerVersionInfo.otherMods` check also excludes them | Host sends **0** custom packets to this peer → zero `NetMessageBus` errors, zero desync |
| **BaseLib-only friend (has BaseLib, no our Mod)** | Never sends `AdviceSubscribeMessage`; `PeerVersionInfo.otherMods` lacks our Mod ID | Host sends **0** custom packets to this peer → zero `KeyNotFoundException` in `CustomMessageWrapper.Deserialize` |
| **Modded friend with incompatible protocol version** | Sends `AdviceSubscribeMessage(ProtocolVersion=X)` → host replies `AdviceSessionStateMessage(Status=ProtocolMismatch)` and does not add to subscribers | Client HUD shows clear `"Host/Client Mod version mismatch"` badge; gameplay unaffected |
| **Modded friend disconnects mid-run** | `INetHostGameService.ClientDisconnected` removes `peerId` from `_subscribers` immediately | No stale sends or exceptions |
| **Modded friend reconnects / continues run** | `RunManagerPatches` re-registers `CustomMessageWrapper`; client re-sends `AdviceSubscribeMessage` on `RunStarted` | Sync resumes automatically within 1 RTT |
| **Host's `:19042` Python server restarts or stops** | Host sends `AdviceSessionStateMessage(Status=ServerOffline)` to subscribers; sends `Status=Active` once reconnected | Friends see `"Host AI offline"` instead of frozen stale probabilities |
| **Packet arrives late (after combat action already played)** | Client checks `msg.Seq <= _lastSeq` and `msg.BoardEpoch < LocalBoardEpoch` | Stale packet silently dropped; HUD clears advice on action execution |
| **Host is in Lobby (before `RunStarted`)** | Do NOT send custom messages in lobby (works around BaseLib `v3.4.10` `NetClientCustomMessagePatches` copy-paste bug) | Zero missed-handler errors on clients |

---

## 6. Concrete C# Integration Points

All changes isolate cleanly inside a single new folder `MpM1/Networking/` (~350–450 LOC total) plus 4 minimal hooks into existing files:

### 6.1 New Files (`MpM1/Networking/`)

1. **`AdviceSyncMessages.cs`** (`namespace SpireCoop.Networking` — frozen!):
   - `public sealed class AdviceSubscribeMessage : ICustomMessage`
   - `public sealed class AdviceSessionStateMessage : ICustomMessage`
   - `public sealed class HostAdviceSnapshotMessage : ICustomMessage`
   - All three have public parameterless constructors, `ShouldBroadcast => false`, `ShouldBuffer => false`, and delegate `HandleMessage(ulong senderId)` to `MpAdviceSyncManager.Instance`.
2. **`MpAdviceSyncManager.cs`**:
   - Lifecycle:
     - `OnRunStarted(RunState run)`: detects whether `RunManager.Instance.NetService` is `INetHostGameService` (Host) or `INetClientGameService` (Client).
       - **Host**: hooks `hostService.ClientDisconnected`, resets `_subscribers` & `_seq`, validates each subscriber against `hostService.GetVersionInfoForPeer(peerId)` and `run.Players`.
       - **Client**: if local `:19042` server is not configured (`mp_m1_vocab_dir` empty or `mp_receive_host_advice == true` and not host), sends `AdviceSubscribeMessage` via `CustomMessageWrapper.Send(msg, netService)` (on a client, `NetClientGameService.SendMessage` only targets the host).
     - `OnRunEnded()`: clears `_subscribers`, unhooks `ClientDisconnected`, resets remote HUD cache.
   - Host push API:
     - `PublishHostInference(RunState run, int boardEpoch, MpM1DecisionKind kind, DecisionResponse reply, Decision decision)`
     - Applies 150 ms debounce + dedup key; encodes `HostAdviceSnapshotMessage` tailored to each subscriber's `AllowedScope` and seat index; calls `hostService.SendMessage(new CustomMessageWrapper { Message = msg }, peerId)`.
   - Client receive API:
     - `OnSnapshotReceived(HostAdviceSnapshotMessage msg, ulong senderId)`: validates `senderId == clientService.HostNetId`, drops stale `seq`/`BoardEpoch`, converts `SeatAdviceWire` → `SimAdvice` + `PartnerIntentBoard` entries via local `RunState` card/enemy lookup, and posts to Godot main thread (`Callable.From(...).CallDeferred()`) to update `SimHud.Instance` and `MpTeamView`.

### 6.2 Existing Files to Hook (Minimal Diffs)

| Existing File (`mp-unified`) | Exact Hook Point | Purpose |
|---|---|---|
| `MpM1/SimMpM1Runtime.cs` | `EnsureRunConfigured(RunState)` & `OnRunEnded()` | Call `MpAdviceSyncManager.Instance.OnRunStarted(run)` / `OnRunEnded()`; notify subscribers when `:19042` connects/disconnects |
| `MpM1/SimMpM1Advisor.cs` | After `client.DecideAsync(...)` succeeds on Host | Call `MpAdviceSyncManager.Instance.PublishHostInference(...)` so one host inference feeds both local HUD and remote subscribers |
| `MpM1/SimMpM1Advisor.cs` | Top of `RequestAdvice(...)` on Client | If `NetService is INetClientGameService` and `MpAdviceSyncManager.Instance.HasActiveHostSession`, render cached host snapshot instead of trying to connect to local `127.0.0.1:19042` |
| `SimConfig.cs` & `SpireCoopModConfig.cs` | Config properties + BaseLib UI entries | Expose `mp_share_advice_mode` (Host) and `mp_receive_host_advice` (Client) |

### 6.3 Implementation & Verification Plan (Next Phase)

1. **Unit tests (`mp-core-tests` / `tests/unit`)**:
   - Round-trip `PacketWriter` → `PacketReader` serialization tests for all 3 message types (0..4 seats, empty/full top-K, win prob bounds, UTF-8 labels).
   - Subscription state machine tests (vanilla peer ignored, BaseLib-only peer ignored, version mismatch rejected, `ClientDisconnected` cleanup, stale `Seq` / `BoardEpoch` drop, privacy scope clamping).
2. **Real 2-client Steam P2P smoke test (Windows + Mac or 2 Steam accounts)**:
   - Case A: Host (Mod + `:19042`) + 1 Vanilla friend → verify 0 errors in friend's `godot.log`.
   - Case B: Host (Mod + `:19042`) + 1 BaseLib-only friend → verify 0 `KeyNotFoundException` in friend's `godot.log`.
   - Case C: Host (Mod + `:19042`) + 1 Modded friend (no Python, no weights) → verify friend sees live probability bars in combat & map within `< 100 ms` of host inference and toggles cleanly with `F8` / `Shift+F4`.
