# `mp_env.py` 接口规格文档（Multiplayer Environment Interface v1.0）

> 路径：`<WORKSPACE>/mopd_sh/multiplayer/mp_env.py`
> 配套设计稿：`multiplayer/multiplayer_design.md` (multiplayer_design.md)
> 协议依据：`spirenet/host/SpireHost.Obs/SCHEMA-ERRATA-H5.md` (SCHEMA-ERRATA-H5.md)、`spirenet/py/spire/{schema,proto,host}.py`
> 用途：供多人合作训练管线（多人 B）与零样本评测管线（`eval_mp_zeroshot.py`）共同依赖的稳定接口契约。

---

## 1. 设计总览

`MultiplayerEnv` 在 SpireHost H5 多座位 `TEAM` 视图（`view_mode=0, view_seat=-1`）上包一层纯 Python 环境接口，不修改 `spirenet/` C# 或 Python 源码：

1. **按座位逐个决策**：将 SpireHost 战斗中的全体动作并集（`acting_seat=-1`）按座位拆分，以固定轮询（round-robin）顺序每次只向一个座位返回 `SeatObservation`。
2. **`WAIT` 动作与防死锁**：战斗中支持虚拟动作 `WAIT`（不向 SpireHost 发 `STEP`，仅将本座位加入本回合等待集并轮到下一个活跃未等待座位）；其他所有活跃座位均处于 `WAIT` 或已结束回合时，强制禁止 `WAIT`。任一座位执行真实动作后清空等待集。
3. **局外与投票顺序**：完全沿用 SpireHost H5-2 优先级（pending prompt -> 远程座位 REWARD -> 战斗 -> 局外按座位顺序的房间画面 -> 团队投票）。
4. **交流模式开关（`comm_enabled`）**：
   - `False`：只暴露 TEAM 视图中人人可见的信息；屏蔽/剥离所有非本座位的私有画面（选牌候选、商店货架、火堆选项、非共享事件、奖励列表、水晶球格子、父菜单）与队友打算。
   - `True`：额外暴露队友的私有画面快照（`teammate_private_screens`）与外部传入的队友当前打算（`teammate_intents`，含 top-k 动作及概率）。
5. **辅助 AI 机制**：每局指定一个主座位 `main_seat`；其余座位按设计稿 3.4 抽取 `HelperAiType`（`CLEAN` / `EPS_RANDOM` / `SUBOPTIMAL` / `OLD_CKPT`）。每步记录 `action_replaced` 和 `pg_mask`，供训练管线屏蔽策略梯度（同时保留价值估计和 GAE）。辅助 AI 类型与 `ε` **绝不**进入 `SeatObservation`。

---

## 2. 常量与枚举

```python
WAIT_HOST_ACTION: int = -1          # 表示本地动作对应环境级 WAIT，非 SpireHost 动作行
DEFAULT_MP_RESET_FLAGS: int = 15131 # 1..4 座位均合法：AUTO_SINGLE|MAP_IN_COMBAT|UPGRADE_PREVIEWS|TARGET_PREVIEWS|FORECAST|CALC|KNOWN_DRAW_POSITIONS|STRUCTURED_REFS|PUBLIC_INPUTS_V2
RESET_FLAG_ASK_EVERY_SEAT: int = 1 << 6      # 仅 n_seats > 1 合法（H5-1 bit 6）
RESET_FLAG_OFFER_UNDO_END_TURN: int = 1 << 7 # 仅 n_seats > 1 合法（H5-1 bit 7）

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

class HelperAiType(str, Enum):
    MAIN = "main"             # 主 AI（正在学习的座位）
    CLEAN = "clean"           # 当前模型，不出错（默认比例 40%）
    EPS_RANDOM = "eps_random" # 每步以概率 ε 替换为均匀随机合法动作，ε ∈ {0.05, 0.10, 0.20}（默认 30%）
    SUBOPTIMAL = "suboptimal" # 当前模型高温度采样，或选第 2–3 名合法动作（默认 15%）
    OLD_CKPT = "old_ckpt"     # 旧版 checkpoint（默认 15%）
```

---

## 3. 配置数据结构

### 3.1 `HelperAiConfig`
```python
@dataclass(frozen=True)
class HelperAiConfig:
    enabled: bool = True
    # 非主座位的采样权重（自动归一化）
    prob_clean: float = 0.40
    prob_eps_random: float = 0.30
    prob_suboptimal: float = 0.15
    prob_old_ckpt: float = 0.15
    eps_choices: tuple[float, ...] = (0.05, 0.10, 0.20)
    # SUBOPTIMAL 子模式："high_temp" | "rank_2_3" | "mixed"（按局 50/50 抽）
    suboptimal_mode: str = "mixed"
    suboptimal_temp: float = 2.0
    # 旧版 checkpoint 标识池（由训练器传入；若为空则 OLD_CKPT 自动回退为 SUBOPTIMAL 或保留标签供训练器处理）
    old_ckpt_pool: tuple[str, ...] = ()
    # 主座位策略：None 表示每局均匀随机抽 0..n_seats-1；int 表示固定该座位
    fixed_main_seat: int | None = None
```

### 3.2 `MpEnvConfig`
```python
@dataclass(frozen=True)
class MpEnvConfig:
    enable_wait: bool = True
    # 交流模式：True=强制开，False=强制关，None=按 comm_open_prob 每局随机抽（设计稿 3.2：0.75）
    comm_enabled: bool | None = True
    comm_open_prob: float = 0.75
    reset_flags: int = DEFAULT_MP_RESET_FLAGS
    ask_every_seat: bool = False       # H5-1 bit 6（仅 n_seats > 1 生效）
    offer_undo_end_turn: bool = False  # H5-1 bit 7（仅 n_seats > 1 生效）
    max_host_steps: int = 8000         # 单局最多 SpireHost 步数（防异常死循环）
    max_wait_streak_per_turn: int = 64 # 安全上限（防死锁规则已保证每轮最多 n_seats-1 次连续 WAIT）
    intent_top_k: int = 4              # 交流模式下队友打算保留的 top-k 动作数
    helper: HelperAiConfig = field(default_factory=HelperAiConfig)
    # 是否在每次产生 SeatObservation 时构建相对座位旋转后的 ego_frame（默认 True）
    build_ego_frame: bool = True
```

---

## 4. 观测数据结构（Observation）

### 4.1 相对座位映射规则
对于观察座位 `viewer_seat = s`（`0 <= s < n_seats`）：
- 相对座位号 `rel_seat = (abs_seat - s) % n_seats`
  - `0` = 自己（self）
  - `1 .. n_seats - 1` = 队友 1 .. 队友 `n_seats - 1`
- `abs_seat = (s + rel_seat) % n_seats`

### 4.2 `PrivateScreenSnapshot`（交流模式开时暴露的队友私有画面）
```python
@dataclass(frozen=True)
class PrivateScreenSnapshot:
    abs_seat: int
    rel_seat: int                     # 相对于当前 viewer_seat（1..n_seats-1）
    kind: int                         # spire.schema.Kind（如 CARD_REWARD/REWARD/SHOP/REST/EVENT/CARD_SELECT/BUNDLE/CRYSTAL/CONFIRM）
    kind_sub: int                     # G.KIND_SUB
    floor: int                        # G.TOTAL_FLOOR
    act_index: int                    # G.ACT_INDEX
    room_type: int                    # G.ROOM_TYPE
    step_id: int                      # 捕获时的 SpireHost step_id（或外部注入时为 -1）
    event_id: int                     # 非共享事件 G.EVENT_ID，否则 0
    event_page_key: int               # 非共享事件 G.EVENT_PAGE_KEY，否则 0
    # 以下均为只读 int32 numpy 数组，列定义与 spire.schema 对应表完全一致：
    options: np.ndarray               # (M, 14) Table.OPTIONS 中该座位的私有行
    offer_cards: np.ndarray           # (K, 25) Table.CARDS 中该座位 Zone.OFFER 行
    choice_cards: np.ndarray          # (C, 25) Table.CARDS 中该座位 Zone.CHOICE 行
    offer_relics: np.ndarray          # (R, 9)  Table.RELICS 中该座位 ItemZone.OFFER 行
    offer_potions: np.ndarray         # (P, 7)  Table.POTIONS 中该座位 ItemZone.OFFER 行
    cells: np.ndarray                 # (G, 6)  Table.CELLS（仅 CRYSTAL 画面非空）
    refs: np.ndarray                  # (F, 6)  关联到上述 options 的 Table.REFS 行
    vars: np.ndarray                  # (V, 8)  关联到上述 offer/choice cards 与 options 的 Table.VARS 行
```
说明：
- 仅记录**私有**画面内容；进入新房间/楼层（`(act_index, total_floor, room_type)` 变化）时自动清空房间缓存。
- 支持通过 `env.set_teammate_private_screen(abs_seat, snapshot)` 外部注入（用于测试或实时 mod 同步）。

### 4.3 `IntentAction` 与 `TeammateIntent`（交流模式开时暴露的队友打算）
```python
@dataclass(frozen=True)
class IntentAction:
    local_action: int                 # 该队友本地动作空间中的索引
    host_action: int                  # 对应 raw_frame.actions 的行号，或 WAIT_HOST_ACTION (-1)
    is_wait: bool
    verb: int                         # spire.schema.Verb（WAIT 时为 0）
    src_table: int                    # Table id（WAIT 时为 -1）
    src_row: int                      # 源表行号（WAIT 时为 -1）
    tgt_row: int                      # 目标生物行号（无目标或 WAIT 时为 -1）
    aux: int                          # MEND 目标座位已转成相对 viewer_seat 的座位号（无则 0）
    prob: float                       # 概率 ∈ [0.0, 1.0]

@dataclass(frozen=True)
class TeammateIntent:
    abs_seat: int
    rel_seat: int                     # 1..n_seats-1（相对于当前 viewer_seat）
    step_id: int                      # 生成该打算时的 SpireHost step_id（-1 表示外部无 step 绑定）
    valid: bool
    top_k: tuple[IntentAction, ...]   # 按概率降序排列，最多 intent_top_k 项
```
外部传入方式：
- `env.set_teammate_intent(abs_seat, top_k_actions, *, step_id=None)`
- 或辅助构造函数 `build_intent_from_logits(obs, logits, top_k=4)`：给定某座位 `obs` 与模型输出 `logits`（形状 `(obs.n_actions,)`），自动做 softmax 并提取 top-k `IntentAction`。
- 当该队友执行真实动作或回合推进时，旧 intent 自动失效/清空（除非调用方重新设置）。

### 4.4 `SeatObservation`（每步返回给 Actor 的核心观测）
```python
@dataclass(frozen=True)
class SeatObservation:
    # ---- 身份与局势元数据 ----
    episode_id: int
    host_step_id: int                  # 底层 SpireHost 当前帧的 step_id
    env_step_id: int                   # MpEnv 的决策计数（含 WAIT 步）
    seat: int                          # 当前决策的绝对座位号 0..n_seats-1
    n_seats: int                       # 1..4
    character_id: int                  # 本座位职业 vocab id
    character_name: str                # 本座位职业名（如 "IRONCLAD"）
    lineup_rel_char_ids: tuple[int, ...] # 相对座位顺序 [self, mate1, ...] 的职业 vocab id
    rel_to_abs_seat: tuple[int, ...]   # rel -> abs 映射，长度 n_seats
    abs_to_rel_seat: tuple[int, ...]   # abs -> rel 映射，长度 n_seats

    # ---- 帧数据 ----
    ego_frame: Frame                   # 合法的 SpireHost 二进制 Frame：
                                       #   1. 所有座位号/位掩码/伤害列旋转至 viewer_seat -> 0；
                                       #   2. G.ACTING_SEAT = 0；
                                       #   3. ACTIONS 表仅保留本座位的合法动作（长度 == len(legal_host_actions)）；
                                       #   4. comm_enabled=False 时，剥离任何非本座位的私有画面行；
                                       #   5. 可直接送入 spire.tokenize.Tokenizer 或 SpireToE2EStudent。
    raw_frame: Frame                   # 底层 SpireHost 原始 TEAM 帧（供集中式 Critic / 诊断使用；
                                       #   注意：Actor 禁止直接读取 raw_frame 中的非本座位私有信息！）

    # ---- 动作空间（本地动作 0 .. n_actions - 1）----
    legal_host_actions: tuple[int, ...] # 长度 K：本地动作 a ∈ [0, K) 映射到 raw_frame.actions 的行号
    has_wait: bool                     # True 当且仅当 WAIT 当前合法（满足防死锁规则）
    wait_action_index: int | None      # 若 has_wait 为 True 则为 K，否则为 None
    n_actions: int                     # K + (1 if has_wait else 0)
    raw_action_mask: np.ndarray        # bool[raw_frame.n_actions]：raw_frame 中属于本座位的行掩码

    # ---- 多人公开状态（相对座位顺序 [self, mate1, ...]）----
    kind: int                          # G.KIND
    in_combat: bool
    combat_round: int
    total_floor: int
    act_index: int
    public_seat_screens: tuple[int, ...]  # 来自 GLOBAL[52..55]，按相对座位排序
    public_seat_statuses: tuple[int, ...] # 来自 GLOBAL[56..59]，按相对座位排序
    waiting_rel_seats: tuple[bool, ...]   # 当前战斗回合中处于 WAIT 状态的座位（按相对座位排序）
    ready_to_end_rel_seats: tuple[bool, ...] # SEATS.READY_TO_END_TURN（按相对座位排序）

    # ---- 交流模式字段 ----
    comm_enabled: bool                 # 交流开关位（Actor 必须将其作为输入特征）
    teammate_private_screens: Mapping[int, PrivateScreenSnapshot]
                                       # key = rel_seat ∈ 1..n_seats-1；comm_enabled=False 时恒为空 {}
    teammate_intents: Mapping[int, TeammateIntent]
                                       # key = rel_seat ∈ 1..n_seats-1；comm_enabled=False 时恒为空 {}
```

**重要安全不变量**：
1. `SeatObservation` **绝不包含** `main_seat`、`helper_type`、`helper_epsilon`、`helper_ckpt_id` 等任何辅助 AI 隐藏信息。
2. `comm_enabled == False` 时：
   - `teammate_private_screens == {}` 且 `teammate_intents == {}`；
   - `ego_frame.payload` 中不包含任何其他座位的私有画面行；
   - 改变任何队友的私有画面或打算，`obs.actor_fingerprint()` 与 `ego_frame.payload` 必须**逐字节完全一致**。
3. `comm_enabled == True` 时：
   - 改变队友的私有画面（选牌/商店/火堆/事件）或队友打算（top-k 动作/概率），`obs.actor_fingerprint()` 必须发生变化。
4. `obs.actor_fingerprint() -> bytes`：对 Actor 可见的全部字段（`ego_frame.payload`、`has_wait`、`waiting_rel_seats`、`comm_enabled`、`teammate_private_screens`、`teammate_intents`）计算 SHA-256 摘要，用于泄露测试与回归校验。

---

## 5. 辅助 AI 与步进数据结构（Action / Helper AI / Step）

### 5.1 `SeatAssignment`（每局每个座位的角色分配）
```python
@dataclass(frozen=True)
class SeatAssignment:
    seat: int
    character_id: int
    character_name: str
    is_main: bool
    helper_type: HelperAiType
    epsilon: float = 0.0           # 仅 EPS_RANDOM 非零（从 eps_choices 抽）
    suboptimal_mode: str = "none"  # "none" | "high_temp" | "rank_2_3"
    suboptimal_temp: float = 1.0
    old_ckpt_id: str | None = None # 仅 OLD_CKPT 非空
```

### 5.2 `PerturbedAction`（辅助 AI 扰动结果）
```python
@dataclass(frozen=True)
class PerturbedAction:
    executed_action: int            # 最终送入 env.step() 的本地动作索引
    proposed_action: int            # 原策略提议的本地动作索引
    action_replaced: bool           # True = 本步动作被替换或来自非当前策略（屏蔽策略梯度）
    pg_mask: bool                   # == not action_replaced（True = 计入 PPO 策略梯度，False = 仅做 V/GAE）
    replacement_reason: str         # "none" | "eps_random" | "suboptimal_high_temp" | "suboptimal_rank_2_3" | "old_ckpt"
    executed_differs_from_proposed: bool
    behavior_logp: float | None = None # 若传入 logits，记录实际行为分布下 executed_action 的 logp
```

### 5.3 `StepInfo`（`env.step()` 返回的步进信息）
```python
@dataclass(frozen=True)
class StepInfo:
    env_step_id: int
    host_step_id: int               # 执行本步时的 SpireHost step_id
    seat: int                       # 执行本步的绝对座位号
    is_main_seat: bool
    helper_type: HelperAiType
    proposed_action: int
    executed_action: int
    is_wait: bool
    host_stepped: bool              # WAIT 为 False，真实动作且成功发给 SpireHost 为 True
    host_action: int                # raw_frame.actions 行号，WAIT 时为 WAIT_HOST_ACTION (-1)
    action_replaced: bool           # 训练器核心标记：是否被替换/非当前策略采样
    pg_mask: bool                   # == not action_replaced
    replacement_reason: str
    comm_enabled: bool
    done: bool
    terminal: TerminalInfo | None   # done=True 时非空
```

### 5.4 `TerminalInfo`（终局分类与每座位死亡记录）
```python
@dataclass(frozen=True)
class TerminalInfo:
    outcome: str                    # "win" | "loss" | "error"（严格区分：ABORTED/TRUNCATED/ERROR/CAP 均为 "error"，绝不记为 "loss"）
    won: bool
    result_name: str                # 明确区分："WIN" | "LOSS" | "ABORTED" | "STEP_CAP"（含 host DECISION_CAP 与 Python max_host_steps）| "COMBAT_TURN_CAP" | "OTHER_TRUNCATION" | "ERROR"
    terminal_reason: str            # spire.schema.TerminalReason 名称或 "STEP_CAP" / "ERROR"
    abort_reason: int
    error_message: str | None
    final_floor: int
    final_act: int                  # 1..3
    host_decisions: int             # SpireHost 实际步数
    env_decisions: int              # MpEnv 总决策步数（含 WAIT）
    wait_actions: int               # 本局总 WAIT 次数
    seat_death_floors: tuple[int | None, ...]      # 每座位最终死亡层数（存活通关或未在终局死亡则为 None）
    seat_all_death_floors: tuple[tuple[int, ...], ...] # 每座位所有死亡过的层数（含战后复活）
    seat_final_alive: tuple[bool, ...]
    seat_final_hp: tuple[int, ...]
    raw_terminal_frame: Frame | None
```

---

## 6. `MultiplayerEnv` 核心方法

```python
class MultiplayerEnv:
    def __init__(
        self,
        host: Host,
        vocab: Vocab,
        config: MpEnvConfig = MpEnvConfig(),
        *,
        rng_seed: int = 0,
    ) -> None: ...

    # ---- 只读局级属性 ----
    @property
    def n_seats(self) -> int: ...
    @property
    def main_seat(self) -> int: ...
    @property
    def comm_enabled(self) -> bool: ...
    @property
    def seat_assignments(self) -> tuple[SeatAssignment, ...]: ...
    @property
    def current_obs(self) -> SeatObservation | None: ...
    @property
    def done(self) -> bool: ...

    # ---- 主生命周期 ----
    def reset(
        self,
        *,
        seed: int | None,
        characters: Sequence[int | str],
        ascension: int = 10,
        comm_enabled: bool | None = None,
        main_seat: int | None = None,
        seat_assignments: Sequence[SeatAssignment] | None = None,
        flags: int | None = None,
        max_decisions: int = 0,
    ) -> tuple[SeatObservation | None, TerminalInfo | None]:
        """重置一局 1–4 座位游戏。正常返回 (obs, None)；若首帧即终局/错误返回 (None, terminal_info)。"""

    def step(
        self,
        local_action: int,
        *,
        proposed_action: int | None = None,
        action_replaced: bool = False,
        replacement_reason: str = "none",
    ) -> tuple[SeatObservation | None, bool, StepInfo]:
        """执行当前座位的本地动作（合法范围 [0, obs.n_actions)）。
        - 若选择 WAIT：不推进 SpireHost，更新 waiting_seats，返回下一活跃未等待座位的 SeatObservation。
        - 若选择真实动作：清空 waiting_seats，向 SpireHost 发送 STEP，按 H5-2 与轮询返回下一 SeatObservation 或终局。
        """

    # ---- 辅助 AI 动作扰动 ----
    def perturb_action(
        self,
        obs: SeatObservation,
        logits: np.ndarray,
        *,
        proposed_action: int | None = None,
        greedy: bool = False,
    ) -> PerturbedAction:
        """根据 obs.seat 对应的 SeatAssignment 对策略 logits/proposed_action 施加辅助 AI 机制：
        - MAIN / CLEAN：返回 proposed_action（若未传则从 logits 采样或贪心），action_replaced=False, pg_mask=True。
        - EPS_RANDOM：以概率 ε 替换为 [0, obs.n_actions) 均匀随机动作（action_replaced=True, pg_mask=False）。
        - SUBOPTIMAL：高温度采样或选第 2/3 名合法动作（仅 1 个合法动作时仍记为未替换或可选；超过 1 个动作时 action_replaced=True, pg_mask=False）。
        - OLD_CKPT：直接使用传入的旧模型 logits/proposed_action，并标记 action_replaced=True, pg_mask=False。
        """

    # ---- 交流模式外部接口 ----
    def set_teammate_intent(
        self,
        abs_seat: int,
        top_k: Sequence[IntentAction],
        *,
        step_id: int | None = None,
    ) -> None: ...

    def clear_teammate_intents(self) -> None: ...

    def set_teammate_private_screen(
        self,
        abs_seat: int,
        snapshot: PrivateScreenSnapshot | None,
    ) -> None: ...

    def critic_private_screens(self) -> Mapping[int, PrivateScreenSnapshot]:
        """只读视图：返回全部座位当前/同房间缓存的私有画面（key = 绝对座位号 0..n_seats-1），供集中式 Critic 训练使用。
        无论 comm_enabled 开或关均有数据；其内容绝不进入 comm_enabled=False 时的 SeatObservation。"""

    def make_observation_for_seat(self, viewer_seat: int) -> SeatObservation:
        """从当前底层 SpireHost 帧为任意座位构造 SeatObservation（供泄露测试、集中评估、计算队友打算用）。"""
```

---

## 7. 帧投影与多老师兼容工具函数（同样由 `mp_env.py` 导出）

供 `eval_mp_zeroshot.py` 与 M1 蒸馏共用：

1. `canonicalize_frame_for_seat(frame: Frame, viewer_seat: int, *, filter_actions_to_seat: bool = True, strip_foreign_private: bool = True, mend_key_id: int = -1) -> tuple[Frame, tuple[int, ...]]`
   - 返回 `(ego_frame, ego_to_raw_action_indices)`。
   - 将所有座位相关字段循环旋转 `s -> (s - viewer_seat) % n_seats`，使 `viewer_seat` 成为相对座位 `0`。
   - 重建完整、符合 `spire.proto.parse_frame` 校验（含表目录偏移与 FNV-1a 哈希）的二进制 `Frame`。
2. `strip_frame_trailers(frame: Frame, *, keep_structured_refs: bool, keep_public_inputs_v2: bool) -> Frame`
   - 当对局以 `flags=15131`（27 表）运行，而某个座位的 SpireNet 老师是 `SILENT`（只接受 20 表）或 `DEFECT`（只接受 20/21 表）时，无损截断多余尾部表并更新 `H.N_TABLES` 与 `H.FRAME_BYTES`，使 `spire.tokenize.Tokenizer.encode` 直接通过严格表数断言。
3. `build_intent_from_logits(obs: SeatObservation, logits: np.ndarray, *, top_k: int = 4) -> tuple[IntentAction, ...]`
   - 将策略在 `obs` 上的 `logits` 转为按概率降序的 `IntentAction` 元组，可直接喂给 `env.set_teammate_intent(...)`。

---

## 8. 典型训练循环示例（供多人 B 参考）

```python
env = MultiplayerEnv(host, vocab, MpEnvConfig(
    enable_wait=True,
    comm_enabled=None,       # 每局 75% 开 / 25% 关
    comm_open_prob=0.75,
    helper=HelperAiConfig(enabled=True, old_ckpt_pool=("ckpt_100k", "ckpt_200k")),
))
obs, term = env.reset(seed=seed_int, characters=lineup, ascension=10)
while obs is not None:
    seat = obs.seat
    assign = env.seat_assignments[seat]
    # 1) 若交流开，可预先给其他活跃座位前向一次并调用 env.set_teammate_intent(...)
    # 2) 用当前策略（或 OLD_CKPT 对应旧模型）对 obs.ego_frame (+ comm 特征 + WAIT head) 打分 -> logits[obs.n_actions]
    logits = policy_forward(obs, ckpt_id=assign.old_ckpt_id)
    # 3) 施加辅助 AI 机制
    pert = env.perturb_action(obs, logits)
    # 4) 执行动作
    next_obs, done, info = env.step(
        pert.executed_action,
        proposed_action=pert.proposed_action,
        action_replaced=pert.action_replaced,
        replacement_reason=pert.replacement_reason,
    )
    # 5) 写入 rollout buffer：
    #    - 策略梯度损失乘以 float(info.pg_mask)
    #    - Critic 输入 obs.raw_frame（全队状态），价值损失和 GAE 对所有步均生效
    obs = next_obs
```
