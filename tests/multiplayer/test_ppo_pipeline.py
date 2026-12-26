from types import SimpleNamespace

import numpy as np
import pytest
import torch
from spire.host import HostTimeout

from spire_coop.models.global_policy import GlobalPolicy
from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig
from spire_coop.models.team_features import attach_team_features
from spire_coop.multiplayer import global_ppo as ppo
from spire_coop.multiplayer.env.global_ppo_env import GlobalPPOEnvPool, GlobalPPOPoolConfig, _RolloutHost


def test_prepared_reply_is_consumed_once():
    host = object.__new__(_RolloutHost)
    frame = object()
    host.reply = (3, 12, frame)
    assert host.step(3, step_id=12) is frame
    assert host.reply is None
    host.reply = (4, 14, HostTimeout("timeout"))
    with pytest.raises(HostTimeout):
        host.step(4, step_id=14)
    assert host.reply is None
    host.reply = (1, 1, frame)
    with pytest.raises(RuntimeError, match="pending action"):
        host.step(2, step_id=1)


def test_critic_prefetch_preserves_order_and_mode(monkeypatch):
    critic = torch.nn.Identity()
    monkeypatch.setattr(ppo, "collate_global_batch", lambda tok, frames, **kw: (torch.tensor(frames), None))
    monkeypatch.setattr(ppo, "move_batch_to_device", lambda b, m, dev, **kw: (b, m))

    def forward(model, batch, meta, seats, acting, **kw):
        assert not model.training
        return SimpleNamespace(value=batch * 100 + seats * 10 + acting)

    monkeypatch.setattr(ppo, "forward_global_critic", forward)
    fn = ppo.make_critic_eval_fn(
        critic,
        None,
        device=torch.device("cpu"),
        use_packed=False,
        bf16=False,
        g_in_combat_slot=None,
        promote_powers=False,
        eval_batch_size=2,
    )
    assert fn([], [], []).size == 0
    actual = fn([1, 2, 3, 4, 5], [2, 3, 4, 3, 4], [0, 1, 2, 0, 3])
    np.testing.assert_array_equal(actual, [120, 231, 342, 430, 543])
    assert critic.training


def test_pair_start_cli(tmp_path):
    ckpt = tmp_path / "init.pt"
    ckpt.touch()
    args = ["--dry-run", "--init-ckpt", str(ckpt), "--out-dir", str(tmp_path)]
    assert not ppo.run_cli(args)["pair_host_starts"]
    assert ppo.run_cli([*args, "--pair-host-starts"])["pair_host_starts"]
    with pytest.raises(SystemExit):
        ppo.run_cli([*args, "--pair-host-starts", "--workers", "0"])


@pytest.mark.real_host
@pytest.mark.parametrize(("paired", "slots"), [(False, 2), (True, 3)])
def test_real_two_group_rollouts(spire_host_cmd, vocab, catalog, tok, tmp_path, paired, slots):
    cfg = StudentConfig(
        dim=64, n_layers=2, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32
    )
    net = SpireToE2EStudent(tok.layout, catalog, cfg)
    attach_team_features(net, tok.layout)
    path = tmp_path / "actor.pt"
    torch.save(
        dict(
            format="team_global_b2/1",
            state_dict=net.state_dict(),
            vocab_hash=int(vocab.hash),
            student_config=cfg.to_dict(),
            team_features=True,
        ),
        path,
    )
    actor = GlobalPolicy("cpu", path, use_packed=True)
    critic = ppo.build_global_critic(actor, init_ckpt=path)
    values = ppo.make_critic_eval_fn(
        critic,
        actor.tok,
        device=actor.device,
        use_packed=True,
        bf16=False,
        g_in_combat_slot=actor.g_in_combat_slot,
        promote_powers=actor.promote_powers,
        eval_batch_size=3,
    )
    config = GlobalPPOPoolConfig(
        host_cmd=spire_host_cmd,
        n_workers=2,
        envs_per_worker=slots,
        pair_host_starts=paired,
        segment_len=4,
        seat_choices=(4,),
        seat_probs=(1.0,),
    )
    # The final dispatch can leave a partial segment that crosses the update boundary.
    from collections import defaultdict

    next_step = defaultdict(int)
    with GlobalPPOEnvPool(config, actor.tok) as pool:
        for update in (1, 2):
            target = 2 * slots * config.segment_len
            items, info = pool.collect_rollout(actor, values, target_steps=target, gen_update=update)
            assert len(items) >= target
            assert info["group_wait_s"] >= 0
            assert all(x.frame.legal[x.action] and np.isfinite(x.advantage) for x in items)
            assert {x.ep_key[:2] for x in items} == {(w, s) for w in range(2) for s in range(slots)}
            for x in items:
                assert x.step_in_ep == next_step[x.ep_key]
                next_step[x.ep_key] += 1
                # With two workers, the first gets one extra dispatch after the
                # second worker completes its first segment of four steps.
                first_round_steps = 5 if x.ep_key[0] == 0 else 4
                assert x.gen_update == (1 if x.step_in_ep < first_round_steps else 2)


def test_telemetry_records_one_phase(monkeypatch):
    from spire_coop.runtime import gpu_telemetry as gt

    with gt.GpuTelemetry(0, None) as disabled:
        assert disabled.drain() == {}
    monitor = gt.GpuTelemetry(1, "GPU-test")

    def sample(cmd, **kw):
        assert "--id=GPU-test" in cmd
        monitor._stop.set()
        return SimpleNamespace(stdout="95, 355.5, 21514")

    monkeypatch.setattr(gt.subprocess, "run", sample)
    monitor._poll()
    assert monitor.drain() == dict(samples=1, util=95, watts=355.5, peak_mib=21514)
    assert monitor.drain() == {"samples": 0}


@pytest.mark.parametrize("eps", [0.0, 0.05])
def test_rollout_sampler_preserves_distribution(eps):
    from spire_coop.multiplayer.rl.ppo_pool import sample_actions_logp_and_maxp

    z = torch.tensor([[1.0, -torch.inf, 0.7], [-0.5, 1.0, 2.0]])
    temp = torch.tensor([0.2, 0.4])
    actions, logp, maxp = sample_actions_logp_and_maxp(z, temp=temp, eps=torch.full((2,), eps))
    legal = torch.isfinite(z)
    expected = (1 - eps) * torch.softmax(z / temp[:, None], -1) + eps * legal / legal.sum(-1, keepdim=True)
    torch.testing.assert_close(maxp, expected.max(-1).values)
    torch.testing.assert_close(logp, expected[torch.arange(2), actions].log())
