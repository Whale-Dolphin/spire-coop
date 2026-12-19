import torch

from spire_coop.evaluation import global_eval
from spire_coop.mod_bridge.device import resolve_inference_device
from spire_coop.mod_bridge.global_backend import GlobalB2PolicyBackend
from spire_coop.models.export_global_weights import export_checkpoint
from spire_coop.models.global_policy import GlobalPolicy
from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig
from spire_coop.models.team_features import attach_team_features
from spire_coop.multiplayer import global_ppo, global_sft
from spire_coop.multiplayer.env.env_adapter import SyntheticMpEnv
from spire_coop.multiplayer.env.global_ppo_env import collect_global_excluded_seeds


def test_global_forward_and_reload(vocab, catalog, tok, spire_vocab_dir, tmp_path):
    cfg = StudentConfig(
        dim=64, n_layers=2, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32
    )
    net = SpireToE2EStudent(tok.layout, catalog, cfg)
    attach_team_features(net, tok.layout)
    source = tmp_path / "actor.pt"
    torch.save(
        dict(
            format="team_global_b2/1",
            state_dict=net.state_dict(),
            vocab_hash=int(vocab.hash),
            student_config=cfg.to_dict(),
        ),
        source,
    )
    actor = GlobalPolicy("cpu", source)
    actor.begin_episode(2)
    obs = SyntheticMpEnv(vocab, max_steps=10).reset(
        seed=777, characters=(int(vocab["character"].index["IRONCLAD"]),) * 2
    )
    frame = actor.encode(obs.team_frame)
    critic = global_ppo.build_global_critic(actor, init_ckpt=source)
    for packed in (False, True):
        batch, meta = actor.collate([frame], use_packed=packed)
        logits = actor.logits_from_batch(batch, meta, use_packed=packed)
        assert torch.isfinite(logits[batch["act_mask"]]).all()
        result = global_ppo.forward_global_critic(
            critic, batch, meta, torch.tensor([2]), torch.tensor([0]), use_packed=packed
        )
        assert torch.isfinite(result.value).all() and result.value_logits.shape == (1, 51)
        assert logits.shape == batch["act_mask"].shape
    ce, _ = global_sft.objective_from_tensors(logits, logits.detach(), "full")
    ones = torch.ones(1)
    mask = ones.bool()
    actions = logits.argmax(1)
    losses = global_ppo.compute_global_ppo_loss(
        logits,
        result,
        actions=actions,
        logp_old=logits.detach().log_softmax(-1).gather(1, actions[:, None]).flatten(),
        advantages=ones,
        returns=ones,
        values_old=result.value.detach(),
        win_target=ones,
        win_mask=mask,
        is_combat=mask,
        pol_mask=mask,
        val_mask=mask,
        behavior_temp=ones,
        behavior_eps=ones * 0,
        sample_weights=ones,
        hl_gauss_edges=critic.val_edges,
    )
    total = ce + losses.actor_loss + losses.critic_loss
    assert torch.isfinite(total)
    total.backward()
    for model in (actor.net, critic):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
    assert global_sft.build_infer_ckpt(actor, 1)["team_features"]
    ppo = tmp_path / "ppo.pt"
    global_ppo.save_global_infer_ckpt(ppo, actor.net.state_dict(), actor=actor, step=1)
    exported = tmp_path / "export.pt"
    export_checkpoint(ppo, exported)
    backend = GlobalB2PolicyBackend.from_checkpoint(
        exported, spire_vocab_dir, device=resolve_inference_device("cpu")
    )
    assert backend.model_format == "team_global_b2/1"
    assert len(collect_global_excluded_seeds()) >= 4000
    assert len(global_eval.make_seeds(2, 2, None)) == 2
