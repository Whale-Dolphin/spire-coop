# Global B2 model card

## Intended use

Global B2 provides local advice and cooperative play for one to four seats in *Slay the Spire 2*. Use it with consenting players. It can make poor decisions, stall or misread changed game mechanics. Scores depend on the game build, catalog and team composition. Mega Crit Games owns the game and does not endorse this independent project.

## Lineage and architecture

Solo B2 is a shared six-character, 70.6M-parameter student trained with online distillation and PPO. Its six-layer SwiGLU Transformer encodes SpireHost observations. Global B2 extends that student with team features and scores legal host actions in one shared frame. Combat selection can choose the acting seat. Menu selection respects seat ownership and per-seat cycle history. The training path supports supervised search labels and out-of-combat targets, followed by PPO with a separate centralized critic. The critic and optimizer stay out of the inference file. A particular checkpoint's training stages must be verified against its run metadata.

## Evaluation

The README reports historical Ascension 10 results. Solo uses blind1000[200:400] for each of six characters. The 200-game multiplayer comparison there is for M1. No Global B2 win rate is asserted here. For a reproducible Global run, set SPIRE_HOST_CMD to your SpireHost executable and repeat the following with matching seat counts and panels from 1 through 4. Record the checkpoint hash, game build, panel subset and precision. Keep evaluation seeds out of training.

```sh
python scripts/eval_global.py --ckpt global-b2-bf16.pt --seats 2 --games 1000 --seed-file configs/panels/mp_eval_s2_n1000.json --out-dir outputs/eval-s2
```

## Files and credits

Use [SpireNet](https://github.com/YuuLuo/spirenet) by YuuLuo (MIT) to build SpireHost and generate host/vocab/vocab.json and catalog.json locally from a legally owned game. Install its Python package and set SPIRE_VOCAB and SPIRE_CATALOG to those files. They must be from the matching game build. Never redistribute either file or game binaries. See [NOTICE](../NOTICE) for upstream attribution.

Export with `python scripts/export_global_weights.py --checkpoint step.pt --output global-b2-bf16.pt`. The team_global_b2/1 file includes actor tensors, team feature flag, both configs and vocabulary hash. Older config-free files assume the standard B2 architecture. Verify SHA-256 against a trusted release before loading. Use only trusted training data and checkpoints.
