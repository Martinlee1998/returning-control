# Verified listener training details

Verified directly against the running server's original `external/fried_scone81/code/scone/follower.py` and installed DyNet 2.0.3 documentation on 2026-11-30.

- Optimizer: `dy.AdamTrainer(model)` (follower.py line 804), with installed defaults initial learning rate 0.001, beta1=0.9, beta2=0.999, epsilon=1e-8.
- Batch size: one complete training instance/trajectory. The loop renews the computation graph for each instance, calculates its sequence loss, calls `loss.backward()` then `optimizer.update()` before moving to the next instance. No gradient accumulation/minibatching is used.
- 25 epochs; original epoch bookkeeping `optimizer.update_epoch(1)` is retained. DEV is decoded after every epoch; a model is saved only if `acc_end_state` strictly exceeds all previous DEV scores, giving the first maximum on ties.
- Alchemy: encoder/decoder state 50, action embedding 50, attention 50, dropout 0.1.
- Scene: encoder/decoder state 100, action embedding 100, attention 100, dropout 0.1.
- Tangrams: encoder/decoder state 50, action embedding 50, attention 100, dropout 0.3.
- Bidirectional instruction encoder, attention, factored multihead contextual action layer, and actions fed to the decoder. Vocabulary uses fit tokens with count >1. Same source partition: fit rows 966/1110/1192; official DEV is used only for model selection; the test placeholder is a DEV duplicate, not official TEST.
- New initialization seeds 181121, 181122, 181123 are supplied to DyNet and the original training program. These supplement the two evaluation seeds 181119/181120. Scene uses the previously documented safe graph-boundary GC compatibility procedure, preserving the model and training objective.

This note reports actual implementation, not assumed modern-library defaults. No optimizer setting, dropout, batch size, scoring function or source data was changed for the new fits.
