# Ordering-condition structure audit

All results below are read from original native action histories and recorded endpoint labels. No scoring or labels changed. Counts are roster records; risk/uniform and the two listener fits overlap in tasks.

| Fit | Entry | Domain | All-five reference + none successes | Same fourth action/history | Different action | Final-world reference + none successes | Different action under final-world |
|---|---|---|---:|---:|---:|---:|---:|
| 181119 | risk | alchemy | 107 | 107 | 0 | 124 | 0 |
| 181119 | risk | scene | 113 | 113 | 0 | 170 | 4 |
| 181119 | risk | tangram | 193 | 193 | 0 | 210 | 1 |
| 181119 | risk | pooled | 413 | 413 | 0 | 504 | 5 |
| 181119 | uniform | alchemy | 160 | 160 | 0 | 170 | 0 |
| 181119 | uniform | scene | 206 | 206 | 0 | 271 | 2 |
| 181119 | uniform | tangram | 266 | 266 | 0 | 275 | 1 |
| 181119 | uniform | pooled | 632 | 632 | 0 | 716 | 3 |
| 181120 | risk | alchemy | 110 | 110 | 0 | 128 | 1 |
| 181120 | risk | scene | 113 | 113 | 0 | 164 | 3 |
| 181120 | risk | tangram | 201 | 201 | 0 | 210 | 0 |
| 181120 | risk | pooled | 424 | 424 | 0 | 502 | 4 |
| 181120 | uniform | alchemy | 164 | 164 | 0 | 179 | 1 |
| 181120 | uniform | scene | 195 | 195 | 0 | 273 | 2 |
| 181120 | uniform | tangram | 274 | 274 | 0 | 284 | 1 |
| 181120 | uniform | pooled | 633 | 633 | 0 | 736 | 4 |

In every all-five common-success record, the native fourth actions and their full histories coincide. With the same frozen listener and scoring inputs, fifth-only consultation therefore matches the continued-consultation reference in these records. The absence of the forbidden pattern here is structurally supported by the observed action identity, not evidence that an imperfect expert can never spoil an autonomous success.

All-five success requires both fourth worlds to equal the annotated world. If the correct reachable action is unique, action identity follows. However, this uniqueness must not be assumed universally: five original roster entries have distinct fourth actions and the same world, but none belongs to the all-five common-success subgroup. Their distinct histories are retained in the native records.

Under the final-world-only endpoint, earlier errors may recover. Common-success records with different fourth actions occur 5/3/4/4 times across 181119 risk/uniform and 181120 risk/uniform. None has the forbidden outcome in this archive. That portion is an empirical result and does not follow from all-five trajectory correctness.

Machine-readable counts and exceptional histories are in `ordering_structure.json`. The local verifier cross-checks them against the compact native action identity annotations and endpoint projection. Run `python -B evidence/restart_stress/verify_ordering.py` from the repository root.
