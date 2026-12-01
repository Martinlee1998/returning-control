# Numerical replay for the 736-task timed-handback development study

Run `python verify.py` with Python 3.10 or newer and NumPy. In the manuscript evidence layout the script locates the shared formal and pilot evidence automatically. In a different layout specify those locations explicitly.

```sh
python verify.py --formal PATH_TO_FORMAL_TASKS.jsonl.gz --pilot PATH_TO_96_TASK_PILOT
```

This is a development replay of 736 tasks in 65 rooms outside the historical trigger-fitting rooms. It uses 2,208 verified P2, R2 and P4 paths with 57,655 native actions. The study reused archived task identities and their earlier REF, P1 and R1 results. Native success uses the original TextWorld won flag within 40 actions.

## Numerical inputs

- `NATIVE_EVIDENCE.jsonl.gz` gives native outcomes and logical call counts, eligibility and room bands, and the prefix, diagnostic and branch receipt equivalences required for the acquisition bills. Each task has its own remapped receipt numbers. The verifier independently checks REF, P1 and R1 against the original formal compact table.
- `PUBLIC_FEATURES.jsonl.gz` contains the 41 numeric features at actual valid late checkpoints, in the order recorded by `HEADS.json`, plus public readiness markers. Missing checkpoints have null features. `PUBLIC_SCORES.jsonl.gz` contains the archived repeat/S and weighted-head scores. The verifier reconstructs the public-progress schedule and recomputes all 1,818 finite learned predictions.
- `HEADS.json` contains the frozen imputation, missingness flags, feature selection, scaling and logistic coefficients. `PILOT_FEATURES.jsonl.gz`, `PILOT_LABELS.jsonl.gz` and `PILOT_SCORES.jsonl.gz` keep the original pilot feature vectors, labels and weights, and fitted predictions separate. The verifier uses the shared 96-task pilot package to check the source outcomes, reached examples, stratum weights and preprocessing. It reconstructs the 252 archived pilot probabilities from the frozen coefficients.
- `TRAINING_FRAME.json` and `TRAINING_UNIONS.jsonl.gz` provide the 928 training-frame IDs and matching per-task acquisition receipt sets in the same order. The sets distinguish screening, original trigger fitting and each head's full or sufficient label-acquisition path. Source identities are used only to preserve within-task receipt overlap before remapping.
- `EXPECTED.json.gz` and `PERMANENT_MIXTURE.json` contain the comparison results. The verifier builds decisions and bills from scores, native outcomes and call records before comparing results.

The script reconstructs 90 policy/fold/risk cells and 450 acquisition accounts. It checks actual fold costs and the separate workload illustrations under full pairs, reference-first and marginal prefix-first acquisition, including late diagnostics paid on rejected handbacks. The risk denominators are the original 639 eligible tasks and 373 eligible reference wins. It also checks the raw family summaries, primary paired room intervals and leave-one-room-out results, and the permanent-mixture envelope with paired room resampling at all five workloads. The workload illustrations keep the observed rates and do not estimate the rank or search depth at a different calibration size.

All inputs are numerical evidence and benchmark task or room identifiers. No raw prompts, provider request IDs, physical SQLite databases, credentials or runtime environments are needed. Replaying the native environment, refitting the models and requesting new inference are outside this verifier.

The study protocol, frozen configuration, roster and room bands accompany the numerical inputs. Paths inside `CONFIG.json` describe the original research layout. `COLLECTION_RECEIPT.json` records actual acquisition and `INDEPENDENT_SUFFIX_AUDIT.json` summarizes the completed raw-path check. `INDEPENDENT_REVIEW.md` reports the independent numerical findings; its links have been adapted to this release. The compressed task and score inputs preserve the published roster and bands for replay.
