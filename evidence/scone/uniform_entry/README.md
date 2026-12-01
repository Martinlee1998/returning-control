# Uniform allocation of the first SCONE consultation

This check fixes the listener, consultant, source groups and original blocks. One eligible task per complete block receives the third-step consultation. The listener immediately completes the remaining instructions. Blocks with fewer than four tasks contribute their unaided outcomes. Each listener faces the same 5,877 tasks across all entry rules.

| Listener | Eligible recipients | Risk-based completions | Fixed-draw completions | Expected uniform completions | Risk gain per 1,000 tasks vs. expected uniform |
|---|---:|---:|---:|---:|---:|
| 181119 | 5,849 | 2,638 | 2,607 | 2,606.58 | 5.35 |
| 181120 | 5,831 | 2,668 | 2,641 | 2,640.17 | 4.74 |

Risk-based entry gained 31.42 and 27.83 completions over the exact expectation, respectively, compared with 31 and 27 over the fixed draw. On the designated 2,941-task deployment the corresponding gains over the exact expectation were 22.42 and 13.50. The equal-fit whole-pool average is 29.625 additional completions, or 5.04 per 1,000 tasks.

For an eligible recipient, the original listener lattice contains two executed continuations. Both finish without further expert help. They differ in whether the first-ranked or runner-up third action was taken. Applying the original 0.25-nat margin to the candidate pair selects the measured all-five outcome for that recipient. A block's uniform expectation is its total unaided completions plus the average recipient-specific change over eligible tasks. Each complete block incurs one deployed consultation under all three rules. Calls made to measure the alternative recipients are research costs.

`replay_entry.py` takes the study's `scone_numeric.json.gz` and the additional `tasks.json.gz` as positional arguments. It checks task and block identities, reconstructs both original rosters and their archived outcomes, applies the fixed score margin, and computes the uniform expectation with exact rational arithmetic. The full-pool report and the original target-half report use 5,877 and 2,941 tasks respectively. The reported central 95% range describes the lottery across the fixed tasks and listener. It comes from convolution of the independent blocks' outcome distributions.

The original projection used the six listener-specific lattices, decisions and block-outcome files. Cached expert scores could be reused only for an identical public context, candidate action and instruction. Each listener uses its own outcome branches. Its originally scored third decisions took precedence and were checked against the archived score gaps and selected outcomes. The original development-fit integration was independently reproduced at 2,634 expected completions.

Missing candidate scores were obtained with the offline Qwen3.5-9B NF4 scorer and batch size eight. The score receipts record the model, system prompt, inference code hash, counts and elapsed time. The run used the original one-thread OMP, OpenBLAS and MKL settings. The file `source_sha256.json` identifies the original listener-specific outcome and decision files.

The randomization changes the recipient of the first call only. The source archive contains all four measured suffix schedules for 2,541 and 2,590 eligible recipients, respectively. A uniform draw lands on these recipients in 43.49% and 44.49% of complete blocks in expectation. A fresh draw with permanent return or calibrated re-entry would require the later expert branches for newly selected tasks and a refitted cutoff. Those policies retain their published fixed-roster comparison.
