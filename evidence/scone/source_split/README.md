# Reconstructing the SCONE source split

With Python 3.8 or later, run these commands from this directory. The first downloads the twelve public TSV files (about 10 MiB) and reconstructs the split. The second repeats the calculation offline and writes one assignment per original TRAIN row to a new file. If you already have the TSVs, pass their directory as the first argument and omit the download option. [SCONE dataset and license](https://nlp.stanford.edu/projects/scone/) · [Pinned TSV mirror](https://github.com/junzeye/neural-meaning-representation/tree/f0b5357bce8816c36c5219e34f4116497d1bcc55/rlong)

```sh
python verify_split.py rlong --download
python verify_split.py rlong --assignments train_assignments.tsv
```

The program verifies each input's SHA-256 and prints the domain totals. It checks all 11,198 TRAIN assignments against per-domain digests derived from the study's original manifests. The digest covers the sorted rows containing the domain, task ID, component ID, assignment, primary flag and connected official folds. With `--assignments`, readers can inspect every inclusion and exclusion. A fresh download from the pinned mirror and an offline run on the original research inputs produced byte-identical assignment files under Python 3.12.3. The 5,877 primary task and component IDs also matched the records in both listener evaluations. [Reference digests and counts](reference.json)

| Domain | Excluded TRAIN rows | Fit components / rows | Held components / rows | Primary tasks | Complete blocks / tail tasks |
|---|---:|---:|---:|---:|---:|
| Alchemy | 600 | 703 / 966 | 1,505 / 2,091 | 1,505 | 376 / 1 |
| Scene | 0 | 1,110 / 1,110 | 2,242 / 2,242 | 2,242 | 560 / 2 |
| Tangrams | 477 | 1,004 / 1,192 | 2,130 / 2,520 | 2,130 | 532 / 2 |
| Total | 1,077 | 2,817 / 3,268 | 5,877 / 6,853 | 5,877 | 1,468 / 5 |

Within each domain, records are linked by numerical source ID, exact complete five-instruction or six-state sequences, or matching paired instruction and state sequences. An original short annotation can also match an exact contiguous window in a longer record. Whitespace is normalized and case is preserved. A component touching official DEV or TEST is excluded in full. Of the 204 excluded Tangrams components, 44 touched DEV only, 144 touched TEST only and 16 touched both. Among the remaining TRAIN components, a SHA-256 hash modulo three assigns one residue to fitting and two to evaluation. A second hash picks one representative per evaluation component.

Across fit and primary records in the same domain, 4,851 representatives repeat at least one individual instruction and 206 repeat an instruction together with both surrounding states. Each count includes a representative once whenever any position matches any fit position. None shares its entire five-instruction sequence or six-state sequence with a fit record.

## Listener checkpoints

The six evaluation listeners trained from fresh weights using the fit rows above. Each used bidirectional instruction encoding, attention, a factored multihead contextual action layer, actions fed to the decoder, Adam, and a vocabulary of fit tokens occurring more than once. The training seed was supplied to both DyNet and the training procedure. The trainer evaluated official DEV after every epoch and retained the first maximum of terminal-state accuracy. Its test-file placeholder duplicated DEV. The compact CSV gives the observed best epochs, scores, checkpoint hashes and domain-specific settings. The encoder and decoder state dimensions were equal. The CSV summarizes the training receipts; the split verifier needs only the public TSVs. [Checkpoint selections](checkpoints.csv) · [Upstream training script at the source commit](https://github.com/dpfried/pragmatic-instructions/blob/451aef8cd2d23acede408b547e58e478f1785acd/train_follower.sh)

The separate official-TEST controls used locally trained reproductions on the full official TRAIN partition. The single-listener control used seed 1. The ten-member reproduction used listener seeds 1–10 in each domain and, for offline pragmatic reranking, ten speakers per domain. The speakers trained for 15 epochs with checkpoint selection by DEV BLEU. [Original listener and speaker implementation](https://github.com/dpfried/pragmatic-instructions/tree/451aef8cd2d23acede408b547e58e478f1785acd)
