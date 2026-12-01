# Archived secondary measurements

The main numerical companion replays the factorial experiment from individual task and branch records. This folder preserves selected fields from the authors' original aggregate outputs for twelve measurement groups. Each group names its project-relative source JSON. The script below reads the distributed records without loading a model or rerunning a simulator.

~~~sh
python -B evidence/secondary/read.py
python -B evidence/secondary/read.py warmed_scoring
~~~

| Receipt | Measurement |
|---|---|
| `listener_set_sensitivity` | Development and evaluation listener sets reported separately on the same blocks. |
| `warmed_scoring` | Time, scored input tokens, calls and forward batches in the 288-task–listener timing sample. |
| `uniform_draw` | Random selection integrated over eligible members of each block on the development listener. |
| `entry_forests` | Intervention-value, failure and runner-up rankings on the project-trained seed-1 listener. |
| `smaller_scorer` | Completed tasks under 4B and 9B coverage policies and the observed batching ratios. |
| `direct_choice` | Direct 9B selection versus inverse instruction scoring, within the same risk-selected blocks. |
| `published_listener_rankings` | Three rankings and two return policies for the ten-member reproduction trained with the published implementation. |
| `published_offline_search` | Greedy and online execution, offline beam and pragmatic reranking on identical official test tasks. |
| `fixed_schedules_and_stepwise` | Outcome-informed fixed mixtures and the separately calibrated two-step controller. |
| `source_domain_transfer`, `percentile_transfer` | Cutoffs fitted on other domains, with and without percentile rescaling. |
| `responsive_instructions` | A responding teacher and the four possible later consultation schedules. |

Counts such as `hits` follow the metric order stored by the original program. In the cited entry and ensemble tables the first count denotes all five intended states. The aggregate file can be opened with standard gzip and JSON utilities.
