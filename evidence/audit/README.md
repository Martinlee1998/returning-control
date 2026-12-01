# Provenance and endpoint audit

The margin panel records the archived official-test task ID, domain, eligibility for the earlier top-quarter panel, expert score gap and both observed suffix and terminal outcomes. The replay reconstructs all nine margin candidates and the four-candidate sensitivity. The old-ID mapping connects the legacy task names to the original canonical identifiers.

The compressed source signatures record the canonical ID, numerical ID, normalized instruction and state sequence hashes and connected component hash of each primary TRAIN and official TEST task. The projection checks the twelve pinned input hashes and original TRAIN assignments. The local replay reconstructs intersections from these signatures and checks the full assignment file against the per-domain digests. To regenerate the signatures with the pinned public inputs, run the following from the repository root.

~~~sh
python -B evidence/audit/project_source_signatures.py path/to/rlong --output signatures.json.gz
~~~

The strict endpoint projection preserves paired ordinary and action-executed all-five labels, native terminal labels and the executed-step counts for unaided paths. The replay checks all ordinary and strict all-five labels against each other and the compact ledger. It recomputes the labels of recorded boundary cases directly from their saved per-step hit and execution masks. Native simulator and listener execution were audited in the original project environment. The local program coverage check uses the archived location model and the two household task lists.
