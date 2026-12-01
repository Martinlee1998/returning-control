# Native ALFWorld experiment sources

This directory contains the original acquisition, policy, and reporting code for the independent study with 64 fitting tasks, 800 calibration tasks and 800 evaluation tasks, including the two reset controls. For the runnable offline analysis of those records, use the [numerical replay](../../evidence/native_interactive/README.md).

## Source layout

- [`scripts/revision_20261130/interactive/`](scripts/revision_20261130/interactive/) follows the original module paths. It contains the gate, branch and reset policies, native TextWorld and vLLM workers, qualification, collection, and original reporting and verification code. The queue launches collection phases from this experiment directory in the original Linux setup.
- [`reporting_snapshot/`](reporting_snapshot/) is the source frozen at the start of population collection. It includes the later manifest variant that saves the final freeze receipt. [`reporting_update/`](reporting_update/) contains the report variant that bounds the physical request ledger at the primary study's original endpoint. These snapshot directories hold source for inspection. Their modules originally lived under `scripts/revision_20261130/interactive/`.
- [`scripts/ircot_control_20261031/models.py`](scripts/ircot_control_20261031/models.py) records the earlier backend. The other `scripts/` dependencies preserve the study's module paths. They include the public message and response parser fragments, the historical RPC class, the FastDownward resident-library shim and the DeepSeek client constructor.
- The [collection protocol](../../evidence/native_interactive/CURRENT_PROTOCOL.md), [original freeze receipt](../../evidence/native_interactive/FINAL_FROZEN.json) and [reset protocol](../../evidence/native_interactive/reset_controls/RESET_CONTROLS_PROTOCOL.md) sit alongside the evidence. Archive names in those records refer to the original snapshots. The release expands the source into plain files.

## Original runtime and inputs

The collector used ALFWorld and upstream TextWorld for legal actions, transition and success labels, with a resident FastDownward library. The Linux launchers used separate native and GPU Python environments. The GPU worker used Qwen3-4B-Instruct-2507 weights and the vLLM backend documented in the collection protocol. The expert role used DeepSeek Flash. Its constructor reads the externally supplied `DEEPSEEK_API_KEY`; the offline replay has no provider dependency.

Fresh acquisition also requires the original ALFWorld game files, development task designs, frozen runtime configuration and model weights. The compact task rows distributed in this repository support numerical replay, while the original collectors read the native experiment files and write a physical request ledger. The original environments, weights, unprojected trajectories and physical request database are outside this release.

Upstream projects include [ALFWorld](https://github.com/alfworld/alfworld), [TextWorld](https://github.com/microsoft/TextWorld), [vLLM](https://github.com/vllm-project/vllm) and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
