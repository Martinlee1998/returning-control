# Native scoring source check

The current collector (`v3_native.py`) starts TextWorld directly, with the upstream `AlfredDemangler(shuffle=False)`. It copies `native_won` from `bool(st.won)`, reward from the environment return value, and `native_done` from `done`. Neither a model's text nor a proxy progress count supplies these values. The independent replay (`formal_validate.py`) checks the same native observations, menus, rewards, terminal flags and wins after each recorded legal action.

The imported project helper `scripts/natural_native_20261110/native.py` replaces only FastDownward library loading/closing: it keeps one C++ library resident and calls its cleanup routine between environments. It does not replace a goal, reward or success predicate. The older `Native` wrapper defined in that module is not instantiated by this study's worker or verifier; its horizon handling is therefore not the new study's scoring path. Each worker runs one TextWorld instance in its own process.

This is a source-path inspection, not a second experiment or a claim that model outputs define correctness. The upstream native simulator and task files are separate dependencies from the portable numerical replay.
