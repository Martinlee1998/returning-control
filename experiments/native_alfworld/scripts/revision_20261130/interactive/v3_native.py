"""One resident TextWorld instance per process because the native library is global."""
import json
import sys
import traceback

import scripts.natural_native_20261110.native
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

env = None
for line in sys.stdin:
    try:
        req = json.loads(line)
        if "path" in req:
            if env:
                env.close()
            env = textworld.start(req["path"], request_infos=textworld.EnvInfos(
                won=True, admissible_commands=True), wrappers=[AlfredDemangler(shuffle=False)])
            st, reward, done = env.reset(), 0, False
        else:
            assert req["action"] in st.admissible_commands
            st, reward, done = env.step(req["action"])
        result = dict(ok=True, observation=st.feedback, admissible_commands=sorted(st.admissible_commands),
                      native_won=bool(st.won), native_reward=float(reward), native_done=bool(done))
    except Exception:
        result = {"ok": False, "error": traceback.format_exc()}
    print("@@" + json.dumps(result), flush=True)
if env:
    env.close()
