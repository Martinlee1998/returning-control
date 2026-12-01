"""Single-change v2 replication; identical singleton greedy decoding, only cap 256 -> 768."""
import fcntl
import json
from pathlib import Path
import sys
import time
import uuid

from scripts.revision_20261130.interactive.llm_pilot_v2 import SYSTEM
from scripts.revision_20261130.interactive.v3_study import BASE, ROOT, PREFIX, Worker, roster, store_new

WORK=BASE/"development_v4"

def messages(initial,history,obs,menu):
    public={"initial_observation":initial,"history":[{"action":s["action"],"observation":s["observation"]} for s in history],
            "current_observation":obs,"current_menu":{str(i):a for i,a in enumerate(menu)},
            "your_task":initial.split("Your task is to:")[-1].strip()}
    return [{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps(public)}]

def main():
    finish_numeric="--finish-numeric-choice" in sys.argv[1:]
    work=BASE/"development_v5" if finish_numeric else WORK
    out=work/"interface"
    out.mkdir(parents=True,exist_ok=True)
    tasks=roster("interface")
    design=dict(stage="six_old_development_tasks",tasks=tasks,reference_version="v2",system=SYSTEM,
                receiver="Qwen3-4B-instruct-2507 BF16 greedy singleton batch",receiver_cap=768,
                original_cap=256,horizon=40,max_serialized_input_bytes=12000,
                expert="unchanged exact v2 receipts; no new paid call",score="native TextWorld won",
                logprob="passive full-vocabulary log-probability per generated choice digit")
    if finish_numeric:
        design.update(numeric_finish="only after 768-token truncation with no valid choice; close partial plan and greedily decode menu index",
                      reuse="same singleton model, v4 full messages and all 768-capped first-stage tokens")
    frozen=out/"DESIGN.json"
    if frozen.exists():
        assert json.loads(frozen.read_text())==design
    else:
        store_new(frozen,design)
    launch=work/("launch-"+uuid.uuid4().hex)
    launch.mkdir()
    with (BASE/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu_command=[str(ROOT/".venv-semantic-qlora/bin/python"),"-u","-m",PREFIX+"v4_gpu",str(launch/"loader")]
        if finish_numeric:
            gpu_command.append("--finish-numeric-choice")
        gpu=Worker(gpu_command,launch/"gpu.stderr")
        native=Worker([sys.executable,"-u","-m",PREFIX+"v3_native"],launch/"native.stderr")
        try:
            for task in tasks:
                final=out/"base"/(task["id"]+".json")
                if final.exists():
                    continue
                st=native.send({"path":str(BASE/"assets"/task["game_id"])})
                initial=st["observation"]
                history,receipts=[],[]
                error=None
                while not (st["native_won"] or st["native_done"]) and len(history)<40 and not error:
                    menu=st["admissible_commands"]
                    mm=messages(initial,history,st["observation"],menu)
                    if len(json.dumps(mm).encode())>12000:
                        error="input_byte_limit"
                        break
                    tag=f'{task["id"]}_{len(history):02}'
                    old=list(work.glob("launch-*/"+tag+".out.json"))
                    if old:
                        assert len(old)==1
                        old_request=old[0].with_name(tag+".in.json")
                        assert json.loads(old_request.read_text())==mm
                        batch=json.loads(old[0].read_text())
                        source=old[0]
                    else:
                        store_new(launch/(tag+".in.json"),mm)
                        query={"requests":[dict(messages=mm,n=len(menu))]}
                        origin=next((p for p in WORK.glob("launch-*/"+tag+".out.json")
                             if json.loads(p.with_name(tag+".in.json").read_text())==mm),None) if finish_numeric else None
                        if origin:
                            first=json.loads(origin.read_text())["results"][0]
                            if first.get("parse_error") and first["status"]=="length":
                                batch=gpu.send({**query,"cached_first_stage":first})
                            else:
                                batch=dict(results=[first],batch_size=1,seconds=0.,reused_first_stage=True)
                            batch["previous_physical_first_stage"]=str(origin.relative_to(BASE))
                        else:
                            batch=gpu.send(query)
                        source=launch/(tag+".out.json")
                        store_new(source,batch)
                    receipts.append(str(source.relative_to(work)))
                    r=batch["results"][0]
                    if "parse_error" in r or r["status"]!="ok":
                        error=r.get("parse_error",r["status"])
                        break
                    action=menu[r["choice"]]
                    st=native.send({"action":action})
                    history.append(dict(action=action,**st))
                store_new(final,dict(task=task,initial_observation=initial,trace=history,receipts=receipts,
                    error=error,native_won=st["native_won"],native_done=st["native_done"],
                    truncated=len(history)==40 and not st["native_won"]))
                print(time.strftime("%FT%T"),task["id"],len(history),st["native_won"],error,flush=True)
        finally:
            native.close()
            gpu.close()

if __name__=="__main__":
    main()
