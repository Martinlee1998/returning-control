"""Post-consultation development triplets with the minimally changed v2 interface."""
import fcntl
import argparse
import json
import math
import re
import sqlite3
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from scripts.revision_20261130.interactive.v3_study import (
    BASE, ROOT, PREFIX, HORIZON, WINDOW, BURST, Worker, ModelCalls, Episode,
    roster, store_new, run_chunk,
)
from scripts.revision_20261130.interactive.v4_qualify import WORK, SYSTEM, messages

class Calls(ModelCalls):
    @staticmethod
    def parse(receipt,n):
        raw=(receipt.get("raw_text") or "").strip()
        if raw.startswith("```"):
            raw=re.sub(r"^```(?:json)?\s*","",raw)
            raw=re.sub(r"\s*```$","",raw)
        try:
            choice=json.loads(raw)["choice"]
            assert type(choice) is int and 0<=choice<n
        except (ValueError,KeyError,TypeError,AssertionError):
            receipt["parse_error"]="invalid_json_choice"
        else:
            receipt["choice"]=choice
        return receipt

class NativeEpisode(Episode):
    def request(self):
        menu=self.st["admissible_commands"]
        return dict(n=len(menu),messages=messages(self.initial,self.trace,self.st["observation"],menu),
                    tag=f"{self.task['id']}_{self.arm}_{len(self.trace)}")

    def uncertainty(self,result):
        scores=result["choice_token_logprobs"]
        return 1-math.exp(sum(scores)/len(scores))

    def act(self,role,ident,result):
        if result.get("parse_error") and result["status"]=="ok":
            result={**result,"status":"invalid_json_choice"}
        return super().act(role,ident,result)

class PlanEpisode(NativeEpisode):
    def __init__(self,*args,gate,**kwargs):
        super().__init__(*args,**kwargs)
        self.gate=gate

    def handback_signal(self,result,repeated):
        from scripts.revision_20261130.interactive.plan_gate import plan_score
        value=plan_score(result)
        if value is None:
            return None
        return {"score":value,"metric":"first32_prechoice_nats","repeat":repeated}

    def reentry_trigger(self,signal):
        return signal["repeat"] or signal["score"]>=self.gate

    def act(self,role,ident,result):
        # A complete valid indexed action remains executable if EOS fell just beyond
        # the cap. The original provider/generation finish reason stays on its receipt.
        if result["status"]=="length" and type(result.get("choice")) is int and not result.get("parse_error"):
            result={**result,"status":"ok"}
        return super().act(role,ident,result)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--finish-numeric-choice",action="store_true")
    parser.add_argument("--window",choices=[8,12,40],type=int,default=8)
    parser.add_argument("--vllm",action="store_true")
    parser.add_argument("--retry-infrastructure",action="store_true")
    parser.add_argument("--plan-score",action="store_true")
    args=parser.parse_args()
    finish_numeric=args.finish_numeric_choice
    work=BASE/"development_v5" if finish_numeric else WORK
    if args.vllm:
        assert finish_numeric
        work=BASE/"development_v5_vllm"
    window=args.window
    out=work/("branches" if window==WINDOW else f"branches_window{window}")
    gate=None
    if args.plan_score:
        assert args.vllm
        gate=json.loads((work/"PLAN_GATE.json").read_text())
        out=work/f"branches_plan_window{window}"
    out.mkdir(parents=True,exist_ok=True)
    tasks=roster("branches")
    arms=["reference","permanent","reentry"]
    protocol=dict(stage="development_only",tasks=tasks,arms=arms,system=SYSTEM,source="v2",
        horizon=HORIZON,window=window,reentry_burst_max=BURST,receiver_cap=768,expert_cap=256,
        ranking="1 - exp(mean(raw model log probability of selected index digits)); geometric mean accounts for index length",
        entry="earliest repeated observation/action or uncertainty >= .20 from action 3, mandatory at action 8",
        reentry="one burst after at least one receiver action; first repeat or uncertainty >= .20 within window",
        first_expert_terminal="entered, no return opportunity",native_success="TextWorld won",
        missing_handback_score="policy-format or capped probe failure retains the entire reference continuation on all arms; infrastructure remains pending",
        max_input_bytes=12000,max_paid_calls_all_v4_dev=1100,peak_reservation_usd=4.34016)
    if finish_numeric:
        protocol.update(decoder="v5 singleton-compatible HF; 768 natural greedy tokens; constrained index only on exhausted incomplete plan",
                        max_paid_calls_all_v5_dev=1100)
    if args.vllm:
        protocol.update(decoder="v5 vLLM 0.34.0 BF16, FlashAttention, original numeric prompt/greedy, 768-token conditional finish",
                        backend_comparison="runtime_benchmark/BENCHMARK_ROSTER.json",
                        scheduling="cohorts of six complete paired triplets")
    if args.plan_score:
        protocol.update(ranking=gate["score"],entry=protocol["entry"]+" (original choice-digit uncertainty)",
            reentry=gate["gate"],reentry_threshold=gate["threshold"],gate_source="PLAN_GATE.json")
    frozen=out/"DESIGN.json"
    if frozen.exists():
        assert json.loads(frozen.read_text())==protocol
    else:
        store_new(frozen,protocol)
    launch=work/("launch-"+uuid.uuid4().hex)
    launch.mkdir()
    with (BASE/"gpu.lock").open("a") as lock,ThreadPoolExecutor(max_workers=6) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX)
        elsewhere=0
        for path in BASE.glob("development_v*/physical.sqlite"):
            if path.parent in (work,BASE/"development_v3"):
                continue
            with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as older:
                accounted=older.execute("SELECT count(*) FROM calls WHERE role='expert'").fetchone()[0]
                if path.parent.name=="development_v5_expert_control" and len(list((path.parent/"expert").glob("*.json")))<18:
                    accounted=max(accounted,720)
                elsewhere+=accounted
        models=Calls(launch,work,"vllm_worker" if args.vllm else "v4_gpu",expert_cap=256,max_paid_calls=1100-elsewhere,
                     gpu_options=("--finish-numeric-choice",) if finish_numeric and not args.vllm else (),
                     gpu_python=ROOT/".venv-interactive-vllm/bin/python" if args.vllm else None,
                     continuous=args.vllm,retry_infrastructure=args.retry_infrastructure)
        models.pool=pool
        slots=[]
        try:
            for _ in range(18 if args.vllm else 6):
                slots.append(Worker([sys.executable,"-u","-m",PREFIX+"v3_native"],launch/"native.stderr"))
            # Finish complete triplets in small cohorts. All 18 preassigned tasks stay in scope.
            for i in range(0,len(tasks),6):
                cohort=tasks[i:i+6]
                arm_batches=[arms] if args.vllm else [[arm] for arm in arms]
                for arm_batch in arm_batches:
                    pending=[(r,arm) for r in cohort for arm in arm_batch
                             if not (out/arm/(r["id"]+".json")).exists()]
                    eps=[PlanEpisode(r,arm,launch,slot,window=window,gate=gate["threshold"])
                         if gate else NativeEpisode(r,arm,launch,slot,window=window)
                         for (r,arm),slot in zip(pending,slots)]
                    run_chunk(eps,models)
                    incomplete=[]
                    for e in eps:
                        packed=e.pack()
                        if packed["execution_status"]=="pending_infrastructure":
                            incomplete.append((e.task["id"],e.arm,e.error))
                            store_new(launch/"pending"/e.arm/(e.task["id"]+".json"),packed)
                        else:
                            store_new(out/e.arm/(e.task["id"]+".json"),packed)
                    print(time.strftime("%FT%T"),i,arm_batch,[(e.task["id"],e.arm,len(e.trace),
                         e.st["native_won"],e.error) for e in eps],flush=True)
                    if incomplete:
                        raise RuntimeError(f"pending infrastructure; unfinished frozen rows retained: {incomplete}")
                release=work/"REQUEST_GPU_RELEASE"
                if release.exists():
                    release.rename(launch/"RELEASE_REQUEST_ACKNOWLEDGED")
                    print("GPU release after durable complete cohort; next run resumes remaining frozen tasks.",flush=True)
                    break
        finally:
            for slot in slots:
                slot.close()
            models.gpu.close()
            models.db.close()

if __name__=="__main__":
    main()
