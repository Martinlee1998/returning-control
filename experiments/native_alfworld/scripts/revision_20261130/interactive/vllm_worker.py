"""Persistent vLLM receiver with the same original numeric prompt and bounded fallback."""
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",VLLM_NO_USAGE_STATS="1",
                  TOKENIZERS_PARALLELISM="false",CC=str(Path(__file__).with_name("vllm_cc.sh").resolve()))
from transformers import AutoTokenizer
from vllm import LLM,SamplingParams
from scripts.revision_20261130.interactive.runtime_benchmark import WEIGHTS,read_choice

def main():
    loader=Path(sys.argv[1])
    loader.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(WEIGHTS),local_files_only=True)
    settings=dict(model=str(WEIGHTS),dtype="bfloat16",max_model_len=8192,max_num_seqs=16,
        max_num_batched_tokens=1024,gpu_memory_utilization=.77,enforce_eager=True,
        generation_config="vllm",enable_prefix_caching=True,max_logprobs=1,trust_remote_code=False,
        logprobs_mode="raw_logprobs")
    start=time.perf_counter()
    model=LLM(**settings)
    (loader/"LOAD.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,settings=settings))+"\n")
    params=SamplingParams(temperature=0,max_tokens=768,logprobs=1,stop_token_ids=[tok.eos_token_id])
    special=set(tok.all_special_ids)
    digit_tokens={ch:tok(ch,add_special_tokens=False)["input_ids"] for ch in "0123456789}"}
    assert all(len(ids)==1 for ids in digit_tokens.values())

    def encode(messages):
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(text,add_special_tokens=False,truncation=False)["input_ids"]

    def infer(requests):
        begin=time.perf_counter()
        contexts=[encode(req["messages"]) for req in requests]
        assert all(len(v)+768<=8192 for v in contexts),"model context capacity insufficient; never truncate"
        outputs=model.generate([dict(prompt_token_ids=v) for v in contexts],params,use_tqdm=False)
        results=[]
        unfinished=[]
        for i,(context,row,req) in enumerate(zip(contexts,outputs,requests,strict=True)):
            assert row.prompt_token_ids==context
            out=row.outputs[0]
            ids=list(out.token_ids)
            probabilities=[lp[t].logprob for t,lp in zip(ids,out.logprobs,strict=True)]
            status="ok" if out.finish_reason=="stop" else out.finish_reason
            r=dict(status=status,raw_text=out.text,prompt_tokens=len(context),generated_tokens=len(ids),
                   generated_ids=ids,generated_logprobs=probabilities,backend="vllm")
            choice=read_choice(out.text,req["n"])
            if choice is not None:
                match=list(re.finditer(r'"choice"\s*:\s*(\d+)',out.text))[-1]
                assert int(match.group(1))==choice
                offset=0
                start_byte=len(out.text[:match.start(1)].encode())
                positions=[]
                for j,tid in enumerate(ids):
                    if tid in special:
                        continue
                    piece=tok.convert_ids_to_tokens(tid)
                    if start_byte<=offset<start_byte+len(str(choice)):
                        positions.append(j)
                        assert piece.isascii() and piece.isdigit()
                    offset+=len(piece)
                assert len(positions)==len(str(choice))
                r.update(choice=choice,choice_token_positions=positions,
                         choice_token_logprobs=[probabilities[j] for j in positions])
            else:
                r["parse_error"]="invalid_json_choice"
                if status=="length":
                    fragment=re.sub(r'^\s*\{\s*"plan"\s*:\s*"','',out.text,count=1)
                    suffix='{"plan":'+json.dumps(fragment,ensure_ascii=False)+',"choice":'
                    unfinished.append(dict(i=i,context=context+tok(suffix,add_special_tokens=False)["input_ids"],
                                           digits="",steps=[],suffix=suffix))
            results.append(r)
        while unfinished:
            sp=[]
            for state in unfinished:
                digits=state["digits"]
                nums=[str(i) for i in range(requests[state["i"]]["n"])]
                legal={s[len(digits)] for s in nums if s.startswith(digits) and len(s)>len(digits)}
                if digits in nums:
                    legal.add("}")
                state["allowed"]=sorted((digit_tokens[s][0],s) for s in legal)
                sp.append(SamplingParams(temperature=0,max_tokens=1,logprobs=1,
                                         allowed_token_ids=[t for t,s in state["allowed"]]))
            forced=model.generate([dict(prompt_token_ids=s["context"]) for s in unfinished],sp,use_tqdm=False)
            next_round=[]
            for state,output in zip(unfinished,forced,strict=True):
                o=output.outputs[0]
                tid=o.token_ids[0]
                char=dict(state["allowed"])[tid]
                state["steps"].append(dict(token_id=tid,text=char,allowed=state["allowed"],
                                           unmasked_logprob=o.logprobs[0][tid].logprob))
                if char=="}":
                    r=results[state["i"]]
                    r["first_stage_error"]=r.pop("parse_error")
                    r.update(status="ok",first_stage_status="length",choice=int(state["digits"]),
                             choice_token_logprobs=[s["unmasked_logprob"] for s in state["steps"][:-1]],
                             numeric_decode=dict(assistant_prefix=state["suffix"],symbols=state["steps"],
                                                 additional_forwards=len(state["steps"])))
                else:
                    state["digits"]+=char
                    state["context"].append(tid)
                    next_round.append(state)
            unfinished=next_round
        return dict(results=results,batch_size=len(results),seconds=time.perf_counter()-begin)

    for line in sys.stdin:
        try:
            r={"ok":True,**infer(json.loads(line)["requests"])}
        except Exception:
            r={"ok":False,"error":traceback.format_exc()}
        print("@@"+json.dumps(r),flush=True)

if __name__=="__main__":
    main()
