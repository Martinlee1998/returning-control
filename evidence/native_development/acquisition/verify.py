"""Standard-library replay using the companion portable veto evidence."""
import argparse
from functools import lru_cache
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
roles=("base","expert")
P,R,V,F="permanent","reentry","veto_reentry","reference"


def load_lines(path):
    with gzip.open(path,"rt") as f:
        return {x["id"]:x for x in map(json.loads,f)}


def verify(evidence_dir):
    e=load_lines(evidence_dir/"evidence.jsonl.gz")
    features=load_lines(evidence_dir/"features.jsonl.gz")
    aux=load_lines(HERE/"scores_and_prefix_counts.jsonl.gz")
    assert len(e)==1664 and e.keys()==features.keys()==aux.keys()
    truth=json.load(gzip.open(HERE/"expected.json.gz","rt"))
    assert set(truth)=={"original","928_old","928_confidence_logistic","928_full_logistic","928_forest","800_veto"}
    own={"P/P":(P,P,P),"R/R":(R,R,R),"R/Pmask":(R,P,P),"R/Pscore":(R,P,R),"P/Rscore":(P,R,P),
         "V/Pmask":(V,P,P),"V/V":(V,V,V),"V/Pscore":(V,P,V),"P/Vscore":(P,V,P)}
    bare={i:({k:{(role,n) for role in roles for n in ids[role]}
                  for k,ids in x["unique_local_receipts"].items()}) for i,x in e.items()}
    veto={i:(R if x["burst_candidate"] and x["burst_candidate"]["score"]>0 else P) for i,x in features.items()}
    alt=lambda i,a: veto[i] if a==V else a
    won=lambda i,a:e[i]["native_wins"][alt(i,a)]
    def pair(i,a):
        return bare[i][F]|bare[i][alt(i,a)]
    def key(i,src,h):
        if src=="800_veto":return (features[i]["first_handback_scores"][h],)
        if src in ("original","928_old"):return tuple(aux[i]["score"]["old"])
        return tuple(aux[i]["score"][src[4:]][int(h==R)])
    @lru_cache(maxsize=None)
    def training(src,policy,schedule):
        executor,h,target=own[policy]
        uses_v=V in (executor,h,target)
        uses_gate=uses_v or R in (executor,target) or (src not in ("original","928_old") and h==R)
        total={r:0 for r in roles}
        for i,x in e.items():
            bill=set()
            if src=="original" and x["original_gate_fit"]:
                bill.update(bare[i][F])
                if schedule=="full_pairs":
                    bill.update(pair(i,P)|pair(i,R))
            elif src not in ("original","928_old"):
                training_id=(x["training_stage"]=="head" if src=="800_veto" else x["holdout_band"]=="train")
                if training_id:
                    bill.update(bare[i][F])
                    if schedule=="full_pairs" or (x["actionable"] and won(i,F)):
                        bill.update(pair(i,h))
            if uses_v:bill.update(bare[i]["veto_training"])
            if uses_gate:bill.update(bare[i]["old_trigger_fit"])
            for role,_ in bill:total[role]+=1
        return total
    cells,accounts=0,0
    for src,expected in truth.items():
        for cell in expected:
            band,cond,name=cell["band"],cell["conditional"],cell["policy"]
            execute,head,target=own[name]
            if src=="original":
                cal=[i for i in e if aux[i]["original_role"]=="calibration"]
                assess=[i for i in e if aux[i]["original_role"]=="evaluation"]
            else:
                cal=[i for i,x in e.items() if x["holdout_band"]!="train" and int(x["holdout_band"])!=band]
                assess=[i for i,x in e.items() if x["holdout_band"]!="train" and int(x["holdout_band"])==band]
            ordered=sorted((i for i in cal if e[i]["actionable"]),key=lambda i:(key(i,src,head),i))
            n=sum(won(i,F) for i in ordered) if cond else len(ordered)
            rank=(n+1)//200
            for schedule,target_data in cell["schedules"].items():
                visited=set(); tested=set(); losses=0; threshold=None
                if rank:
                    for i in ordered:
                        visited.add(i)
                        if won(i,F):
                            tested.add(i)
                            if not won(i,target):
                                losses+=1
                                if losses==rank:
                                    threshold=key(i,src,head)
                                    break
                cal_calls=dict.fromkeys(roles,0)
                for i in cal:
                    if schedule=="prefix_first" and i not in visited:
                        for j,r in enumerate(roles):cal_calls[r]+=aux[i]["prefix"][j]
                    else:
                        bought=pair(i,target) if i in tested or schedule=="full_pairs" else bare[i][F]
                        for role,_ in bought:cal_calls[role]+=1
                deployed={r:0 for r in roles}; adm=wins=0
                for i in assess:
                    ok=bool(rank and e[i]["actionable"] and (threshold is None or key(i,src,head)<threshold))
                    arm=alt(i,execute) if ok else F; adm+=ok; wins+=e[i]["native_wins"][arm]
                    for r in roles:deployed[r]+=e[i]["logical_calls"][arm].get(r,0)
                fitted=training(src,name,schedule)
                gold=target_data["calibration"]
                assert gold["n"]==n and gold["rank"]==rank and gold["calls"]==cal_calls
                assert gold["cutoff"]==(list(threshold) if threshold else "positive infinity" if rank else "keep REF")
                assert gold["inspected_alternatives"]==(len(cal) if schedule=="full_pairs" else len(tested))
                assert gold["inspected_ref_suffix"]==(len(visited) if schedule=="prefix_first" else len(cal))
                assert gold["actual_loss_count_inspected"]==losses
                assert target_data["training"]==fitted and target_data["deployment"]==dict(admit=adm,wins=wins,calls=deployed)
                for r in roles:
                    assert target_data["actual_complete"][r]==fitted[r]+cal_calls[r]+deployed[r]
                    for count,projected in target_data["projected_complete"].items():
                        assert abs(projected[r]-(fitted[r]+800*cal_calls[r]/len(cal)+int(count)*deployed[r]/len(assess)))<1e-8
                accounts+=1
            cells+=1
    assert cells==184 and accounts==460
    return dict(policy_fold_risk_cells=cells,collection_accounts=accounts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--veto-evidence",type=Path,default=HERE.parent/"burst_veto")
    args=parser.parse_args()
    print(json.dumps(verify(args.veto_evidence.resolve())))
