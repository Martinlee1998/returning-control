"""Read-only retrospective conditional-risk replay of archived SCONE branches.

Only the calibration subset and its reference outcomes determine a cutoff.
All native branch success labels, task membership, and frozen rankings are inputs.
"""
import sys
sys.dont_write_bytecode = True
import argparse, gzip, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCONE = HERE.parent / 'scone'
sys.path[:0] = [str(SCONE), str(SCONE/'fair_rankers')]
from project import partition, read_gz, SEEDS
from evaluate import billing, make_masks, counts
from replay_splits import branch_arrays, ABSENT

FIELDS = ['n_success_cal','rank','cutoff_node_rank','calibration_calls','deployment_calls',
          'deployment_wins','deployment_reference','misses','rescues','full_calls','full_wins']

def summary(a):
    return {'fixed':dict(zip(FIELDS,a[0].tolist())),
            'mean':dict(zip(FIELDS,a[1:].mean(axis=0).tolist())),
            'rank_frequencies':{str(int(k)):int(v) for k,v in zip(*np.unique(a[1:,1],return_counts=True))},
            'n_s_min_max':[int(a[1:,0].min()),int(a[1:,0].max())],
            'conditional_realized_miss_fraction_mean':float(np.mean(np.divide(a[1:,7],a[1:,6],out=np.zeros(len(a)-1),where=a[1:,6]>0))),
            'conditional_realized_fraction_exceeds_alpha':float(np.mean(a[1:,7] > .005*a[1:,6]))}

def cell(rows, blocks, masks, policy, conditional, basecost, background, trainwins):
    nodes,hits,curves = branch_arrays(rows,blocks)
    onset,labels = curves[policy]
    ref = hits[:,3]
    out = np.zeros((len(masks),len(FIELDS)),dtype=np.int32)
    for start in range(0,len(masks),32):
        cal=masks[start:start+32]; target=~cal
        ns=(cal*ref).sum(axis=1)
        rank=((ns if conditional else cal.sum(axis=1))+1)//200
        # First-loss keys outside the reference-success population are excluded.
        selected=cal & ((ref==1)[None,:] if conditional else True)
        ordered=np.sort(np.where(selected,onset,ABSENT),axis=1)
        cut=np.where(rank>0,ordered[np.arange(len(cal)),np.maximum(rank-1,0)],-1)[:,None]
        fourth,fifth,success,_=counts(nodes,hits,policy,cut)
        ncall=((fourth.astype(int)+fifth)*target).sum(axis=1)
        wins=(success*target).sum(axis=1)
        misses=((ref>success)*target).sum(axis=1)
        gains=((ref<success)*target).sum(axis=1)
        reference=(ref*target).sum(axis=1)
        calcall=(cal*labels).sum(axis=1)
        assert np.all(misses <= ((onset<cut)*target).sum(axis=1))
        assert np.all(misses[rank==0]==0)
        assert np.all(wins==reference-misses+gains)
        out[start:start+len(cal)]=np.stack([ns,rank,cut[:,0],calcall,ncall,wins,reference,
            misses,gains,basecost+calcall+ncall,background+trainwins+ns+wins],axis=1)
    return out

def main(reps,outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    data=read_gz(SCONE/'scone_numeric.json.gz')
    rankings=read_gz(SCONE/'fair_rankers/rankings.json.gz')
    features=read_gz(SCONE/'fair_rankers/features.json.gz')
    blocks=sorted(r[2] for r in data['paths'][SEEDS[0]]['risk'])
    train,formal,deploy=partition(blocks)
    assert (len(train),len(formal),len(deploy))==(334,400,734)
    report={'protocol':'Frozen conditional_risk_protocol.md; no native labels modified',
            'repetitions':reps,'alpha':.005,'outputs':{},'patterns':{},'paired':{},'billing':{}}
    arrays={}
    for design in ('original_734_734','train334_cal400_target734'):
        allblocks=blocks if design.startswith('original') else sorted(formal+deploy)
        fixed=set(train+formal) if design.startswith('original') else set(formal)
        if design.startswith('original'):
            rng=np.random.default_rng(20261111083)
            masks=np.zeros((reps+1,len(allblocks)),dtype=bool)
            masks[0]=[b in fixed for b in allblocks]
            for mask in masks[1:]:mask[rng.choice(len(allblocks),734,replace=False)]=True
        else:masks=make_masks([allblocks.index(b) for b in formal],len(allblocks),reps)
        for seed in SEEDS:
            allrows=data['paths'][seed]['risk']; by={r[2]:r for r in allrows}
            chosen={(r[0],r[1]) for r in allrows}
            background=sum(r[4] for r in data['tasks'][seed] if (r[0],r[1]) not in chosen)
            bill=billing(features['fits'][seed],set(train))
            report['billing'][seed]=bill
            original=design.startswith('original')
            trainwins=0 if original else sum(by[b][5][3] for b in train)
            basecost=1468 if original else 1468+bill['training_extra_initial']+bill['training_later_calls']
            for candidate in (('raw',) if original else ('raw','failure','rescue')):
                rows=[]
                for b in allblocks:
                    row=by[b].copy()
                    if not original:row[3]=rankings['fits'][seed]['scores'][b][candidate]
                    rows.append(row)
                for conditional in (False,True):
                    mode='conditional' if conditional else 'marginal'
                    vals=[]
                    for policy in ('permanent','reentry'):
                        a=cell(rows,allblocks,masks,policy,conditional,basecost,background,trainwins)
                        key='/'.join([design,seed,candidate,mode,policy])
                        report['outputs'][key]=summary(a);arrays[key]=a;vals.append(a)
                    delta=np.stack([vals[0][:,9]-vals[1][:,9],vals[1][:,5]-vals[0][:,5]],axis=1)
                    key='/'.join([design,seed,candidate,mode])
                    report['paired'][key]={'fixed_calls_saved_wins_gained':delta[0].tolist(),
                        'mean_calls_saved_wins_gained':delta[1:].mean(axis=0).tolist(),
                        'mcse_calls_saved_wins_gained':(delta[1:].std(axis=0,ddof=1)/np.sqrt(reps)).tolist(),
                        'q10_median_q90':np.quantile(delta[1:],[.1,.5,.9],axis=0).tolist()}
        for seed in SEEDS:
            for entry in ('risk','uniform'):
                for domain in ('alchemy','scene','tangram','pooled'):
                    rows=[r for r in data['paths'][seed][entry] if domain=='pooled' or r[0]==domain]
                    patterns={format(i,'04b'):0 for i in range(16)}
                    for r in rows:patterns[''.join(map(str,r[5]))]+=1
                    bad=sum(r[5][0]==1 and r[5][2]==0 and r[5][3]==1 for r in rows)
                    report['patterns']['/'.join([seed,entry,domain])]={'n':len(rows),'order_none_four_five_both':patterns,'ordering_violation':bad}
    (outdir/'conditional_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(outdir/'conditional_draws.npz',**arrays)
    for key,item in report['outputs'].items():
        if '/conditional/' in key:
            f=item['fixed'];m=item['mean']
            print(key,'fixed ns/k/full/calls/wins/miss=',[f[k] for k in ('n_success_cal','rank','full_calls','deployment_calls','deployment_wins','misses')],
                  'mean=',[round(m[k],4) for k in ('n_success_cal','rank','full_calls','deployment_calls','deployment_wins','misses')],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=10000)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();main(args.reps,args.output)
