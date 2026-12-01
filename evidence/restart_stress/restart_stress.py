"""Simulated restart-only action substitution; original native files are inputs."""
import argparse,sys,json,gzip
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.dont_write_bytecode=True
SCONE=HERE.parent/'scone'
sys.path[:0]=[str(SCONE),str(SCONE/'fair_rankers')]
from replay_splits import branch_arrays,ABSENT
from evaluate import counts
from project import partition
from verify_factorial import nodes_and_curve
FIELDS=['cutoff_rank','deployment_calls','deployment_wins','misses','rescues','reentries',
        'reference_successes','calibration_historical_calls','calibration_fresh_mode_calls',
        'full_historical_calls','full_fresh_mode_calls','deployment_fault_calls']

def evaluate(rows,blocks,masks,policy,fault):
    nodes,hits,curves=branch_arrays(rows,blocks);onset,labels=curves[policy]
    reference=hits[:,3]
    reachable=(nodes[:,0]!=ABSENT)&(nodes[:,1]!=ABSENT)&(nodes[:,1]>nodes[:,0])
    normal=((nodes[:,0]!=ABSENT).astype(int)+(nodes[:,2]!=ABSENT))
    fresh_labels=normal+(reachable if policy=='reentry' else 0)
    out=np.zeros((len(masks),len(FIELDS)),dtype=np.int32)
    for start in range(0,len(masks),32):
        cal=masks[start:start+32];target=~cal
        cut=np.partition(np.where(cal,onset,ABSENT),2,axis=1)[:,2,None]
        q4,q5,wins,restarted=counts(nodes,hits,policy,cut)
        # A noneligible fourth step never voluntarily returns.
        assert not np.any(restarted & (nodes[:,0]==ABSENT))
        call=((q4.astype(int)+q5)*target).sum(axis=1)
        success=(wins*target).sum(axis=1);miss=((reference>wins)*target).sum(axis=1)
        gains=((reference<wins)*target).sum(axis=1)
        historical=(cal*labels).sum(axis=1);fresh=(cal*fresh_labels).sum(axis=1)
        faults=(target*restarted*fault).sum(axis=1) if policy=='reentry' else np.zeros(len(cal),int)
        assert np.all(miss<=((onset<cut)*target).sum(axis=1))
        assert np.all(success==(reference*target).sum(axis=1)-miss+gains)
        out[start:start+len(cal)]=np.stack([cut[:,0],call,success,miss,gains,(restarted*target).sum(axis=1),
            (reference*target).sum(axis=1),historical,fresh,1468+historical+call,1468+fresh+call,faults],axis=1)
    return out,onset,reachable

def summarize(a):
    return dict(fixed=dict(zip(FIELDS,a[0].tolist())),
        split_mean=dict(zip(FIELDS,a[1:].mean(axis=0).tolist())))

def verify_population(candidates):
    rows=candidates['rows']
    key=lambda row:(row['seed'],row['domain'],row['id'])
    assert candidates['ordering']=='fit/domain/id' and rows==sorted(rows,key=key)
    assert len(rows)==len({key(row) for row in rows})==2936
    rng=np.random.default_rng(candidates['rng_seed'])
    np.testing.assert_array_equal([r['U'] for r in rows],rng.random(len(rows)))
    for row in rows:
        assert row['fourth_eligible']==(row['raw_risks'][0] is not None)
        assert row['eligible']==(row['raw_risks'][1] is not None)
        if row['eligible']:
            assert row['original_index']==int(row['score_gap']>.25)
            assert row['alternative_index']==1-row['original_index']
            assert row['original_action']!=row['alternative_action']
            for kind in ('original','alternative'):
                hits=row[kind+'_strict_hits']
                assert len(hits)==5 and int(all(hits))==row[kind+'_success']
            assert row['original_success']==row['original_arms'][2]

def main(out,conditional_draws):
    with gzip.open(SCONE/'scone_numeric.json.gz','rt',encoding='utf8') as stream:
        source=json.load(stream)
    with gzip.open(HERE/'frozen_fault_population.json.gz','rt',encoding='utf8') as stream:
        candidates=json.load(stream)
    verify_population(candidates)
    blocks=sorted(r[2] for r in source['paths']['181119']['risk'])
    train,formal,target=partition(blocks);cal=set(train+formal)
    rng=np.random.default_rng(20261111083);masks=np.zeros((10001,1468),bool)
    masks[0]=[b in cal for b in blocks]
    for mask in masks[1:]:mask[rng.choice(1468,734,replace=False)]=True
    report=dict(simulation_only=True,numpy_version=np.__version__,fault_rng_seed=candidates['rng_seed'],split_rng_seed=20261111083,
        rates=candidates['rates'],draws=10000,fields=FIELDS,per_fit={},equal_fit={},p0_checks={})
    samples={};audit=[]
    with np.load(conditional_draws,allow_pickle=False) as draws:
        olddraws={name:draws[name] for name in draws.files
                  if name.startswith('original_734_734/') and '/raw/marginal/' in name}
    for seed in ('181119','181120'):
        orig={r[2]:r for r in source['paths'][seed]['risk']}
        native={r['block']:r for r in candidates['rows'] if str(r['seed'])==seed}
        assert set(native)==set(orig)==set(blocks)
        original_rows=[orig[b] for b in blocks]
        p,ponset,reachable=evaluate(original_rows,blocks,masks,'permanent',np.zeros(1468,bool))
        keys=sorted({e for row in original_rows for e in nodes_and_curve(row,'reentry')[0]})
        results=report['per_fit'][seed]={}
        for rate in candidates['rates']:
            rows=[];fault=np.zeros(1468,bool)
            for i,b in enumerate(blocks):
                row=orig[b];c=native[b]
                assert row[3]==c['raw_risks'] and row[4]==c['tracks'] and row[5]==c['original_arms']
                selected=c['eligible'] and c['fourth_eligible'] and c['U']<rate
                new_y=list(row[5])
                if selected:
                    assert c['original_success']==new_y[2]
                    new_y[2]=c['alternative_success'];fault[i]=True
                    audit.append(dict(seed=seed,rate=rate,block=b,domain=c['domain'],id=c['id'],U=c['U'],
                        reachable_under_some_cutoff=bool(reachable[i]),
                        original_action=c['original_action'],alternative_action=c['alternative_action'],
                        original_strict_hits=c['original_strict_hits'],alternative_strict_hits=c['alternative_strict_hits'],
                        original_after_state=c['original_after_state'],alternative_after_state=c['alternative_after_state'],
                        changed_success=c['original_success']!=c['alternative_success']))
                rows.append(row[:5]+[new_y])
            r,ronset,reach=evaluate(rows,blocks,masks,'reentry',fault)
            # P never accesses the restarted (five-only) arm, so validate that
            # its *full* replay and first-loss calibration are unchanged.
            pp,pponset,_=evaluate(rows,blocks,masks,'permanent',fault)
            np.testing.assert_array_equal(pp,p);np.testing.assert_array_equal(pponset,ponset)
            y=np.array([row[5] for row in rows]);forbidden=(y[:,0]==1)&(y[:,3]==1)&(y[:,2]==0)
            by_domain={}
            for dom in ('alchemy','scene','tangram'):
                mask=np.array([row[0]==dom for row in rows])
                by_domain[dom]=dict(n=int(mask.sum()),selected_fault_assignments=int((fault&mask).sum()),
                    reachable_fault_assignments=int((fault&mask&reach).sum()),
                    forbidden_patterns=int((forbidden&mask).sum()),reachable_forbidden_patterns=int((forbidden&mask&reach).sum()))
            delta=np.stack([p[:,1]-r[:,1],r[:,2]-p[:,2],r[:,3]-p[:,3],
                p[:,9]-r[:,9],p[:,10]-r[:,10]],axis=1)
            key=str(rate);results[key]=dict(permanent=summarize(p),reentry=summarize(r),
                pointwise_first_loss_order_violations=int((ronset<ponset).sum()),
                forbidden_patterns=int(forbidden.sum()),reachable_forbidden_patterns=int((forbidden&reach).sum()),
                fixed_cutoff_order_reversal=bool(r[0,0]<p[0,0]),
                split_cutoff_reversal_count=int((r[1:,0]<p[1:,0]).sum()),
                split_cutoff_reversal_fraction=float((r[1:,0]<p[1:,0]).mean()),
                fixed_cutoff_public_score={pol:None if z[0,0]==ABSENT else keys[z[0,0]][0] for pol,z in [('permanent',p),('reentry',r)]},
                by_domain=by_domain,paired_fields=['deployment_calls_saved','wins_gained','additional_misses','historical_full_calls_saved','fresh_mode_full_calls_saved'],
                fixed_paired=delta[0].tolist(),split_mean_paired=delta[1:].mean(axis=0).tolist(),
                split_mcse_paired=(delta[1:].std(axis=0,ddof=1)/100).tolist())
            samples[seed+'/'+key+'/P']=p;samples[seed+'/'+key+'/R']=r
            if rate==0:
                assert all(row==orig[row[2]] for row in rows)
                for pol,arr in [('permanent',p),('reentry',r)]:
                    archived=olddraws['original_734_734/'+seed+'/raw/marginal/'+pol]
                    for j,k in [(1,4),(2,5),(3,7),(4,8),(7,3),(9,9)]:
                        np.testing.assert_array_equal(arr[:,j],archived[:,k])
                report['p0_checks'][seed]='All original arms and all 10001 P/R calls,wins,misses,rescues,historical calibration/full bills identical; fresh-mode ledger is deliberately separate.'
    for rate in candidates['rates']:
        key=str(rate)
        p=np.mean([samples[s+'/'+key+'/P'] for s in ('181119','181120')],axis=0)
        r=np.mean([samples[s+'/'+key+'/R'] for s in ('181119','181120')],axis=0)
        report['equal_fit'][key]=dict(permanent=summarize(p),reentry=summarize(r))
    (out/'restart_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    (out/'perturbation_action_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    directions={}
    for item in audit:
        key=str(item['seed'])+'/'+str(item['rate'])
        d=directions.setdefault(key,dict(selected=0,spoil=0,repair=0,unchanged=0,reachable=0))
        before=all(item['original_strict_hits']);after=all(item['alternative_strict_hits'])
        d['selected']+=1;d['spoil']+=int(before and not after);d['repair']+=int(not before and after)
        d['unchanged']+=int(before==after);d['reachable']+=int(item['reachable_under_some_cutoff'])
    (out/'fault_outcome_direction_audit.json').write_text(json.dumps(directions,indent=2)+'\n',encoding='utf8')
    for seed,rr in report['per_fit'].items():
        for rate,r in rr.items():print(seed,rate,'forbidden',r['forbidden_patterns'],'pointwise',r['pointwise_first_loss_order_violations'],
            'cutoff reversal',r['split_cutoff_reversal_fraction'],'fixed',r['fixed_paired'],'mean',r['split_mean_paired'],flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--conditional-draws',type=Path,required=True)
    args=cli.parse_args()
    if args.output.resolve()==HERE:
        cli.error('Use a separate output directory for the replay.')
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.output,args.conditional_draws)
