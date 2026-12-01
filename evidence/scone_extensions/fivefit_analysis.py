"""Original raw-score 734/734 experiment, per seed and across five fits."""
import sys,json,gzip
from pathlib import Path
import numpy as np
# scipy.stats.t.ppf(.975, 4) for five fits.
HERE=Path(__file__).resolve().parent
SCONE=HERE.parent/'scone'
sys.dont_write_bytecode=True
sys.path[:0]=[str(SCONE),str(SCONE/'fair_rankers')]
from check_calibration import Pool
from project import partition
OUT=Path(sys.argv[1]).resolve()
assert OUT!=HERE, 'Use a separate replay output directory'
OUT.mkdir(parents=True,exist_ok=True)
def read(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
old=read(SCONE/'scone_numeric.json.gz');new=read(HERE/'new_threefit_numeric.json.gz')
data={'tasks':{**old['tasks'],**new['tasks']},'paths':{**old['paths'],**new['paths']}}
assert set(data['paths'])=={'181119','181120','181121','181122','181123'}
assert set(data['tasks'])==set(data['paths'])
for seed in data['paths']:
    assert len(data['tasks'][seed])==len({(r[0],r[1]) for r in data['tasks'][seed]})==5877
    for entry in ('risk','uniform'):
        assert len(data['paths'][seed][entry])==len({r[2] for r in data['paths'][seed][entry]})==1468
result=dict(alpha=.005,calibration_blocks=734,deployment_blocks=734,rank=3,
    endpoint='strict native all-five',per_fit={},across_fit={},
    cohorts=dict(original_two_rechecked=['181119','181120'],new_three_training_replicates=['181121','181122','181123']),
    interpretation='Five independent listener initializations on the same original corpus; no new tasks. Exact split expectations condition on each fitted listener. Across-fit t4 intervals are descriptive small-sample initialization intervals, not task-population intervals or hard risk guarantees.')
for seed in sorted(data['paths']):
    result['per_fit'][seed]={}
    for entry in ('risk','uniform'):
        rows=data['paths'][seed][entry];pool=Pool(rows)
        train,formal,target=partition(pool.names);cal=set(train+formal)
        calidx=np.array([i for i,b in enumerate(pool.names) if b in cal]);tidx=np.array([i for i,b in enumerate(pool.names) if b not in cal])
        selected={(r[0],r[1]) for r in rows}
        bg=sum(r[4] for r in data['tasks'][seed] if (r[0],r[1]) not in selected)
        cells={}
        cells['ordering_diagnostic']=dict(reference_and_immediate_success=int(((pool.y[:,3]==1)&(pool.y[:,0]==1)).sum()),
            forbidden_reference_immediate_success_late_failure=int(((pool.y[:,3]==1)&(pool.y[:,0]==1)&(pool.y[:,2]==0)).sum()),
            reentry_first_loss_before_permanent=int((pool.b[1]<pool.b[0]).sum()),
            interpretation='Protocol-specific diagnostic; native history uniqueness can impose equality. Not a general expert reliability claim.')
        cells['baselines']=dict(
            unaided=dict(full_calls=0,full_wins=sum(r[4] for r in data['tasks'][seed])),
            immediate_return=dict(full_calls=1468,full_wins=bg+int(pool.y[:,0].sum())),
            continued_consultation=dict(full_calls=1468+int(pool.normal.sum()),full_wins=bg+int(pool.y[:,3].sum())))
        for reentry,policy in ((False,'permanent'),(True,'reentry')):
            cutoff=int(np.sort(pool.b[int(reentry)][calidx])[2]);s=pool.state(cutoff,reentry,tidx)
            labelcost=int((pool.normal+int(reentry)*pool.extra)[calidx].sum())
            fixed=dict(cutoff_node_rank=cutoff,target_calls=int(s[1].sum()),target_wins=int(s[0].sum()),
                misses=int(s[2].sum()),gains=int(s[3].sum()),calibration_calls=labelcost,
                full_calls=1468+labelcost+int(s[1].sum()),full_wins=bg+int(pool.y[calidx,3].sum())+int(s[0].sum()))
            exact=pool.exact(734,reentry)
            exact.update(full_calls=1468+exact['calibration_calls']+exact['target_followup_calls'],
                full_wins=bg+.5*pool.y[:,3].sum()+exact['target_success'])
            cells[policy]=dict(fixed=fixed,exact=exact)
        cells['difference']={}
        for kind in ('fixed','exact'):
            p,r=[cells[m][kind] for m in ('permanent','reentry')]
            winfield='target_wins' if kind=='fixed' else 'target_success'
            cells['difference'][kind]=dict(full_calls_saved=p['full_calls']-r['full_calls'],
                completions_gained=r[winfield]-p[winfield])
        result['per_fit'][seed][entry]=cells
for entry in ('risk','uniform'):
    result['across_fit'][entry]={}
    for kind in ('fixed','exact'):
        fields={}
        for metric in ('full_calls_saved','completions_gained'):
            values=np.array([result['per_fit'][s][entry]['difference'][kind][metric] for s in sorted(data['paths'])])
            mean=float(values.mean());sd=float(values.std(ddof=1));half=float(2.7764451051977934*sd/np.sqrt(5))
            fields[metric]=dict(per_seed=values.tolist(),mean=mean,sd_across_seeds=sd,ci95_t4=[mean-half,mean+half])
        for policy in ('permanent','reentry'):
            metric='misses' if kind=='fixed' else 'target_misses'
            values=np.array([result['per_fit'][s][entry][policy][kind][metric] for s in sorted(data['paths'])])
            mean=float(values.mean());sd=float(values.std(ddof=1));half=float(2.7764451051977934*sd/np.sqrt(5))
            fields[policy+'_misses']=dict(per_seed=values.tolist(),mean=mean,sd_across_seeds=sd,ci95_t4=[mean-half,mean+half])
            for metric in ('full_calls','full_wins',* (('target_calls','target_wins') if kind=='fixed' else ('target_followup_calls','target_success'))):
                values=np.array([result['per_fit'][s][entry][policy][kind][metric] for s in sorted(data['paths'])])
                mean=float(values.mean());sd=float(values.std(ddof=1));half=float(2.7764451051977934*sd/np.sqrt(5))
                fields[policy+'_'+metric]=dict(per_seed=values.tolist(),mean=mean,sd_across_seeds=sd,ci95_t4=[mean-half,mean+half])
        result['across_fit'][entry][kind]=fields
    result['across_fit'][entry]['baselines']={}
    for method in ('unaided','immediate_return','continued_consultation'):
        result['across_fit'][entry]['baselines'][method]={}
        for metric in ('full_calls','full_wins'):
            values=np.array([result['per_fit'][s][entry]['baselines'][method][metric] for s in sorted(data['paths'])])
            mean=float(values.mean());sd=float(values.std(ddof=1));half=float(2.7764451051977934*sd/np.sqrt(5))
            result['across_fit'][entry]['baselines'][method][metric]=dict(per_seed=values.tolist(),mean=mean,sd_across_seeds=sd,ci95_t4=[mean-half,mean+half])
(OUT/'fivefit_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
report=['# Five listener initializations: fixed and exact split results','',
    'Original fits 181119/181120 are rechecked archival results; 181121/181122/181123 are newly trained repetitions. All fits use the same 5,877 primary tasks, 1,468 blocks, native strict all-five endpoint, and 734/734 split design.',
    '', 'Calls include the original full acquisition bill. Wins and misses below refer to the 734 target blocks. Exact values average over every split mathematically using the original rank calculation; they are not additional training replicates. The fixed-batch miss count is not bounded by the marginal guarantee.','']
compact={}
for entry in ('risk','uniform'):
    compact[entry]={}
    for kind in ('exact','fixed'):
        report += ['## '+entry+' / '+kind,'',
            '| Fit | Cohort | Calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |',
            '|---|---|---:|---:|---:|---:|---:|']
        compact[entry][kind]=[]
        for seed in sorted(data['paths']):
            cell=result['per_fit'][seed][entry];p,r=[cell[m][kind] for m in ('permanent','reentry')]
            w='target_success' if kind=='exact' else 'target_wins';m='target_misses' if kind=='exact' else 'misses'
            diff=cell['difference'][kind];cohort='original' if seed in ('181119','181120') else 'new'
            def fmt(v):return f'{v:.3f}' if kind=='exact' else str(v)
            report.append('| '+' | '.join([seed,cohort,fmt(p['full_calls'])+' / '+fmt(r['full_calls']),
                fmt(p[w])+' / '+fmt(r[w]),fmt(p[m])+' / '+fmt(r[m]),fmt(diff['full_calls_saved']),fmt(diff['completions_gained'])])+' |')
            compact[entry][kind].append(dict(seed=seed,cohort=cohort,p_calls=p['full_calls'],r_calls=r['full_calls'],
                p_wins=p[w],r_wins=r[w],p_misses=p[m],r_misses=r[m],**diff))
        mean=result['across_fit'][entry][kind]
        report += ['',f"Across the five initializations: calls saved = {mean['full_calls_saved']['mean']:.3f} +/- {mean['full_calls_saved']['sd_across_seeds']:.3f}; wins gained = {mean['completions_gained']['mean']:.3f} +/- {mean['completions_gained']['sd_across_seeds']:.3f} (mean +/- sample SD, ddof=1).",'']
report += ['## JSON field paths','',
    '`fivefit_results.json`: `per_fit.<seed>.<risk|uniform>.<permanent|reentry>.<fixed|exact>` holds absolute cost/win/miss results; fixed fields are `full_calls`, `target_wins`, `misses`; exact fields are `full_calls`, `target_success`, `target_misses`. `full_wins` retains the full 5,877-task count in both cases.',
    '', '`per_fit.<seed>.<entry>.difference.<kind>.full_calls_saved` and `.completions_gained` hold paired differences. `across_fit.<entry>.<kind>.<metric>.mean` and `.sd_across_seeds` hold the five-initialization mean and sample SD. `fivefit_compact_table.json` contains the direct five-row tables.','']
(OUT/'FIVEFIT_COMPACT_REPORT.md').write_text('\n'.join(report),encoding='utf8')
(OUT/'fivefit_compact_table.json').write_text(json.dumps(compact,indent=2)+'\n',encoding='utf8')
print(json.dumps(result['across_fit'],indent=2))
