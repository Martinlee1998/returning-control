"""All frozen margins, original 734/734 units and full bills; no margin selection."""
import sys,json,gzip
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
SCONE=HERE.parent/'scone'
OUT=Path(sys.argv[1]).resolve()
assert OUT!=HERE, 'Use a separate replay output directory'
OUT.mkdir(parents=True,exist_ok=True)
sys.dont_write_bytecode=True
sys.path[:0]=[str(SCONE),str(SCONE/'fair_rankers')]
from check_calibration import Pool
from project import partition
def load(path):return json.loads(gzip.decompress(path.read_bytes()))
old=load(SCONE/'scone_numeric.json.gz')
report=dict(margins=[.1,.25,.5,1.],scope='risk entry only; original two fits',
    retrospective=True,margin_selection=False,primary_margin_unchanged=.25,
    endpoint='unchanged native strict all-five',calibration_blocks=734,target_blocks=734,alpha=.005,rank=3,
    per_margin={},original_margin_checks={})
for margin in report['margins']:
    # All task tables were checked against the original before packaging.
    # Margin 0.25 also shares the exact original risk-branch records.
    paths=old['paths'] if margin==.25 else load(HERE/('margin_%.2f_paths.json.gz'%margin))
    data=dict(tasks=old['tasks'],paths=paths);group={}
    for seed in ('181119','181120'):
        assert len(data['tasks'][seed])==5877 and len(data['paths'][seed]['risk'])==1468
        taskkey=lambda r:(r[0],r[1])
        assert {taskkey(r):r for r in data['tasks'][seed]}=={taskkey(r):r for r in old['tasks'][seed]}
        if margin==.25:
            assert {taskkey(r):r for r in data['paths'][seed]['risk']}=={taskkey(r):r for r in old['paths'][seed]['risk']}
            report['original_margin_checks'][seed]=dict(all_tasks_equal=5877,all_four_arm_rows_equal=1468)
        rows=data['paths'][seed]['risk'];pool=Pool(rows)
        train,formal,target=partition(pool.names);cal=set(train+formal)
        ci=np.array([i for i,b in enumerate(pool.names) if b in cal]);di=np.array([i for i,b in enumerate(pool.names) if b not in cal])
        chosen={taskkey(r) for r in rows};background=sum(r[4] for r in data['tasks'][seed] if taskkey(r) not in chosen)
        cell={}
        for name,reentry in [('permanent',False),('reentry',True)]:
            threshold=int(np.sort(pool.b[int(reentry)][ci])[2]);s=pool.state(threshold,reentry,di)
            label=int((pool.normal+int(reentry)*pool.extra)[ci].sum())
            fixed=dict(cutoff_node_rank=threshold,target_calls=int(s[1].sum()),target_wins=int(s[0].sum()),
                target_misses=int(s[2].sum()),target_gains=int(s[3].sum()),calibration_calls=label,
                full_calls=1468+label+int(s[1].sum()),full_wins=background+int(pool.y[ci,3].sum())+int(s[0].sum()))
            exact=pool.exact(734,reentry)
            exact.update(full_calls=1468+exact['calibration_calls']+exact['target_followup_calls'],
                full_wins=background+.5*pool.y[:,3].sum()+exact['target_success'])
            cell[name]=dict(fixed=fixed,exact=exact)
        cell['difference']={}
        for kind in ('fixed','exact'):
            p,r=[cell[n][kind] for n in ('permanent','reentry')]
            wins='target_wins' if kind=='fixed' else 'target_success'
            followup='target_calls' if kind=='fixed' else 'target_followup_calls'
            cell['difference'][kind]=dict(full_calls_saved=p['full_calls']-r['full_calls'],wins_gained=r[wins]-p[wins],
                deployment_calls_saved=p[followup]-r[followup],additional_calibration_calls=r['calibration_calls']-p['calibration_calls'])
            delta=cell['difference'][kind]
            assert abs(delta['full_calls_saved']-(delta['deployment_calls_saved']-delta['additional_calibration_calls']))<1e-9
        group[seed]=cell
    report['per_margin'][str(margin)]={'per_fit':group,'equal_fit_mean':{}}
    for kind in ('fixed','exact'):
        means={metric:float(np.mean([v['difference'][kind][metric] for v in group.values()])) for metric in
            ('full_calls_saved','wins_gained','deployment_calls_saved','additional_calibration_calls')}
        for name in ('permanent','reentry'):
            wins='target_wins' if kind=='fixed' else 'target_success'
            for outmetric,field in [('calls','full_calls'),('wins',wins),('misses','target_misses')]:
                means[name+'_'+outmetric]=float(np.mean([v[name][kind][field] for v in group.values()]))
        report['per_margin'][str(margin)]['equal_fit_mean'][kind]=means
expected=report['per_margin']['0.25']['equal_fit_mean']['exact']['full_calls_saved']
assert abs(expected-(303.53151214798163+471.31356880506155)/2)<1e-9
(OUT/'MARGIN_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
lines=['# Main-study margin sensitivity: original risk roster','',
    'All four margins were frozen before their return results were calculated. Native candidates and histories were actually executed; original labels, scores, primary tasks and strict success definitions remain unchanged. This retrospective sensitivity analysis does not replace the primary 0.25 margin. Uniform entry is outside its scope.','']
for kind in ('exact','fixed'):
    lines += ['## '+kind+' 734/734','',
        '| Margin | Fit | Full calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for margin in report['margins']:
        for seed,cell in report['per_margin'][str(margin)]['per_fit'].items():
            p,r=[cell[n][kind] for n in ('permanent','reentry')];w='target_wins' if kind=='fixed' else 'target_success'
            diff=cell['difference'][kind]
            lines.append(f"| {margin:.2f} | {seed} | {p['full_calls']:.3f} / {r['full_calls']:.3f} | {p[w]:.3f} / {r[w]:.3f} | {p['target_misses']:.3f} / {r['target_misses']:.3f} | {diff['full_calls_saved']:.3f} | {diff['wins_gained']:.3f} |")
    lines += ['', '| Margin | Equal-fit mean calls saved | Equal-fit mean wins gained |','|---:|---:|---:|']
    for margin in report['margins']:
        v=report['per_margin'][str(margin)]['equal_fit_mean'][kind]
        lines.append(f"| {margin:.2f} | {v['full_calls_saved']:.3f} | {v['wins_gained']:.3f} |")
    lines.append('')
lines += ['The full bill preserves the main experiment: 1,468 initial consultations plus calibration acquisition and deployment follow-ups. New physical scorer forwards are separately recorded as experimental acquisition costs. Exact split averages condition on each fixed listener and consultation margin; a particular deployment batch may have more misses.','',
    'At margin 1.00, the advantage nearly disappears. In the fixed split, fit 181119 uses 15 additional deployment calls and one additional calibration call under R, while fit 181120 has identical zero-call deployment policies and four extra calibration acquisition calls under R. The latter fit\'s exact -2-call contrast also comes entirely from calibration acquisition, with identical deployment calls and wins. These acquisition differences are not intrinsic deployment costs of an identical policy.','',
    'JSON: `MARGIN_RESULTS.json -> per_margin.<margin>.per_fit.<seed>.<permanent|reentry>.<fixed|exact>`; paired contrasts under `.difference`; equal-fit means under `per_margin.<margin>.equal_fit_mean.<fixed|exact>`. All four margins are reported without selecting a replacement primary margin.','']
(OUT/'MARGIN_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
print(json.dumps({m:v['equal_fit_mean'] for m,v in report['per_margin'].items()},indent=2))
