"""Compact supplementary forest repetition, preserving the original split budget."""
import json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'scone/fair_rankers'
OUT=Path(sys.argv[1]).resolve()
assert OUT!=HERE, 'Use a separate replay output directory'
old=json.loads((OLD/'results.json').read_text());new=json.loads((OUT/'new_learned_results.json').read_text())
old_exact=json.loads((OLD/'exact.json').read_text());new_exact=json.loads((OUT/'new_learned_exact.json').read_text())
result=dict(protocol='unchanged 334 training / 400 calibration / 734 target; OOF selection on training blocks only',
    models='200 trees, depth6, leaf2, random_state0; no new grid',per_fit={},across_fit={})
lines=['# Supplement: five listener fits under the original forest protocol','',
    'All policy choices use only the original five-fold OOF training procedure. Full calls include the common training bank, formal calibration labels, and deployment. Original two fits are archived; the three new fits use the same parameters. Exact expectations average splits conditional on each initialization. Sample SD uses five initializations, not the 10,000 split draws.','']
for candidate in ('raw','failure','rescue','selected'):
    lines += ['## '+candidate,'','| Fit | Cohort | Selected P / R | Exact full calls P / R | Exact target wins P / R | Exact misses P / R | Calls saved | Wins gained |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    values=[]
    for seed in ('181119','181120','181121','181122','181123'):
        original=seed in ('181119','181120');sim=old if original else new;ex=old_exact if original else new_exact
        pair=ex['pair'][seed+'/'+candidate];cell={}
        for policy in ('permanent','reentry'):
            name=seed+'/'+candidate+'/'+policy
            cell[policy]=dict(exact=ex['cell'][name],fixed=sim['absolute'][name]['fixed'],split_mc_mean=sim['absolute'][name]['draw_mean'])
        choices=sim['score_selection'][seed]['selected'];cell['selection']=choices;cell['exact_difference']=pair
        result['per_fit'].setdefault(seed,{})[candidate]=cell
        p,r=[cell[k]['exact'] for k in ('permanent','reentry')]
        selected=(choices['permanent']+' / '+choices['reentry']) if candidate=='selected' else candidate+' / '+candidate
        lines.append(f"| {seed} | {'original' if original else 'new'} | {selected} | {p['full_calls']:.3f} / {r['full_calls']:.3f} | {p['target_wins']:.3f} / {r['target_wins']:.3f} | {p['misses']:.3f} / {r['misses']:.3f} | {pair['full_calls_saved']:.3f} | {pair['wins_gained']:.3f} |")
        values.append([pair['full_calls_saved'],pair['wins_gained']])
    x=np.array(values);result['across_fit'][candidate]={k:dict(mean=float(x[:,i].mean()),sample_sd=float(x[:,i].std(ddof=1))) for i,k in enumerate(('full_calls_saved','wins_gained'))}
    summary=result['across_fit'][candidate]
    lines += ['',f"Across-fit mean +/- sample SD: calls saved {summary['full_calls_saved']['mean']:.3f} +/- {summary['full_calls_saved']['sample_sd']:.3f}; wins gained {summary['wins_gained']['mean']:.3f} +/- {summary['wins_gained']['sample_sd']:.3f}.",'']
lines += ['JSON: `forest_fivefit_results.json -> per_fit.<seed>.<candidate>.<policy>.<fixed|exact|split_mc_mean>` and `across_fit.<candidate>.<metric>.<mean|sample_sd>`. These are supplementary repeated training results; original main figures and the primary raw-score 734/734 comparison are unchanged.','']
(OUT/'forest_fivefit_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
(OUT/'FOREST_FIVEFIT_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
print(json.dumps(result['across_fit'],indent=2))
