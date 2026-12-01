"""Versioned public-interface correction. Old pilot outcomes remain untouched."""
import argparse, fcntl, json, re, time, traceback, zipfile
from pathlib import Path
from scripts.revision_20261130.interactive.llm_pilot import RPC

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/revision_20261130/interactive'
SYSTEM='''You control an ALFWorld household environment using its public observations.
The task requires the EXACT named object type, count, destination, and state (hot/cold/clean). Never substitute a similar object type. Search unseen receptacles if the target has not been found. Opening a closed container reveals its contents. Multiple containers can be co-located, so you may open a container directly when that is in the current command menu. You can carry one object at a time; move it to a receptacle to free your hands. Heat, cool, clean, and use-light actions have their normal task meanings. Do not repeat an examine action that revealed no new information. Consult the history to remember what you found, processed, or placed.
At every step choose ONLY from the CURRENT numbered menu. Give a short plan and choice as a JSON object, exactly {"plan":"short reason","choice":integer}. The choice must be a number actually present in the current menu. Never invent a command or select a number from an earlier menu.'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['base','expert'],required=True);parser.add_argument('--stage',choices=['debug','extension'],default='debug');args=parser.parse_args()
    out=BASE/('llm_pilot_v2_'+args.stage);out.mkdir(parents=True,exist_ok=True)
    def write(name,obj):
        p=out/name;q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)
    old=[json.loads(s) for s in (BASE/'PILOT_TASKS.jsonl').read_text().splitlines()]
    candidates=[json.loads(s) for s in (BASE/'CANDIDATES.jsonl').read_text().splitlines()]
    rows=[];families=set()
    for r in old:
        if r['family'] not in families:rows.append(r);families.add(r['family'])
        if len(rows)==2:break
    if args.stage=='extension':
        fresh=[]
        for r in candidates:
            if r['family'] not in families and r['id'] not in {x['id'] for x in old}:fresh.append(r);families.add(r['family'])
            if len(fresh)==4:break
        rows=fresh
    frozen={'status':'development_only_pre_inference','roster':rows,'horizon':40,'receiver':'Qwen3-4B-Instruct-2507 BF16 greedy max256 JSON short plan','expert':'deepseek-flash nonthinking temperature0 max256 JSON short plan','system':SYSTEM,'policy_inputs':'public initial/history/current observation/current numbered native menu/public task repeated last','max_api_requests':40*len(rows),'max_request_input_bytes':12000,'max_output_tokens':256,'peak_USD_bound':len(rows)*40*(12000*.30+256*1.20)/1e6,'no_retries':True,'invalid_selection':'absorbing failure, no repair','native_success':'native won only; failures/truncations retained','selection':'debug=first2 distinct family initial pilot; extension=first hash-ranked unseen pilot task in each remaining family','price_source':'https://api-docs.deepseek.com/quick_start/pricing/'}
    if (out/'FROZEN.json').exists():assert json.loads((out/'FROZEN.json').read_text())==frozen
    else:write('FROZEN.json',frozen)
    cp=out/(args.phase+'_CHECKPOINT.json');state=json.loads(cp.read_text()) if cp.exists() else {'episodes':{},'calls':0,'started':time.time()}
    import fast_downward
    resident=fast_downward.load_lib();fast_downward.load_lib=lambda:resident;fast_downward.close_lib=lambda lib:lib.cleanup()
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    gpu=None;lock=None;expert=None
    try:
        if args.phase=='base':
            lock=(BASE/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
            gpu=RPC([str(ROOT/'.venv-semantic-qlora/bin/python'),'-u','-m','scripts.revision_20261130.interactive.gpu_plan_worker',str(out/'local_generations')])
        else:
            from scripts.ircot_control_20261031.models import FlashModel
            expert=FlashModel(out/'provider',max_requests=40*len(rows)-state['calls'],timeout=60)
        z=zipfile.ZipFile(ROOT/'external/alfworld_text_20261118.zip')
        for row in rows:
            if state['episodes'].get(row['id'],{}).get('finished'):continue
            path=BASE/'assets'/row['game_id'];path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():path.write_bytes(z.read(row['game_id']))
            env=textworld.start(str(path),request_infos=textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler(shuffle=False)])
            e=state['episodes'].setdefault(row['id'],{'task':row,'trace':[],'calls':[],'error':None,'finished':False});st=env.reset();initial=st.feedback;done=False
            try:
                for h in e['trace']:
                    st,reward,done=env.step(h['action']);assert st.feedback==h['observation'] and bool(st.won)==h['native_won']
                while not done and not st.won and len(e['trace'])<40 and not e['error']:
                    menu=sorted(st.admissible_commands);task=initial.split('Your task is to:')[-1].strip()
                    public={'initial_observation':initial,'history':[{'action':h['action'],'observation':h['observation']} for h in e['trace']],'current_observation':st.feedback,'current_menu':{str(i):a for i,a in enumerate(menu)},'your_task':task}
                    mm=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(public)}]
                    if len(json.dumps(mm).encode())>12000:e['error']='input_byte_limit';break
                    if gpu:r=gpu.call({'messages':[mm]})['results'][0]
                    else:r=expert.generate(mm,256,row['id']+'_'+str(len(e['trace'])))
                    state['calls']+=1;e['calls'].append(r);raw=(r.get('raw_text') or '').strip()
                    if raw.startswith('```'):
                        raw=re.sub(r'^```(?:json)?\s*','',raw);raw=re.sub(r'\s*```$','',raw)
                    try:choice=json.loads(raw)['choice'];assert type(choice) is int and 0<=choice<len(menu)
                    except Exception:e['error']='invalid_json_choice';break
                    if r['status']!='ok':e['error']='provider_or_generation_'+r['status'];break
                    action=menu[choice];st,reward,done=env.step(action)
                    e['trace'].append({'action':action,'observation':st.feedback,'admissible_commands':sorted(st.admissible_commands),'native_won':bool(st.won),'native_done':bool(done),'native_reward':float(reward)})
                    write(args.phase+'_CHECKPOINT.json',state)
                e.update(initial_observation=initial,finished=True,native_won=bool(st.won),native_done=bool(done),task_success=bool(st.won) and e['error'] is None,truncated=len(e['trace'])>=40 and not st.won)
            except Exception as exc:e.update(error=type(exc).__name__+':'+str(exc),finished=True,task_success=False)
            finally:env.close();write(args.phase+'_CHECKPOINT.json',state)
        write(args.phase+'_SUMMARY.json',{'n':len(rows),'completed_records':len(state['episodes']),'success':sum(e.get('task_success',False) for e in state['episodes'].values()),'physical_calls':state['calls'],'steps':sum(len(e['trace']) for e in state['episodes'].values()),'errors':[e['error'] for e in state['episodes'].values()],'truncated':sum(e.get('truncated',False) for e in state['episodes'].values()),'wall_seconds':time.time()-state['started']})
    finally:
        if gpu:gpu.close()
        if lock:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':main()
