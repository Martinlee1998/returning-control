"""Public decision code extracted from scripts/natural_native_20261110/actors.py."""
import re
import time


def goal(initial):
    m=re.search(r'Your task is to:\s*(.*?)(?:\n|$)',initial,re.I)
    task=(m.group(1) if m else initial).strip().rstrip('.')
    low=task.lower(); obj=None;dest=None
    m=re.search(r'(?:put|place)\s+(?:a |an |the |two |some )?(?:clean |hot |cool |cold )?([a-z]+)',low)
    if not m:m=re.search(r'(?:clean|heat|cool|examine|look at)\s+(?:a |an |the )?([a-z]+)',low)
    if m:obj=m.group(1)
    # Task-language destination, including processing tasks with pronoun 'it'.
    m=re.search(r'(?:in|on|under)\s+(?:a |an |the )?([a-z]+)\s*$',low)
    if m:dest=m.group(1)
    op=next((v for v in ['clean','heat','cool','examine'] if re.search(r'\b'+v+r'\b',low)), 'put')
    if 'hot ' in low:op='heat'
    if 'cold ' in low:op='cool'
    if 'look at ' in low:op='examine'
    return dict(task=task,obj=obj,dest=dest,op=op,two=bool(re.search(r'\btwo\b',low)))


def replay(initial,history):
    g=goal(initial); mem=dict(carried=[],located={},visited={},processed=set(),placed=set(),location=None,opened=set())
    # Every fact below comes from executed public commands or their observations.
    for h in history:
        a=h.get('action','');o=h.get('observation','');failed=('Nothing happens' in o or 'not ' in o[:35].lower())
        if a.startswith('go to ') and not failed:
            mem['location']=a[6:];mem['visited'][a[6:]]=mem['visited'].get(a[6:],0)+1
        if a.startswith('open ') and not failed:mem['opened'].add(a[5:])
        for item in re.findall(r'\b([a-z]+ \d+)\b',o.lower()):
            if mem['location']:mem['located'][item]=mem['location']
        m=re.match(r'take (.+) from (.+)',a)
        if m and not failed:
            if m[1] not in mem['carried']:mem['carried'].append(m[1])
        m=re.match(r'(?:put (.+) in/on (.+)|move (.+) to (.+))',a)
        if m:
            groups=m.groups();item,target=(groups[0],groups[1]) if groups[0] else (groups[2],groups[3])
            m={1:item,2:target}
        if m and not failed:
            if m[1] in mem['carried']:mem['carried'].remove(m[1])
            if g['dest'] and m[2].startswith(g['dest']+' '):mem['placed'].add(m[1])
        m=re.match(r'(clean|heat|cool) (.+) with (.+)',a)
        if m and not failed:mem['processed'].add((m[1],m[2]))
    return g,mem


class Ordinary:
    def choose(self,initial,history,admissible):
        start=time.perf_counter();g,m=replay(initial,history);cmds=sorted(admissible);obs=history[-1]['observation'] if history else initial
        obj=g['obj'];dest=g['dest'];op=g['op'];action=None;rule='unsupported_task'
        def choose(xs,label):
            nonlocal action,rule
            if xs and action is None:action=xs[0];rule=label
        carried=[x for x in m['carried'] if obj and x.startswith(obj+' ')]
        takes=[a for a in cmds if a.startswith('take '+str(obj)+' ') and not any(a.startswith('take '+p+' from ') for p in m['placed'])]
        if carried:
            item=carried[0]
            if op in ['clean','heat','cool'] and (op,item) not in m['processed']:
                choose([a for a in cmds if a.startswith(op+' '+item+' with ')],'known_processing')
                tool={'clean':'sinkbasin','heat':'microwave','cool':'fridge'}[op]
                choose([a for a in cmds if a.startswith('open '+tool+' ')],'open_processing_tool')
                choose([a for a in cmds if a.startswith('go to '+tool+' ')],'route_processing')
            elif op=='examine':
                choose([a for a in cmds if a.startswith('use '+str(dest)+' ')],'known_examine')
                choose([a for a in cmds if a.startswith('go to '+str(dest)+' ')],'route_examine')
            else:
                choose([a for a in cmds if a.startswith('put '+item+' in/on '+str(dest)+' ') or a.startswith('move '+item+' to '+str(dest)+' ')],'known_placement')
                choose([a for a in cmds if a.startswith('open '+str(dest)+' ')],'open_destination')
                choose([a for a in cmds if a.startswith('go to '+str(dest)+' ')],'route_destination')
        choose(takes,'known_take')
        # Open a visible closed container before abandoning its contents.
        choose([a for a in cmds if a.startswith('open ') and a[5:] not in m['opened']],'open_unseen_contents')
        knownloc=sorted(set(loc for item,loc in m['located'].items() if obj and item.startswith(obj+' ') and item not in m['placed']))
        choose([a for a in cmds if a.startswith('go to ') and a[6:] in knownloc and a[6:]!=m['location']],'route_last_seen')
        routes=[a for a in cmds if a.startswith('go to ') and a[6:]!=m['location']]
        routes.sort(key=lambda a:(m['visited'].get(a[6:],0),a))
        choose(routes,'unresolved_search')
        choose([a for a in cmds if a not in ['look','inventory','help']],'unresolved_fallback')
        choose(cmds,'unresolved_wait')
        supported=rule.startswith('known_') or rule in ['route_last_seen','route_destination','route_processing','open_destination','open_processing_tool','route_examine']
        return dict(action=action,status='supported' if supported else 'unresolved',rule=rule,features=dict(task_supported=bool(obj and dest),supported=supported,ambiguity=len(takes),admissible_count=len(cmds),steps=len(history),visited_count=len(m['visited']),carrying_target=bool(carried),placed_count=len(m['placed']),draft_rule=rule),cost={'wall_seconds':time.perf_counter()-start,'generated_tokens':0,'prompt_tokens':0,'expert_calls':0})
