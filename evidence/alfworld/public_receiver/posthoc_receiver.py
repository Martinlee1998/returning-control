"""Public decision code extracted from scripts/natural_event_20261110/posthoc_receiver.py."""
import re
from .actors import replay
from .public_binding import normalize_initial


def repair(initial,h,s,d,mode):
 normalized=normalize_initial(initial);g,m=replay(normalized,h);cmds=sorted(s['admissible'])
 if mode in ['restore','both']:
  for item in m['carried']:
   if g['obj'] and not item.startswith(g['obj']+' '):
    origin=next((q.group(2) for x in reversed(h) if (q:=re.fullmatch(r'take (.+) from (.+)',x['action'])) and q.group(1)==item),None)
    if not origin:continue
    for a in [f'move {item} to {origin}',f'put {item} in/on {origin}',f'open {origin}',f'go to {origin}']:
     if a in cmds:return a,dict(rule='restore_wrong_pickup',item=item,origin=origin,restored_write=a.startswith(('move ','put ')))
 if mode in ['lamp','both'] and g['obj'] and any(item.startswith(g['obj']+' ') for item in m['carried']):
  eligible=g['op']=='examine' or g['op']=='put' or any((g['op'],item) in m['processed'] for item in m['carried'])
  if eligible and g['dest']:
   locations={}
   for x in h:
    if not x['action'].startswith(('go to ','open ')):continue
    loc=x['action'][6:] if x['action'].startswith('go to ') else x['action'][5:]
    for item in re.findall(r'\b'+re.escape(g['dest'])+r' \d+\b',x['observation'].lower()):locations[item]=loc
   for item,loc in sorted(locations.items()):
    # Prefer native direct use/place when available, then route to observed container.
    direct=[a for a in cmds if a==f'use {item}' or any(a in [f'move {held} to {item}',f'put {held} in/on {item}'] for held in m['carried'])]
    if direct:return direct[0],dict(rule='observed_destination',item=item,location=loc,restored_write=False)
    for a in [f'open {loc}',f'go to {loc}']:
     if a in cmds:return a,dict(rule='observed_destination',item=item,location=loc,restored_write=False)
 return d['action'],dict(rule='unchanged_strong',restored_write=False)
