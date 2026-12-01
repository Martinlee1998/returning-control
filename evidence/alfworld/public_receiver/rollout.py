"""Public decision code extracted from scripts/natural_event_20261110/rollout.py."""
from .search_receiver import route_action


def strong(ordinary,model,initial,h,s):
 from .public_binding import normalize_initial
 normalized=normalize_initial(initial)
 d=ordinary.choose(normalized,h,s['admissible']);d['base_action']=d['action'];d['action']=route_action(ordinary,model,'target',normalized,h,s['admissible']);return d
