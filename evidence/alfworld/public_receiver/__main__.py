"""Choose one action from a JSON object with the four public inputs on stdin."""
import json
import sys

from . import choose

print(json.dumps(choose(**json.load(sys.stdin)), ensure_ascii=False))
