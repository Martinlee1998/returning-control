"""Execute the original metered Flash request under the attempt's hard wall deadline."""
import json
from pathlib import Path
import sys

from scripts.ircot_control_20261031.models import FlashModel
from scripts.timing_return_20261201.collect import Calls


def main():
    directory, ident, token_cap = sys.argv[1:]
    request = json.load(sys.stdin)
    model = FlashModel(Path(directory), max_requests=1, timeout=60)
    result = model.generate(request["messages"], int(token_cap), ident)
    sys.stdout.write(json.dumps(Calls.parse(result, request["n"])))


if __name__ == "__main__":
    main()
