"""FastDownward resident-library shim from the original native import.

The active statements below were extracted from the opening of
scripts/natural_native_20261110/native.py in the research checkout.
The old Native class is omitted because the formal worker and verifier
instantiate upstream TextWorld directly.

FastDownward's C++ library is process-global. Each research worker
keeps one loaded copy and calls its cleanup method on environment close.
The worker uses a separate process for each resident TextWorld session.
"""

import fast_downward

# Keep the same library handle for the lifetime of this native process.
_RESIDENT=fast_downward.load_lib()
fast_downward.load_lib=lambda:_RESIDENT
fast_downward.close_lib=lambda lib:lib.cleanup()

# TextWorld still defines the transition, reward and win flag.
# This import does not instantiate an environment or read a task.
# The numerical replay does not execute this shim.
