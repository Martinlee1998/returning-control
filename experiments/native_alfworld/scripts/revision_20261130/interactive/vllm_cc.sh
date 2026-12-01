#!/bin/sh
# Project-local C build for Triton's CPython extensions; no system package changes.
set -eu
project=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
toolchain="$project/external/native-toolchain/usr"
pydev="$project/external/revision_interactive_tools/python312dev/usr/include"
export LD_LIBRARY_PATH="$toolchain/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$toolchain/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C_INCLUDE_PATH="$pydev/python3.12:$pydev:$pydev/x86_64-linux-gnu:$toolchain/include:$toolchain/include/x86_64-linux-gnu${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export PATH="$toolchain/bin:$PATH"
exec "$toolchain/bin/gcc-13" -B"$toolchain/lib/gcc/x86_64-linux-gnu/13" -B"$toolchain/libexec/gcc/x86_64-linux-gnu/13" "$@"
