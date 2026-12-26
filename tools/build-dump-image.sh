#!/usr/bin/env bash
# Builds tools/dump-image against a built llama.cpp tree.
#   tools/build-dump-image.sh <llama.cpp dir> <bin dir of its build> [output name, default dump-image]
# A CPU-only build of the tree will do.
set -eu
L=$(realpath "$1"); B=$(realpath "$2")
here=$(dirname "$0")
out=$here/../target/${3:-dump-image}
mkdir -p "$here/../target"
g++ -O2 -std=c++17 -Wall -Wno-deprecated-declarations -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" "$here/dump-image.cpp" \
  -L"$B" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$B" -o "$out"
echo "built $out"
