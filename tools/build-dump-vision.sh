#!/usr/bin/env bash
# Builds tools/dump-vision against a built llama.cpp tree.
#   tools/build-dump-vision.sh <llama.cpp dir> <bin dir of its build> [output name, default dump-vision]
# A CPU-only build of the tree will do.
set -eu
L=$(realpath "$1"); B=$(realpath "$2")
here=$(dirname "$0")
out=$here/../target/${3:-dump-vision}
mkdir -p "$here/../target"
g++ -O2 -std=c++17 -Wall -Wno-deprecated-declarations -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" "$here/dump-vision.cpp" \
  -L"$B" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$B" -o "$out"
echo "built $out"
