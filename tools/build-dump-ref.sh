#!/usr/bin/env bash
# Builds tools/dump-ref against a built llama.cpp tree. Run it where that tree was built.
#   tools/build-dump-ref.sh <llama.cpp dir> [build dir name, default build-rocm]
set -eu
L=$(realpath "$1"); B=$L/${2:-build-rocm}/bin
here=$(dirname "$0")
mkdir -p "$here/../target"
g++ -O2 -std=c++17 -Wall -Wno-deprecated-declarations -I"$L/include" -I"$L/ggml/include" "$here/dump-ref.cpp" \
  -L"$B" -lllama -lggml -lggml-base -Wl,-rpath,"$B" -o "$here/../target/dump-ref"
echo "built $here/../target/dump-ref"
