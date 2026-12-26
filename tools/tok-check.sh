#!/usr/bin/env bash
# Compares the engine's tokenizer with llama.cpp's on files, token for token.
#   tools/tok-check.sh <llama-tokenize> <model.gguf> <file>...
# Special tokens are parsed and escapes are left alone, in both.
set -u
ref=$1; model=$2; shift 2
elbowroom=$(dirname "$0")/../target/release/elbowroom
bad=0; total=0
for f in "$@"; do
  a=$("$ref" -m "$model" -f "$f" --ids --no-escape --log-disable 2>/dev/null | grep '^\[' | tail -1)
  b=$("$elbowroom" tokenize "$model" "$f")
  n=$(tr -cd ',' <<<"$a" | wc -c)
  total=$((total + n + 1))
  if [ -z "$a" ]; then
    echo "NO REFERENCE $f"; bad=$((bad + 1))
  elif [ "$a" = "$b" ]; then
    echo "ok        $((n + 1)) tokens  $f"
  else
    bad=$((bad + 1))
    first=$(diff <(tr ',' '\n' <<<"$a") <(tr ',' '\n' <<<"$b") | grep -m1 '^[0-9]')
    echo "MISMATCH  $((n + 1)) tokens  $f  (first difference at token line $first)"
  fi
done
echo "$# files, ~$total tokens, $bad mismatched"
[ "$bad" = 0 ]
