#!/usr/bin/env bash
# The checks used most, with the settings of elbowroom.conf.
#   tools/check.sh code                       format, lints and unit tests; seconds, without the card or the model; the commit hook.
#                                             If kernels/ changed, also which kernels compile to other code than before
#   tools/check.sh quick                      unit tests, the card, reads against single steps, launches held to their bounds, images, two known texts; about two minutes
#   tools/check.sh exact                      every part of every layer, then the engine and llama.cpp, against a pass in 64-bit arithmetic; needs no llama.cpp; about two minutes
#   tools/check.sh speed [llama.cpp folder]   gdepth: tokens/s over code, prose and reasoning, twice; the folder is that of tools/setup-llama.sh
#   tools/check.sh soak [turns]               one conversation that grows by about 750 tokens a turn (60 turns)
#   tools/check.sh gate <base file> [<other>]  accuracy against llama.cpp, see CONTRIBUTING.md
#   tools/check.sh gate-exact <exact file> <rounded file>  the same against a pass in 64-bit arithmetic; needs no llama.cpp
# What they write goes to ref/, which git leaves alone. Stop the server first, except for `code`: two copies do not fit on one card.
set -euo pipefail
cd "$(dirname "$0")/.."
# as install.sh: rustup's Rust goes before an older one of the system
[ ! -x "$HOME/.cargo/bin/cargo" ] || PATH="$HOME/.cargo/bin:$PATH"
die() { echo "check.sh: $*" >&2; exit 1; }
failed=0
result() { if [ "$1" = 0 ]; then echo "ok      $2"; else echo "FAILED  $2"; failed=1; fi; }

if [ "${1:-}" = code ]; then
  # for the build; a clone without settings searches for the ROCm kit itself
  if [ -f elbowroom.conf ]; then
    ROCM_SDK='' GPU_ARCH=gfx1201
    . ./elbowroom.conf
    [ -z "$ROCM_SDK" ] || export ELBOW_ROCM_SDK=$ROCM_SDK
    export ELBOW_GPU_ARCH=$GPU_ARCH
  fi
  cargo fmt --version > /dev/null 2>&1 && cargo clippy --version > /dev/null 2>&1 || die "rustfmt or clippy is missing: rustup component add rustfmt clippy"
  run() { local name=$1 r=0 out; shift; out=$("$@" 2>&1) || r=1; [ $r = 0 ] || echo "$out" | tail -40; result $r "$name"; }
  run "format (cargo fmt mends it)" cargo fmt --check
  run "lints" cargo clippy --release --locked --all-targets -- -D warnings
  run "unit tests" cargo test --release --locked
  # a list to read, not a test: most changes to kernels are meant. One that was not meant shows as a name too many
  if [ -n "$(git status --porcelain -- kernels 2> /dev/null)" ]; then
    r=0; out=$(python3 -I tools/compare-kernels.py HEAD --arch="${ELBOW_GPU_ARCH:-gfx1201}" 2>&1) || r=$?
    case $r in
      0) echo "ok      kernels: $out" ;;
      1) echo "read    kernels that compile to other code than at the last commit. Is one here that you did not mean to change?"; sed 's/^/          /' <<< "$out" ;;
      *) echo "note    the kernels could not be compared with the last commit:"; tail -5 <<< "$out" | sed 's/^/          /' ;;
    esac
  fi
  exit $failed
fi

[ -f elbowroom.conf ] || die "no elbowroom.conf; run ./install.sh first"
LEAVE_MIB=2048 CTX=131072 MODEL='' MMPROJ='' ROCM_SDK='' GPU_ARCH=gfx1201 LLAMA_DIR=''
. ./elbowroom.conf
[ -f "$MODEL" ] || die "MODEL in elbowroom.conf is not a file: '$MODEL'"
[ -z "$ROCM_SDK" ] || export ELBOW_ROCM_SDK=$ROCM_SDK
export ELBOW_GPU_ARCH=$GPU_ARCH
E=target/release/elbowroom
if pgrep -x elbowroom > /dev/null; then die "the engine is running; stop it first"; fi
vram=$(./run.sh --show | grep -oE -- '--vram=[0-9]+') || exit 1
# slots per layer for the checks that take a fixed number; fewer on a smaller card. They change the time, not the result
slots=$(( (${vram#--vram=} - 5600) / 100 )); (( slots <= 64 )) || slots=64
(( slots >= 32 )) || die "too little memory for the checks: ${vram#--vram=} MiB, 8800 needed"

# q6, q5 or q5-q8table, see tools/model.py
quant=$(python3 -I tools/model.py quant "$MODEL" 2> /dev/null) || die "the model is not one Elbowroom runs: python3 tools/model.py check '$MODEL' says why"

what=${1:-}
case "$what" in
  quick)
    out=ref/check; mkdir -p "$out"
    cargo build --release --locked 2>&1 | tail -1
    r=0; cargo test --release --locked > "$out/unit.log" 2>&1 || r=1; result $r "unit tests: $(grep -oE '[0-9]+ passed; [0-9]+ failed' "$out/unit.log" || echo 'did not build')"
    r=0; "$E" selftest > "$out/selftest.log" 2>&1 || r=1; result $r "a kernel on the card"
    r=0; "$E" check-pick > "$out/pick.log" 2>&1 || r=1; result $r "choice of attention blocks, card against host"
    "$E" tokenize "$MODEL" tests/gate-text.txt > "$out/read.ids"
    r=0; "$E" check-wide "$MODEL" "$out/read.ids" --n=4096 --layerwise=4096 --pin --draft=3 "$vram" > "$out/wide.log" 2>&1 || r=1; result $r "a read against steps of 4, bit for bit"
    # past 2048 tokens the card itself chooses which cells attention reads
    r=0; ELBOW_CHECK=1 "$E" check-wide "$MODEL" "$out/read.ids" --n=2304 --layerwise=2304 --pin --draft=3 "$vram" > "$out/bounds.log" 2>&1 || r=1; result $r "the same with every launch checked (ELBOW_CHECK)"
    if [ -n "$MMPROJ" ]; then
      r=0; ELBOW_CHECK=1 "$E" check-vision "$MMPROJ" tests/images/rectangle.png --gpu > "$out/vision.log" 2>&1 || r=1; result $r "an image, encoder on the card against the host"
    else
      echo "skipped an image: no MMPROJ in elbowroom.conf"
    fi
    for p in chat-hip raw-build; do
      r=0; "$E" generate "$MODEL" "prompts/$p.txt" --n=128 --draft=3 --verify --pin --slots=$slots --trace="$out/$p.trace" > "$out/$p.txt" 2> "$out/$p.err" || r=1
      cmp -s "$out/$p.trace" "tests/traces/$quant-$p.trace" || r=1
      result $r "known text $p, $quant"
    done
    [ $failed = 0 ] || die "something failed; the logs are in $out/"
    ;;
  exact)
    mkdir -p ref/check
    cargo build --release --locked 2>&1 | tail -1
    "$E" tokenize "$MODEL" tests/exact/prompt.txt > ref/check/exact.ids
    r=0; "$E" check-parts "$MODEL" ref/check/exact.ids > ref/check/parts.log 2>&1 || r=1
    sed -n '/^relative RMS/,$p' ref/check/parts.log
    result $r "every part of every layer against the exact result, $quant"
    r=0; "$E" check-exact "$MODEL" "tests/exact/$quant.txt" --gpu > ref/check/exact.log 2>&1 || r=1
    sed -n '/^the engine.s distance/,$p' ref/check/exact.log
    result $r "no further from the exact result than llama.cpp, $quant"
    [ $failed = 0 ] || die "the logs are ref/check/parts.log and ref/check/exact.log"
    ;;
  speed)
    llama=${2:-$LLAMA_DIR}
    [ -f "$llama/src/llama-moe-cache.cpp" ] || die "give a llama.cpp folder that has src/llama-moe-cache.cpp, or run tools/setup-llama.sh"
    out=ref/gdepth; mkdir -p "$out"
    python3 -I tools/gdepth-convs.py "$llama" "$out"
    for i in 1 2; do
      "$E" converse "$MODEL" "$out/code.conv" "$out/prose.conv" "$out/reason.conv" --n=400 --ctx="$CTX" "$vram" --draft=3 --pin --draft-vocab=65536 > "$out/run-$i.log" 2>&1 || die "it stopped: $(tail -1 "$out/run-$i.log")"
      echo "run $i"; grep '^==' "$out/run-$i.log"
    done
    ;;
  soak)
    out=ref/soak; mkdir -p "$out"
    python3 -I tools/soak.py conv "$out/soak.conv" "${2:-60}"
    "$E" converse "$MODEL" "$out/soak.conv" --n=700 --ctx="$CTX" "$vram" --draft=3 --pin --draft-vocab=65536 > "$out/run.log" 2>&1 || die "it stopped: $(tail -1 "$out/run.log")"
    python3 -I tools/soak.py table "$out/run.log"
    ;;
  gate)
    [ -f "${2:-}" ] || die "give the base file, see CONTRIBUTING.md"
    [ -z "${3:-}" ] || [ -f "$3" ] || die "no such file: $3"
    # the engine's fixed limits are those of Q6
    [ "$quant" = q6 ] || [ -n "${3:-}" ] || die "for $quant give two base files, or use gate-exact, see CONTRIBUTING.md"
    cargo build --release --locked 2>&1 | tail -1
    "$E" gate "$MODEL" "$2" ${3:+"$3"} --gpu
    ;;
  gate-exact)
    [ -f "${2:-}" ] && [ -f "${3:-}" ] || die "give the exact file and the rounded one, see CONTRIBUTING.md"
    cargo build --release --locked 2>&1 | tail -1
    "$E" gate "$MODEL" "$2" "$3" --rounded --gpu
    ;;
  *) sed -n '2,11p' "$0" | cut -c3-; exit 2 ;;
esac
