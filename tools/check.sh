#!/usr/bin/env bash
# The checks used most, with the settings of elbowroom.conf.
#   tools/check.sh code                       format, lints and unit tests; seconds, without the card or the model; the commit hook.
#                                             If kernels/ changed, also which kernels compile to other code than before
#   tools/check.sh quick                      unit tests, the card, reads against single steps, launches held to their bounds, images, two known texts; about two minutes,
#                                             with Mistral 5 Nano seven, and there also drafts and saved conversations, and no images
#   tools/check.sh exact                      every part of every layer, then the engine and llama.cpp, against a pass in 64-bit arithmetic; needs no llama.cpp; about two minutes.
#                                             With Mistral 5 Nano the limit is a fixed one and not llama.cpp's distance
#   tools/check.sh speed [llama.cpp folder]   gdepth: tokens/s over code, prose and reasoning, twice; the folder is that of tools/setup-llama.sh
#   tools/check.sh soak [turns]               one conversation that grows by about 750 tokens a turn, with Nano by up to 2,000 (60 turns)
#   tools/check.sh gate-exact <exact file> <rounded file>...  the accuracy gate, against a pass in 64-bit arithmetic, see CONTRIBUTING.md; needs no llama.cpp
#   tools/check.sh gate <base file>           the same figures against llama.cpp's file, for information: no verdict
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
LEAVE_MIB=2048 CTX=131072 MODEL='' MMPROJ='' DRAFT_MODEL='' ROCM_SDK='' GPU_ARCH=gfx1201 LLAMA_DIR=''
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

# q6, q5, nano-q4 and so on, see tools/model.py
quant=$(python3 -I tools/model.py quant "$MODEL" 2> /dev/null) || die "the model is not one Elbowroom runs: python3 tools/model.py check '$MODEL' says why"

what=${1:-}
draft=(--draft=3)
if [ "$quant" = nano-q4 ]; then
  # its draft block is a file of its own, found as run.sh does
  if [ -z "$DRAFT_MODEL" ]; then for f in "$(dirname "$MODEL")"/mtp-*.gguf; do [ ! -f "$f" ] || DRAFT_MODEL=$f; done; fi
  case "$what" in quick|speed|soak) [ -f "$DRAFT_MODEL" ] || die "no draft block (mtp-*.gguf) next to the model: python3 tools/model.py download --quant=nano-q4 <its folder> fetches it" ;; esac
  draft+=("--draft-model=$DRAFT_MODEL")
  # its image encoder, if it is there
  encoder=''; for f in "$(dirname "$MODEL")"/mmproj-*.gguf; do [ ! -f "$f" ] || encoder=$f; done
  # experts in page-locked RAM, as in the server: as many as fit, up to all of them
  ram=--ram=46000
  case "$what" in quick|exact) what=nano-$what ;; esac
fi

# known_texts FOLDER: two replies, which have to be those in tests/traces/
known_texts() {
  local p r
  for p in chat-hip raw-build; do
    r=0; "$E" generate "$MODEL" "prompts/$p.txt" --n=128 "${draft[@]}" --verify --pin --slots=$slots --trace="$1/$p.trace" > "$1/$p.txt" 2> "$1/$p.err" || r=1
    cmp -s "$1/$p.trace" "tests/traces/$quant-$p.trace" || r=1
    result $r "known text $p, $quant"
  done
}

case "$what" in
  nano-quick)
    out=ref/check; mkdir -p "$out"
    cargo build --release --locked 2>&1 | tail -1
    r=0; cargo test --release --locked > "$out/unit.log" 2>&1 || r=1; result $r "unit tests: $(grep -oE '[0-9]+ passed; [0-9]+ failed' "$out/unit.log" || echo 'did not build')"
    r=0; "$E" selftest > "$out/selftest.log" 2>&1 || r=1; result $r "a kernel on the card"
    "$E" tokenize "$MODEL" tests/exact/prompt.txt > "$out/exact.ids"
    "$E" tokenize "$MODEL" tests/gate-text.txt > "$out/all.ids"
    # past 2048 tokens attention reads only the ones its indexer picks
    python3 -I -c 'import json, sys; a = json.load(open(sys.argv[1])); [json.dump(a[:n], open(f"{sys.argv[2]}/{name}.ids", "w")) for name, n in (("read", 2304), ("save", 480))]' "$out/all.ids" "$out"
    known_texts "$out"
    r=0; "$E" nano-save "$MODEL" "$DRAFT_MODEL" "$out/save.ids" --n=40 "$vram" $ram > "$out/save.log" 2>&1 || r=1; result $r "conversations saved to RAM and back, bit for bit"
    r=0; ELBOW_CHECK=1 "$E" nano-draft "$MODEL" "$DRAFT_MODEL" "$out/exact.ids" --n=40 "$vram" $ram > "$out/bounds.log" 2>&1 || r=1; result $r "drafts against the exact ones, with every launch checked (ELBOW_CHECK)"
    r=0; "$E" nano-draft "$MODEL" "$DRAFT_MODEL" "$out/read.ids" --n=40 "$vram" $ram --no-exact > "$out/wide.log" 2>&1 || r=1; result $r "reads, drafts and steps of 4 against single steps, bit for bit"
    if [ -n "$encoder" ]; then
      r=0; "$E" nano-image "$MODEL" "$DRAFT_MODEL" "$encoder" tests/images/rectangle.png --n=40 "$vram" $ram > "$out/image.log" 2>&1 || r=1; result $r "an image read at once against steps, bit for bit"
    fi
    [ $failed = 0 ] || die "something failed; the logs are in $out/"
    ;;
  nano-exact)
    mkdir -p ref/check
    cargo build --release --locked 2>&1 | tail -1
    "$E" tokenize "$MODEL" tests/exact/prompt.txt > ref/check/exact.ids
    r=0; "$E" nano-parts "$MODEL" ref/check/exact.ids > ref/check/parts.log 2>&1 || r=1
    result $r "every part of every layer against the exact result, $quant"
    r=0; "$E" nano-pass "$MODEL" ref/check/exact.ids "$vram" $ram > ref/check/exact.log 2>&1 || r=1
    grep -E '^(the card|the exact pass) ' ref/check/exact.log || true
    result $r "the whole pass near the exact result, $quant"
    if [ -n "$encoder" ]; then
      r=0; "$E" check-nano-vision "$encoder" tests/images/rectangle.png --gpu > ref/check/vision.log 2>&1 || r=1
      result $r "every part of the image encoder against the exact result"
    fi
    [ $failed = 0 ] || die "the logs are parts.log, exact.log and vision.log in ref/check/"
    ;;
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
    known_texts "$out"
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
      "$E" converse "$MODEL" "$out/code.conv" "$out/prose.conv" "$out/reason.conv" --n=400 --ctx="$CTX" "$vram" "${draft[@]}" --pin --draft-vocab=65536 > "$out/run-$i.log" 2>&1 || die "it stopped: $(tail -1 "$out/run-$i.log")"
      echo "run $i"; grep '^==' "$out/run-$i.log"
    done
    ;;
  soak)
    out=ref/soak; mkdir -p "$out"
    python3 -I tools/soak.py conv "$out/soak.conv" "${2:-60}"
    # Nano always reasons first, at length: room for the answer too, and the reasoning stays in the conversation, as in the server
    replies=(--n=700); [ "$quant" != nano-q4 ] || replies=(--n=2000 --keep-reasoning)
    "$E" converse "$MODEL" "$out/soak.conv" "${replies[@]}" --ctx="$CTX" "$vram" "${draft[@]}" --pin --draft-vocab=65536 > "$out/run.log" 2>&1 || die "it stopped: $(tail -1 "$out/run.log")"
    python3 -I tools/soak.py table "$out/run.log"
    python3 -I tools/soak.py grew "$out/run.log" || die "the conversation stayed short, so this was no test of a long one"
    ;;
  gate)
    [ -f "${2:-}" ] || die "give the base file, see CONTRIBUTING.md"
    cargo build --release --locked 2>&1 | tail -1
    "$E" gate "$MODEL" "$2" --gpu
    ;;
  gate-exact)
    [ -f "${2:-}" ] && [ -f "${3:-}" ] || die "give the exact file and the rounded one, see CONTRIBUTING.md"
    cargo build --release --locked 2>&1 | tail -1
    "$E" gate "$MODEL" "${@:2}" --rounded --gpu
    ;;
  *) sed -n '2,13p' "$0" | cut -c3-; exit 2 ;;
esac
